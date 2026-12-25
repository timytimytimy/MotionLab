"""First-contact sweep for the thoracic proxy. Not a task pose or a force law."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from body_variant import AC, SC
from exact_joints import Exact
from joint_start import Joint
from native_contact import wrist
from native_report import save
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation
from source_envelope import install


def build(folder, *, paired=False):
    j = Joint(folder)

    def add(s):
        wrist(s)
        j.add(s)
        b = s.worldbody.add_body(name="probe", mocap=True)
        b.add_geom(
            name="shaft",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            size=[0.0145, 1.1, 0],
            contype=0,
            conaffinity=0,
        )
        b = s.worldbody.add_body(name="bench_probe", mocap=True, pos=[0, 0, 5])
        b.add_geom(
            name="bench",
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[0.025, 0.23, 0.15],
            contype=0,
            conaffinity=0,
        )

        if paired:
            for side in "rl":
                for obj in ("shaft", "bench"):
                    s.add_pair(geomname1=obj, geomname2="scapula_" + side, condim=1)

    ex = Exact(folder, free_shoulders="chart", probe_hook=add)
    install(ex)
    return ex


def meshes(m, d, base, R):
    for i in range(m.ngeom):
        g = m.geom(i)
        b = m.body(g.bodyid[0]).name
        if g.type[0] != mj.mjtGeom.mjGEOM_MESH or b not in (
            "torso",
            "scapula_r",
            "scapula_l",
            "clavicle_r",
            "clavicle_l",
            "neck",
        ):
            continue
        k = g.dataid[0]
        start = m.mesh_vertadr[k]
        v = m.mesh_vert[start : start + m.mesh_vertnum[k]].astype(float)
        yield (
            b,
            g.name,
            (v @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i] - base) @ R,
        )


def signed(v, x, y, bench):
    t = v - [x, y, 0.0]
    if bench:
        a = abs(t) - [0.025, 0.23, 0.15]
        return np.linalg.norm(np.maximum(a, 0), axis=1) + np.minimum(a.max(1), 0)
    if np.max(abs(t[:, 2])) >= 1.1:
        raise ValueError("outside shaft")
    return np.linalg.norm(t[:, :2], axis=1) - 0.0145


def extent(m, d, g, base, R, y, direction, bench):
    p = (d.geom_xpos[g] - base) @ R
    mat = R.T @ d.geom_xmat[g].reshape(3, 3)
    size = m.geom_size[g]

    def support(t):
        n = np.array([direction, t, 0.0])
        local = mat.T @ n
        if m.geom_type[g] == mj.mjtGeom.mjGEOM_CAPSULE:
            delta = (
                size[0] * n / np.linalg.norm(n)
                + size[1] * np.sign(local[2]) * mat[:, 2]
            )
        elif m.geom_type[g] == mj.mjtGeom.mjGEOM_ELLIPSOID:
            delta = mat @ (size**2 * local) / np.linalg.norm(size * local)
        else:
            raise ValueError("unexpected shape")
        return p + delta

    if bench:
        v = support(0)
        if abs(v[1] - y) > 0.23 or abs(v[2]) > 0.15:
            # Infinite plane is an upper bound whenever the point lies outside.
            return direction * v[0] + 0.025, v, False
        return direction * v[0] + 0.025, v, True

    def objective(t):
        v = support(t)
        return direction * v[0] + t * (v[1] - y) + 0.0145 * np.hypot(1, t)

    ans = minimize_scalar(objective, bounds=(-1000, 1000), method="bounded")
    v = support(ans.x)
    return ans.fun, v, abs(ans.x) < 999 and abs(v[2]) < 1.1


def sweep(ex, d, B, deg):
    m = ex.m
    base = d.body("torso").xpos.copy()
    R = d.body("torso").xmat.reshape(3, 3).copy()
    cloud = list(meshes(m, d, base, R))
    pads = [
        i
        for i in range(m.ngeom)
        if m.geom_contype[i] and m.body(m.geom_bodyid[i]).name in ("torso", "thorax")
    ]
    columns = [ex.names.index(n + "_" + side) for side in "rl" for n in SC + AC]
    d.mocap_quat[:] = np.roll(Rotation.from_matrix(R).as_quat(), 1)
    heights = {
        i: float(((d.geom(f"torso_geom_{13 - i}").xpos - base) @ R)[1])
        for i in range(1, 11)
    }
    for obj, level, direction in (
        [("shaft", i, -1) for i in range(1, 6)]
        + [("shaft", i, 1) for i in range(5, 11)]
        + [("bench", 6, -1)]
    ):
        bench = obj == "bench"
        probe = m.geom(obj).id
        y = heights[level]

        u, g, point, valid = max(
            (u, i, v, ok)
            for i in pads
            for u, v, ok in [extent(m, d, i, base, R, y, direction, bench)]
        )
        if not valid:
            raise ValueError((obj, level, g, point))
        d.mocap_pos[:] = [0, 0, 5]
        d.mocap_pos[int(bench)] = base + R @ np.array(
            [direction * (u - 0.0001), y, 0.0]
        )
        mj.mj_fwdPosition(m, d)
        native = mj.mj_geomDistance(m, d, g, probe, 0.01, None)
        err = float(signed(point[None, :], direction * u, y, bench)[0])
        jac = np.zeros((3, m.nv))
        mj.mj_jac(m, d, jac, None, base + R @ point, m.geom_bodyid[g])
        paths = {
            name: float(signed(v, direction * u, y, bench).min())
            for _, name, v in cloud
        }
        worst = min(paths, key=paths.get)
        yield {
            "elevation_deg": deg,
            "face": "bench" if bench else ("back" if direction < 0 else "chest"),
            "level": level,
            "proxy": m.geom(g).name or "torso",
            "x_mm": direction * u * 1000,
            "height_mm": y * 1000,
            "residual_mm": 1000 * err,
            "native_inset_mm": 1000 * native,
            "worst": worst,
            "vertex_mm": 1000 * paths[worst],
            "right_mm": 1000 * paths["scapula_r"],
            "left_mm": 1000 * paths["scapula_l"],
            "girdle_jac_norm": np.linalg.norm((jac @ B)[:, columns]),
        }


def audit(folder):
    ex = build(folder)
    link = Exact(folder)
    d = mj.MjData(ex.m)
    ref = mj.MjData(link.m)
    for deg in (0, 30, 60, 90):
        q = {"shoulder_elv_" + s: np.deg2rad(deg) for s in "rl"}
        link.forward(ref, q)
        for side in "rl":
            for key in SC + AC:
                n = key + "_" + side
                q[n] = ref.joint(n).qpos[0]
        B = ex.forward(d, q)
        for row in sweep(ex, d, B, deg):
            margin = min(
                min(q[n] - ex.m.joint(n).range[0], ex.m.joint(n).range[1] - q[n])
                for n in q
            )
            yield row | {"shoulder_margin_deg": np.rad2deg(margin)}


if __name__ == "__main__":
    save(Path(sys.argv[2]), "upper", list(audit(Path(sys.argv[1]))))
