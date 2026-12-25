"""Scapula-only contact fixture. Quantify direct transmission without adding tissue."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
from upper_contact import AC, SC, Exact, Rotation, build, meshes, save, signed


def onset(v, y, bench):
    if bench:
        # First intersection with a finite rectangular face, including edge crossings.
        limits = np.array([0.23, 0.15])
        yz = v[:, 1:] - [y, 0]
        sol = linprog(
            v[:, 0],
            A_ub=np.vstack((yz.T, -yz.T)),
            b_ub=np.tile(limits, 2),
            A_eq=np.ones((1, len(v))),
            b_eq=[1],
            bounds=(0, None),
            method="highs",
        )
        if not sol.success:
            raise ValueError("outside bench span")
        return 0.025 - sol.fun
    if np.max(abs(v[:, 2])) >= 1.1:
        raise ValueError("end cap")
    radius = 0.0145
    p = v[ConvexHull(v[:, :2]).vertices, :2] - [0, y]
    # Maximum of -x + sqrt(r²-y²) along every projected hull edge.
    best = -np.inf
    for a, b in zip(p, np.roll(p, -1, axis=0), strict=True):
        if a[1] > b[1]:
            a, b = b, a
        low, high = max(-radius, a[1]), min(radius, b[1])
        if low > high:
            continue
        if a[1] == b[1]:
            x = min(a[0], b[0])
            z = a[1]
        else:
            dx, dy = b - a
            z = np.clip(-radius * dx / np.hypot(dx, dy), low, high)
            x = a[0] + (z - a[1]) * dx / dy
        best = max(best, -x + np.sqrt(max(0, radius**2 - z**2)))
    return best


def contact(ex, d, B, deg):
    m = ex.m
    base = d.body("torso").xpos.copy()
    R = d.body("torso").xmat.reshape(3, 3).copy()
    cloud = {b: v for b, _, v in meshes(m, d, base, R) if b.startswith("scapula_")}
    d.mocap_quat[:] = np.roll(Rotation.from_matrix(R).as_quat(), 1)
    for level in range(1, 7):
        bench = level == 6
        obj = "bench" if bench else "shaft"
        probe = m.geom(obj).id
        y = float(((d.geom(f"torso_geom_{13 - level}").xpos - base) @ R)[1])
        for side in "rl":
            name = "scapula_" + side
            g = m.geom(name).id
            v = cloud[name]
            u = onset(v, y, bench)
            if not np.isfinite(u):
                continue
            columns = [ex.names.index(n + "_" + side) for n in SC + AC]

            def sample(value, *, bench=bench, y=y, g=g, probe=probe):
                d.mocap_pos[:] = [0, 0, 5]
                d.mocap_pos[int(bench)] = base + R @ [-value, y, 0.0]
                d.qacc[:] = 0
                mj.mj_inverse(m, d)
                return [
                    (i, c)
                    for i, c in enumerate(d.contact)
                    if set(c.geom) == {probe, g} and c.efc_address >= 0
                ]

            before = sample(u + 0.0001)
            if before:
                raise ValueError("premature contact")
            hits = sample(u - 0.0001)
            if not hits:
                raise ValueError((deg, level, side, "miss"))
            response = np.zeros(m.nv)
            independent = np.zeros(m.nv)
            total = 0.0
            for i, c in hits:
                f = np.zeros(6)
                mj.mj_contactForce(m, d, i, f)
                force = (1 if c.geom2 == g else -1) * (f[:3] @ c.frame.reshape(3, 3))
                mj.mj_applyFT(
                    m, d, force, np.zeros(3), c.pos, m.geom_bodyid[g], response
                )
                single = np.zeros(d.nefc)
                single[c.efc_address] = d.efc_force[c.efc_address]
                temp = np.zeros(m.nv)
                mj.mj_mulJacTVec(m, d, temp, single)
                independent += temp
                total += f[0]
            np.testing.assert_allclose(response, independent, atol=1e-8, rtol=0)
            if not total > 0:
                raise ValueError("no response")
            yield {
                "elevation_deg": deg,
                "face": obj,
                "level": level,
                "side": side,
                "onset_mm": 1000 * u,
                "vertex_at_onset_mm": 1000 * signed(v, -u, y, bench).min(),
                "normal_N": total,
                "girdle_arm_norm_m": np.linalg.norm((response @ B)[columns]) / total,
                "transmission_error": abs(response - independent).max(),
            }


def audit(folder):
    ex = build(folder, paired=True)
    ref = build(folder)
    for key in (
        "body_mass",
        "body_inertia",
        "body_ipos",
        "dof_armature",
        "jnt_range",
        "actuator_gainprm",
    ):
        np.testing.assert_array_equal(getattr(ex.m, key), getattr(ref.m, key))
    link = Exact(folder)
    d = mj.MjData(ex.m)
    src = mj.MjData(link.m)
    for deg in (0, 30, 60, 90):
        q = {"shoulder_elv_" + s: np.deg2rad(deg) for s in "rl"}
        link.forward(src, q)
        for side in "rl":
            for key in SC + AC:
                n = key + "_" + side
                q[n] = src.joint(n).qpos[0]
        B = ex.forward(d, q)
        yield from contact(ex, d, B, deg)


if __name__ == "__main__":
    save(Path(sys.argv[2]), "blade", list(audit(Path(sys.argv[1]))))
