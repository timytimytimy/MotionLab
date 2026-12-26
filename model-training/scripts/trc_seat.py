"""Minimum-norm change on the source shoulder chart at fixed hands and bar."""

import sys
from pathlib import Path

import fcl
import mujoco as mj
import numpy as np
from rib_blade import mesh
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from trc_fixture import build, starts
from trc_rig import source_pose
from trc_static_bar import axes, balance, columns, save, sites
from upper_common import limits
from upper_joint import AC, JOINTS, SC, closest, meshes


def fit(r, s, pose, bounds, offset=None):
    m, d = r.m, r.d
    names = [j + "_" + s for j in [*SC, *AC, *JOINTS]]
    ix = [r.names.index(n) for n in names]
    x0 = np.array([pose[n] for n in names])
    box = [bounds.get(n, r.ex.source_ranges[n]) for n in names]
    if getattr(r, "preserve_margin", False):
        lo, hi = np.asarray(box).T
        margin = min(np.r_[x0[5:] - lo[5:], hi[5:] - x0[5:]])
        if margin <= 0:
            raise ValueError("no interior")
        box[5:] = list(zip(lo[5:] + margin, hi[5:] - margin, strict=True))
    link = "scapula_" + s
    cap = d.body("capitate_" + s)
    O = d.geom("bar_load").xpos.copy()
    R = d.geom("bar_load").xmat.reshape(3, 3).copy()
    P = cap.xpos.copy()
    Q = cap.xmat.reshape(3, 3).copy()
    k = m.geom(link).dataid[0]
    v = m.mesh_vert[m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]].astype(
        float
    )

    def equality(x):
        B = r.ex.forward(d, pose | dict(zip(names, x, strict=True)))[:, ix]
        g = d.geom(link)
        p = closest((v @ g.xmat.reshape(3, 3).T + g.xpos - O) @ R)
        normal = p.copy()
        normal[2] = 0
        dist = np.linalg.norm(normal)
        jac = np.empty((3, m.nv))
        mj.mj_jac(m, d, jac, None, O + R @ p, m.body(link).id)
        J = np.empty((6, m.nv))
        mj.mj_jacBody(m, d, J[:3], J[3:], m.body("capitate_" + s).id)
        w = Rotation.from_matrix(cap.xmat.reshape(3, 3) @ Q.T).as_rotvec()
        K = np.cross(w, np.eye(3)).T
        a = np.linalg.norm(w)
        coef = 1 / 12 if a < 1e-5 else (1 - a / (2 * np.tan(a / 2))) / a**2
        J[3:] = (np.eye(3) - 0.5 * K + coef * K @ K) @ J[3:]
        equality.jac = np.vstack([J, (R @ normal / dist) @ jac]) @ B
        return np.r_[cap.xpos - P, w, dist - 0.0145]

    target = x0 if offset is None else x0 + offset
    ans = minimize(
        lambda x: 0.5 * np.dot(x - target, x - target),
        x0,
        method="SLSQP",
        bounds=box,
        jac=lambda x: x - target,
        constraints=[{"type": "eq", "fun": equality, "jac": lambda x: equality.jac}],
        options={"maxiter": 100, "ftol": 1e-12},
    )
    err = max(abs(equality(ans.x)))
    if not ans.success or err > 1e-9:
        raise ValueError((s, err, ans.message))
    pose.update(zip(names, ans.x, strict=True))
    return np.degrees(max(abs(ans.x - x0))), err


def seat(r, case, q, bounds, offset=None):
    m, d = r.m, r.d
    r.read(case["frame"])
    r.equipment.target_pose = q[-7:]
    r.forward(q[:-7])
    pose = source_pose(r.ex, r.idx, q)
    if offset is not None:
        r.fixed_sites = [z for z in sites(r) if z[0] != "back"]
        bodies = {z[1] for z in r.fixed_sites}
        ids = [
            i
            for i in range(m.ngeom)
            if m.body(m.geom_bodyid[i]).name in bodies or i == r.equipment.geom
        ]
        previous = d.geom_xpos[ids].copy(), d.geom_xmat[ids].copy()
    changes = [fit(r, s, pose, bounds, offset) for s in "rl"]
    q1 = d.qpos.copy()
    r.forward(q1[:-7])
    if offset is not None:
        for x, y in zip(previous, [d.geom_xpos[ids], d.geom_xmat[ids]], strict=True):
            if np.max(abs(x - y)) > 1e-9:
                raise ValueError(
                    [
                        m.body(m.geom_bodyid[i]).name
                        for i, z in zip(ids, x - y, strict=True)
                        if max(abs(z)) > 1e-9
                    ]
                )
    shaft = d.geom("bar_load")
    R = shaft.xmat.reshape(3, 3)
    cyl = fcl.CollisionObject(fcl.Cylinder(0.0145, 2.2), fcl.Transform(R, shaft.xpos))
    gaps = []
    native = []
    for _, name, vertices in meshes(m, d, shaft.xpos, R):
        if not name:
            continue
        obj, _ = mesh(m, d, name)
        dist = fcl.distance(obj, cyl, fcl.DistanceRequest(), fcl.DistanceResult())
        res = fcl.CollisionResult()
        fcl.collide(obj, cyl, fcl.CollisionRequest(), res)
        if name.startswith("scapula_"):
            p = closest(vertices)
            if (
                np.max(abs(vertices[:, 2])) >= 1.1
                or abs(np.linalg.norm(p[:2]) - 0.0145) > 1e-9
            ):
                raise ValueError("projected support plane")
            n = R @ np.r_[p[:2] / np.linalg.norm(p[:2]), 0.0]
            flags = []
            for h in [-1e-6, 1e-6]:
                neighbor = fcl.CollisionObject(
                    fcl.Cylinder(0.0145, 2.2), fcl.Transform(R, shaft.xpos + h * n)
                )
                result = fcl.CollisionResult()
                fcl.collide(obj, neighbor, fcl.CollisionRequest(), result)
                flags.append(bool(result.is_collision))
            native.append((dist, bool(res.is_collision), *flags))
            continue
        if not np.isfinite(dist) or (dist < 0) != bool(res.is_collision):
            raise ValueError("mesh consistency")
        gaps.append(dist)
    if (
        len(gaps) != 16
        or len(native) != 2
        or min(gaps) < 0
        or not np.isfinite([z[0] for z in native]).all()
    ):
        raise ValueError("mesh count")
    report = {
        "frame": case["frame"],
        "chart": case["chart"],
        "max_change_deg": max(z[0] for z in changes),
        "fit_error": max(z[1] for z in changes),
        "scapula_zero_hits": sum(z[1] for z in native),
        "zero_disagreement": sum(bool(z[0] < 0) != z[1] for z in native),
        "outward_hits": sum(z[2] for z in native),
        "inward_hits": sum(z[3] for z in native),
        "other_mesh_collisions": sum(x < 0 for x in gaps),
        "min_mesh_mm": 1000 * min(gaps) if min(gaps) >= 0 else None,
    }
    return q1, report


def run(r, cases, dest):
    bounds = limits(r.folder)
    names, idx = axes(r)
    rows = []
    for case, q in cases:
        _q1, report = seat(r, case, q, bounds)
        print(report, flush=True)
        r.endpoint()
        M = r.M[idx]
        M = M[:, np.any(M != 0, axis=0)]
        contacts = list(sites(r))
        gaps = [z[-1] for z in contacts if z[0] == "back"]
        if len(contacts) != 12 or len(gaps) != 2 or max(abs(np.array(gaps))) > 1e-6:
            raise ValueError("contact")
        for outer in (False, True):
            J = columns(r, idx, contacts, outer)
            for kg in [5, 20]:
                result = balance(
                    M, r.target[idx], J, np.r_[-kg * r.m.opt.gravity, np.zeros(3)]
                )
                if result is None:
                    raise ValueError("shaft")
                gap, dual, w, check = result
                rows.append(
                    {
                        **report,
                        "outer": outer,
                        "kg": kg,
                        "peak_Nm": gap,
                        "dual_Nm": dual,
                        "max_check": check,
                        "axes": " ".join(
                            names[j] for j in np.flatnonzero(abs(w) > 1e-7)
                        ),
                    }
                )
        save(dest, "seat", rows)


if __name__ == "__main__":
    folder, lib, source, root, poses, cache, dest = map(Path, sys.argv[1:])
    rig = build(folder, lib, source, 20)
    run(rig, starts(rig, root, poses, cache), dest)
