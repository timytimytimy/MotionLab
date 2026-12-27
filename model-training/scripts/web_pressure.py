"""Centroidal wrench and support polygon for offline unloaded motion search."""

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull


def pressure(com, force, rate):
    """Moment about world origin: (y Fz, -x Fz, Mz) on the ground plane."""
    tau = rate + np.cross(com, force)
    if not np.isfinite([com, force, rate]).all() or np.any(force[..., 2] <= 0):
        raise ValueError("nonpositive vertical support")
    return np.stack([-tau[..., 1], tau[..., 0]], axis=-1) / force[..., 2, None]


def motion(m, q, v):
    d = mj.MjData(m)
    samples = []
    footprints = []
    for x, u in zip(q, v, strict=True):
        d.qpos[:] = x
        d.qvel[:] = u
        mj.mj_step1(m, d)
        mj.mj_subtreeVel(m, d)
        samples.append(
            np.array([d.subtree_com[1], d.subtree_linvel[1], d.subtree_angmom[1]])
        )
        pts = [
            c.pos[:2].copy()
            for c in d.contact
            if m.geom("floor").id in c.geom and c.efc_address >= 0
        ]
        if len(pts) < 3:
            raise ValueError("insufficient floor support")
        footprints.append(ConvexHull(pts).equations)
    return (*np.array(samples).transpose(1, 0, 2), footprints)


def targets(m, q, v, dt=0.01):
    com, speed, angular, footprints = motion(m, q, v)
    force = m.body_subtreemass[1] * (
        np.gradient(speed, dt, axis=0, edge_order=2) - m.opt.gravity
    )
    rate = np.gradient(angular, dt, axis=0, edge_order=2)
    cop = pressure(com, force, rate)
    margins = np.array(
        [-(h[:, :2] @ p + h[:, 2]).max() for h, p in zip(footprints, cop, strict=True)]
    )
    return force, rate, cop, margins


def costs(m, d, B, pred, course, i, j):
    # Ground reaction in world coordinates from translational root rows.
    # Works for both elliptic and pyramidal friction cones.
    n = pred.shape[1]
    F = np.zeros((3, n))
    moment = np.zeros_like(F)
    floor = m.geom("floor").id
    for c in d.contact:
        r = c.efc_address
        if floor not in c.geom or r < 0:
            continue
        size = 2 * (c.dim - 1) if mj.mj_isPyramidal(m) and c.dim > 1 else c.dim
        sl = slice(r, r + size)
        f = B[sl, :3].T @ pred[sl]
        F += f
        moment += np.cross(c.pos - d.subtree_com[1], f.T).T
    force, rate, cop, _ = course
    region = slice(min(i, j), j + 1)
    desired = force[region].mean(0)
    L = rate[region].mean(0)
    xy = cop[region].mean(0)
    height = d.subtree_com[1, 2]
    # First moments avoid dividing by a predicted, possibly zero normal force.
    ground = moment + np.cross(d.subtree_com[1], F.T).T
    error = np.array([-ground[1], ground[0]]) - xy[:, None] * F[2]
    return (
        np.vstack([F, moment[:2] / height, error / height])
        / np.sqrt(m.body_subtreemass[1]),
        np.r_[desired, L[:2] / height, 0, 0] / np.sqrt(m.body_subtreemass[1]),
    )


def posture_report(m, reference, seed):
    """Inspect depth, technique and static vs moving support on matched reset geometry."""
    from high_knee import check_model
    from web_technique import measure

    check_model(reference)
    check_model(seed)
    if reference["target_stance"] != seed["stance"] or reference["bar_kg"]:
        raise ValueError("expected matched unloaded stance")
    q = reference["qpos"].copy()
    q[:, 2] += seed["alignment_z_m"]
    np.testing.assert_allclose(q[0], seed["q0"], atol=1e-7, rtol=0)
    metrics, _, _ = measure(m, mj.MjData(m), reference)
    k = metrics["frame"]
    static = targets(m, np.tile(q[k], (3, 1)), np.zeros((3, m.nv)))
    moving = targets(m, q, reference["qvel"])
    keys = (
        "hip_above_knee_mm",
        "hip_bottom_deg",
        "knee_bottom_deg",
        "ankle_bottom_deg",
        "lumbar_flexion_delta_deg",
        "hip_external_rotation_bottom_r_deg",
        "knee_outward_r_mm",
        "wrist_forward_mm",
    )
    return {
        **{key: metrics[key] for key in keys},
        "com_x_delta_mm": 1000 * (reference["com"][k, 0] - reference["com"][0, 0]),
        "static_margin_mm": 1000 * min(static[3]),
        "motion_margin_mm": 1000 * min(moving[3]),
    }


def timing(m, q, v, dt=0.01, steps=None):
    """Monotone time warp. Optimize action timing, never pose or physical parameters."""
    from scipy.interpolate import CubicSpline
    from scipy.optimize import least_squares

    com, speed, L, hulls = motion(m, q, v)
    t = np.arange(len(q)) * dt
    steps = len(q) - 1 if steps is None else steps
    if not 1 <= steps <= 250:
        raise ValueError("reserve 50 standing steps")
    duration = steps * dt
    knots = np.linspace(0, t[-1], 17)
    basis = CubicSpline(knots, np.eye(len(knots)))(t)
    a = np.gradient(speed, dt, axis=0, edge_order=2)
    rate = np.gradient(L, dt, axis=0, edge_order=2) / m.body_subtreemass[1]
    ell = L / m.body_subtreemass[1]
    rows = np.vstack(hulls)
    frames = np.repeat(np.arange(len(q)), [len(h) for h in hulls])

    def warp(x):
        pace = np.exp(basis @ x)
        u = np.r_[0, np.cumsum(pace[:-1] + pace[1:])]
        return u * duration / u[-1], pace * duration / (0.5 * dt * u[-1])

    def residual(x):
        _, pace = warp(x)
        z = pace[:, None] ** -2
        b = 0.5 * np.gradient(z, dt, axis=0)
        # d²c/dt² = c''(s) z + c'(s) z'/2, z=(ds/dt)².
        f = a * z + speed * b - m.opt.gravity
        tau = rate * z + ell * b + np.cross(com, f)
        h = np.stack([-tau[:, 1], tau[:, 0], f[:, 2]], axis=1)
        violation = (rows * h[frames]).sum(1) + 0.01 * f[frames, 2]
        return np.r_[
            np.maximum(0, violation),
            np.minimum(f[:, 2], 0),
            0.04 * x,
            0.14 * np.diff(x, 2),
        ]

    x = least_squares(
        residual, np.zeros(len(knots)), bounds=(-0.65, 0.65), max_nfev=40
    ).x
    u, _ = warp(x)
    return np.clip(CubicSpline(u, t)(np.arange(steps + 1) * dt), 0, t[-1])


def retime(m, reference_curves, reference, dz, out, steps=None, keep_original=False):
    from high_knee import check_model, model_id
    from scipy.interpolate import CubicSpline
    from scipy.spatial.transform import Rotation
    from squat_stance import rates
    from trc_ranges import violations

    with np.load(reference) as a:
        check_model(a)
        data = dict(a)
    if (
        model_id() == "legacy"
        or data["reset_allowed"]
        or data["bar_kg"]
        or data["dt"] != 0.01
        or str(data["provenance"]) != "synthetic-web-ik"
    ):
        raise ValueError("offline unloaded IK only")
    q = data["qpos"].copy()
    q[:, 2] += dz
    v = data["qvel"]
    try:
        old = targets(m, q, v)
    except ValueError as exc:
        print(reference.stem, "rejected", exc, flush=True)
        return
    u = timing(m, q, v, steps=steps)
    if (np.diff(u) <= 0).any():
        raise ValueError("motion reversed")
    t = np.arange(len(q)) * 0.01
    y = CubicSpline(t, q)(u)
    y[:, 3:7] /= np.linalg.norm(y[:, 3:7], axis=1, keepdims=True)
    from high_knee import remap

    for i in range(1, len(y) - 1):
        y[i] = remap(m, reference_curves, y[i])
    y[[0, -1]] = q[[0, -1]]
    v, acc = rates(m, y, 0.01)
    try:
        new = targets(m, y, v)
    except ValueError as exc:
        print(reference.stem, "rejected", exc, flush=True)
        return
    if keep_original and old[3].min() >= 0 and old[3].min() > new[3].min():
        # Subject the original to the same range, foot and depth checks below.
        print(reference.stem, "original timing retained", flush=True)
        y, v, acc, u, new = q.copy(), data["qvel"], data["qacc"], t, old
    com, points, rot = [], [], []
    d = mj.MjData(m)
    ids = [m.body("calcn_" + s).id for s in "rl"]
    y[:, 2] -= dz
    for x in y:
        if list(violations(m, x)):
            raise ValueError("range")
        d.qpos[:] = x
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        com.append(d.subtree_com[1].copy())
        points.append(d.xpos[ids])
        rot.append(d.xmat[ids].reshape(2, 3, 3))
    com = np.array(com)
    err = np.linalg.norm(np.array(points) - points[0], axis=2).max()
    angle = (
        Rotation.from_matrix(
            (np.array(rot) @ rot[0].transpose(0, 2, 1)).reshape(-1, 3, 3)
        )
        .magnitude()
        .max()
    )
    depth = com[0, 2] - com[:, 2].min()
    print(
        reference.stem,
        *[
            round(z, 3)
            for z in (
                1000 * old[3].min(),
                1000 * new[3].min(),
                1000 * err,
                np.degrees(angle),
                1000 * depth,
            )
        ],
        flush=True,
    )
    if (
        err > 0.001
        or angle > np.radians(0.5)
        or abs(depth * 1000 - data["goal_mm"]) > 1
        or new[3].min() < max(0.0, old[3].min())
    ):
        return
    data.update(
        qpos=y,
        qvel=v,
        qacc=acc,
        com=com,
        clock_s=u,
        required_cop=new[2],
        support_margin=new[3],
    )
    np.savez(out / reference.name, **data)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from high_knee import check_model
    from rib_backward import DiscreteTrial

    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int)
    parser.add_argument("--keep-original", action="store_true")
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    e = DiscreteTrial(task="dip", posture="girdle", ms=0.5, horizon=300)
    e.enable_contact()
    e.reset(seed=7)
    try:
        for p in sorted((args.root / "check").glob("*.npz")):
            with np.load(p) as seed:
                check_model(seed)
                retime(
                    e.m,
                    e.session.cache["reset"][1].curves,
                    args.root / "native" / p.name,
                    float(seed["alignment_z_m"]),
                    args.out,
                    args.steps,
                    args.keep_original,
                )
    finally:
        e.close()
