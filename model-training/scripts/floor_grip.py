"""Prescribed vertical wrist carriage, free short bar with two plates, fixed floor."""

import json

import clarabel as cl
import mujoco as mj
import numpy as np
import scipy.sparse as sp
from grip_audit import duplicates
from grip_jig import hand_spec


def model(side="r", mass=5, *, wrist=False, chart=None):
    s = hand_spec(side, True, wrist=wrist)
    s.body("Full Body").add_joint(
        name="carriage", type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], limited=False
    )
    s.worldbody.add_geom(
        name="ground",
        type=mj.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.01],
        contype=8,
        conaffinity=0,
    )
    b = s.worldbody.add_body(name="load")
    b.add_freejoint()
    b.add_geom(
        name="rod",
        type=mj.mjtGeom.mjGEOM_CYLINDER,
        size=[0.0145, 0.13, 0],
        mass=1,
        contype=0,
        conaffinity=5,
    )
    for i in [-1, 1]:
        b.add_geom(
            name=f"plate{i}",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            size=[0.1, 0.01, 0],
            pos=[0, 0, i * 0.115],
            mass=(mass - 1) / 2,
            contype=0,
            conaffinity=8,
        )
    if chart is not None:
        chart.install(s)
    m = s.compile()
    m.geom_contype[duplicates(m)] = 0
    assert (
        m.nv == 27 + 2 * int(wrist) + 2 * int(chart is not None)
        and m.joint("carriage").id == 0
    )
    if chart is not None:
        chart.bind(m)
    return m


def initial(m, side, level, *, centre=None):
    d = mj.MjData(m)
    for i in range(1, m.nv - 6):
        n = m.joint(i).name
        if n.startswith(("mc", "pm", "md")) and "flexion" in n:
            d.qpos[i] = 0.6
    d.joint("cmc_flexion_" + side).qpos[0] = 0.7
    mj.mj_forward(m, d)
    w = d.body("lunate_" + side)
    R = w.xmat.reshape(3, 3)
    p = w.xpos + R @ [0, -0.075, -0.035 if side == "r" else 0.035]
    d.qpos[0] = 0.1 - p[2]
    d.qpos[-7:-4] = [p[0], p[1], 0.1]
    if centre is not None:
        # The shaft axis at initialization is world X. Preserve height and depth.
        d.qpos[-7] += centre(m, d, p)
    d.qpos[-4:] = [2**-0.5, 0, 2**-0.5, 0]
    for n in [f"{k}{i}" for k in ("FDP", "FDS") for i in range(2, 6)] + ["FPL", "OP"]:
        d.ctrl[m.actuator(n + ("_left" if side == "l" else "")).id] = level
    mj.mj_forward(m, d)
    return d


def lift(t):
    x = np.clip((t - 0.3) / 0.6, 0, 1)
    return 0.10 * x**3 * (10 - 15 * x + 6 * x * x)


def rigid(m, d, acc, chart=None):
    h = m.opt.timestep
    M = np.empty((m.nv, m.nv))
    mj.mj_fullM(m, M, d.qM)
    # Eliminate the prescribed proximal speed, retaining inertia coupling.
    v = d.qvel[1:]
    force = d.qfrc_passive + d.qfrc_actuator - d.qfrc_bias
    damping = np.diag(m.dof_damping)
    if chart is not None:
        P, curvature = chart.basis()
        force = P.T @ (force - M @ curvature)
        M = P.T @ M @ P
        damping = P.T @ damping @ P
        v = chart.speed[1:]
    rhs = M[1:, 1:] @ v + h * force[1:]
    rhs -= h * M[1:, 0] * acc
    M = M[1:, 1:] + h * damping[1:, 1:]
    J = []
    gaps = []
    for c in d.contact:
        a, b = np.empty((2, 3, m.nv))
        mj.mj_jac(m, d, a, None, c.pos, int(m.geom_bodyid[c.geom[0]]))
        mj.mj_jac(m, d, b, None, c.pos, int(m.geom_bodyid[c.geom[1]]))
        J.append(c.frame.reshape(3, 3) @ (b - a))
        gaps.append(c.dist / h)
    # Velocity bounds for all finger and optional wrist joints, no soft stops.
    idx = np.arange(1, m.nv - 6)
    limits = m.jnt_range[idx] - d.qpos[idx, None]
    if chart is not None:
        J = [j @ P for j in J]
        idx = np.arange(1, P.shape[1] - 6)
        limits = chart.limits(d)
    eye = np.eye(len(v))[: len(idx)]
    blocks = [eye, -eye]
    bounds = [limits[:, 1] / h, -limits[:, 0] / h]
    cones = [cl.NonnegativeConeT(2 * len(idx))]
    for j, c, gap in zip(J, d.contact, gaps):
        B = j.copy()
        B[1:] *= c.friction[:2, None]
        blocks.append(-B[:, 1:])
        bounds.append(B[:, 0] * d.qvel[0] + [gap, 0, 0])
        cones.append(cl.SecondOrderConeT(3))
    cfg = cl.DefaultSettings()
    cfg.verbose = False
    sol = cl.DefaultSolver(
        sp.csc_matrix(np.triu(M)),
        -rhs,
        sp.csc_matrix(np.vstack(blocks)),
        np.concatenate(bounds),
        cones,
        cfg,
    ).solve()
    if str(sol.status) not in ("Solved", "AlmostSolved"):
        raise RuntimeError(str(sol.status))
    v[:] = sol.x
    forces = []
    for c, z in zip(d.contact, np.array(sol.z[2 * len(idx) :]).reshape(-1, 3)):
        forces.append((z * [1, *c.friction[:2]]) @ c.frame.reshape(3, 3) / h)
    if chart is None:
        mj.mj_integratePos(m, d.qpos, d.qvel, h)
    else:
        chart.advance(d, h)
    d.act[:] = np.clip(d.act + h * d.act_dot, 0, 1)
    d.time += h
    return forces


def run(
    m,
    side="r",
    ms=2,
    level=0.15,
    hard=True,
    record=None,
    ellipse=False,
    *,
    release=False,
    feedback=None,
    wrench_observer=None,
    chart=None,
    swept=False,
    centre=None,
    duration_ms=2000,
    release_ms=1200,
):
    m.opt.timestep = h = ms / 1000
    # Near pairs only. The hard solve uses the full signed distance, not margin.
    m.geom("ground").margin[0] = 9.81 * h * h if hard else 0
    m.opt.cone = int(ellipse)
    d = initial(m, side, level, centre=centre)
    if chart is not None:
        if not hard:
            raise ValueError("chart requires reduced solve")
        chart.reset(d)
    z0 = d.qpos[0]
    load = m.body("load").id
    peak = 0.0
    clearance = 1.0
    plate_depth = limit = error = positive_gap = 0.0
    t_off = None
    frames = []
    start_v = 0.0
    # Check capsule against the infinite rod axis (conservative also near ends).
    ids = np.flatnonzero(
        (m.geom_type == mj.mjtGeom.mjGEOM_CAPSULE) & np.isin(m.geom_contype, [1, 4])
    )
    rod = m.geom("rod").id
    cap_radius = m.geom_size[ids, 0] + m.geom_size[rod, 0]
    tail = []
    if duration_ms < 2000 or (
        release and (release_ms % ms or not 0 <= release_ms < duration_ms)
    ):
        raise ValueError("timeline")
    for t in np.arange(0.0, duration_ms, ms):
        if release and t == release_ms:
            d.ctrl[:] = 0
            for key in ("EDC2", "EDC3", "EDC4", "EDC5", "EPL", "EPB", "EIP", "EDM"):
                d.ctrl[m.actuator(key + ("_left" if side == "l" else "")).id] = 1
        d.qpos[0] = z0 + lift(t * 0.001)
        next_v = (lift(t * 0.001 + h) - lift(t * 0.001)) / h
        acc = (next_v - start_v) / h
        d.qvel[0] = start_v
        start_v = next_v
        old_v = d.qvel[-4]
        if not hard:
            # Feed forward gravity and desired carriage acceleration only.
            d.qfrc_applied[0] = m.body_subtreemass[m.jnt_bodyid[0]] * (9.81 + acc)
        if hard:
            if swept:
                # Broad phase only. Contact constraints still see the signed geometric gap.
                radius = np.hypot(0.125, 0.1)
                closing = max(0.0, -old_v) + radius * np.linalg.norm(d.qvel[-3:])
                m.geom("ground").margin[0] = h * (closing + 9.81 * h)
            mj.mj_forward(m, d)
            if feedback is not None and t % 10 == 0:
                feedback(m, d)
            d.qvel[0] = next_v
            f = rigid(m, d, acc, chart)
        else:
            mj.mj_step(m, d)
            f = []
            for i, c in enumerate(d.contact):
                w = np.zeros(6)
                mj.mj_contactForce(m, d, i, w)
                f.append(w[:3] @ c.frame.reshape(3, 3))
        if wrench_observer is not None:
            wrench_observer(m, d, t, f)
        hand = ground = 0
        for c, F in zip(d.contact, f):
            bodies = m.geom_bodyid[c.geom]
            if load not in bodies:
                continue
            val = F[2] * (1 if bodies[1] == load else -1)
            if 0 in bodies:
                ground += val
            else:
                hand += val
                peak = max(peak, -c.dist * 1000)
                if abs(val) > 0.01:
                    positive_gap = max(positive_gap, c.dist * 1000)
        if not np.isfinite(d.qpos).all() or d.warning.number.any():
            raise RuntimeError("unstable")

        axis = d.geom_xmat[rod].reshape(3, 3)[:, 2]
        dz = abs(axis[2])
        low = d.geom_xpos[rod, 2] - 0.125 * dz - 0.1 * np.sqrt(max(0, 1 - dz**2))
        if t >= 300 and low > 0.001 and t_off is None:
            t_off = t
        plate_depth = max(plate_depth, -low * 1000)
        rel = d.geom_xpos[ids] - d.geom_xpos[rod]
        axes = d.geom_xmat[ids].reshape(-1, 3, 3)[:, :, 2]
        uv = axes - np.outer(axes @ axis, axis)
        dist = rel - np.outer(rel @ axis, axis)
        span = m.geom_size[ids, 1]
        alpha = np.clip(
            -np.sum(uv * dist, axis=1) / np.maximum(1e-15, np.sum(uv * uv, axis=1)),
            -span,
            span,
        )
        clearance = min(
            clearance,
            float(min(np.linalg.norm(dist + alpha[:, None] * uv, axis=1) - cap_radius)),
        )
        q = d.qpos[1 : m.nv - 6]
        limit = max(
            limit,
            max(q - m.jnt_range[1 : m.nv - 6, 1]),
            max(m.jnt_range[1 : m.nv - 6, 0] - q),
        )
        error = max(
            error,
            abs(m.body_mass[load] * ((d.qvel[-4] - old_v) / h + 9.81) - hand - ground),
        )
        if t % 20 == 0:
            row = [t, low * 1000, hand, ground, peak]
            if chart is not None:
                row.extend(np.rad2deg(chart.q).tolist())
            if m.nv == 29:
                row.extend(np.rad2deg(d.qpos[1:3]).tolist())
            frames.append(row)
            if record:
                record(m, d, frames[-1])
        if t >= duration_ms - 500:
            tail.append(
                [low * 1000, hand, ground, 1000 * np.linalg.norm(d.qvel[-6:-3])]
            )
    end = np.array(tail)
    return dict(
        side=side,
        step_ms=ms,
        hard=hard,
        ellipse=ellipse,
        excitation=level,
        first_unload_ms=t_off,
        min_tail_plate_mm=min(end[:, 0]),
        mean_hand_N=end[:, 1].mean(),
        max_ground_N=max(abs(end[:, 2])),
        mean_speed_mm_s=end[:, 3].mean(),
        peak_contact_mm=peak,
        capsule_min_gap_mm=clearance * 1000,
        max_loaded_gap_mm=positive_gap,
        plate_depth_mm=plate_depth,
        limit_deg=np.rad2deg(limit),
        max_balance_error_N=error,
        trace=frames[::5],
    )


def suite(side):
    m = model(side)
    for ms in (2, 1):
        for hard, level in [(False, 0.15), (True, 0.15), (True, 0)]:
            yield run(m, side, ms, level, hard)
        yield run(m, side, ms, hard=False, ellipse=True)
    yield run(m, side, 0.5)


if __name__ == "__main__":
    import sys

    for result in suite(sys.argv[1]):
        print(json.dumps(result, allow_nan=False), flush=True)
