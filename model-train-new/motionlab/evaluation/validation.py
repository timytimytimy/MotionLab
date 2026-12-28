"""Independent, no-reset muscle rollout and reference-free scoring."""

import numpy as np

from motionlab.body.physics import independent, mj, model, state


def evaluate(p, controller, reps=3, m=None, *, observe_contact=None, max_steps=None):
    if m is None:
        m = model()
    d = mj.MjData(m)
    mj.mj_setState(m, d, np.r_[0.0, p["initial"]], mj.mjtState.mjSTATE_FULLPHYSICS)
    mj.mj_forward(m, d)
    feet = [m.body(n + "_" + s).id for s in "rl" for n in ("calcn", "toes")]
    floor = m.geom("floor").id
    c0 = d.subtree_com[1].copy()
    f0 = d.xpos[feet].copy()
    period = int(p["period"])
    traj = []
    cmd = []
    metrics = []
    loads = []
    joints = []
    ext = []
    leg = [
        m.joint(n + "_" + s).qposadr[0]
        for s in "rl"
        for n in ("hip_flexion", "knee_angle", "ankle_angle")
    ]
    ids = independent(m)
    limited = np.flatnonzero(m.jnt_limited)
    coupled = np.setdiff1d(limited, ids)
    slides = coupled[m.jnt_type[coupled] == mj.mjtJoint.mjJNT_SLIDE]
    hinges = coupled[m.jnt_type[coupled] == mj.mjtJoint.mjJNT_HINGE]
    lo, hi = m.jnt_range.T
    force = np.zeros(6)
    if reps < 1 or period <= 50:
        raise ValueError("evaluation settings")
    ticks = period * reps
    if max_steps is not None:
        if not 1 <= max_steps <= ticks:
            raise ValueError("A prefix must be part of the requested evaluation")
        # Never shorten the scoring period. A truncated final rep cannot pass.
        ticks = max_steps
    for i in range(ticks):
        x = state(m, d)[1:]
        traj.append(x)
        u = controller(d, x, i % period)
        if u.shape != (m.nu,) or np.any((u < 0) | (u > 1)):
            raise ValueError("excitation range")
        if not np.isfinite(u).all():
            raise ValueError("nonfinite excitation")
        d.ctrl[:] = u
        cmd.append(u)
        support = np.zeros((5, 3))
        over = np.zeros(m.njnt)
        for step in range(5):
            mj.mj_step(m, d)
            q = d.qpos[m.jnt_qposadr]
            over = np.maximum(over, np.maximum(lo - q, q - hi))
            for j, c in enumerate(d.contact):
                g0, g1 = c.geom
                if floor not in (g0, g1):
                    continue
                body = m.geom_bodyid[g1 if g0 == floor else g0]
                k = feet.index(body) // 2 if body in feet else 2
                mj.mj_contactForce(m, d, j, force)
                support[step, k] += (1 if g0 == floor else -1) * (
                    force[:3] @ c.frame.reshape(3, 3)
                )[2]
        loads.append(support)
        if observe_contact is not None:
            observe_contact(support[:, :2].mean(0))
        if any(z.number for z in d.warning) or abs(d.time - (i + 1) * 0.01) > 1e-7:
            raise RuntimeError("solver")
        mj.mj_forward(m, d)
        delta = (c0 - d.subtree_com[1]) * 1000
        slip = np.linalg.norm(d.xpos[feet, :2] - f0[:, :2], axis=1).max() * 1000
        metrics.append(
            [
                *delta,
                slip,
                d.ncon,
                np.degrees(d.joint("flex_extension").qpos[0]),
                np.degrees(d.joint("knee_angle_r").qpos[0]),
            ]
        )
        joints.append(np.degrees(d.qpos[leg]))
        # Native dependent joint stops and coupling are soft. Report both units
        # separately, without clamping the simulated state.
        ext.append(
            [
                np.rad2deg(over[ids].max()),
                np.rad2deg(over[hinges].max(initial=0)),
                1000 * over[slides].max(initial=0),
            ]
        )
        if abs(delta[:2]).max() > 200 or d.body("head").xpos[2] < 0.7:
            break
    traj.append(state(m, d)[1:])
    return {
        "states": np.array(traj),
        "u": np.array(cmd),
        "metrics": np.array(metrics),
        "loads": np.array(loads),
        "joints": np.array(joints),
        "excess_deg": np.array(ext)[:, 0],
        "coupled_deg": np.array(ext)[:, 1],
        "coupled_mm": np.array(ext)[:, 2],
        "period": period,
    }


def score(r, goal):
    if not np.isfinite(goal) or goal <= 0:
        raise ValueError("invalid target")
    period = int(r["period"])
    rows = []
    for start in range(0, len(r["metrics"]), period):
        sl = slice(start, start + period)
        h = r["metrics"][sl]
        w = r["loads"][sl]
        j = r["joints"][sl]
        peak = int(np.argmax(h[:, 2]))
        tail = h[-50:]
        speed = np.max(abs(np.diff(h[-51:, 2])), initial=0) * 100
        passed = (
            len(h) == period
            and 0 < peak < period - 50
            and h[peak, 2] >= goal
            and np.max(abs(tail[:, 2])) <= 10
            and speed < 60
            and np.max(abs(h[:, :2])) < 30
            and h[:, 3].max() < 30
            and w[:, :, :2].min() > 0
            and w[:, :, 2].max() < 1
            and np.max(abs(j[-50:, 1::3] - r["joints"][0, 1::3])) < 5
            and np.all(j[peak, 1::3] - r["joints"][0, 1::3] > 15)
        )
        rows.append(
            {
                "rep": len(rows) + 1,
                "passed": bool(passed),
                "frames": len(h),
                "depth_mm": float(h[peak, 2]),
                "end_mm": float(h[-1, 2]),
                "foot_mm": float(h[:, 3].max()),
                "min_foot_N": float(w[:, :, :2].min()),
                "return_speed_mm_s": float(speed),
                "peak_angles": j[peak].tolist(),
                "independent_excess_deg": float(r["excess_deg"][sl].max()),
                "coupled_excess_deg": float(r["coupled_deg"][sl].max()),
                "coupled_excess_mm": float(r["coupled_mm"][sl].max()),
                "horizontal_mm": float(np.max(abs(h[:, :2]))),
                "end_knee_error_deg": float(
                    np.max(abs(j[-50:, 1::3] - r["joints"][0, 1::3]))
                ),
            }
        )
    return rows
