"""Diagnostic stationary fixture. Fit once, then only muscle excitation can control motion."""

import copy

import mujoco as mj
import numpy as np
from body_cpu import PROTOCOL, independent, project
from scipy.optimize import least_squares, lsq_linear


def torque_map(m, d):
    """Static generalized actuator force at zero activation and gain per activation."""
    saved = d.act.copy()
    d.act[:] = 0
    mj.mj_forward(m, d)
    mat = np.zeros((m.nu, m.nv))
    mj.mju_sparse2dense(
        mat, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind
    )
    passive = d.qfrc_actuator.copy()
    force = d.actuator_force.copy()
    d.act[:] = 1
    mj.mj_forward(m, d)
    gain = mat.T * (d.actuator_force - force)
    d.act[:] = saved
    mj.mj_forward(m, d)
    return passive, gain


def fit(m):
    d = mj.MjData(m)
    for side in "rl":
        for key, v in [
            ("hip_flexion", 6),
            ("knee_angle", 12),
            ("ankle_angle", 7),
            ("shoulder_elv", 15),
            ("elbow_flex", 12),
        ]:
            d.joint(key + "_" + side).qpos[0] = np.radians(v)
    basis = project(m, d)
    projection = np.column_stack([np.eye(m.nv)[:, :6], basis])

    def residual(x):
        d.qpos[2] = x[0]
        for side, a in zip("rl", x[1:]):
            d.joint("ankle_angle_" + side).qpos[0] = a
        d.qacc[:] = 0
        mj.mj_inverse(m, d)
        return d.qfrc_inverse[:6].copy()

    result = least_squares(
        residual,
        [0.938, np.radians(7), np.radians(7)],
        bounds=([0.90, 0, 0], [1.0, 0.3, 0.3]),
        max_nfev=80,
    )
    residual(result.x)
    target = projection.T @ d.qfrc_inverse
    passive, gain = torque_map(m, d)
    A = projection.T @ gain
    y = target - projection.T @ passive
    sol = lsq_linear(
        np.vstack([A, 0.1 * np.eye(m.nu)]),
        np.r_[y, np.zeros(m.nu)],
        bounds=(0, 1),
        method="bvls",
    )
    if not sol.success or not result.success:
        raise RuntimeError("initialization solve failed")
    d.act[m.actuator_actadr] = d.ctrl[:] = sol.x
    mj.mj_forward(m, d)
    return d, A @ sol.x - y


def controller(
    m,
    d,
    kp=2700,
    kd=560,
    lateral=True,
    *,
    thoracolumbar=False,
    online=False,
    lumbar_scale=None,
):
    # Offline linearization at the fitted state. No change to the live rollout.
    names = ["flex_extension", "lat_bending", "axial_rotation"] + [
        k + "_" + s
        for s in "rl"
        for k in [
            "hip_flexion",
            "hip_adduction",
            "hip_rotation",
            "knee_angle",
            "ankle_angle",
            "subtalar_angle",
        ]
    ]
    if thoracolumbar:
        names.extend(["T12_L1_FE", "T12_L1_LB", "T12_L1_AR"])
    ids = [m.joint(n).id for n in names]
    J, V = m.jnt_qposadr[ids], m.jnt_dofadr[ids]
    q = d.qpos.copy()
    x0, y0 = d.subtree_com[1, :2]
    init = d.act[m.actuator_actadr].copy()
    work = copy.copy(d)
    proj = project(m, work)[:, [list(independent(m)).index(k) for k in ids]]
    if lumbar_scale is not None:
        # q_local = S q_source. Work conservation gives tau_source = S.T tau_local.
        proj[:, :3] *= np.asarray(lumbar_scale)
    passive, gain = torque_map(m, work)
    A = proj.T @ gain
    target = A @ init + proj.T @ passive
    K = np.linalg.pinv(A)
    weights = np.r_[600, 500, 200, np.tile([500, 380, 180, 420, 300, 90], 2)]
    if thoracolumbar:
        weights = np.r_[weights, weights[:3]]
    ankles = [names.index("ankle_angle_" + s) for s in "rl"]

    subtalar = [names.index("subtalar_angle_" + s) for s in "rl"]

    def policy(state):
        mj.mj_subtreeVel(m, state)
        u = 0.85 * weights * ((q[J] - state.qpos[J]) - 0.04 * state.qvel[V])
        if lumbar_scale is not None:
            u[:3] /= lumbar_scale
        u[ankles] -= (
            kp * (state.subtree_com[1, 0] - x0) + kd * state.subtree_linvel[1, 0]
        )
        # Opposite local signs produce a common world-frame roll correction.
        if lateral:
            roll = (state.subtree_com[1, 1] - y0) + 0.30 * state.subtree_linvel[1, 1]
            u[subtalar] += np.array([-800.0, 800.0]) * roll
        if online:
            from muscle_qp import allocate

            work.qpos[:] = state.qpos
            work.qvel[:] = state.qvel
            passive, gain = torque_map(m, work)
            return allocate(proj.T @ gain, target + u - proj.T @ passive, init)
        x = init.copy()
        for _ in range(6):
            x = np.clip(x + K @ (u - A @ (x - init)), 0, 1)
        return x

    return policy


def trial(m, start, policy, seconds=PROTOCOL["duration_s"], *, observer=None):
    d = copy.copy(start)
    dt = m.opt.timestep
    stride = round(PROTOCOL["control_interval_s"] / dt)
    floor = m.geom("floor").id
    feet = {m.body(b + "_" + s).id: s for b in ("calcn", "toes") for s in "lr"}
    trace = []
    error = None
    for i in range(round(seconds / dt) + 1):
        mj.mj_forward(m, d)
        support = {"l": 0.0, "r": 0.0}
        for j, c in enumerate(d.contact):
            if floor not in c.geom:
                continue
            other = c.geom[1] if c.geom[0] == floor else c.geom[0]
            side = feet.get(m.geom_bodyid[other])
            if side is None:
                error = "other_support"
                break
            wrench = np.empty(6)
            mj.mj_contactForce(m, d, j, wrench)
            support[side] += max(0.0, wrench[0])
        if observer is not None:
            observer(d, support)
        if min(support.values()) < PROTOCOL["minimum_normal_force_per_foot_N"]:
            error = error or "foot_lost"
        if np.linalg.norm(d.qpos[:3] - start.qpos[:3]) > PROTOCOL["max_root_drift_m"]:
            error = error or "root_drift"
        if np.any(d.warning.number) or not np.isfinite(d.qacc).all():
            raise RuntimeError("solver warning or nonfinite acceleration")
        if i % stride == 0 or error:
            trace.append(
                [
                    float(d.time),
                    *d.qpos[:3].tolist(),
                    float(np.linalg.norm(d.qvel[:3])),
                    support["l"],
                    support["r"],
                    min([float(c.dist) for c in d.contact] + [0.0]),
                ]
            )
        if error or i == round(seconds / dt):
            break
        if i % stride == 0 and policy is not None:
            d.ctrl[:] = policy(d)
        mj.mj_step(m, d)
    if max(row[4] for row in trace) > PROTOCOL["max_sampled_speed_m_s"]:
        error = error or "peak_speed"
    if trace[-1][4] > PROTOCOL["max_terminal_speed_m_s"]:
        error = error or "terminal_speed"
    return {
        "result": error or "held",
        "duration_s": trace[-1][0],
        "end_speed_m_s": trace[-1][4],
        "peak_sampled_speed_m_s": max(row[4] for row in trace),
        "max_root_drift_m": max(
            float(np.linalg.norm(row[1:4] - start.qpos[:3])) for row in trace
        ),
        "min_sampled_foot_N": min(min(row[5:7]) for row in trace),
        "max_sampled_overlap_m": -min(row[-1] for row in trace),
    }, trace
