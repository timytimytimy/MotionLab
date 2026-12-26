"""Offline short-horizon excitation trajectory optimization. No policy at replay."""

import argparse
from pathlib import Path

import clarabel as cl
import mujoco as mj
import numpy as np
from body_rollout import cone_step
from mechanics import arms
from rib_backward import DiscreteTrial
from squat_bank import configure


def solve(A, y, prior, reg):
    n = len(prior)
    eye = np.eye(n)
    H = A.T @ A + reg * eye
    u, _ = cone_step(
        H,
        A.T @ y + reg * prior,
        np.vstack([eye, -eye]),
        np.r_[np.zeros(n), np.ones(n)],
        [cl.NonnegativeConeT(2 * n)],
    )
    return np.clip(u, 0, 1)


def forecast(case, L, vel, state, x, u, params, steps):
    up, down, smooth = params.T
    if smooth.any():
        raise ValueError("expected unsmoothed activation")
    total = 0.0
    for i in range(steps):
        state, f, _err = case.step(L + vel * (i * 0.0005), state, x, 0.0005)
        total += f
        scale = 0.5 + 1.5 * x
        x = x + 0.0005 * (u - x) / np.where(u > x, up * scale, down / scale)
    return total / steps


def plan(e, ref, i, guess, window, reg, isometric=False, centroid=False):
    live = e.session.live
    k = live.knee
    b = e.session.cache["reset"][0]
    _, src, state = live.boundary
    m = e.m
    d = mj.MjData(m)
    d.qpos[:] = src.qpos
    d.qvel[:] = src.qvel
    mj.mj_step1(m, d)
    b.routes.apply(m, d)
    c = k.chart(d)
    P = k.P.copy()
    R = arms(m, d, P)[b.ids].T
    M = np.empty((m.nv, m.nv))
    mj.mj_fullM(m, M, d.qM)
    T = window * 0.01
    H = P.T @ M @ P + T * 0.5 * (P.T * m.dof_damping) @ P
    bias = P.T @ (M @ c + d.qfrc_bias - d.qfrc_passive)
    J = np.empty((d.nefc, m.nv))
    if mj.mj_isSparse(m):
        mj.mju_sparse2dense(J, d.efc_J, d.efc_J_rownnz, d.efc_J_rowadr, d.efc_J_colind)
    else:
        J[:] = d.efc_J.reshape(J.shape)
    B = J @ P
    # Implicit mean contact acceleration over a window, sticking model for proposals.
    K, D, imp, _ = d.efc_KBIP.T
    G = K * imp
    H += (B.T * (d.efc_D * (1 + T * 0.5 * D + G * T * T / 6))) @ B
    bias += B.T @ (d.efc_D * (J @ c - d.efc_aref + G * T * 0.5 * d.efc_vel))
    if i:
        bias -= P.T @ e.extra_tau
        bias -= e.surface.G.T @ e.surface.history[-1][1]
    v = d.qvel[k.keep]
    L = d.actuator_length[b.ids].copy()
    speed = -R.T @ v
    act = live.drive.history[-1][:416]

    def forces(u, delta=0):
        return forecast(
            b.case,
            L,
            np.zeros_like(speed) if isometric else speed + delta,
            state.copy(),
            act,
            u,
            live.drive.base.params,
            20 * window,
        )

    init = guess[:416]
    f = forces(init)
    grad = (forces(init, 0.0001) - f) / 0.0001
    du = np.where(init > 0.5, -0.0001, 0.0001)
    slope = (forces(init + du) - f) / du
    H += (R * (np.maximum(grad, 0) * T * 0.5)) @ R.T
    j = min(i + window, len(ref[0]) - 1)
    dx = np.empty(m.nv)
    mj.mj_differentiatePos(m, dx, T, src.qpos, ref[0][j])
    # Least squares terminal displacement and velocity errors, mass metric.
    desired = (0.5 * 2 * (dx[k.keep] - v) + 0.5 * (ref[1][j, k.keep] - v)) / T
    idx = np.flatnonzero(abs(R * slope).max(0) > 1e-8)
    jac = R[:, idx] * slope[idx]
    offset = R @ f - bias - jac @ init[idx]
    acc = np.linalg.solve(H, np.column_stack((offset, jac)))
    weight = np.linalg.cholesky(P.T @ M @ P).T
    if centroid:
        # Add task-space terminal displacement and momentum errors for the
        # whole body. Only the proposal metric changes, never simulation.
        Jcom = np.empty((3, m.nv))
        mj.mj_jacSubtreeCom(m, d, Jcom, 1)
        target = mj.MjData(m)
        target.qpos[:] = ref[0][j]
        target.qvel[:] = ref[1][j]
        mj.mj_kinematics(m, target)
        mj.mj_comPos(m, target)
        mj.mj_comVel(m, target)
        mj.mj_subtreeVel(m, target)
        displacement = (target.subtree_com[1] - d.subtree_com[1]) / T
        velocity = Jcom @ d.qvel
        mean_acc = (
            displacement - velocity + 0.5 * (target.subtree_linvel[1] - velocity)
        ) / T
        priority = np.sqrt(m.body_subtreemass[1] * 3)
        lhs = np.vstack([weight @ acc[:, 1:], priority * (Jcom @ P @ acc[:, 1:])])
        rhs = np.r_[
            weight @ (desired - acc[:, 0]), priority * (mean_acc - Jcom @ P @ acc[:, 0])
        ]
    else:
        lhs, rhs = weight @ acc[:, 1:], weight @ (desired - acc[:, 0])
    cmd = guess.copy()
    cmd[idx] = solve(lhs, rhs, init[idx], reg)
    return cmd


def run(a):
    if a.window < 1 or a.reg <= 0 or not np.isfinite(a.reg):
        raise ValueError("invalid optimization settings")
    e = DiscreteTrial(task="dip", posture="girdle", ms=0.5, horizon=300)
    e.enable_contact()
    e.reset(seed=7)
    e.goal = a.goal * 0.001
    configure(e)

    def observe(_, F, R):
        e.extra_tau = R.T @ F

    e.session.live.joint.force_observer = observe
    tag = f"native-{a.style}-{a.goal}.npz"
    with np.load(a.root / "native" / tag) as f:
        if (
            f["goal_mm"] != a.goal
            or f["dt"] != 0.01
            or f["bar_kg"]
            or f["reset_allowed"]
            or f["provenance"] != "synthetic-web-ik"
            or f["target_stance"] != "native"
        ):
            raise ValueError("invalid Web reference")
        ref = f["qpos"], f["qvel"]
        np.testing.assert_allclose(ref[0][0], e.fk.qpos, rtol=0, atol=1e-7)
    with np.load(a.root / "check" / tag) as f:
        if f["goal_mm"] != a.goal or f["stance"] != "native" or f["verified"]:
            raise ValueError("expected unverified inverse seed")
        seq = f["u"]
        if seq.shape != (len(ref[0]) + 49, 438) or not np.all((seq >= 0) & (seq <= 1)):
            raise ValueError("excitation seed")
        np.testing.assert_array_equal(e.fk.qpos, f["q0"])
        np.testing.assert_array_equal(e.session.names, f["names"])
    commands = []
    q = [e.fk.qpos.copy()]
    depth = []
    act = [e.bias.copy()]
    hips = [int(e.m.joint("hip_flexion_" + s).qposadr[0]) for s in "rl"]
    try:
        for i, seed in enumerate(seq):
            cmd = (
                plan(e, ref, i, seed, a.window, a.reg, a.isometric, a.centroid)
                if i
                else seed
            )
            _, _, end, cut, info = e.step(cmd - e.bias)
            if not info["valid_transition"]:
                raise ValueError(info)
            commands.append(cmd)
            q.append(e.fk.qpos.copy())
            depth.append(1000 * (e.z0 - e.com[2]))
            act.append(e.session.live.drive.history[-1].copy())
            if i % 10 == 9 or end or cut:
                print(
                    i + 1,
                    round(depth[-1], 2),
                    round(np.rad2deg((q[-1] - q[0])[hips].mean()), 2),
                    round(info["support_N"]),
                    e.lock,
                    info["reason"],
                    flush=True,
                )
            if end or cut:
                break
        np.savez(
            a.out,
            u=commands,
            qpos=q,
            depth=depth,
            act=act,
            names=e.session.names,
            reason=info["reason"] if end or cut else "sequence_end",
            lock=e.lock,
            window=a.window,
            style=a.style,
            centroid=a.centroid,
            isometric=a.isometric,
            goal_mm=a.goal,
        )
    finally:
        e.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--style", type=int, choices=[31, 33, 35, 37, 39], default=35)
    p.add_argument("--goal", type=int, default=60)
    p.add_argument("--window", type=int, default=4)
    p.add_argument("--reg", type=float, default=1.0)
    p.add_argument("--isometric", action="store_true")
    p.add_argument("--centroid", action="store_true")
    run(p.parse_args())
