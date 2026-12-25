"""Hand-level static counterfactuals. No contribution removed from any executable model."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from body_rollout import Body, arms
from joint_start import solve
from native_report import save


def fingers(b, d, side):
    target = [
        n
        for n in b.ex.names
        if n.endswith("_" + side)
        and n.startswith(("cmc_", "mp_", "ip_", "mcp", "pm", "md"))
    ]
    if len(target) != 20:
        raise ValueError(target)
    return target


def measure(b, d, q):
    m = b.m
    d.qpos[:7] = b.root
    B = b.ex.forward(d, q)
    b.routes.apply(m, d)
    L = d.actuator_length[b.ids].copy()
    A = arms(m, d, B)[b.ids].T
    lo, hi = [b.equilibrate(L, x)[1] for x in [0.0, 1.0]]
    return A, lo, hi, B.T @ d.qfrc_bias, B.T @ d.qfrc_passive


def report(folder, lib):
    b = Body(folder, lib, True)
    m = b.m
    d = mj.MjData(m)
    A, lo, hi, g, p = measure(b, d, b.initial)
    names = b.case.names
    axes = []
    budgets = []
    tests = []
    for side in "rl":
        joints = fingers(b, d, side)
        idx = [b.ex.names.index(n) for n in joints]
        Q = A[idx]
        torque = g[idx] - p[idx]
        passive = Q @ lo
        M = Q * (hi - lo)
        target = torque - passive

        def compare(test, mat, rhs, select=None):
            if select is not None:
                mat, rhs = mat[select], rhs[select]
            _, _, err, bound, x = solve(
                mat, np.zeros(mat.shape[1]), np.ones(mat.shape[1]), rhs
            )
            tests.append(
                dict(
                    side=side,
                    mode=test,
                    rank=np.linalg.matrix_rank(mat, tol=1e-9),
                    axes=len(rhs),
                    residual_Nm=np.linalg.norm(err),
                    bound_Nm=bound,
                )
            )
            return err, x

        residual, x = compare("all", M, target)
        compare("zero_gravity", M, target - g[idx])
        compare("zero_joint_passive", M, target + p[idx])
        compare("zero_muscle_baseline", M, torque)
        compare("bidirectional_control", np.column_stack([M, -M]), target)
        for digit in range(5):
            compare(
                "digit" + str(digit + 1), M, target, slice(digit * 4, digit * 4 + 4)
            )
        for j in np.flatnonzero(np.max(abs(Q), axis=0) > 1e-8):
            compare("subtract_baseline_" + names[j], M, target + Q[:, j] * lo[j])
        for i, n in enumerate(joints):
            j = idx[i]
            low = np.minimum(M[i], 0).sum()
            high = np.maximum(M[i], 0).sum()
            axes.append(
                dict(
                    axis=n,
                    start_deg=np.degrees(d.joint(n).qpos[0]),
                    gravity=g[j],
                    joint_passive=p[j],
                    muscle_baseline=passive[i],
                    required=target[i],
                    min_Nm=low,
                    max_Nm=high,
                    isolated_gap=max(low - target[i], target[i] - high, 0),
                    joint_gap=residual[i],
                )
            )
            for k in np.flatnonzero(abs(Q[i]) > 1e-8):
                budgets.append(
                    dict(
                        axis=n,
                        muscle=names[k],
                        arm_mm=Q[i, k] * 1e3,
                        low_N=lo[k],
                        high_N=hi[k],
                        baseline_Nm=Q[i, k] * lo[k],
                        active_Nm=M[i, k] * x[k],
                    )
                )
    return axes, budgets, tests


if __name__ == "__main__":
    for key, rows in zip(
        ["digit", "budget", "ablation"], report(Path(sys.argv[1]), sys.argv[2])
    ):
        save(Path(sys.argv[3]), key, rows)
