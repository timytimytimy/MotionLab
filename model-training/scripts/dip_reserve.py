"""Static force redistribution with other muscle moments preserved at a pose."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from body_rollout import arms
from fiber_fixedpoint import stationary
from rib_backward import BackwardTrial
from scipy.optimize import linprog


def span(A, F, low, high, j):
    change = A * (high - low)
    keep = np.arange(len(A)) != j
    rhs = A @ (F - low)
    values = []
    for direction in (1, -1):
        sol = linprog(
            direction * change[j],
            A_eq=change[keep],
            b_eq=rhs[keep],
            bounds=(0, 1),
            method="highs",
        )
        if not sol.success:
            raise ValueError(sol.message)
        discrepancy = change @ sol.x - rhs
        if max(abs(discrepancy[keep])) > 1e-6:
            raise ValueError("other moments")
        values.append(float((A @ F)[j] + discrepancy[j]))
    return [values[0], float(A[j] @ F), values[1]]


def posture(e, x):
    m = e.m
    b, ex, *_ = e.session.cache["reset"]
    d = mj.MjData(m)
    d.qpos[:] = x[: m.nq]
    B = ex.forward(d, {k: d.joint(k).qpos[0] for k in ex.names})
    b.routes.apply(m, d)
    L = d.actuator_length[b.ids]
    A = arms(m, d, B)[b.ids].T
    low = stationary(b.case, L, np.zeros(416))[1]
    high = stationary(b.case, L, np.ones(416))[1]
    act = x[m.nq + m.nv : m.nq + m.nv + 416]
    F = stationary(b.case, L, act)[1]
    if max(np.maximum(low - F, F - high)) > 1e-6:
        raise ValueError("force outside")
    return {
        k: span(A, F, low, high, ex.names.index(k))
        for k in ["hip_flexion_r", "knee_angle_r", "ankle_angle_r"]
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    e = BackwardTrial(posture="girdle", task="dip", ms=0.5, horizon=150)
    try:
        o, _ = e.reset(seed=7)
        with np.load(a.src / "dip-0.5.npz") as z:
            x = z["obs"]
        np.testing.assert_array_equal(o, x[0])
        ans = {}
        for i in [0, 30, 43, 59, 70, 80, 88, 100, 120, 150]:
            ans[str(i * 10)] = posture(e, x[i])
            print(i, ans[str(i * 10)], flush=True)
        a.out.write_text(json.dumps(ans, indent=2, allow_nan=False) + "\n")
    finally:
        e.close()
