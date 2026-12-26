"""No optimization. Audit open-loop standing elbow balance at each valid boundary."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
from body_rollout import arms
from joint_start import Joint
from squat_env import SquatEnv


def inspect_pose(env):
    m = env.m
    b, _ex, *_ = env.session.cache["reset"]
    j = env.session.live.joint
    _, live, _ = env.session.live.boundary
    d = mj.MjData(m)
    d.qpos[:] = live.qpos
    mj.mj_forward(m, d)
    b.routes.apply(m, d)
    L = d.actuator_length[b.ids].copy()
    low, mid, high = (
        b.equilibrate(L, a)[1] for a in (np.zeros(416), env.bias[:416], np.ones(416))
    )
    R = arms(m, d, np.eye(m.nv))[b.ids]
    rows = {}
    for s in "lr":
        name = "elbow_flex_" + s
        q = m.joint(name)
        idx = q.dofadr[0]
        if np.max(abs(j.matrix(m, d)[:, idx])) > 1e-10:
            raise ValueError("additional path")
        r = R[:, idx]
        lo, hi = r * low, r * high
        # Single-axis optimistic envelope using static endpoint forces.
        need = d.qfrc_bias[idx] - d.qfrc_passive[idx]
        rows[s] = {
            "angle_deg": float(np.degrees(d.joint(name).qpos[0])),
            "rate_rad_s": float(live.qvel[idx]),
            "lower_deg": float(np.degrees(q.range[0])),
            "need_Nm": float(need),
            "lower_Nm": float(np.minimum(lo, hi).sum()),
            "upper_Nm": float(np.maximum(lo, hi).sum()),
            "bias_Nm": float(r @ mid),
            "passive_muscle_Nm": float(r @ low),
            "crossings": int(np.count_nonzero(abs(r) > 1e-8)),
        }
    return rows


def run(ms):
    e = SquatEnv(horizon=150, ms=ms)
    try:
        e.reset(seed=7)
        rows = [{"t_ms": 0, "elbows": inspect_pose(e)}]
        while True:
            _, _, end, cut, info = e.step(np.zeros(438, np.float32))
            if info["valid_transition"]:
                rows.append(
                    {
                        "t_ms": 10 * e.elapsed,
                        "elbows": inspect_pose(e),
                        "support_N": info["support_N"],
                        "momentum_Ns": info["momentum_error_Ns"],
                        "stable": info["stable"],
                        "slip_mm": 1000 * info["slip_m"],
                    }
                )
            if end or cut:
                return {
                    "ms": ms,
                    "reason": info["reason"],
                    "stop_ms": info.get("substep", e.elapsed * 10 / ms) * ms,
                    "valid_windows": len(rows) - 1,
                    "rows": rows,
                }
    finally:
        e.close()


def compare(ms, allocation):
    if allocation not in ("original", "economical", "reserve"):
        raise ValueError(allocation)
    # Scope the existing static allocation alternatives to the initialization.
    with (
        patch.object(Joint, "economy", allocation == "economical"),
        patch.object(Joint, "balanced", allocation == "reserve"),
    ):
        result = run(ms)
    result["allocation"] = allocation
    return result


if __name__ == "__main__":
    report = compare(float(sys.argv[1]), sys.argv[2])
    Path(sys.argv[3]).write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(report["allocation"], report["ms"], report["reason"], report["stop_ms"])
