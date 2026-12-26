"""Causal ablations of a rejected command prefix with signed reduced-knee moments."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
from body_rollout import arms
from rib_native import RibTrial
from stand_balance import reaction


def run(e, z, mode):
    o, _ = e.reset(seed=7)
    m = e.m
    b, ex, ref, *_ = e.session.cache["reset"]
    key = "knee_angle_r"
    j = m.joint(key).dofadr[0]
    d = mj.MjData(m)
    d.qpos[:] = ref.qpos
    B = ex.forward(d, {n: d.joint(n).qpos[0] for n in ex.names})
    b.routes.apply(m, d)
    R = arms(m, d, B)[b.ids, ex.names.index(key)]
    ix = np.flatnonzero(abs(R) > 1e-9)
    if len(ix) != 13 or not np.array_equal(m.joint(key).range, ex.source_ranges[key]):
        raise ValueError("knee axes")
    names = [b.case.names[i] for i in ix]
    actions = z["commands"].copy()
    if actions.ndim == 3 and actions.shape[1] == 1:
        actions = actions[:, 0]
    if actions.ndim != 2 or actions.shape[1] != 438:
        raise ValueError("command layout")
    realized = []
    if mode == "remove":
        actions[:, ix] = 0
    if mode == "only":
        actions[:, np.setdiff1d(np.arange(438), ix)] = 0
    if mode == "remove_ext":
        actions[:, ix[R[ix] < 0]] = 0
    if mode == "hold":
        actions[:] = 0
    steps = []
    samples = []
    knee = e.session.live.knee
    step = knee.step
    fiber = b.case.step
    tension = None

    def record_force(*a, **kwargs):
        nonlocal tension
        state, f, other = fiber(*a, **kwargs)
        tension = f.copy()
        return state, f, other

    def measure(m, d):
        t = d.time
        vel = d.qvel.copy()
        muscles = arms(m, d, np.eye(m.nv))[b.ids]
        M = np.empty((m.nv, m.nv))
        mj.mj_fullM(m, M, d.qM)
        step(m, d)
        col = knee.ids[j]
        P = knee.P
        axis = P[:, col]
        tau = (muscles @ axis) * tension
        if (
            abs(tau.sum() - axis @ d.qfrc_applied) > 1e-7
            or abs(tau[ix].sum() - tau.sum()) > 1e-7
        ):
            raise ValueError("virtual work")
        mass = P.T @ M @ P
        a = (d.qvel[knee.keep] - vel[knee.keep]) / m.opt.timestep
        diag = mass[col, col] * a[col]
        coupled = diag - mass[col] @ a
        curved = -axis @ M @ (d.qacc - P @ knee.last)
        damping = -m.opt.timestep * (axis * m.dof_damping) @ (P @ a)
        forces = reaction(m, d)
        ext = np.minimum(tau, 0).sum()
        flex = np.maximum(tau, 0).sum()
        support = axis @ forces["contact"]
        limit = axis @ forces["limit"]
        other = (
            axis
            @ (forces["coupling"] + forces["friction"] + d.qfrc_passive - d.qfrc_bias)
            + damping
            + curved
        )
        residual = abs(diag - (flex + ext + support + limit + coupled + other))
        if residual > 1e-6:
            raise ValueError("knee balance")
        steps.append(
            [
                t * 1000,
                flex,
                ext,
                flex + ext,
                support,
                limit,
                coupled,
                other,
                diag,
                a[col],
                residual,
                *tau[ix],
            ]
        )

    if mode == "sample" and "obs" in z:
        np.testing.assert_array_equal(o, z["obs"][0])
    with (
        patch.object(b.case, "step", record_force),
        patch.object(knee, "step", measure),
    ):
        for i, a in enumerate(actions):
            obs, _, t, l, info = e.step(a)
            if mode == "sample" and "obs" in z:
                np.testing.assert_array_equal(obs, z["obs"][i + 1])
            realized.append(e.last - e.bias)
            samples.append(
                [
                    e.session.clock.steps * e.m.opt.timestep * 1000,
                    *np.degrees([e.fk.joint("knee_angle_" + s).qpos[0] for s in "rl"]),
                    e.fk.qvel[j],
                    int(info["valid_transition"]),
                ]
            )
            if t or l:
                break
    x = np.array(steps)
    n = round(0.01 / m.opt.timestep)
    avg = [x[i : i + n, 1:10].mean(0).tolist() for i in range(0, len(x), n)]
    # All estimates for comparisons use the same first 110 ms of valid input.
    prefix = x[: 11 * n]
    if len(prefix) != 11 * n:
        raise ValueError("short prefix")
    realized = np.asarray(realized[:11])
    return {
        "mode": mode,
        "ms": m.opt.timestep * 1000,
        "reason": info["reason"],
        "min_knee_deg": float(np.degrees(m.joint(key).range[0])),
        "max_residual": float(x[:, 10].max()),
        "columns": [
            "end_ms",
            "right_deg",
            "left_deg",
            "speed_rad_s",
            "valid",
            "flex_Nm",
            "ext_Nm",
            "muscle_Nm",
            "contact_Nm",
            "limit_Nm",
            "coupled_Nm",
            "other_Nm",
            "diag_Nm",
            "acc_rad_s2",
        ],
        "windows": np.round(np.column_stack([samples, avg]), 8).tolist(),
        "mean_110ms": prefix[:, 1:10].mean(0).tolist(),
        "muscles": [
            {
                "name": name,
                "arm_mm": 1000 * R[q],
                "base": e.bias[q],
                "raw": float(actions[:11, q].mean()),
                "applied": float(realized[:, q].mean()),
                "moment_Nm": prefix[:, 11 + k].mean(),
            }
            for k, (name, q) in enumerate(zip(names, ix, strict=True))
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument(
        "--quadratic",
        action="store_true",
        help="replay the rejected long standing batch",
    )
    p.add_argument("--ms", type=float, choices=(0.5, 0.25), default=0.5)
    a = p.parse_args()
    a.dest.mkdir(exist_ok=True, parents=True)
    e = RibTrial(
        posture="girdle",
        horizon=150,
        ms=a.ms,
        action_map="quadratic" if a.quadratic else "linear",
    )
    name = "girdle.rejected.npz" if a.quadratic else "girdle-sample.npz"
    try:
        with np.load(a.src / name) as z:
            if a.quadratic and (
                z["posture"] != "girdle" or z["action_map"] != "quadratic"
            ):
                raise ValueError("wrong input")
            for mode in ["sample", "hold", "only", "remove", "remove_ext"]:
                r = run(e, z, mode)
                if (
                    a.quadratic
                    and mode == "sample"
                    and a.ms == 0.5
                    and (
                        r["reason"] != z["reason"]
                        or e.session.clock.steps != z["substep"]
                    )
                ):
                    raise ValueError("rejection not reproduced")
                print(
                    mode, r["windows"][-1][:3], r["reason"], r["mean_110ms"], flush=True
                )
                (a.dest / f"knee-{mode}.json").write_text(
                    json.dumps(r, indent=2, allow_nan=False) + "\n"
                )
    finally:
        e.close()
