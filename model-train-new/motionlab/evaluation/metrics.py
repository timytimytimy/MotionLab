"""Independent double-precision MuJoCo certification. No optimizer or teacher at evaluation."""

import time

import numpy as np
import torch

from motionlab.body.anatomy import key, measurements, stand_state
from motionlab.data.artifacts import write_csv
from motionlab.models import ResponsiveMotor
from motionlab.body.physics import independent, mj
from motionlab.body.subjects import build, standing
from motionlab.evaluation.validation import evaluate, score


def first_violation(metrics, loads):
    """Check all physics substeps for support, including ones between video frames."""
    tests = (
        (loads[:, :, 0] <= 0, 1, "右脚失去支撑"),
        (loads[:, :, 1] <= 0, 1, "左脚失去支撑"),
        (loads[:, :, 2] >= 1, 1, "其他部位触地"),
        (metrics[:, 3] >= 30, 5, "足部位移超标"),
        (abs(metrics[:, :2]).max(1) >= 30, 5, "重心水平位移超标"),
    )
    return min(
        (
            ((int(mask.argmax()) + 1) * stride, label)
            for mask, stride, label in tests
            if mask.any()
        ),
        default=(5 * len(metrics) + 1, ""),
    )


def check(m, run, goal, *, verdict=None):
    h = run["metrics"]
    if not len(h):
        raise ValueError("Empty evaluation")
    if len(h) > run["period"]:
        raise ValueError("Audit repeated movements one cycle at a time")
    if verdict is None:
        verdict = score(run, goal)[0]
    fail, reason = first_violation(h, run["loads"])
    ok = (fail - 1) // 5
    clips = np.flatnonzero(run["excess_deg"] > 0)
    if len(clips) and clips[0] < ok:
        ok = int(clips[0])
        reason = "独立关节越界"
    t = int(np.argmax(h[:ok, 2])) if ok else None
    peak = h[t, 2] if t is not None else 0.0
    height = ["", ""]
    if t is not None:
        d = mj.MjData(m)
        d.qpos[:] = run["states"][t + 1, : m.nq]
        mj.mj_kinematics(m, d)
        height = [
            (d.body(f"femur_{s}").xpos[2] - d.body(f"tibia_{s}").xpos[2]) * 1000
            for s in "rl"
        ]
    reached = peak >= goal
    accepted = bool(verdict["passed"] and ok == run["period"] and peak <= goal + 5)
    if not reason and len(h) < run["period"]:
        final = mj.MjData(m)
        final.qpos[:] = run["states"][-1, : m.nq]
        mj.mj_kinematics(m, final)
        if final.body("head").xpos[2] < 0.7:
            reason = "触发原有头部高度安全线"
    if not reason and not accepted:
        reason = (
            "动作未完成"
            if len(h) != run["period"]
            else "未达目标"
            if not reached
            else "超过目标"
            if peak > goal + 5
            else "回站或时序"
        )
    return {
        "pass": int(accepted),
        "goal_mm": goal,
        "reached": int(reached),
        "attempt_ticks": len(h),
        "period_ticks": run["period"],
        "uninterrupted_ticks": ok,
        "first_failure": reason,
        "physical_prefix_peak_mm": peak,
        "bottom_tick": t + 1 if ok else "",
        "hip_minus_knee_R_mm": height[0],
        "hip_minus_knee_L_mm": height[1],
        "hips_below_knees": int(t is not None and max(height) < 0),
        "foot_max_mm": verdict["foot_mm"],
        "horizontal_max_mm": verdict["horizontal_mm"],
        "minimum_support_N": verdict["min_foot_N"],
        "other_support_N": run["loads"][:, :, 2].max(),
        "independent_excess_deg": verdict["independent_excess_deg"],
        "coupled_excess_deg": verdict["coupled_excess_deg"],
        "coupled_excess_mm": verdict["coupled_excess_mm"],
        "end_z_mm": verdict["end_mm"],
        "hold_abs_mm": abs(h[-50:, 2]).max() if len(h) == run["period"] else "",
        "knee_return_deg": verdict["end_knee_error_deg"]
        if len(h) == run["period"]
        else "",
        "hold_speed_mm_s": verdict["return_speed_mm_s"]
        if len(h) == run["period"]
        else "",
    }


def cycles(m, run, goal):
    """Score only the uninterrupted prefix, keeping the original standing baseline."""
    period = int(run["period"])
    rows = []
    alive = True
    for i, verdict in enumerate(score(run, goal)):
        t = i * period
        sub = {
            k: v[t : t + period + int(k == "states")]
            for k, v in run.items()
            if k != "period"
        }
        sub["period"] = period
        report = check(m, sub, goal, verdict=verdict)
        alive = alive and bool(report["pass"])
        rows.append({"rep": i + 1, **report, "pass": int(alive)})
    return rows


def motor_noise(frames, channels, level, seed):
    if not np.isfinite(level) or level < 0:
        raise ValueError("Invalid motor noise")
    if level == 0:
        return None
    return np.random.default_rng(seed).standard_normal((frames, channels)) * level


@torch.no_grad()
def simulate(m, x, net, block, period, *, error=None, reps=1):
    if error is not None and error.shape != (period * reps, m.nu):
        raise ValueError("Expected one error for each physical command")
    disturbances = iter(error) if error is not None else None
    u = None
    forward = net.controller() if isinstance(net, ResponsiveMotor) else net

    def controller(d, state, t):
        nonlocal u
        if t % block == 0:
            obs = torch.from_numpy(state)
            u = forward(obs).double().numpy()
        if disturbances is not None:
            return (u + next(disturbances)).clip(0.0, 1.0)
        return u

    return evaluate({"initial": x, "period": period}, controller, reps, m)


def result(m, run, goal):
    (verdict,) = cycles(m, run, goal)
    verdict["success"] = int(verdict["pass"] and verdict["hips_below_knees"])
    whole = len(run["u"]) == int(run["period"])
    idx = m.jnt_qposadr[independent(m)]
    verdict["end_joint_max_deg"] = (
        np.rad2deg(abs(run["states"][-1, idx] - run["states"][0, idx]).max())
        if whole
        else ""
    )
    verdict["end_horizontal_mm"] = (
        np.linalg.norm(run["metrics"][-1, :2]) if whole else ""
    )
    return verdict


def evaluate_set(
    models,
    cfg,
    web,
    output,
    cases,
    seeds,
    sigma,
    *,
    flat=False,
    held=False,
    save=False,
    shared_feedback=False,
):
    if (
        len(set(seeds)) != len(seeds)
        or any(seed <= 0 for seed in seeds)
        or (seeds and not sigma > 0)
    ):
        raise ValueError(
            "Use unique positive error seeds, distinct from the clean control"
        )
    requested = [key(w, s) for s, ww in cases for w in ww]
    if not requested or len(requested) != len(set(requested)):
        raise ValueError("Duplicate or empty experiment conditions")
    trained = set(cfg["conditions"]).union(cfg.get("rl_conditions", []))
    if held and set(requested).intersection(trained):
        raise ValueError("A test condition appears in training")
    rows = []
    output.parent.mkdir(parents=True, exist_ok=True)
    for s, widths in cases:
        m = build(s)
        for width in widths:
            label = key(width, s)
            start = standing(m, web, width)
            x = stand_state(m, start)
            c = measurements(m, x)
            for level, seed in [(0.0, 0), *((sigma, k) for k in seeds)]:
                err = motor_noise(cfg["period"], m.nu, level, seed)
                baseline = None
                for name, net in models:
                    for active in (True, False) if flat else (True,):
                        policy = net.controller(c, feedback=active)
                        t0 = time.monotonic()
                        trial = simulate(
                            m, x, policy, cfg["block"], cfg["period"], error=err
                        )
                        elapsed = time.monotonic() - t0
                        row = dict(
                            case=label,
                            mm=width,
                            trained=int(label in trained),
                            actual_mm=c[0] * 1000,
                            femur_mm=c[1] * 1000,
                            tibia_mm=c[2] * 1000,
                            lumbar_span_mm=c[3] * 1000,
                            mass=m.body_mass.sum(),
                            sigma=level,
                            noise_seed=seed,
                            feedback=int(active),
                            shared_feedback=int(shared_feedback),
                            seconds=elapsed,
                            **result(m, trial, cfg["goal"]),
                        )
                        if name:
                            if baseline is None:
                                baseline = row["success"]
                            row.update(policy=name, delta=row["success"] - baseline)
                        print(
                            label,
                            level,
                            seed,
                            int(active),
                            row["success"],
                            round(row["physical_prefix_peak_mm"], 3),
                            row["uninterrupted_ticks"],
                            row["first_failure"],
                            name,
                            flush=True,
                        )
                        rows.append(row)
                        if save and seed == 0 and active:
                            np.savez_compressed(
                                output.with_name(output.stem + "-" + label + ".npz"),
                                **trial,
                            )
            write_csv(output, rows)
    return rows
