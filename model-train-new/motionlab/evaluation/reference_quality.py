"""Native pose readback and staged inverse-dynamics screening of references."""

import numpy as np

from motionlab.body.physics import independent
from motionlab.body.spine import MASTER, SHARES
from motionlab.body.foot_axis import toe_axis
from motionlab.data.reference import feasibility
from motionlab.evaluation.atg_preview import inspect
from motionlab.tasks.reference_quality import acceptance, classify, historic_depth


def depth_check(case, row):
    """Compare measured grades only on target-driven library slots.

    Fixed panels screen the original requests once and report all achieved grades.
    """
    target = case.get("target_grade")
    if target is None:
        return True
    grades = ("shallow", "partial", "parallel", "below", "contact")
    rank = grades.index(row["achieved"])
    goal = grades.index(target)
    row["target_met"] = rank >= goal
    return rank >= goal - int(case["fallback"])


def inverse_screen(m, path):
    """Every decision, dwell boundaries and adjacent ticks. Includes inertial loads."""
    return next(_inverse_passes(m, path, dense=False))


def _summary(residuals, foot):
    peak = residuals.max(axis=0)
    return dict(
        force_residual_N=peak[0],
        moment_residual_Nm=peak[1],
        joint_residual_Nm=peak[2],
        min_estimated_foot_N=foot.min(),
    )


def _inverse_passes(m, path, *, dense):
    """Yield the existing coarse screen, then fill all omitted native ticks on demand."""
    ids = independent(m)
    if tuple(m.joint(i).name for i in ids[:3]) != MASTER:
        raise ValueError("Expected lumbar coordinates first")
    scale = np.ones(6 + len(ids))
    scale[6:9] = SHARES[0]
    q, v = path["qpos"], path["qvel"]
    acc = np.gradient(v, m.opt.timestep, axis=0)
    bottom = np.flatnonzero(path["web_phase"] == 1)
    switches = np.array([0, bottom[0], bottom[-1], len(path["web_phase"]) - 1]) * 5
    coarse = np.unique(
        np.r_[
            path["decision_frames"],
            (switches[:, None] + np.arange(-1, 2)).ravel().clip(0, len(q) - 1),
        ]
    )
    # The inverse solve is memoryless. Reuse results only inside this one model
    # and clip, and only for byte-identical pose, velocity AND acceleration.
    cache = {}
    stages = (coarse, np.arange(len(q))) if dense else (coarse,)
    for ticks in stages:
        values = np.empty((len(ticks), 5))
        for i, t in enumerate(ticks):
            key = (q[t].tobytes(), v[t].tobytes(), acc[t].tobytes())
            if key not in cache:
                r = feasibility(m, q[t], v[t], acc[t], coordinate_scale=scale)
                cache[key] = (
                    r["root_force_N"],
                    r["root_moment_Nm"],
                    r["joint_Nm"],
                    *r["foot_N"],
                )
            values[i] = cache[key]
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite inverse dynamics")
        residuals, foot = values[:, :3], values[:, 3:]
        summary = dict(inverse_samples=len(ticks), **_summary(residuals, foot))
        if dense:
            summary.update(
                coarse_inverse_samples=len(coarse),
                inverse_solves=len(cache),
                inverse_complete=len(ticks) == len(q),
                force_peak_tick=int(ticks[residuals[:, 0].argmax()]),
                moment_peak_tick=int(ticks[residuals[:, 1].argmax()]),
                joint_peak_tick=int(ticks[residuals[:, 2].argmax()]),
                foot_min_tick=int(ticks[foot.min(axis=1).argmin()]),
            )
        yield (
            dict(inverse_ticks=ticks, inverse_residuals=residuals, inverse_foot_N=foot),
            summary,
        )


def _failures(trace, row):
    """Keep inclusive intervals for rejected recipes, using the task's own gates."""
    ranges = []
    for tick, residuals, foot in zip(
        trace["inverse_ticks"],
        trace["inverse_residuals"],
        trace["inverse_foot_N"],
        strict=True,
    ):
        sample = _summary(residuals[None], foot)
        if acceptance(trace, {**row, **sample}):
            if ranges and tick == ranges[-1][1] + 1:
                ranges[-1][1] = int(tick)
            else:
                ranges.append([int(tick), int(tick)])
    return ranges


def measure(m, path, stand, case, *, dense=False):
    trace, row = inspect(m, path, stand, validate=False)
    toes = np.array(toe_axis(m, stand))
    row.update(
        toe_r_deg=toes[0],
        toe_l_deg=toes[1],
        achieved=classify(row),
        historic_480_485=historic_depth(row),
    )
    row["near_limit"] = bool(row["margin_deg"] < 0.25)
    why = acceptance(trace, row, dynamics=False)
    if not depth_check(case, row):
        why.append("insufficient squat depth")
    grade = case.get("measured_grade")
    if grade is not None and grade != row["achieved"]:
        why.append("different measured grade")
    if (
        abs(row["heel_mm"] - case["width"]) > 0.5
        or np.max(abs(toes - case["toe"])) > 0.05
    ):
        why.append("footprint mismatch")
    if why:
        return trace, row, why
    for values, summary in _inverse_passes(m, path, dense=dense):
        row.update(summary)
        trace.update(values)
        why = acceptance(trace, row)
        if why:
            break
    if dense:
        ranges = _failures(trace, row) if why else []
        row.update(
            inverse_bad_ranges=ranges,
            inverse_bad_ticks=sum(hi - lo + 1 for lo, hi in ranges),
        )
    return trace, row, why
