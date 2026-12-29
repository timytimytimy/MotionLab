"""Native 500 Hz readback and a sampled upper bound on dynamic feasibility."""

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
    ids = independent(m)
    if tuple(m.joint(i).name for i in ids[:3]) != MASTER:
        raise ValueError("Expected lumbar coordinates first")
    scale = np.ones(6 + len(ids))
    scale[6:9] = SHARES[0]
    q, v = path["qpos"], path["qvel"]
    acc = np.gradient(v, m.opt.timestep, axis=0)
    bottom = np.flatnonzero(path["web_phase"] == 1)
    switches = np.array([0, bottom[0], bottom[-1], len(path["web_phase"]) - 1]) * 5
    ticks = np.unique(
        np.r_[
            path["decision_frames"],
            (switches[:, None] + np.arange(-1, 2)).ravel().clip(0, len(q) - 1),
        ]
    )
    dyn = [feasibility(m, q[t], v[t], acc[t], coordinate_scale=scale) for t in ticks]
    cols = ("root_force_N", "root_moment_Nm", "joint_Nm")
    residuals = np.array([[entry[name] for name in cols] for entry in dyn])
    foot = np.stack([entry["foot_N"] for entry in dyn])
    if not np.isfinite(residuals).all() or not np.isfinite(foot).all():
        raise ValueError("Nonfinite inverse dynamics")
    peak = residuals.max(axis=0)
    return dict(
        inverse_ticks=ticks, inverse_residuals=residuals, inverse_foot_N=foot
    ), dict(
        inverse_samples=len(ticks),
        force_residual_N=peak[0],
        moment_residual_Nm=peak[1],
        joint_residual_Nm=peak[2],
        min_estimated_foot_N=foot.min(),
    )


def measure(m, path, stand, case):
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
    if (
        abs(row["heel_mm"] - case["width"]) > 0.5
        or np.max(abs(toes - case["toe"])) > 0.05
    ):
        why.append("footprint mismatch")
    if why:
        return trace, row, why
    values, summary = inverse_screen(m, path)
    row.update(summary)
    trace.update(values)
    return trace, row, acceptance(trace, row)
