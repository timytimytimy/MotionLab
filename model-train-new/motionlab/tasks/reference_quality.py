"""Acceptance criteria for kinematic demonstrations, never simulator limits."""

import numpy as np

from motionlab.tasks.atg_preview import DEPTH_MM


def classify(row):
    """Separate achieved depth from the requested style and historic 480 mm test."""
    low = row["hip_below_knee_mm"]
    if low > 0 and row["min_compression_mm"] > 0:
        return "contact"
    if low > 0:
        return "below"
    if low >= -25:
        return "parallel"
    if row["knee_deg"] >= 65:
        return "partial"
    return "shallow"


def acceptance(trace, row, *, dynamics=True):
    depth = trace["depth_mm"]
    top = row["bottom_frame"]
    gate = {
        "complete": 0 < top < len(depth) - 1 and depth[top] > 0,
        "lumbar excursion": row["spine_max_deg"] <= 5,
        "standing alignment": row["spine_initial_deg"] <= 10.0,
        "ground support": row["planted_frames"] == len(depth)
        and not row["other_support_frames"],
        "self collision": row["self_contact_frames"] == 0,
        "foot pose": row["foot_mm"] < 0.05 and row["foot_deg"] < 0.01,
        "joint limits": row["margin_deg"] >= 0 and row["max_limit_error"] < 1e-10,
        "joint coupling": row["coupling_error"] < 1e-10,
        "balance": row["horizontal_mm"] < 30 and row["support_margin_mm"] > 0,
        "head": row["min_head_m"] >= 0.70,
        "return": row["return_error"] < 1e-10 and row["end_speed"] < 1e-9,
        "single cycle": np.all(np.diff(depth[: top + 1]) > -1e-6)
        and np.all(np.diff(depth[top:]) < 1e-6),
    }
    if dynamics:
        gate.update(
            {
                "root force": row["force_residual_N"] <= 2,
                "root moment": row["moment_residual_Nm"] <= 2,
                "joint moment": row["joint_residual_Nm"] <= 2,
                "both feet loaded": row["min_estimated_foot_N"] > 0,
            }
        )
    return [reason for reason, ok in gate.items() if not ok]


def historic_depth(row):
    return bool(
        classify(row) == "contact" and DEPTH_MM[0] <= row["depth_mm"] <= DEPTH_MM[1]
    )
