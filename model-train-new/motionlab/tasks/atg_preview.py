"""Kinematic review only. No reward, rollout success or expert labels."""

import numpy as np


DEPTH_MM = (480, 485)


def check(trace, row):
    """Reject unsuitable references before presenting them, even between decisions."""
    depth = trace["depth_mm"]
    top = row["bottom_frame"]
    gate = {
        "depth": DEPTH_MM[0] <= depth[top] <= DEPTH_MM[1],
        "hips below knees": np.all(trace["hip_below_knee_mm"][top] > 0),
        "bilateral soft contact": np.all(trace["compression_mm"][top] > 0),
        "ground contact": row["planted_frames"] == len(depth)
        and row["other_support_frames"] == 0,
        "foot pose": row["foot_mm"] < 0.05 and row["foot_deg"] < 0.01,
        "joint limits": row["margin_deg"] >= 0 and row["max_limit_error"] < 1e-10,
        "joint coupling": row["coupling_error"] < 1e-10,
        "COM excursion": row["horizontal_mm"] < 30,
        "head": row["min_head_m"] >= 0.7,
        "return": row["return_error"] < 1e-10 and row["end_speed"] < 1e-9,
        "single cycle": np.min(np.diff(depth[: top + 1])) > -1e-6
        and np.max(np.diff(depth[top:])) < 1e-6,
    }
    errors = [key for key, ok in gate.items() if not ok]
    if errors:
        raise ValueError(f"Rejected kinematic reference ({', '.join(errors)}): {row}")
