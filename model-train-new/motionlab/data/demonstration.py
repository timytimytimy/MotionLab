"""Translate measured subject geometry and an editor motion into native samples."""

import numpy as np

from motionlab.body.subjects import standing
from motionlab.data.atg_reference import sample, web_guide
from motionlab.data.neutral_squat import NeutralSquat

DEFAULT_CLOCK = (184, 32, 184)


def retime(guide, clock):
    """Warp the two moving sections independently and keep the exact bottom."""
    down, hold, up = clock
    if not all(type(v) is int for v in clock) or min(down, up) < 40 or hold < 0:
        raise ValueError("Expected positive phase durations in centiseconds")
    first, last = np.flatnonzero(guide["f"] == 1)[[0, -1]]
    indices = np.r_[
        np.linspace(0, first, down + 1),
        np.full(hold, first),
        np.linspace(last, len(guide["f"]) - 1, up + 1)[1:],
    ]
    left = indices.astype(int)
    right = np.minimum(left + 1, len(guide["f"]) - 1)
    result = {}
    for key, values in guide.items():
        w = (indices - left).reshape((-1,) + (1,) * (values.ndim - 1))
        result[key] = values[left] + w * (values[right] - values[left])
    return result


def produce(m, web, case):
    standing_pose = standing(m, web, case["width"], pitch=case["toe"])
    stand = standing_pose["stand"]
    info, guide = web_guide(
        m, stand, depth=case["depth"], shin=case["shin"], rise=case.get("rise", 2.5)
    )
    clock = case.get("clock_cs", DEFAULT_CLOCK)
    scaled = retime(guide, clock)
    ik = NeutralSquat(
        m,
        stand,
        scaled,
        arms=case.get("arms", "reach"),
        seek_contact=case.get("seek_contact", False),
    )
    period = sum(clock) + 60
    if period % 4:
        raise ValueError("Use a whole number of 40 ms decisions")
    path = sample(m, stand, scaled, None, period, 4, ik=ik)
    info.update(clock_cs=clock, stand_cs=60, reset_residual=standing_pose["residual"])
    path["standing_activation"] = standing_pose["activation"]
    return info, path, stand
