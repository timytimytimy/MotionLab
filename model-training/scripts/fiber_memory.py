"""Counterfactual only. Never publish altered state as a real transition."""

import sys
from pathlib import Path

import numpy as np
from body_checkpoint import checksum
from body_session import Session
from native_report import save


def trial(folder, lib, ms):
    s = Session(folder, lib, ms, 6, squat=True)
    u = s.reset()["activation"]
    first = s.live.boundary[2].copy()
    for i in range(3):
        a = u.copy()
        a[i::41] = 1 - a[i::41]
        start, *_ = s.step(a)
    saved = s.checkpoint()
    ref = s.step(u)
    prev = np.array(saved["data"]["fiber"])
    saved["data"]["fiber"] = first.tolist()
    saved["checksum"] = checksum(saved["data"])
    restored = s.reset(snapshot=saved)
    for key in start:
        np.testing.assert_array_equal(start[key], restored[key])
    other = s.step(u)
    if other[1] or ref[1]:
        raise ValueError("unexpected stop")
    s.close()
    return {
        "ms": ms,
        "prior_fiber_delta_mm": 1000 * np.max(abs(first - prev)),
        "next_root_mm": 1000
        * np.linalg.norm(ref[0]["qpos"][:3] - other[0]["qpos"][:3]),
        "max_abs_velocity_delta_SI": max(abs(ref[0]["qvel"] - other[0]["qvel"])),
        "activation_delta": max(abs(ref[0]["activation"] - other[0]["activation"])),
        "support_delta_N": max(
            abs(x["avg_N"] - y["avg_N"])
            for x, y in zip(ref[3]["support"], other[3]["support"], strict=True)
        ),
    }


if __name__ == "__main__":
    save(
        Path(sys.argv[3]),
        "fiber_" + sys.argv[4],
        [trial(Path(sys.argv[1]), sys.argv[2], float(sys.argv[4]))],
    )
