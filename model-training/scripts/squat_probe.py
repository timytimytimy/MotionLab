"""Paired standing and deep-motion clocks on identical controls. No task labels."""

import sys
from pathlib import Path

import numpy as np
from body_session import Session
from native_report import save


def probe(folder, lib, ms):
    traces = []
    for squat in (False, True):
        s = Session(folder, lib, ms, 10, squat=squat)
        obs = s.reset()
        u = obs["activation"].copy()
        for i in range(10):
            obs, stop, end, info = s.step(u)
            if stop or end != (i == 9):
                raise RuntimeError(info)
            if not squat:
                traces.append((obs, info))
                continue
            baseline, ref = traces[i]
            if info["support"] != ref["support"]:
                raise ValueError("support changed")
            for k, v in baseline.items():
                np.testing.assert_array_equal(obs[k], v)
            diag = info["diagnostic"]
            rows = info["support"]
            yield {
                "ms": ms,
                "tick": i + 1,
                "substep": info["substep"],
                "max_state_delta": max(abs(obs[k] - v).max() for k, v in baseline.items()),
                "min_support_N": min(r["min_N"] for r in rows),
                "min_rear_N": min(r["min_rear_N"] for r in rows),
                "max_floor_mm": max(r["floor_peak_mm"] for r in rows),
                "max_slip_mm": max(r["max_move_mm"] for r in rows),
                "lumbar_margin_deg": np.rad2deg(diag["lumbar_margin_rad"]),
                "lumbar_residual_deg": np.rad2deg(diag["lumbar_coupling_rad"]),
                "stops": diag["lumbar_stops"],
                "left_center_m": diag["center_depth_m"][0],
                "right_center_m": diag["center_depth_m"][1],
                "label": "unscored",
            }


if __name__ == "__main__":
    save(
        Path(sys.argv[3]),
        "session",
        [
            row
            for ms in (1, 0.5, 0.25)
            for row in probe(Path(sys.argv[1]), sys.argv[2], ms)
        ],
    )
