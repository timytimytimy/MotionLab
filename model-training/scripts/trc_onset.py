"""Measure timing on the original baseline. The curve residual is pre-step."""

import sys
from pathlib import Path

from trc_report import FRAMES, read, save


def timing(root):
    for ms in (1, 0.5, 0.25):
        rows = read(root / f"dynamic_{ms}.csv", ms)
        for f in FRAMES:
            part = [r for r in rows if r["frame"] == f]
            peak = max(part, key=lambda r: r["root_mm"])
            first = next(r for r in part if r["root_mm"] < 0)
            bad = next(r for r in part if r["outside"] > 0)
            yield {
                "frame": f,
                "ms": ms,
                "peak_um": 1000 * peak["root_mm"],
                "peak_ms": peak["tick"] * ms,
                "below_ms": first["tick"] * ms,
                "pre_curve_mm": first["curve_mm"],
                "first_limit_ms": bad["tick"] * ms,
                "axes": bad["axes"],
            }


if __name__ == "__main__":
    save(Path(sys.argv[2]), "onset", list(timing(Path(sys.argv[1]))))
