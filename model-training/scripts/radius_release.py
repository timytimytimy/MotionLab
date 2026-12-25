"""Reallocate at fixed CPU74 poses. Do not copy the baseline static bound."""

import sys
from pathlib import Path
from blade_release import run, save

if __name__ == "__main__":
    folder, lib, source, data, out, deg, ms = sys.argv[1:]
    rows = list(
        run(
            Path(folder),
            lib,
            Path(source),
            Path(data),
            int(deg),
            float(ms),
            radius=True,
        )
    )
    for row in rows:
        row.pop("upper_limb_minimum")
    save(Path(out), "rerun_" + deg + "_" + ms, rows)
