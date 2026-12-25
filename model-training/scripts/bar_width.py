"""Recompute the full bilateral pose, endpoint and clearance checks per grip span."""

from pathlib import Path
import sys
from upper_common import read, limits, violations, run, replay, save
from bar_balance import run as load_check
from bar_cone import test_cone as cone
import numpy as np


def check(deg, level, A, lo, hi, t, C, W, g, normals):
    for mu in (0.5, 1.0):
        yield dict(
            deg=deg,
            level=level,
            mu=mu,
            **cone(A, lo, hi, t, C, W, np.r_[20 * g, np.zeros(3)], normals, mu),
        )


def grid(folder, lib, source, out):
    bounds = limits(folder)
    for width in (610, 700, 780, 810, 900):
        work = out / str(width)
        work.mkdir(parents=True, exist_ok=True)
        poses = list(run(folder, read(source), True, domain=bounds, span=width / 1000))
        save(work, "poses", poses)
        poses = read(work / "poses.csv")
        audit = list(replay(folder, poses, span=width / 1000))
        for p, a in zip(poses, audit, strict=True):
            if (int(p["chart_deg"]), int(p["level"]), p["side"]) != (
                a["chart_deg"],
                a["level"],
                a["side"],
            ):
                raise ValueError("order")
            a["over_deg"] = violations(p, bounds)[1]
            a["solver"] = int(p["success"])
            p["success"] = int(
                a["solver"]
                and a["err_mm"] < 0.001
                and abs(a["blade_gap_mm"]) < 0.001
                and a["hull_gap_mm"] >= 0
                and a["over_deg"] < 1e-6
            )
            a["admit"] = p["success"]
        save(work, "poses", poses)
        save(out, "audit_" + str(width), audit)
        for row in load_check(folder, lib, work, inspect=check):
            yield dict(width=width, **row)


if __name__ == "__main__":
    folder, lib, source, out = sys.argv[1:]
    save(Path(out), "width", list(grid(Path(folder), lib, Path(source), Path(out))))
