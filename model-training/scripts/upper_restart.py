"""Use the two nearest converged postures as starts for the failed 90/T2 case."""

import sys, csv
from pathlib import Path
import numpy as np
from upper_common import read, limits, save, replay
from upper_joint import build, Exact, mj, SC, AC, sweep, optimize


def run(folder, src, out):
    inputs = read(src / "seed.csv")
    bounds = limits(folder)
    ex = build(folder)
    link = Exact(folder)
    d = mj.MjData(ex.m)
    src = mj.MjData(link.m)
    link.forward(src, {"shoulder_elv_" + s: np.pi / 2 for s in "rl"})
    q = {k + "_" + s: src.joint(k + "_" + s).qpos[0] for s in "rl" for k in SC + AC}
    B = ex.forward(d, q)
    a = next(x for x in sweep(ex, d, B, 90) if x["face"] == "back" and x["level"] == 2)
    for deg, lev in [(60, 2), (90, 4)]:
        rows = [
            r for r in inputs if int(r["chart_deg"]) == deg and int(r["level"]) == lev
        ]
        fit = list(optimize(ex, d, q, rows, a, True, domain=bounds))
        yield from [dict(start_deg=deg, start_level=lev, **r) for r in fit]


if __name__ == "__main__":
    folder, src, out = map(Path, sys.argv[1:])
    rows = list(run(folder, src, out))
    save(out, "restart", rows)
    original = read(src / "seed.csv")
    data = [r for r in original if (r["chart_deg"], r["level"]) != ("90", "2")]
    ok = [r for r in rows if r["success"] and r["err_mm"] < 0.001]
    if len(ok) >= 2:
        if ok[0]["start_deg"] != ok[1]["start_deg"]:
            raise ValueError("pair")
        data.extend(ok[:2])
    else:
        data = original
    with (out / "poses.csv").open("w") as f:
        w = csv.DictWriter(
            f, fieldnames=original[0].keys(), extrasaction="ignore", lineterminator="\n"
        )
        w.writeheader()
        w.writerows(data)
    save(out, "replay", list(replay(folder, read(out / "poses.csv"))))
