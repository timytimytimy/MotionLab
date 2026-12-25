"""Re-solve CPU55 in the intersection of MoBL and compiled shoulder ranges."""

import csv, sys
from pathlib import Path
import numpy as np
from upper_joint import run, save, JOINTS
from upper_replay import replay
from arm_domain import Pair


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def limits(folder):
    p = Pair(folder, True)
    return {key + "_" + s: p.bounds[p.keys.index(key)] for key in JOINTS for s in "rl"}


def violations(r, bounds):
    gaps = []
    for key in JOINTS:
        v = float(r[key])
        lo, hi = np.degrees(bounds[key + "_" + r["side"]])
        gaps.append(max(0.0, lo - v, v - hi))
    return JOINTS[np.argmax(gaps)] if max(gaps) > 0 else "", max(gaps)


def check(folder, original, initial, out):
    bounds = limits(folder)
    prev = read(original)
    for mode, rows in [("seed", read(initial)), ("restart", prev)]:
        result = list(run(folder, rows, True, domain=bounds))
        path = out / (mode + ".csv")
        with path.open("w") as f:
            w = csv.DictWriter(f, fieldnames=result[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(result)
        result = read(path)
        key = lambda r: (int(r["chart_deg"]), int(r["level"]), r["side"])
        source = {key(r): r for r in prev}
        fits = {key(r): r for r in result}
        for row in replay(folder, result):
            id = key(row)
            old = source[id]
            new = fits[id]
            name, before = violations(old, bounds)
            _, after = violations(new, bounds)
            yield dict(
                mode=mode,
                **row,
                prior_axis=name,
                prior_over_deg=before,
                over_deg=after,
                solver=int(new["success"]),
                rotation_deg=float(new["shoulder_rot"]),
            )


if __name__ == "__main__":
    folder, original, initial, out = map(Path, sys.argv[1:])
    save(out, "recheck", list(check(folder, original, initial, out)))
