"""Independently reconstruct horizontal adduction moment capacity for all 216 poses."""

import argparse
import json
import subprocess
from pathlib import Path

from choice_paths import RESULTS, SHIFTS, write
from compensation import HERE, fit, new_model, osIM, upstream
from moment_arms import geometry
from recruitment import prepare


def collect(root):
    rmr, _ = upstream(root)
    osIM.Logger.setLevelString("error")
    src = json.loads(subprocess.check_output(["node", str(HERE / "choice.mjs")]))
    result = []
    for shift in SHIFTS:
        poses = list(
            fit(new_model(root), [dict(fr, elevation_shift=shift) for fr in src])
        )
        for f in prepare(new_model(root), rmr, poses, 16):
            _, _, arms, fd = geometry(f)
            pec = [
                i
                for i, n in enumerate(f.engine.muscleNames)
                if n.startswith("PectoralisMajor")
            ]
            d = {"shift": shift, "t": f.pose.phase, "retract": f.pose.retract}
            for i in pec:
                d[f.engine.muscleNames[i] + "_mm"] = arms[i, 1] * 1000
                d[f.engine.muscleNames[i] + "_active_limit_N"] = f.active[i]
            d["max_difference_mm"] = max(abs(arms[i, 1] - fd[i]) for i in pec) * 1000
            result.append(d)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rmr-root", type=Path, required=True)
    p.add_argument("--out", type=Path, default=RESULTS)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    write(args.out / "choice_arms.csv", collect(args.rmr_root.resolve()))
