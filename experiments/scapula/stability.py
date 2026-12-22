"""Experiment 05. Resolve identical postures at four GH reaction direction limits."""

import argparse
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from choice_paths import MASSES, RESULTS, SHIFTS, write
from compensation import HERE, fit, new_model, osIM, upstream
from moment_arms import geometry
from recruitment import conic, prepare, replay

# Positive offsets relax the constraint. None disables the cone for comparison.
LEVELS = (None, 3, 0, -3)


def evaluate(root, kg, shift):
    rmr, _ = upstream(root)
    osIM.Logger.setLevelString("error")
    frames = json.loads(subprocess.check_output(["node", str(HERE / "choice.mjs")]))
    poses = list(
        fit(new_model(root), [dict(fr, elevation_shift=shift) for fr in frames])
    )
    poses.sort(key=lambda p: -p.retract)
    for f in prepare(new_model(root), rmr, poses, kg):
        gh, limb, arms, _ = geometry(f)
        external = limb + np.cross(f.pose.bar - gh, [-f.force, 0, 0])
        names = f.engine.muscleNames
        pec = [i for i, n in enumerate(names) if n.startswith("PectoralisMajor")]
        assert (
            len(pec) == 3
            and np.linalg.norm(arms[names.index("PectoralisMinor")]) < 1e-9
        )
        for level, delta in enumerate(LEVELS):
            test = SimpleNamespace(**vars(f))
            test.limit = f.limit + (delta or 0)
            cone = delta is not None
            need = conic(test, cone=cone, demand=True)
            row = {
                "kg": kg,
                "shift": shift,
                "t": f.pose.phase,
                "retract": f.pose.retract,
                "level": level,
                "limit": test.limit if cone else None,
                "need": need,
            }
            if need > 1:
                yield row
                continue
            x = conic(test, cone=cone)
            met = replay(test, x, cone=cone)
            R, bias = f.system[2:]
            reaction = R @ x + bias
            normal = reaction @ f.axis
            shear = np.linalg.norm(reaction - normal * f.axis)
            active = x[:33] * f.active
            balance = np.linalg.norm((active + f.passive) @ arms + external)
            if balance > 1e-4 or met["reserve_Nm"] > 1e-8:
                raise ValueError((balance, met))
            row.update(
                angle=met["angle_deg"],
                gh=met["gh_N"],
                normal=normal,
                shear=shear,
                cost=x[:33] @ x[:33],
                major=active[pec] @ arms[pec, 1],
                balance=balance,
            )
            row.update(
                {n: round(float(val), 5) for n, val in zip(names, active, strict=True)}
            )
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rmr-root", type=Path, required=True)
    parser.add_argument("--kg", type=int, choices=MASSES, required=True)
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [
        row
        for shift in SHIFTS
        for row in evaluate(args.rmr_root.resolve(), args.kg, shift)
    ]
    write(args.out / f"stability_{args.kg}.csv", rows)
