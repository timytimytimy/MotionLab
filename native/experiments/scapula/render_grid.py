"""Add sampled posture sweeps to the checked Experiment 05 grid for offline rendering."""

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from choice_paths import MASSES, PHASES, SHIFTS
from compensation import HERE, fit, new_model, osIM, upstream
from moment_arms import geometry
from recruitment import conic, prepare, replay
from stability import LEVELS

SWEEPS = {
    "grip": [46, 48, 60, 68, 84],
    "flare": [35, 55, 65, 80],
    "palm": [0, 35],
    "touch": [16, 23],
    "stop": [7, 15],
    **{f"pair{grip}": [35, 55, 65, 80] for grip in [46, 48, 60, 68, 84]},
}


def sample(job):
    root, folder, key, value, shift, kg = job
    target = folder / f"{key}.{value}.{shift}.{kg}.json"
    if target.exists():
        return
    rmr, _ = upstream(root)
    osIM.Logger.setLevelString("error")
    frames = json.loads(
        subprocess.check_output(
            ["node", str(HERE / "render_frames.mjs"), key, str(value)]
        )
    )
    for fr in frames:
        fr["elevation_shift"] = shift
    poses = [
        p
        for p in fit(new_model(root), frames, skip_unreachable=True)
        if key != "core" or p.phase not in PHASES
    ]
    entries = []
    for f in prepare(new_model(root), rmr, poses, kg):
        gh, limb, arms, _ = geometry(f)
        external = limb + np.cross(f.pose.bar - gh, [-f.force, 0, 0])
        for i, d in enumerate(LEVELS):
            test = SimpleNamespace(**vars(f))
            test.limit = f.limit + (d or 0)
            cone = d is not None
            need = conic(test, cone=cone, demand=True)
            if need > 1:
                continue
            x = conic(test, cone=cone)
            met = replay(test, x, cone=cone)
            active = x[:33] * f.active
            residual = np.linalg.norm((active + f.passive) @ arms + external)
            if residual > 1e-4 or met["reserve_Nm"] > 1e-8:
                raise ValueError((residual, met))
            entries.append(
                [
                    key,
                    value,
                    shift,
                    kg,
                    i,
                    f.pose.phase,
                    f.pose.retract,
                    *[round(float(v), 4) for v in active],
                ]
            )
    target.write_text(json.dumps(entries, separators=(",", ":")))
    print(target.name, len(entries), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rmr-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    cases = [("core", 0, s) for s in SHIFTS] + [
        (k, v, -5) for k, vals in SWEEPS.items() for v in vals
    ]
    jobs = [
        (args.rmr_root.resolve(), args.out, *case, kg)
        for case in cases
        for kg in MASSES
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(sample, jobs))
