"""One bounded CPU arm of the paired ten-clip timing study."""

import argparse
import json
import os
import platform
from pathlib import Path

import numpy as np
import torch

from motionlab.body.physics import mj
from motionlab.experiments.tracking import arguments, settings
from motionlab.infra.storage import digest

from .._shared.timed_tracking import run_arm

LIBRARY = Path("runs/teacher-balanced-pilot-10")
DONOR = Path("runs/experiments/65/donor/knee.npz")
CATALOGUE = "f703d115ff70dc6d867aaa8e209281ef36e3064acea7ee3475d3d6b7fcbaa3c6"
RECIPE = "c2edd231adac93f54da86cc7f10b9814b07576d83df5e4178413cc88978a1e86"
ARMS = {"A": (40, False), "B": (40, True), "C": (20, True), "D": (10, True)}
SEEDS = (7, 19, 31)


def schedule(lib, step, index, rng):
    """Each ten starts cover all slots. Rotate standing starts across batches."""
    pool = {(s.clip, s.phase): s for s in lib.starts}
    result = []
    for half in range(2):
        slots = np.roll(np.arange(10), -(step * 4 + half * 2 + index // 20) % 10)
        rest = [1, 1, 2, 2, 3, 3, 4, 2 if half == 0 else 3]
        phases = [0, 0, *rng.permutation(rest)]
        # Only the pilot's slot 3 bottom was excluded. Keep the phase quotas.
        for i, slot in enumerate(slots):
            if (slot, phases[i]) not in pool:
                j = next(
                    j
                    for j in range(2, 10)
                    if (slot, phases[j]) in pool and (slots[j], phases[i]) in pool
                )
                phases[i], phases[j] = phases[j], phases[i]
        result.extend(
            pool[slot, phase] for slot, phase in zip(slots, phases, strict=True)
        )
    return result


def options(opt):
    ms, early = ARMS[opt.arm]
    p = argparse.ArgumentParser()
    arguments(p)
    cmd = [
        str(LIBRARY),
        str(opt.out),
        "--updates",
        str(opt.updates),
        "--device",
        "native",
        "--threads",
        "1",
        "--seed",
        str(opt.seed),
        "--lanes",
        "20",
        "--horizon",
        "4",
        "--epochs",
        str(opt.epochs),
        "--no-adaptive",
        "--control-ms",
        str(ms),
        "--lattice-learn",
        "both",
        "--lattice-period",
        str(40 // ms),
        "--sigma",
        "0.02",
        "--lattice-share",
        "0.5",
    ]
    if early:
        cmd.append("--early-feedback")
    return settings(p.parse_args(cmd))


def describe(lib, seed):
    slots = [r["case"]["slot"] for r in lib.rows]
    failures = [(r["slot"], r["phase"]) for r in lib.log if not r["passed"]]
    if (
        slots != list(range(10))
        or failures != [(3, "bottom")]
        or len(lib.unique) != 5
        or len(lib.starts) != 49
    ):
        raise ValueError("Pilot qualification or subject order changed")
    return {
        "split": "train",
        "slots": slots,
        "seed": seed,
        "library": CATALOGUE,
        "donor": digest(DONOR),
        "model_initialization": "fresh",
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "mujoco": mj.__version__,
        "tick_ms": 10,
        "steps_per_tick": 5,
        "decision_ms": lib.clock.control_ms,
        "goal_lookahead_ms": 40,
        "history_ms": 160,
        "latent_ms": 40,
        "screening_physics_steps": len(lib.log) * 20,
        "qualified": len(lib.starts),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("--out", type=Path, default=os.getenv("EXPERIMENT_OUT"))
    opt = p.parse_args()
    if opt.out is None:
        p.error("Provide a new directory or use the experiment wrapper")
    if (
        digest(LIBRARY / "catalogue.json") != CATALOGUE
        or digest(LIBRARY / "recipe.json") != RECIPE
    ):
        raise ValueError("Expected the approved pilot library")
    opt.updates, opt.ticks, opt.epochs = 4, 80, 2
    config, summary, final = run_arm(
        opt,
        opt.out,
        options(opt),
        LIBRARY,
        DONOR,
        describe,
        schedule=schedule,
        stream_id=79,
    )
    if (
        not summary["verified"]
        or summary["physical_substeps"] != 1600
        or len(final) != 10
        or summary["init"] == summary["actor"]
    ):
        raise RuntimeError("Incomplete comparison. Preserve the run for review.")
    # Only retire runs with no standing prefix beyond the first 40 ms.
    keep = any(r["valid_ticks"] >= 4 for r in final)
    decision = {
        "closed": True,
        "dependencies_checked": True,
        "revision": config["git"],
        "command": f"python -m {__spec__.name} {opt.arm} {opt.seed} --out <new-run>",
        "inputs": {
            k: config[k] for k in ("library", "donor", "recipe", "initial", "slots")
        },
        "environment": {k: config[k] for k in ("torch", "mujoco", "numpy", "python")},
        "seed": opt.seed,
        "decision": "review" if keep else "reject",
        "best": None,
        "protect": [],
        "outputs": {"policy.pt": summary["policy"]},
        "conclusion": f"Native standing at 40 ms: {summary['after40']}/10. Independent fresh arm. No downstream checkpoint consumer.",
    }
    with (opt.out / "decision.json").open("x") as f:
        json.dump(decision, f, indent=2)


if __name__ == "__main__":
    main()
