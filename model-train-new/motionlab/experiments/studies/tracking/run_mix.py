"""Launch independent, resumable PPO arms. Never silently drop a removal or a seed."""

import argparse
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from motionlab.experiments.studies._shared.cycle_plan import ARMS, FULL
from motionlab.experiments.studies._shared.mix_plan import RECIPES, SEEDS, UPDATES


def launch(source, out, jobs, cycle=False, threads=0):
    if jobs < 1 or threads < 0:
        raise ValueError("Use positive jobs and nonnegative threads")
    queue = []
    for seed in SEEDS:
        target = out / str(seed)
        target.mkdir(parents=True, exist_ok=True)
        for filename in ("warm.pt", "web.npz"):
            old = source / str(seed) / filename
            local = target / filename
            if local.exists() and old.read_bytes() != local.read_bytes():
                raise ValueError(f"Pretraining or data mismatch {local}")
            if not local.exists():
                shutil.copyfile(old, local)
    # Exercise the joint path first. Reuse only finished arms in this run.
    arms = [FULL, *[k for k in ARMS if k != FULL]] if cycle else RECIPES
    for arm in arms:
        if arm == "base":
            continue  # Already measured as experiment 10 C.
        for seed in SEEDS:
            folder = out / str(seed) / arm
            if (folder / "summary.json").exists():
                info = json.loads((folder / "summary.json").read_text())
                if (
                    info["seed"] != seed
                    or info["updates"] != UPDATES
                    or info.get("cycle") != (arm if cycle else None)
                ):
                    raise ValueError(f"Unexpected existing run at {folder}")
                if info.get("threads", 0) != threads:
                    print(
                        f"Keeping existing {folder} with threads={info.get('threads', 0)}. Use a fresh output root to time different threads.",
                        flush=True,
                    )
                continue
            if folder.exists():
                raise FileExistsError(
                    f"Inspect incomplete arm {folder} before restarting"
                )
            queue.append((seed, arm))

    def train(pair):
        seed, arm = pair
        root = out / str(seed)
        with (root / f"{arm}.log").open("w") as log:
            print(f"{seed} {arm} start", flush=True)
            result = subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    __package__ + ".ppo",
                    str(root),
                    "--seed",
                    str(seed),
                    "--threads",
                    str(threads),
                    "--cycle" if cycle else "--mix",
                    arm,
                    "--updates",
                    str(UPDATES),
                ],
                check=False,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        print(f"{seed} {arm} exit {result.returncode}", flush=True)
        return result.returncode

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        codes = list(pool.map(train, queue))
    if any(codes):
        raise RuntimeError("Training failed; inspect individual logs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--cycle",
        action="store_true",
        help="Run the eight observation/reference/reset combinations",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="Native threads per job. 0 uses serial Python.",
    )
    launch(**vars(parser.parse_args()))
