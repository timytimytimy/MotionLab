"""Launch independent, resumable PPO arms. Never silently drop a removal or a seed."""

import argparse
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mix_plan import RECIPES, SEEDS, UPDATES


def launch(source, out, jobs):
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
    for arm in RECIPES:
        if arm == "base":
            continue  # Already measured as experiment 10 C.
        for seed in SEEDS:
            folder = out / str(seed) / arm
            if (folder / "summary.json").exists():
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
            print(seed, arm, "start", flush=True)
            result = subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(Path(__file__).with_name("ppo.py")),
                    str(root),
                    "--seed",
                    str(seed),
                    "--mix",
                    arm,
                    "--updates",
                    str(UPDATES),
                ],
                check=False,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        print(seed, arm, "exit", result.returncode, flush=True)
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
    launch(**vars(parser.parse_args()))
