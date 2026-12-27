"""Stratify offline Web proposals, then run the native physics admission pipeline."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lifters_corpus import TRAIN
from scipy.stats import qmc


def design(n, seed):
    for i, r in enumerate(qmc.LatinHypercube(14, seed=seed).random(n)):
        mm, toe = map(int, TRAIN[int(r[0] * len(TRAIN))].split("-"))
        yield {
            "index": i,
            "mm": mm,
            "toe": toe,
            "style": [35, 37, 39][int(3 * r[1])],
            "down": int(78 + r[2] * 28),
            "hold": int(12 * r[3]),
            "up": int(95 + 25 * r[4]),
            "tilt": round(8 * r[5] - 4, 2),
            "arms": ["free", "reach", "lift"][int(r[6] * 3)],
            "goal": int(8 + 38 * r[7]) * 10,
            "inward": int(18 * (1 - r[8])),
            "hip_prior": [round(16 * r[8] - 4, 2), round(20 * r[9] - 10, 2)],
            "profile": {
                k: round(0.95 + 0.10 * v, 4)
                for k, v in zip(("femur", "tibia", "torso", "hip"), r[10:], strict=True)
            },
        }


def stage(root, c):
    root.mkdir(exist_ok=True, parents=True)
    spec = root / "design.json"
    if spec.exists() and json.loads(spec.read_text()) != c:
        raise ValueError("design changed")
    spec.write_text(json.dumps(c, indent=2))
    clip = root / "clip.json"
    if clip.exists():
        data = json.loads(clip.read_text())
        if (
            data.get("engine") != "src/motions/squat/geometry.js"
            or data["barKg"] != 0
            or data["clips"][0].get("subject", {}).get("engine")
            != "src/human/personal.js"
            or len(data["clips"]) != 1
            or any(data["clips"][0].get(k) != v for k, v in c.items())
        ):
            raise ValueError(
                "different Web engine or parameters, use a new output directory"
            )
    else:
        subprocess.run(
            ["node", "scripts/web_squat.mjs", str(clip), "--design", str(spec)],
            check=True,
        )


def generate(root, c, retry=False):
    result = root / "result.json"
    if result.exists():
        old = json.loads(result.read_text())
        if old["verified"] or not retry:
            return
        saved = root / ("failed-" + str(len(list(root.glob("failed-*")))))
        saved.mkdir()
        (root / "attempt").rename(saved / "attempt")
        result.rename(saved / "result.json")
    attempt = root / "attempt"
    if attempt.exists():
        raise ValueError("interrupted attempt, preserve it and use a new output root")
    attempt.mkdir()
    (attempt / "clip.json").write_bytes((root / "clip.json").read_bytes())
    with (attempt / "log").open("w") as f:
        r = subprocess.run(
            [
                "bash",
                "scripts/lifters_generate.sh",
                str(attempt),
                f"{c['mm']}-{c['toe']}",
                str(c["style"]),
                str(c["goal"]),
                str(c["down"] + c["hold"] + c["up"]),
                c["arms"],
            ],
            stdout=f,
            stderr=subprocess.STDOUT,
            check=False,
        )
    ok = r.returncode == 0 and (attempt / "bc/verified.npz").is_file()
    lines = (attempt / "log").read_text().splitlines()
    stages = [
        l.split()[1]
        for l in lines
        if len(l.split()) == 2 and len(l.split()[0]) == 10 and l.split()[0].isdigit()
    ]
    result.write_text(
        json.dumps(
            {
                "verified": ok,
                "returncode": r.returncode,
                "stage": stages[-1] if stages else None,
                "detail": lines[-1][:200] if lines else "",
            }
        )
    )
    print(root.name, ok, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--count", type=int, default=80)
    cli.add_argument("--seed", type=int, default=27)
    cli.add_argument("--run", type=int, nargs="*", default=[])
    cli.add_argument("--jobs", type=int, default=1)
    cli.add_argument("--retry-failed", action="store_true")
    a = cli.parse_args()
    if a.count < 1 or a.jobs < 1 or any(i < 0 or i >= a.count for i in a.run):
        cli.error("invalid batch")
    bank = list(design(a.count, a.seed))
    for c in bank:
        stage(a.root / str(c["index"]), c)
    with ThreadPoolExecutor(a.jobs) as workers:
        list(
            workers.map(
                lambda i: generate(a.root / str(i), bank[i], a.retry_failed),
                dict.fromkeys(a.run),
            )
        )
