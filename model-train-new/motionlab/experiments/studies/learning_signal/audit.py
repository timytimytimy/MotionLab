"""Fixed development panels, strict from-stand replay, no exploration or teacher."""

import argparse
import time
from pathlib import Path

import torch

from motionlab.data.artifacts import sha, store
from motionlab.data.cohort import labels, partitions
from motionlab.evaluation.native_eval import Evaluator
from motionlab.evaluation.panels import panel

from .protocol import TARGET, inputs

NEW = (255, 315, 355, 395)


def layouts(target):
    dev = partitions()["dev"]
    novel = [(s, list(NEW)) for s, _ in target + dev]
    cases = panel("development") + novel
    ids = labels(cases)
    if (
        len(ids) != 548
        or len(set(ids)) != 548
        or set(NEW) & {w for _, ww in panel("development") for w in ww}
    ):
        raise ValueError("The development matrix changed")
    return cases


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arms", nargs="+")
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--workers", type=int, default=17)
    p.add_argument("--deadline", type=float, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    _, _, target, kept = inputs()
    web = Path("web")
    root = Path("exp")
    cache = Path("reset")
    cases = layouts(target)
    if a.baseline:
        # First 256 rows were independently verified by the public validate command.
        with Evaluator(web, cases, a.workers, cache=cache) as engine:
            rows, timing = engine.run(
                "student", Path("student.pt"), output=root / "base548.csv", reset=True
            )
            assert {r["case"] for r in rows[:256] if r["success"]} == kept
            print("baseline", len(rows), timing["hits"], timing["seconds"], flush=True)
    with (
        Evaluator(web, target, 8, cache=cache, full_forward=True) as critical,
        Evaluator(
            web, cases, a.workers, cache=cache, batch_size=7, compile_rows=True
        ) as engine,
    ):
        for name in a.arms:
            folder = root / name
            while not (folder / "summary.json").is_file():
                if time.time() + 60 >= a.deadline:
                    raise TimeoutError(name)
                time.sleep(1)
            if time.time() + 30 >= a.deadline:
                raise TimeoutError(name)
            for label in ("step4", "step8", "policy"):
                w = folder / (label + ".pt")
                if not w.is_file():
                    continue
                rows, _ = critical.run(
                    name + "-" + label,
                    w,
                    output=folder / ("control-" + label + ".csv"),
                    reset=True,
                )
                q = next(r for r in rows if r["case"] == TARGET)
                print(
                    name,
                    label,
                    "target",
                    q["success"],
                    q["uninterrupted_ticks"],
                    q["first_failure"],
                    flush=True,
                )
            w = folder / "policy.pt"
            full, timing = engine.run(
                name,
                w,
                output=folder / "evaluation.csv",
                reset=True,
                native_group=True,
                pack_rows=True,
                balance=True,
            )
            assert [(r["case"], r["success"]) for r in rows] == [
                (r["case"], r["success"]) for r in full if r["case"] in labels(target)
            ]
            success = {r["case"] for r in full[:256] if r["success"]}
            timing.update(
                sha256=sha(w),
                retained=len(kept & success),
                lost=sorted(kept - success),
                new=sorted(success - kept),
            )
            store(folder / "audit.json", timing)
            print(
                name,
                "panel",
                len(success),
                timing["retained"],
                timing["new"],
                timing["seconds"],
                flush=True,
            )


if __name__ == "__main__":
    main()
