"""Matched expert comparison. Final independent replays precede weight retirement."""

import argparse
import json
import os
import resource
import subprocess
from pathlib import Path
from time import perf_counter

from motionlab.experiments.cli import main
from motionlab.infra.storage import digest

from . import stages
from .collect import save
from .run import INPUTS, OPTIONS, REFERENCES, close
from .start_law import audit


def dense_options():
    # Keep the population, simulator and all task flags paired. Use the expert
    # preset for both Adam optimizers and their epoch count.
    common = OPTIONS.copy()
    for flag in ("--epochs", "--lattice-learn", "--microbatch"):
        i = common.index(flag)
        del common[i : i + 2]
    return [*common, "--microbatch", "40", "--expert", "kinesis"]


ARMS = {"A": [*OPTIONS, "--metal-attention"], "BC": dense_options()}


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--out", type=Path, default=os.getenv("EXPERIMENT_OUT"))
    p.add_argument("--resume", action="store_true")
    opt = p.parse_args()
    out = opt.out
    if not out or any(digest(Path(k)) != v for k, v in INPUTS.items()):
        raise ValueError(
            "Use the original ten approved references and a dedicated output"
        )
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    start = perf_counter()
    status = main(
        [
            "track",
            REFERENCES,
            str(out),
            *ARMS[opt.arm],
            *(["--resume"] if opt.resume else []),
        ]
    )
    if status:
        raise RuntimeError("Training not complete")
    trained = perf_counter()
    side = out / "strict"
    distributions = []

    def before_replay(lib, policy, step):
        distributions.extend(audit(lib, policy, step))

    stages.run([str(out), str(side), "0", "20"], on_policy=before_replay)
    save(side, "standing-laws.csv", distributions)
    summary = json.loads((out / "summary.json").read_text())
    for step in (0, 20):
        report = json.loads((side / f"strict-{step:02}.json").read_text())
        if (
            report["cases"] != summary["qualified"]
            or report["table"] != digest(side / f"strict-{step:02}.csv")
            or step
            and report["checkpoint"] != summary["policy"]
        ):
            raise ValueError("Incomplete or unmatched verification")
    timing = {
        "arm": opt.arm,
        "revision": revision,
        "training_s": trained - start,
        "strict_s": perf_counter() - trained,
        "process_maxrss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    with (out / "paired.json").open("x") as stream:
        json.dump(timing, stream, indent=2)
    print(json.dumps(timing), flush=True)
    close(
        out,
        revision,
        command=f"python -m motionlab.experiments.studies.tracking_population.paired {opt.arm} --out <new-run>",
    )


if __name__ == "__main__":
    run()
