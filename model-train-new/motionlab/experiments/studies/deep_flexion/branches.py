"""Measure physical impulse responses of a new, independently reproduced teacher."""

import argparse
from pathlib import Path
import time
import numpy as np
from motionlab.data.artifacts import sha, store
from motionlab.data.branch_response import measure
from .cohort import partition
from .train import replay
from .anatomy import fingerprint


def create(web, archive, teacher, out, threads=6):
    start = time.perf_counter()
    cfg, m, x, trial, verdict = replay(web, archive, teacher)
    if not verdict["atg_contact"]:
        raise ValueError("Need a bilateral high-flexion success")
    out.mkdir(parents=True, exist_ok=False)
    store(out / "splits.json", partition(cfg["width"]))
    info, steps = measure(m, x, trial, 4, threads, 0.001)
    np.savez(out / "responses.npz", **info)
    stats = dict(
        cfg=cfg,
        body=fingerprint(m),
        steps=steps,
        measured_s=time.perf_counter() - start,
        sha=sha(out / "responses.npz"),
        partition=sha(out / "splits.json"),
        teacher=sha(teacher / "movement.npz"),
    )
    store(out / "summary.json", stats)
    print("measured", steps, stats["measured_s"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("web", "archive", "teacher", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--threads", type=int, default=6)
    create(**vars(p.parse_args()))
