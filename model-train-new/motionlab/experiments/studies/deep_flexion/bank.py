"""Accumulate measured local training branches. Keep predictions out of labels."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from motionlab.body.physics import mj
from motionlab.data.artifacts import sha, store
from motionlab.data.corrections import collect_visits
from motionlab.data.feedback import measure_responses
from motionlab.models import MotorNet
from motionlab.tasks.squat_progress import BLOCK

from .anatomy import fingerprint
from .train import replay


def record(a):
    torch.set_num_threads(1)
    cfg, m, x, tape, verdict = replay(a.web, a.archive, a.teacher)
    if not verdict["atg_contact"]:
        raise ValueError("No successful deep squat")
    branch = a.bank / "impulses.npz"
    if not a.bank.exists():
        a.bank.mkdir(parents=True)
        data, r = measure_responses(
            m, x, tape, BLOCK, 5, 0.001, a.threads, cfg["goal"], True, inward=True
        )
        np.savez_compressed(branch, **data)
        r.update(
            samples=sha(branch),
            trace=sha(a.teacher / "movement.npz"),
            physics=fingerprint(m),
        )
        store(a.bank / "config.json", r)
    r = json.loads((a.bank / "config.json").read_text())
    if (
        r["physics"] != fingerprint(m)
        or r["samples"] != sha(branch)
        or r["trace"] != sha(a.teacher / "movement.npz")
        or r["mujoco"] != mj.__version__
    ):
        raise ValueError("Invalid archived training conditions")
    net, meta = MotorNet.load(a.policy)
    inputs = meta["inputs"]
    if (
        inputs["physics"] != r["physics"]
        or inputs["reset"] != r["initial"]
        or inputs["data"] != r["trace"]
    ):
        raise ValueError("Visitor was trained on a different body or trajectory")
    collect_visits(
        m,
        x,
        a.bank,
        a.policy,
        a.out,
        lanes=a.lanes,
        seed=a.seed,
        threads=a.threads,
        low=a.low,
        high=a.high,
        branch_file=None,
        hold_error=True,
        policy_precision=True,
        continuous_limits=True,
    )
    info = json.loads((a.out / "config.json").read_text())
    info.update(
        actor=sha(a.policy), data=sha(a.out / "branches.npz"), physics=r["physics"]
    )
    store(a.out / "config.json", info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("web", "archive", "teacher", "bank", "policy", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--seed", type=int, default=65239)
    p.add_argument("--lanes", type=int, default=96)
    p.add_argument("--low", type=float, default=0.00001)
    p.add_argument("--high", type=float, default=0.001)
    record(p.parse_args())
