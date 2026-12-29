"""Matched phase-76 conditions, held-out bodies and frozen demonstration covariance."""

import math
from pathlib import Path
import numpy as np
import torch

from motionlab.data.artifacts import sha
from motionlab.training.motor_noise import MotorNoise, principal_modes
from .cohort import groups, strata, TRAIN, CHECK, BLIND
from .fresh import ANCHORS


def balanced():
    # Keep a fixed nested subset of each measured body band. No outcome filter.
    base, extra = groups("rollin"), groups("extended")
    return base[::3] + [extra[16 * b + i] for b in range(4) for i in (0, 5, 10, 15)]


def unseen():
    rows = [
        row
        for i, scale in enumerate((0.16, 0.32, 0.55, 1.0))
        for row in strata(8, 76028 + i, scale, [423, 451, 477])
    ]
    reserved = {s for k in (*TRAIN, *CHECK, *BLIND, "extended") for s, _ in groups(k)}
    if len({s for s, _ in rows} - reserved) != len(rows):
        raise ValueError("Body reused by holdout")
    return rows


def basis(inputs, device, rank=12):
    paths = [Path(inputs) / name / "impulses.npz" for name, _ in ANCHORS]
    commands = []
    for path in paths:
        with np.load(path, allow_pickle=False) as p:
            commands.append(p["action"])
    q = principal_modes(torch.tensor(np.stack(commands), dtype=torch.float64), rank)
    return q.to(device), [sha(p) for p in paths]


def law(q, mode):
    # Same RMS. At 25 Hz the mode correlation time is 200 ms.
    rho = math.exp(-0.04 / 0.20)
    if mode == "iid":
        return MotorNoise(q[:, :0])
    if mode == "smooth":
        # Remove the variance boost alone, keep the identical temporal subspace.
        return MotorNoise(q, rho=rho)
    if mode in ("spatial", "both"):
        return MotorNoise(q, share=0.6, rho=rho if mode == "both" else 0.0)
    raise ValueError("Unknown noise model")


def checked(rec):
    if rec["schema"] != 1 or len(rec["curve"]) != rec["round"]:
        raise ValueError("Corrupt trial")
    if not all(torch.isfinite(v).all() for v in rec["optimizer"]["actor"].values()):
        raise ValueError("Non-finite checkpoint")
