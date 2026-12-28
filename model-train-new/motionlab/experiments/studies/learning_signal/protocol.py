"""Pinned experiment inputs. No blind labels or noise-dependent selection."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from motionlab.data.artifacts import sha
from motionlab.data.cohort import labels, training
from motionlab.data.student_data import ledger, source_map
from motionlab.evaluation.evidence import training_baseline
from motionlab.experiments.runtime import backend_options, verified_cuda
from motionlab.models.policies import load_policy

STUDENT = "e30587032bf9cc98760c4d7f775249032ff9edc22c286d76ac07b46605c419b8"
CERT = "24981d722043d34111e89992122e3c6710858a0ef5f3129529309d996ca1eaa9"
TARGET = "260-1.001-0.9954-0.9305"
AXES = "e38b26d468a751afbd1fe04ae452eefc6a85ae8b3b51947d468b16aa6475d071"
SIGMA = 0.0006
WIDTHS = (260, 270, 290, 310, 330, 350, 380, 420)


def inputs(student=Path("student.pt"), cert=Path("baseline256.csv")):
    if sha(student) != STUDENT or sha(cert) != CERT:
        raise ValueError(
            "Use the original 68-demonstration Student and its matched certificates"
        )
    net, meta = load_policy(student)
    sources = source_map(meta)
    if sources != {r["case"]: r["sha256"] for r in ledger()["conditions"][:68]}:
        raise ValueError("Unverified Student cohort")
    plan = training(meta["conditions"], 256)
    cases = [entry for entry in plan if TARGET in labels([entry])]
    if len(cases) != 1 or tuple(cases[0][1]) != WIDTHS or TARGET in sources:
        raise ValueError("Unexpected study target")
    kept = training_baseline(cert).passed
    if len(kept) != 94 or TARGET in kept:
        raise ValueError("Wrong control")
    return net, meta, cases, kept


def dispatch(device, pairs):
    flags = backend_options(
        SimpleNamespace(device=device, pairs=pairs, fast_physics=None)
    )
    if device.startswith("cuda") and (
        "acceleration" not in flags or not verified_cuda(device)
    ):
        raise ValueError("Expected the verified 512-lane runtime")
    return flags


def modes(root, meta, rank=16):
    """PCA of temporal command fluctuations from verified Student tapes only."""
    sources = source_map(meta)
    if root.is_file():
        with np.load(root, allow_pickle=False) as pack:
            axes = pack["axes"]
            src = json.loads(str(pack["source"]))
            if (
                str(pack["student"]) != STUDENT
                or axes.shape != (354, rank)
                or src["rank"] != rank
                or len(set(src["cases"])) != 52
                or not set(src["cases"]).issubset(sources)
                or hashlib.sha256(axes.tobytes()).hexdigest() != AXES
            ):
                raise ValueError("Wrong archived synergies")
        return torch.from_numpy(axes), src
    cov = np.zeros((354, 354), np.float64)
    included = []
    for row in ledger()["conditions"]:
        case = row["case"]
        if case not in sources or row["kind"] != "muscle":
            continue
        p = root / row["folder"] / "serial.npz"
        if not p.is_file():
            continue
        with np.load(p, allow_pickle=False) as tape:
            commands = tape["u"]
        if (
            commands.shape != (461, 354)
            or hashlib.sha256(commands.tobytes()).hexdigest() != sources[case]
        ):
            raise ValueError(case)
        u = commands[::4].astype(np.float64)
        u -= u.mean(0)
        cov += u.T @ u
        included.append(case)
    if len(included) != 52:
        raise ValueError("Use all 52 verified muscle tapes or the archived axes")
    eig, q = np.linalg.eigh(cov)
    if eig[-rank] <= 0:
        raise ValueError("Insufficient synergy rank")
    return torch.from_numpy(q[:, -rank:].copy()).float(), {
        "cases": included,
        "explained": float(eig[-rank:].sum() / eig.sum()),
        "rank": rank,
    }
