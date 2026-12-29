"""Decompose the last accepted population KL from two verified dense snapshots."""

import json

import torch

from motionlab.infra.storage import digest
from motionlab.models.dense_expert import DenseExpert
from motionlab.training.output_lattice import joint_kl, law

from .collect import check


@torch.no_grad()
def decompose(out, step):
    records = json.loads((out / "rolling.json").read_text())["saved"][-2:]
    check(
        [r["step"] for r in records] == [step - 1, step], "Need consecutive checkpoints"
    )
    factors = []
    basis = None
    for rec in records:
        path = out / rec["name"]
        check(rec["sha256"] == digest(path), "Changed checkpoint")
        obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        check(obj["step"] == rec["step"], "Wrong generation")
        model = DenseExpert.restore(obj["policy"])
        locked = model.actor.exploration_basis
        check(
            (locked is not None)
            == obj["config"]["options"].get("fixed_exploration_basis", False),
            "Snapshot disagrees with exploration configuration",
        )
        if basis is not None:
            check(torch.equal(basis, locked), "Fixed noise basis drifted")
        basis = locked
        factors.append(law(model.actor)[0])
        del model
    total = obj["history"][-1]["joint_kl"]
    # The Cholesky factors do not depend on state. Equal means isolate
    # covariance KL exactly, leaving the original population's mean term.
    z = torch.zeros((1, len(factors[0])), dtype=torch.float64)
    noise = joint_kl(factors[0], z, factors[1], z)
    check(-1.0e-8 <= noise <= total + 1.0e-8, "Inconsistent joint KL")
    row = dict(
        step=step,
        previous=records[0]["sha256"],
        current=records[1]["sha256"],
        joint_kl=total,
        noise_kl=noise,
        mean_kl=total - noise,
        noise_fraction=noise / total if total > 1.0e-10 else None,
    )
    (out / f"divergence-{step}.json").write_text(json.dumps(row, indent=2))
    return row
