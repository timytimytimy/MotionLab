"""Bound output movement using recorded update norms, without loading any policy."""

import argparse
import hashlib
import json
from pathlib import Path
import math

import numpy as np
import torch

from motionlab.body.subjects import build
from motionlab.data.artifacts import write_csv
from motionlab.data.student_data import ledger
from motionlab.experiments.scratch import fingerprint
from motionlab.models.short_history import ShortHistoryActor


def logistic(x):
    return 1 / (1 + math.exp(-x))


def envelope(actor, low, records, *, noise=8.0, reverse=False):
    """Conservative magnitude envelope at collection policies, including after the last update.

    LayerNorm keeps the pre-affine vector norm <= sqrt(width), SiLU never
    increases magnitude, and sigmoid gates are bounded by their largest entry.
    Only the accepted policy deltas between successive batches are relevant.
    """

    def moved(key):
        # Round the FP32 norm sums outward for this diagnostic estimate.
        return sum(r["param_change"][key] for r in records) * 1.0001

    width = actor.head.in_features

    def norm(prefix):
        return math.sqrt(width) * (1 + moved(prefix + ".weight")) + moved(
            prefix + ".bias"
        )

    hidden = norm("trunk.0.1")
    for i in (1, 2):
        hidden += logistic(moved(f"trunk.{i}.gate")) * norm(f"trunk.{i}.branch.1.1")
    w0 = actor.head.weight.detach().double()[low].norm(dim=1).max().item()
    biases = actor.head.bias.detach()[low]
    b0 = (-biases if reverse else biases).max().item()
    bound = b0 + moved("head.bias") + hidden * (w0 + moved("head.weight"))
    sigma = math.exp(actor.log_std.detach().max().item() + moved("log_std"))
    return dict(
        hidden_norm_limit=hidden,
        initial_row_norm_max=w0,
        head_weight_drift=moved("head.weight"),
        upper_mean_logit=bound,
        center_bound=logistic(bound),
        noise_sd_bound=sigma,
        noise_units=noise,
        excitation_envelope=logistic(bound + noise * sigma),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("runs", nargs="+", type=Path)
    args = p.parse_args()
    with np.load(args.reference, allow_pickle=False) as f:
        states = f["states"]
        z = f["metrics"][:, 2]
        support = f["loads"][:, :, :2].mean(1).sum(1)
    expected = next(
        r["states"] for r in ledger()["conditions"] if r["case"] == "350-1-1-1"
    )
    if hashlib.sha256(states.tobytes()).hexdigest() != expected:
        raise ValueError("Unrecognized demonstration")
    act = states[:, -354:]
    low = act[0] < 1e-5
    high = act[0] > 1 - 1e-5
    early = act[:41].max(0) - act[0]
    early_drop = act[0] - act[:41].min(0)
    model = build()
    print("initially low", low.sum(), "early > .05", np.sum(low & (early > 0.05)))
    print(
        "early muscles",
        [
            (model.actuator(i).name, round(float(early[i]), 4))
            for i in np.flatnonzero(low & (early > 0.05))
        ],
    )
    t = int(np.argmin(abs(z[: z.argmax()] - 100)))
    print(
        "initially high",
        high.sum(),
        [
            (model.actuator(i).name, round(float(early_drop[i]), 4))
            for i in np.flatnonzero(high)
        ],
    )
    print("reference near 100 mm", t + 1, z[t], 100 * (z[t] - z[t - 1]), support[t])
    rows = []
    for run in args.runs:
        cfg = json.loads((run / "config.json").read_text())
        records = [
            json.loads(s) for s in (run / "curve.jsonl").read_text().splitlines()
        ]
        if (
            not records
            or hashlib.sha256(states[0].tobytes()).hexdigest() != cfg["inputs"]["reset"]
        ):
            raise ValueError("Wrong stand state or no updates")
        torch.manual_seed(cfg["options"]["seed"])
        actor = ShortHistoryActor(cfg["options"]["sigma"])
        actor.initialize_stance(act[0])
        if fingerprint(actor) != cfg["inputs"]["actor"]:
            raise ValueError("Unable to reconstruct the initial random actor")
        if cfg["options"]["init"] != "static":
            raise ValueError("This diagnostic assumes the standing-bias run")
        top = envelope(actor, high, records, reverse=True)
        row = dict(
            arm="mimic" if cfg["inputs"]["reference"] else "task",
            updates=len(records),
            low=int(low.sum()),
            early_005=int(np.sum(low & (early > 0.05))),
            high=int(high.sum()),
            early_drop_005=int(np.sum(high & (early_drop > 0.05))),
            high_center_floor=1 - top["center_bound"],
            high_excitation_floor=1 - top["excitation_envelope"],
            **envelope(actor, low, records),
        )
        rows.append(row)
        print(row)
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
