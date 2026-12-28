"""Recheck final policies, forecast baselines and skill from independently saved runs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from motionlab.body.physics import model
from motionlab.data.web import HORIZONS
from motionlab.evaluation.validation import evaluate
from motionlab.experiments.studies._shared.environment import PERIOD
from motionlab.experiments.studies._shared.network import Agent, P, synergy
from motionlab.experiments.studies._shared.optim import assess
from motionlab.experiments.studies._shared.tracking import metrics, save
from motionlab.experiments.studies.tracking.learn import (
    eval_future,
    physical,
    tensor_web,
)


@torch.no_grad()
def analyze(paths, out):
    out.mkdir(exist_ok=True, parents=True)
    m = model()
    scores, curves, forecasts = [], [], []
    for path in paths:
        raw = dict(np.load(path / "web.npz"))
        spec = {
            "initial": np.r_[raw["stand"], np.zeros(m.nv), raw["activation"]],
            "period": PERIOD,
        }
        if not scores:
            # Negative control only. No neural action or feedback.
            flat = evaluate(spec, lambda *_, initial=raw["activation"]: initial, m=m)
            scores.append(
                dict(seed=0, variant="fixed_excitation", goal=160, **metrics(flat, 160))
            )
            np.savez_compressed(out / "constant.npz", **flat)
        seed = json.loads((path / "summary.json").read_text())["seed"]
        valid = torch.load(path / "fresh.pt", map_location="cpu", weights_only=True)[1]
        for arm in ("initial", "warm", "predict", "control", "warm_only"):
            folder = path / arm if arm in ("control", "warm_only") else path
            tag = {"initial": "baseline", "warm": "warm"}.get(arm, "final")
            net = Agent(synergy(m, raw["stand"]))
            checkpoint = "initial" if arm == "initial" else tag
            net.load_state_dict(
                torch.load(
                    folder / (checkpoint + ".pt"), map_location="cpu", weights_only=True
                )
            )
            # Evaluate the exact saved last policy, never the best validation attempt.
            run = dict(np.load(folder / (tag + ".npz")))
            scores.append(dict(seed=seed, variant=arm, goal=160, **metrics(run, 160)))
            if arm in ("control", "predict", "warm_only"):
                for g in (60, 80):
                    name = f"{seed}_{arm}_{g}"
                    assess(net, m, raw, g, out, name)
                    trace = dict(np.load(out / (name + ".npz")))
                    scores.append(
                        dict(seed=seed, variant=arm, goal=g, **metrics(trace, g))
                    )
                for row in (folder / "train.jsonl").read_text().splitlines():
                    values = json.loads(row)
                    if values["phase"] != "ppo":
                        continue
                    curves.append(
                        dict(
                            seed=seed,
                            variant=arm,
                            **{
                                k: v
                                for k, v in values.items()
                                if k
                                not in {"terms", "horizons", "valid", "starts", "phase"}
                            },
                            **{"reward_" + k: v for k, v in values["terms"].items()},
                        )
                    )
            if arm in ("initial", "warm", "predict"):
                evals = eval_future(net, valid, tensor_web(raw))
                same = valid | {"raw": valid["x"][:, 81 : 81 + 354]}
                keep_act = physical(net, same, slice(None))
                for i, h in enumerate(HORIZONS):
                    sel = valid["mask"][:, i]
                    y = valid["y"][sel, i, P - 3 : P]
                    v = valid["x"][sel, -3:]
                    frozen = (keep_act[sel, i, P - 3 : P] - y).norm(dim=1).mean() * 50
                    velocity = (y * 50 - v * 500 * h / 100).norm(dim=1).mean()
                    forecasts.append(
                        dict(
                            seed=seed,
                            variant=arm,
                            **evals["horizons"][i],
                            velocity_mm=float(velocity),
                            replace_action_mm=float(frozen),
                        )
                    )
    for name, body in (
        ("control", scores),
        ("curves", curves),
        ("forecasts", forecasts),
    ):
        save(out / (name + ".csv"), body)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("paths", nargs="+", type=Path)
    torch.set_num_threads(1)
    analyze(**vars(p.parse_args()))
