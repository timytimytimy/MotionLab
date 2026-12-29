"""One recurrent policy conditioned on observed stance and segment dimensions.

All supervised actions come from independently evaluated full episodes. Training
never opens a test subject's state archive. There is no trajectory in inference.
"""

import argparse
import csv
import json
import sys
import shlex
import time
from pathlib import Path
import numpy as np
import torch

from motionlab.body.anatomy import key, stand_state
from motionlab.body.physics import mj
from motionlab.body.subjects import Shape, standing
from motionlab.data.artifacts import sha, save, store
from motionlab.data.examples import admitted
from motionlab.evaluation.metrics import simulate, result
from motionlab.experiments.scratch import revision
from motionlab.training.conditioning import fit, recurrent_update
from .cohort import protocol, TRAIN, CHECK, BLIND
from .anatomy import source, assemble
from .evaluation import load, assess
from .motion import anatomy_metrics


def inputs(a):
    model, cfg, is_family = load(a.weights, a.archive)
    if is_family:
        raise ValueError("Need the nominal feedback model")
    cond = cfg["condition"]
    p = cond["pitch"]
    w = cond["width"]
    m = assemble(source(a.archive))
    x = stand_state(m, standing(m, a.web, w, pitch=p))
    r = simulate(m, x, model, cfg["block"], cfg["period"])
    if not anatomy_metrics(m, r, result(m, r, cfg["goal"]))["atg_contact"]:
        raise ValueError("Nominal neural policy fails the high-flexion task")
    return collect_sources(cfg,a.data,admitted(m,r,cfg["goal"],cfg["block"]))


def collect_sources(cfg,folders,nominal):
    """Admit complete examples, enforcing the original grouped split and file hashes."""
    cond=cfg["condition"]
    p,w=cond["pitch"],cond["width"]
    data=[nominal]
    tags = [key(w, Shape())]
    sets = protocol(cond.get("cohort_width", w))
    restricted = set(sum([sets[n] for n in CHECK + BLIND], []))
    training = set(sum([sets[n] for n in TRAIN], []))
    history = []
    for folder in folders:
        opts = json.loads((folder / "config.json").read_text())
        if (
            opts["goal"] != cfg["goal"]
            or opts["pitch"] != p
            or cfg["inputs"]["data"] not in (opts["donor"], opts.get("source"))
        ):
            raise ValueError("Incompatible physical motion source")
        with (folder / "evaluation.csv").open() as f:
            rows = list(csv.DictReader(f))
        for record in rows:
            case = record["case"]
            if case in restricted or case not in training or case not in opts["cases"]:
                raise ValueError("A validation or unknown case entered training")
            if not int(record["atg_contact"]):
                continue
            if (
                not int(record["success"])
                or int(record["uninterrupted_ticks"]) != cfg["period"]
                or not int(record["hips_below_knees"])
            ):
                raise ValueError("Invalid physical demonstration")
            path = folder / (case + ".npz")
            if sha(path) != record["data"]:
                raise ValueError("Changed physical example")
            if case in tags:
                continue
            with np.load(path, allow_pickle=False) as f:
                demo = tuple(f[k] for k in ("condition", "states", "control"))
            if any(
                b.shape != v.shape or not np.isfinite(v).all()
                for b, v in zip(data[0], demo, strict=True)
            ):
                raise ValueError("Invalid state or muscle command")
            if (
                (demo[2] < 0).any()
                or (demo[2] > 1).any()
                or abs(demo[0][0] * 1000 - float(case.split("-")[0])) > 0.5
            ):
                raise ValueError("Invalid controls or stance")
            data.append(demo)
            tags.append(case)
            history.append(
                dict(
                    case=case,
                    sha=record["data"],
                    body=record["physics"],
                    folder=str(folder),
                )
            )
    register = dict(zip(tags[1:], [record["sha"] for record in history], strict=True))
    for visit in cfg["inputs"].get("visits", []):
        if visit.get("conditions"):
            if visit["conditions"][0] != tags[0] or any(
                register.get(name) != digest
                for name, digest in zip(
                    visit["conditions"][1:], visit["examples"], strict=True
                )
            ):
                raise ValueError(
                    "All correction sources must remain in the training catalog"
                )
    return data, tags, cfg, history


def run(a):
    torch.set_num_threads(1)
    began = time.perf_counter()
    a.out.mkdir(exist_ok=False, parents=True)
    (a.out / ".active").touch()
    data, tags, cfg, history = inputs(a)
    setup = dict(
        command=shlex.join([sys.executable, "-m", __spec__.name, *sys.argv[1:]]),
        environment=dict(
            mujoco=mj.__version__, torch=torch.__version__, numpy=np.__version__
        ),
        seed=a.seed,
        revision=revision(),
        weights=sha(a.weights),
        samples=history,
        conditions=tags,
    )
    store(a.out / "config.json", setup)
    t = time.perf_counter()
    samples, units = data, None
    variation = None
    if a.features in ("technique", "factorial"):
        from .technique import training_features

        sources = [cfg["inputs"]["data"]]
        for example in history:
            opts = json.loads((Path(example["folder"]) / "config.json").read_text())
            sources.append(opts.get("source", opts["donor"]))
        samples, units, gate, variation = training_features(
            data, sources, factorial=a.features == "factorial"
        )
    if a.features == "sensory":
        from motionlab.models import MotorNet
        from .context import observed_data

        samples, units = observed_data(data, MotorNet.load(a.weights)[0])
    dim = 96 if a.features == "hinges" else 0
    if a.features == "joint":
        # Resolve interacting changes along all measured dimensions. Estimate
        # the normalisation on the current training distribution only.
        conditions = np.stack([row[0] for row in data])
        units = conditions.std(axis=0)
        dim = 768
    net, meta = fit(
        a.weights,
        samples,
        seed=a.seed,
        hinges=a.features == "hinges",
        dim=dim,
        cutoff=a.cutoff,
        lengthscales=units,
    )
    if a.features == "sensory":
        from .context import ARCH

        meta["architecture"] = ARCH
    if a.features in ("technique", "factorial"):
        from .technique import ARCH

        meta.update(
            architecture=ARCH,
            gate=gate.state_dict(),
            sources=list(dict.fromkeys(sources)),
        )
    meta["body_features"] = a.features
    if a.robust:
        # Cross-subject sensory differences are *training* variation, never action labels.
        # The recurrent state must survive these, while the measured live error continues
        # to reach the physical response branch at every decision.
        with torch.no_grad():
            b = net.body
            h = None
            codes = []
            for x in torch.as_tensor(data[0][1]):
                z, h = b.observe(x, memory=h)
                codes.append(h)
            if variation is None:
                variation = np.stack([v[1] - data[0][1] for v in data[1:]], axis=1)
            hidden = torch.stack(codes)
            nominal = (torch.as_tensor(data[0][1])[:, b.indices] - b.center) / b.scale
            scale = cfg["scale"] if a.matched_forecast else 11.0
            recurrent_update(
                b, hidden, nominal, [variation, -variation], logit_scale=scale
            )
            meta["forecast_logits"] = scale
            meta["observation_regularization"] = "cross_subject"
    meta.update(
        inputs=cfg["inputs"],
        condition=cfg["condition"],
        conditions=tags,
        examples=history,
    )
    if a.response_models:
        if (
            a.features not in ("technique", "factorial")
            or not a.robust
            or not a.matched_forecast
        ):
            raise ValueError("Shared memory and verified techniques are required")
        from .responses import condition_response

        condition_response(net, meta, data, hidden, a.response_models)
    path = a.out / "policy.pt"
    save(dict(state=net.state_dict(), **meta), path)
    dt = time.perf_counter() - t
    print(len(tags), meta["rank"], meta["fit_max"], dt, flush=True)
    with (a.out / "curve.jsonl").open("x") as f:
        print(
            json.dumps(
                dict(n=len(tags), rank=meta["rank"], fit_s=dt, fit_max=meta["fit_max"])
            ),
            file=f,
        )
    summary = assess(a.web, a.archive, a.cache, path, a.out, a.splits, save=a.save)
    summary.update(train_s=dt, total_s=time.perf_counter() - began)
    store(a.out / "summary.json", summary)
    store(
        a.out / "decision.json",
        dict(
            closed=True,
            dependencies_checked=True,
            revision=setup["revision"],
            command=setup["command"],
            environment=setup["environment"],
            seed=a.seed,
            inputs=[setup["weights"], *history],
            decision="review",
            conclusion="Compare strict deep squat on full episodes. "
            + str(summary["results"]),
            outputs={"policy.pt": summary["policy"]},
            best="policy.pt",
            protect=[],
        ),
    )
    (a.out / ".active").unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("web", "archive", "weights", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--response-models", type=Path, nargs="+")
    p.add_argument("--data", nargs="+", type=Path, required=True)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--cutoff", type=float, default=0.001)
    p.add_argument(
        "--features",
        choices=("hinges", "linear", "sensory", "joint", "technique", "factorial"),
        default="hinges",
    )
    p.add_argument("--splits", nargs="+", default=["dev", "far", "train"])
    p.add_argument("--cache", type=Path, default=Path("runs/experiments/65/resets"))
    p.add_argument("--save", action="store_true")
    p.add_argument("--matched-forecast", action="store_true")
    p.add_argument("--robust", action="store_true")
    run(p.parse_args())
