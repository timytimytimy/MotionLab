"""Supervised training. Expand from verified cumulative examples and check all source hashes."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from motionlab.training.conditioning import extend_conditions, fit
from motionlab.data.cohort import digest, labels, original, training
from motionlab.body.anatomy import key, stand_state
from motionlab.data.artifacts import save, sha, store
from motionlab.evaluation import simulate
from motionlab.data.examples import admitted, subject
from motionlab.models import MotorNet
from motionlab.models.policies import load_policy
from motionlab.body.resets import load_starts
from motionlab.data.student_data import accumulated_folders, check_states, ledger, require_history
from motionlab.body.subjects import Shape, build


def learn(
    weights,
    start,
    output,
    examples,
    probes=(),
    seed=7,
    device="cpu",
    adapt_memory=False,
    adapt_response=False,
    hinges=False,
    response_hinges=False,
):
    t0 = time.monotonic()
    m = build()
    with np.load(start, allow_pickle=False) as f:
        x = stand_state(m, f)
    donor, cfg = MotorNet.load(weights)
    if cfg.get("reps", 1) != 1 or cfg["goal"] != 400:
        raise ValueError("Use the single 400 mm donor")
    donor.eval().float().requires_grad_(False)
    base = simulate(m, x, donor, cfg["block"], cfg["period"])
    dataset = [admitted(m, base, 400, cfg["block"])]
    conditions = [key(round(1000 * dataset[0][0][0]), Shape())]
    used = {}
    labels = []
    if not set(probes) <= set(examples):
        raise ValueError("Extra responses must belong to a supervised condition")
    cache = {Shape(): m}
    for folder in examples:
        m, x, info = subject(folder, cache)
        report = json.loads((folder / "admission.json").read_text())
        if not report["admitted"] or info["key"] in conditions:
            raise ValueError(f"Failed or duplicate condition {folder.name}")
        with np.load(folder / "serial.npz", allow_pickle=False) as f:
            data = dict(f)
        if not np.array_equal(data["states"][0], x):
            raise ValueError("Recorded starting condition changed")
        digest = hashlib.sha256(data["u"].tobytes()).hexdigest()
        labels.append(
            {"key": info["key"], "source": digest, "steps": report["training_steps"]}
        )
        if folder in probes:
            used[len(dataset)] = folder / "interior"
        dataset.append(admitted(m, data, 400, cfg["block"]))
        conditions.append(info["key"])
    t1 = time.monotonic()
    policy, meta = fit(
        weights,
        dataset,
        device=device,
        seed=seed,
        impulses=used,
        adapt_memory=adapt_memory,
        adapt_response=adapt_response,
        hinges=hinges,
        response_hinges=response_hinges,
    )
    policy = policy.float().cpu()
    meta.update(
        conditions=conditions,
        labels=labels,
        device=device,
        preparation_s=t1 - t0,
        fit_s=time.monotonic() - t1,
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    torch.save(dict(**meta, state=policy.state_dict()), output)
    store(output.with_suffix(".json"), meta)
    print("trained", len(dataset), "conditions", meta["fit_s"], "seconds", flush=True)


def expand(
    student, web, output, examples, cache=None, *, previous=None, data_root=Path(".")
):
    """Add verified demonstrations to the existing Student, then validate separately."""

    if output.exists():
        raise FileExistsError(output)
    start_time = time.monotonic()
    torch.set_num_threads(1)
    net, meta = load_policy(student)
    if set(meta["conditions"]) != set(labels(original())) or meta.get("rl_conditions"):
        raise ValueError("Start from the original supervised student")
    if meta["architecture"] != "conditional-muscle-v1":
        raise ValueError("Expected the supervised student")
    history = ledger()
    examples = accumulated_folders(meta, data_root, examples, history)
    net.eval()
    reference = None
    protected = []
    models = {}
    for s, widths in original():
        m = models[s] = build(s)
        x, c = load_starts(m, web, widths, s, "cpu", torch.float64, cache)
        protected.append(c)
        if s == original()[0][0]:
            j = widths.index(310)
            trial = simulate(
                m, x[j].numpy(), net.controller(c[j]), meta["block"], meta["period"]
            )
            _, states, _ = admitted(m, trial, meta["goal"], meta["block"])
            hidden = None
            rows = []
            with torch.no_grad():
                code = net.encode(c[j])
                for state in torch.from_numpy(states):
                    _, hidden = net(state, code, hidden)
                    rows.append(hidden)
            reference = torch.stack(rows)
    if reference is None:
        raise ValueError("Missing original reference")
    extra, sources = [], []
    conditions = list(meta["conditions"])
    allowed = set(labels(training(conditions, 1024)))
    for folder in examples:
        m, x, info = subject(folder, models)
        tag = key(info["width"], Shape(*info["shape"]))
        admission = json.loads((folder / "admission.json").read_text())
        if not (
            tag == info["key"] == admission["case"]
            and tag in allowed
            and tag not in conditions
            and admission["admitted"]
        ):
            raise ValueError(f"Invalid, held-out or duplicate source {tag}")
        # Use only successful independent serial replays, on the same CPU build.
        with np.load(folder / "serial.npz", allow_pickle=False) as f:
            run_data = dict(f)
        if not np.array_equal(run_data["states"][0], x):
            raise ValueError("Changed starting state")
        with np.load(folder / "search.npz", allow_pickle=False) as f:
            if not np.array_equal(run_data["u"], f["u"]):
                raise ValueError("Teacher commands differ from admission")
        check_states(history, tag, run_data["states"])
        extra.append(admitted(m, run_data, meta["goal"], meta["block"]))
        conditions.append(tag)
        sources.append(
            {
                "key": tag,
                "steps": admission["training_steps"],
                "source": hashlib.sha256(run_data["u"].tobytes()).hexdigest(),
            }
        )
    require_history(
        {
            **meta,
            "conditions": conditions,
            "condition_count": len(conditions),
            "labels": [*meta["labels"], *sources],
        },
        previous=previous,
    )
    fit_time = time.monotonic()
    err = extend_conditions(net.double(), torch.cat(protected), reference, extra)
    meta = {
        **meta,
        "conditions": conditions,
        "condition_count": len(conditions),
        "labels": [*meta["labels"], *sources],
        "parent_student": sha(student),
        "new_fit_max": err,
        "preparation_s": fit_time - start_time,
        "fit_s": time.monotonic() - fit_time,
        "rank": net.encoder.shape[1],
        "cohort": digest(),
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    save(dict(**meta, state=net.float().state_dict()), output)
    store(output.with_suffix(".json"), meta)
    print(
        "trained", len(conditions), "including", len(extra), "additional demonstrations"
    )
