"""Capture completed training rollouts and independently replay their excitations.

No failed prediction is a target. Previously solved but unlabeled training
conditions can be retained across later fits without using any held-out data.
"""

import csv
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from motionlab.data.cohort import digest, labels, original, training
from motionlab.body.anatomy import key, measurements
from motionlab.data.artifacts import sha, store
from motionlab.evaluation import result, simulate
from motionlab.data.examples import admitted, attach
from motionlab.models.policies import load_policy
from motionlab.data.student_data import require_history
from motionlab.body.subjects import build, standing
from motionlab.evaluation.validation import evaluate


def selected(rows, allowed, known):
    """The input table only nominates candidates. Every candidate is rerun."""
    choices = {}
    for r in rows:
        tag = r["case"]
        if tag not in allowed or tag in known:
            continue
        if (
            int(r["success"]) == 1
            and int(r["feedback"]) == 1
            and not int(r.get("shared_feedback", 0))
            and not float(r["sigma"])
            and not int(r["noise_seed"])
        ):
            choices.setdefault(tag, r["policy"])
    return choices


@torch.no_grad()
def harvest_one(data):
    s, requested, web, root, count = data
    torch.set_num_threads(1)
    m = build(s)
    rows = []
    for width, teacher, file in requested:
        started = time.monotonic()
        name = key(width, s)
        if name not in set(labels(training(labels(original()), count))):
            raise ValueError("Only the requested training panel is eligible")
        folder = root / name
        folder.mkdir()
        net, meta = load_policy(file)
        if (
            meta["cohort"] != digest()
            or meta.get("rl_conditions")
            or name in meta["conditions"]
        ):
            raise ValueError("Require a nominal policy's novel clean success")
        net.eval().requires_grad_(False)
        x = attach(m, folder, standing(m, web, width), s, width)
        run = simulate(
            m, x, net.controller(measurements(m, x)), meta["block"], meta["period"]
        )
        first = result(m, run, meta["goal"])
        if not first["success"]:
            raise ValueError(f"Clean closed-loop reevaluation failed: {name}")
        admitted(m, run, meta["goal"], meta["block"])
        actions = run["u"]
        repeated = evaluate(
            {"initial": x, "period": meta["period"]},
            lambda d, state, t, tape=actions: tape[t],
            1,
            m,
        )
        verified = result(m, repeated, meta["goal"])
        if not verified["success"] or not np.allclose(
            run["states"], repeated["states"], atol=1e-8, rtol=0
        ):
            raise ValueError(f"Independent muscle replay failed: {name}")
        admitted(m, repeated, meta["goal"], meta["block"])
        # Preserve provenance separately from Web inverse-dynamics trajectories.
        # The search.npz filename is the common admission input, not a claim
        # of optimization. Only one clean rollout was used to produce commands.
        np.savez_compressed(folder / "search.npz", u=actions, metrics=run["metrics"])
        np.savez_compressed(folder / "serial.npz", **repeated)
        data = {
            **verified,
            "case": name,
            "admitted": 1,
            "source_type": "verified_student",
            "teacher": teacher,
            "source_model": sha(file),
            "training_steps": len(actions),
            "replay_steps": len(repeated["u"]),
            "seconds": time.monotonic() - started,
        }
        store(folder / "admission.json", data)
        print(name, teacher, verified["physical_prefix_peak_mm"], flush=True)
        rows.append(data)
    return rows


def harvest(web, nominal, root, sources, workers, count=256, preview=False):
    meta = json.loads(nominal.read_text())
    require_history(meta)
    plan = training(labels(original()), count)
    allowed = set(labels(plan))
    covered = set(meta["conditions"])
    candidates = {}
    weights = {}
    for name, policy, table in sources:
        if name in weights:
            raise ValueError("Duplicate policy name")
        weights[name] = Path(policy)
        with Path(table).open() as f:
            rows = [r for r in csv.DictReader(f) if r["policy"] == name]
            rows = [r for r in rows if r["case"] in allowed]
            if len(rows) != len(allowed) or allowed != {r["case"] for r in rows}:
                raise ValueError("Need complete training outcomes for each source")
            candidates.update(selected(rows, allowed, covered | set(candidates)))
    if preview:
        print(
            json.dumps(
                {
                    "verified_before": len(covered),
                    "candidates": candidates,
                    "new_admissions": 0,
                },
                sort_keys=True,
            )
        )
        return candidates
    if not candidates:
        raise ValueError("No new verified candidates")
    jobs = []
    for s, widths in plan:
        cells = []
        for w in widths:
            label = candidates.get(key(w, s))
            if label:
                cells.append((w, label, weights[label]))
        if cells:
            jobs.append((s, cells, web, root, count))
    for label in set(candidates.values()):
        if not weights[label].is_file():
            raise FileNotFoundError(weights[label])
    root.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        verified = [row for group in pool.map(harvest_one, jobs) for row in group]
    if len(verified) != len(candidates) or {r["case"] for r in verified} != set(
        candidates
    ):
        raise ValueError("Incomplete collection")
    store(root / "index.json", verified)
    print("admitted", len(verified), "in addition to", len(covered), flush=True)
