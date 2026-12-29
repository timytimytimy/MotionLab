"""Fit a state feedback policy from the new model's own measured muscle branches."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import sys
import time
import numpy as np
import torch

from motionlab.body.anatomy import stand_state
from motionlab.body.physics import mj
from motionlab.body.subjects import standing, Shape
from motionlab.data.artifacts import sha, store, write_csv, save
from motionlab.data.examples import provenance
from motionlab.data.feedback import (
    measure_responses,
    local_policy,
    train_response,
    augment,
)
from motionlab.evaluation.metrics import result, simulate
from motionlab.evaluation.validation import evaluate
from motionlab.experiments.scratch import revision
from motionlab.models import MotorNet
from motionlab.tasks.squat_progress import PERIOD, BLOCK

from .anatomy import assemble, source, fingerprint
from .motion import anatomy_metrics


def replay(web, archive, folder):
    cfg = json.loads((folder / "config.json").read_text())
    info = json.loads((folder / "summary.json").read_text())
    if cfg["measurements"] != sha(archive) or cfg["mujoco"] != mj.__version__:
        raise ValueError("Different source or engine")
    m = assemble(source(archive), Shape(*cfg["shape"]))
    if cfg["body"] != provenance(m) or cfg.get(
        "fingerprint", fingerprint(m)
    ) != fingerprint(m):
        raise ValueError("Different body or contact geometry")
    x = stand_state(m, standing(m, web, cfg["width"], pitch=cfg["pitch"]))
    if info["candidate"] != sha(folder / "movement.npz"):
        raise ValueError("Source changed")
    with np.load(folder / "movement.npz", allow_pickle=False) as data:
        u = data["u"]
        saved = data["states"]
    if u.shape != (PERIOD, m.nu) or not np.array_equal(x, saved[0]):
        raise ValueError("Need a complete motion from the same reset")
    trial = evaluate({"initial": x, "period": PERIOD}, lambda d, state, i: u[i], 1, m)
    np.testing.assert_allclose(trial["states"], saved, atol=1e-9, rtol=0)
    verdict = anatomy_metrics(m, trial, result(m, trial, cfg["goal"]))
    if not verdict["success"]:
        raise ValueError(f"Failed independent candidate replay: {verdict}")
    return cfg, m, x, trial, verdict


def run(a):
    torch.set_num_threads(1)
    start = time.perf_counter()
    cfg, m, x, tape, teacher = replay(a.web, a.archive, a.teacher)
    goal = cfg["goal"]
    if not teacher["atg_contact"]:
        raise ValueError(
            "Require a bilateral deep squat before generating feedback labels"
        )
    cohort = cfg["width"] if a.cohort_width is None else a.cohort_width
    if cohort != cfg["width"]:
        from .cohort import TRAIN, protocol
        from motionlab.body.anatomy import key

        fixed = protocol(cohort)
        if key(cfg["width"], Shape(*cfg["shape"])) not in sum(
            (fixed[n] for n in TRAIN), []
        ):
            raise ValueError(
                "A second demonstration source must be in the training set"
            )
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / ".active").touch()
    inputs = dict(
        physics=fingerprint(m),
        measurements=cfg["measurements"],
        reset=hashlib.sha256(x.tobytes()).hexdigest(),
        data=sha(a.teacher / "movement.npz"),
    )
    meta = dict(
        revision=revision(),
        seed=a.seed,
        source=cfg,
        inputs=inputs,
        command=shlex.join([sys.executable, "-m", __spec__.name, *sys.argv[1:]]),
        environment=dict(
            mujoco=mj.__version__, numpy=np.__version__, torch=torch.__version__
        ),
    )
    store(a.out / "config.json", meta)
    print("admitted", teacher, flush=True)
    if a.bank is None:
        data, record = measure_responses(
            m, x, tape, BLOCK, a.history, 0.001, a.threads, goal, True, inward=True
        )
        if a.export_bank is not None:
            a.export_bank.mkdir(exist_ok=False, parents=True)
            archive = a.export_bank / "impulses.npz"
            np.savez_compressed(archive, **data)
            record.update(
                samples=sha(archive), trace=inputs["data"], physics=inputs["physics"]
            )
            store(a.export_bank / "config.json", record)
            inputs["bank"] = record["samples"]
    else:
        record = json.loads((a.bank / "config.json").read_text())
        if (
            sha(a.bank / "impulses.npz") != record["samples"]
            or record["trace"] != inputs["data"]
            or record["history"] != a.history
            or record["physics"] != inputs["physics"]
            or record["initial"] != inputs["reset"]
            or record["mujoco"] != mj.__version__
            or record["actions"] != hashlib.sha256(tape["u"].tobytes()).hexdigest()
        ):
            raise ValueError(
                "Different physical teacher, branch settings or muscle probe bank"
            )
        with np.load(a.bank / "impulses.npz", allow_pickle=False) as f:
            data = dict(f)
        inputs["bank"] = record["samples"]
    n_impulses = data["X"].shape[1]
    visits = []
    for batch in a.visits:
        branch = json.loads((batch / "config.json").read_text())
        if (
            branch["data"] != sha(batch / "branches.npz")
            or branch["physics"] != inputs["physics"]
            or any(x["sha"] == branch["data"] for x in visits)
        ):
            raise ValueError("Duplicate, mismatched or corrupted visit batch")
        extension = {}
        if branch.get("family"):
            from .cohort import TRAIN, protocol
            from motionlab.body.anatomy import key

            anchor = key(cfg["width"], Shape(*cfg["shape"]))
            catalog = protocol(cohort)
            allowed = {anchor} | set(sum((catalog[n] for n in TRAIN), []))
            names = branch["register"]
            if (
                not names
                or names[0] != anchor
                or len(names) != len(set(names))
                or not set(names).issubset(allowed)
                or len(branch["examples"]) != len(names) - 1
                or not set(branch["measured"]).issubset(names)
            ):
                raise ValueError(
                    "Training correction batch contains a held-out subject"
                )
            extension = dict(
                conditions=names,
                measured=branch["measured"],
                examples=branch["examples"],
            )
        data, item = augment(data, record, batch, True, True)
        visits.append(
            dict(
                actor=item["actor"],
                sha=branch["data"],
                steps=5 * item["steps"],
                samples=item["active"],
                **extension,
            )
        )
    inputs["visits"] = visits
    store(a.out / "config.json", meta)
    store(a.out / "branches.json", record)
    begin = time.perf_counter()
    if a.identify:
        from .identify import identify

        gains, stats = identify(data, n_impulses, a.identify)
        store(a.out / "identification.json", stats)
        print("selected dynamics", stats["regression"], stats["max_gain"], flush=True)
    else:
        gains = local_policy(data)
    net = train_response(
        m,
        data,
        gains,
        a.width,
        a.seed,
        correct=True,
        encoded=True,
        whiten=True,
        predictive=True,
        residual_forecast=True,
        robust_forecast=True,
        logit_scale=a.logits,
    )
    path = a.out / "policy.pt"
    save(
        dict(
            architecture="branch_net",
            mujoco=mj.__version__,
            inputs=inputs,
            block=BLOCK,
            period=PERIOD,
            goal=goal,
            model=net.state_dict(),
            seed=a.seed,
            scale=a.logits,
            mode="predictive",
            feedback=True,
            initial=record["initial"],
            actions=record["actions"],
            condition=dict(
                shape=cfg["shape"],
                width=cfg["width"],
                pitch=cfg["pitch"],
                cohort_width=cohort,
            ),
        ),
        path,
    )
    learned = time.perf_counter()
    restored, info = MotorNet.load(path)
    episode = simulate(m, x, restored, BLOCK, PERIOD)
    grade = anatomy_metrics(m, episode, result(m, episode, goal))
    if grade["success"]:
        np.savez_compressed(a.out / "native.npz", **episode)
    write_csv(a.out / "evaluation.csv", [grade])
    report = dict(
        grade=grade,
        policy=sha(path),
        learning_steps=5 * record["steps"] + sum(z["steps"] for z in visits),
        probe_s=record["seconds"],
        train_s=learned - begin,
        verify_s=time.perf_counter() - learned,
        total_s=time.perf_counter() - start,
    )
    store(a.out / "summary.json", report)
    with (a.out / "curve.jsonl").open("x") as stream:
        print(
            json.dumps(
                dict(
                    steps=report["learning_steps"],
                    success=grade["success"],
                    deep=grade["atg_contact"],
                )
            ),
            file=stream,
        )
    store(
        a.out / "decision.json",
        dict(
            closed=True,
            dependencies_checked=True,
            revision=meta["revision"],
            command=meta["command"],
            environment=meta["environment"],
            seed=a.seed,
            inputs=inputs,
            decision="review",
            conclusion="Compare unseen bodies before promoting. "
            + str(grade["success"]),
            outputs={"policy.pt": report["policy"]},
            best="policy.pt",
            protect=[],
        ),
    )
    (a.out / ".active").unlink()
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("web", "archive", "teacher", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--history", type=int, default=5)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--width", type=int, default=192)
    p.add_argument("--logits", type=float, default=4.0)
    p.add_argument("--identify", choices=["cv", "uncertainty"])
    bank = p.add_mutually_exclusive_group()
    bank.add_argument("--bank", type=Path)
    bank.add_argument("--export-bank", type=Path)
    p.add_argument("--cohort-width", type=int)
    p.add_argument("--visits", nargs="*", type=Path, default=[])
    run(p.parse_args())
