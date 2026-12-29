"""Open-loop start controls versus an unmodified closed-loop policy, on identical resets."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from motionlab.body.physics import independent
from motionlab.data.artifacts import sha
from motionlab.evaluation.metrics import first_violation
from motionlab.experiments.workspace import workdir
from motionlab.infra.decisions import native_trials
from motionlab.infra.projection import StaticProduct
from motionlab.models.inference import Conditional
from .evaluation import load
from .panels import collect
from .population import Population
from .technique import measurements

WINDOWS = (2, 4, 10, 50)


def prefix(trial):
    tick, reason = first_violation(trial["metrics"], trial["loads"])
    ok = (tick - 1) // 5
    violations = np.flatnonzero(trial["excess_deg"] > 0)
    if len(violations) and violations[0] < ok:
        ok, reason = int(violations[0]), "joint"
    if ok < WINDOWS[-1] and not reason:
        reason = "safety"
    return ok, reason


def entry(model, trial, initial, info, mode):
    end, failure = prefix(trial)
    u, y = trial["u"][0], initial[-model.nu :]
    ids = independent(model)
    qindex = model.jnt_qposadr[ids]
    lower, upper = model.jnt_range[ids].T
    q = trial["states"][min(end + 1, len(trial["states"]) - 1), qindex]
    idx = np.minimum(q - lower, upper - q).argmin()
    row = dict(
        info,
        mode=mode,
        ticks=end,
        failure=failure,
        joint=model.joint(ids[idx]).name if failure == "joint" else "",
        first_excess_deg=trial["excess_deg"][end] if failure == "joint" else 0,
        margin_deg=np.degrees(
            np.minimum(initial[qindex] - lower, upper - initial[qindex]).min()
        ),
        command_rms=np.sqrt(np.mean((u - y) ** 2)),
        clipped=int(np.count_nonzero((u <= 0) | (u >= 1))),
    )
    for t in WINDOWS:
        row[f"valid_{t*10}ms"] = int(end >= t)
        if t <= len(trial["u"]):
            row[f"drop_{t*10}ms"] = trial["metrics"][t - 1, 2]
            row[f"support_{t*10}ms"] = trial["loads"][:t, :, :2].sum(-1).mean()
            row[f"excess_{t*10}ms"] = trial["excess_deg"][:t].max()
    return row


def cost(trial):
    """Rank constant-excitation probes only. No control rule enters policy/training."""
    end, _ = prefix(trial)
    h = trial["metrics"]
    travel = np.linalg.norm(h[:, :3], axis=1).max()
    return (end, -travel, -h[:, 3].max())


def audit(a, run):
    torch.set_num_threads(1)
    start = perf_counter()
    actor, cfg, _ = load(a.weights, a.archive)
    pop = Population(a.archive, a.web, a.cache, workers=10)
    models, x, info, c = collect(pop, cfg, a.splits, [25.0])
    c = measurements(actor, models, x, c)
    report = dict(
        policy=sha(a.weights),
        cases=len(info),
        setup_s=perf_counter() - start,
        seed=a.seed,
        probes=a.probes,
        timings=[],
        windows_ms=[10 * t for t in WINDOWS],
    )
    run.json("protocol.json", report)
    print("prepared", len(x), report["setup_s"], flush=True)
    rng = np.random.default_rng(a.seed)
    rows = []
    for i in range(0, len(x), 96):
        sl = slice(i, i + 96)
        m, init, desc = models[sl], x[sl], info[sl]
        static = init[:, -m[0].nu :].copy()

        def rollout(choose):
            trials, timing = native_trials(
                m,
                init,
                choose,
                block=cfg["block"],
                period=50,
                workers=a.threads,
                shards=3,
                full=True,
            )
            report["timings"].append(timing)
            return trials

        def record(name, trials):
            rows.extend(
                entry(b, r, z, item, name)
                for b, r, z, item in zip(m, trials, init, desc, strict=True)
            )

        base = rollout(lambda _: static)
        record("static", base)
        policy = Conditional(actor, c[sl], project=StaticProduct)
        learned = rollout(policy)
        record("policy", learned)
        # Same initial activation, constant commands throughout each 0.5 s trajectory.
        # Selection uses only static probes. Never save these controls as training labels.
        best = base.copy()
        commands = static.copy()
        for n in range(a.probes):
            level = (0.0005, 0.003, 0.012)[n % 3]
            proposal = np.clip(commands + rng.normal(0, level, static.shape), 0, 1)
            trials = rollout(lambda _: proposal)
            for j, item in enumerate(trials):
                if cost(item) > cost(best[j]):
                    best[j] = item
                    commands[j] = proposal[j]
        repeat = rollout(lambda _: commands)
        if any(
            not np.array_equal(p["states"], q["states"])
            for p, q in zip(best, repeat, strict=True)
        ):
            raise ValueError("Open-loop validation drifted")
        record("searched", repeat)
        print(
            len(rows) // 3, "of", len(x), round(perf_counter() - start, 1), flush=True
        )
    run.csv("audit.csv", rows)
    report["elapsed_s"] = perf_counter() - start
    report["steps"] = sum(rec["steps"] for rec in report["timings"])
    report["summary"] = []
    for split in a.splits:
        for mode in ("static", "searched", "policy"):
            r = [row for row in rows if row["split"] == split and row["mode"] == mode]
            result = dict(
                split=split,
                mode=mode,
                cases=len(r),
                passed=[sum(u["ticks"] >= t for u in r) for t in WINDOWS],
                first=dict(Counter(u["failure"] for u in r if u["ticks"] < 4)),
            )
            report["summary"].append(result)
            print(result, flush=True)
    run.json("results.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("web", "archive", "weights", "cache", "out"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--splits", nargs="+", default=["rollin", "extended", "test", "outside"]
    )
    p.add_argument("--probes", type=int, default=6)
    p.add_argument("--seed", type=int, default=7600)
    p.add_argument("--threads", type=int, default=18)
    args = p.parse_args()
    with workdir(args.out) as session:
        audit(args, session)
