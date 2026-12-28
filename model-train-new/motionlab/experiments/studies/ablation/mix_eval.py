"""Validate a complete ablation matrix. Never infer success from a reset in mid-movement."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from motionlab.body.physics import model
from motionlab.experiments.studies._shared.ablation_plot import render
from motionlab.experiments.studies._shared.arm_review import (
    assess_one,
    audit,
    check_run,
    summarize,
)
from motionlab.experiments.studies._shared.mix_plan import (
    FEATURES,
    LABELS,
    RECIPES,
    SEEDS,
)
from motionlab.experiments.studies._shared.replay import Attempt, replay
from motionlab.experiments.studies._shared.tracking import save
from motionlab.experiments.studies._shared.turns import paired


def origin(source, baseline, seed, arm):
    return (baseline / str(seed) / "C") if arm == "base" else (source / str(seed) / arm)


def write_audit(out, audits):
    expected = {(arm, seed) for arm in RECIPES for seed in SEEDS}
    if (
        len(audits) != len(expected)
        or {(r["arm"], r["seed"]) for r in audits} != expected
    ):
        raise ValueError("Missing or duplicate training arm")
    for r in audits:
        if (
            r["stand_turns_ended_early"] + r["stand_turns_observed_200ms"]
            > r["turns_stand"]
        ):
            raise ValueError("Unmatched stand turn outcomes")
        if r["pulse"] != (r["pulse_steps"] > 0):
            raise ValueError("Pulse switch disagrees with collected samples")
        for feature, field in (
            ("early", "anticipation"),
            ("expert", "expert"),
            ("correction", "correction"),
        ):
            if r[feature] != (r[field + "_total"] is not None):
                raise ValueError(f"Missing or unexpected {field} records")
    save(out / "mix-audit.csv", audits)


def write_events(out, source, baseline, audits):
    """Only export observed events from the run or an exactly matched replay."""
    rows = []
    for r in audits:
        if not r["turns_stand"]:
            continue
        seed, arm = r["seed"], r["arm"]
        folder = origin(source, baseline, seed, arm)
        original = check_run(folder, seed, arm)
        logs = original
        if not any("standing_events" in d for d in logs):
            trace = source / "recheck" / str(seed) / arm / "train.jsonl"
            if not trace.exists():
                raise ValueError(f"Missing event details for {seed} {arm}")
            logs = [json.loads(line) for line in trace.read_text().splitlines()]
            if len(logs) > len(original):
                raise ValueError("Trace exceeded original budget")
            for a, b in zip(original, logs):
                if a.keys() - {"elapsed_s"} - b.keys() or any(
                    a[k] != b[k] for k in a if k != "elapsed_s"
                ):
                    raise ValueError(f"Trace mismatch at {seed} {arm} {a['update']}")
        events = [
            {"seed": seed, "arm": arm, "update": d["update"], **event}
            for d in logs
            for event in d.get("standing_events", [])
        ]
        if (
            sum(e["after_turn_ms"] == 0 for e in events) != r["turns_stand"]
            or sum(
                e["ended"] and (e["after_turn_ms"] < 200 or e["failed"]) for e in events
            )
            != r["stand_turns_ended_early"]
            or sum(not e["failed"] and e["after_turn_ms"] == 200 for e in events)
            != r["stand_turns_observed_200ms"]
        ):
            raise ValueError("Incomplete turn trace")
        rows.extend(events)
    if rows:
        save(out / "mix-events.csv", rows)


def evaluate(source, baseline, out, wait_seconds=0):
    out.mkdir(parents=True, exist_ok=True)
    m = model()
    knees = [m.joint(f"knee_angle_{s}").qposadr[0] for s in "rl"]
    audits, curves, tests, probes = [], [], [], []
    for seed in SEEDS:
        for name in ("warm.pt", "web.npz"):
            if (source / str(seed) / name).read_bytes() != (
                baseline / str(seed) / name
            ).read_bytes():
                raise ValueError(f"Starting files changed for seed {seed}")
    deadline = time.monotonic() + wait_seconds
    pending = [(arm, s) for arm in RECIPES for s in SEEDS]
    while pending:
        ready = [
            (a, s)
            for a, s in pending
            if (origin(source, baseline, s, a) / "summary.json").is_file()
        ]
        if not ready:
            if time.monotonic() >= deadline:
                raise FileNotFoundError(f"Missing runs {pending}")
            time.sleep(3)
            continue
        for arm, seed in ready:
            folder = origin(source, baseline, seed, arm)
            audits.append(audit(seed, arm, check_run(folder, seed, arm)))
            raw = dict(np.load(source / str(seed) / "web.npz"))
            stand = np.degrees(raw["stand"][knees])
            curve, test, probe = assess_one(m, raw, stand, folder, seed, arm, out)
            curves.extend(curve)
            tests.extend(test)
            probes.extend(probe)
            pending.remove((arm, seed))
    for table in (audits, curves, tests, probes):
        table.sort(key=lambda r: (tuple(RECIPES).index(r["arm"]), r["seed"]))
    comparisons = [("base", "full")] + [("full", "no_" + k) for k in FEATURES]
    comparisons.append(("full", "pulse"))
    write_audit(out, audits)
    write_events(out, source, baseline, audits)
    for name, rows in (
        ("curves", curves),
        ("standing", tests),
        ("summary", list(summarize(tests))),
        ("pairs", list(paired(tests, comparisons))),
        ("switch", probes),
    ):
        save(out / f"mix-{name}.csv", rows)
    render(out, curves, tests, LABELS)
    replay(
        [
            Attempt(out / f"7_{arm}_60.npz", 60)
            for arm in ("base", "full", "no_pair", "pulse")
        ],
        out,
        ("原 C 基线", "完整组合", "去掉肌群配对", "加随机脉冲"),
        search=True,
        policy_comparison=True,
        caption="种子 7    /    关闭探索，从站立开始    /    虚线为目标深度    /    首次失稳时停帧，末帧保持仅供阅读",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "baseline", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--wait-seconds", type=int, default=0)
    torch.set_num_threads(1)
    evaluate(**vars(p.parse_args()))
