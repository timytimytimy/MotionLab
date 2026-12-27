"""Validate a complete ablation matrix. Never infer success from a reset in mid-movement."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ablation_plot import render
from bilateral import SharedAgent
from coach_eval import read_info
from compare import save
from cycle_plan import load_policy
from learn import assess
from mix_plan import CORE, FEATURES, LABELS, RECIPES, SEEDS, UPDATES, manifest
from network import Agent, synergy
from physics import model
from report import Attempt, replay
from skill_eval import GOALS, measure, paired, response


def check_run(folder, seed, arm):
    info = read_info(folder.parent, folder.name)
    expected = (seed, UPDATES, UPDATES * 1280, "sign", 301862)
    actual = tuple(
        info[k] for k in ("seed", "updates", "steps", "profile", "parameters")
    )
    if expected != actual or any(
        info.get(k)
        for k in ("duration", "depth", "trial", "factorial", "control", "warm_only")
    ):
        raise ValueError(f"Budget or model mismatch at {folder}")
    if arm == "base":
        if info["skill"] != "C" or info["exploration"] != "independent":
            raise ValueError("Need experiment 10 C as baseline")
    else:
        selected = json.loads((folder / "recipe.json").read_text())
        if (
            info["recipe"] != manifest(arm)
            or info["recipe"] != selected
            or info["exploration"] != "mixture"
        ):
            raise ValueError(f"Unmatched ablation at {folder}")
    records = [
        json.loads(line) for line in (folder / "train.jsonl").read_text().splitlines()
    ]
    flags = manifest(arm)["switches"]
    if len(records) != UPDATES:
        raise ValueError(f"Incomplete training log at {folder}")
    required = {
        "tracking",
        "deceleration",
        "lift",
        "turn",
        "coordination",
        "brake",
        "failure",
        "hold",
    }
    for i, r in enumerate(records, 1):
        if ("pulse_steps" in r) != (arm == "pulse"):
            raise ValueError("Pulse log mismatch")
        if (
            r["update"] != i
            or r["step"] != i * 1280
            or r["next_roles"] != CORE["phase_slots"]
        ):
            raise ValueError(f"Inconsistent data collection at {folder}:{i}")
        if not required.issubset(r["terms"]) or {"released", "withheld"}.intersection(
            r["terms"]
        ):
            raise ValueError(f"Core terms changed at {folder}:{i}")
        for key, term in (
            ("early", "anticipation"),
            ("correction", "correction"),
            ("expert", "expert"),
        ):
            if (term in r["terms"]) != flags[key]:
                raise ValueError(f"Inconsistent reward switch {key} at {folder}")
    return records


def audit(seed, arm, records):
    end = records[-1]
    row = {
        "seed": seed,
        "arm": arm,
        **manifest(arm)["switches"],
        "pulse": arm == "pulse",
        "pulse_steps": sum(r.get("pulse_steps", 0) for r in records),
        "steps": end["step"],
        "starts_stand": end["starts"][0],
        "turns_stand": end["turn_audit"]["turns"][0],
        "turns_other": sum(end["turn_audit"]["turns"][1:]),
        "stand_turns_ended_early": end["turn_audit"]["early_end"][0],
        "stand_turns_observed_200ms": end["turn_audit"]["observed_200"][0],
        "stand_turns_still_up_200ms": end["turn_audit"]["continued_200"][0],
    }
    for key in (
        "kl",
        "applied_step_fraction",
        "clip_fraction",
        "exploration_rms",
        "exploration_bias",
        "innovation_scale",
    ):
        row[key] = float(np.mean([r[key] for r in records])) if key in end else None
    for key in ("anticipation", "correction", "expert"):
        row[key + "_total"] = (
            sum(r["terms"][key] * 1280 for r in records)
            if key in end["terms"]
            else None
        )
    return row


def origin(source, baseline, seed, arm):
    return (baseline / str(seed) / "C") if arm == "base" else (source / str(seed) / arm)


@torch.no_grad()
def assess_one(m, raw, stand, folder, seed, arm, out, *, cycle=False, extended=False):
    net = SharedAgent(m, Agent(synergy(m, raw["stand"])))
    load_policy(net, folder / "final.pt", arm if cycle else None)
    net.eval()
    curves, tests = [], []
    for j in range(4, UPDATES + 1, 4):
        tag = "final" if j == UPDATES else f"step{j}"
        curves.append(
            {
                "seed": seed,
                "arm": arm,
                "steps": 1280 * j,
                "goal_mm": 160,
                **measure(folder / f"{tag}.npz", stand, 160, extended=extended),
            }
        )
    for goal in GOALS:
        tag = f"{seed}_{arm}_{goal}"
        assess(net, m, raw, goal, out, tag)
        measured = measure(out / f"{tag}.npz", stand, goal, extended=extended)
        if goal == 160 and any(curves[-1][k] != v for k, v in measured.items()):
            raise ValueError(f"Failed deterministic checkpoint replay {tag}")
        tests.append(
            {
                "seed": seed,
                "arm": arm,
                "steps": 1280 * UPDATES,
                "goal_mm": goal,
                **measured,
            }
        )
    return (
        curves,
        tests,
        list(response(m, raw, net, seed, arm, allow_unavailable=cycle or extended)),
    )


def summarize(tests, labels=LABELS):
    for arm in labels:
        rows = [r for r in tests if r["arm"] == arm]
        if {(r["seed"], r["goal_mm"]) for r in rows} != {
            (s, g) for s in SEEDS for g in GOALS
        } or len(rows) != len(SEEDS) * len(GOALS):
            raise ValueError(f"Missing or duplicated trials for {arm}")
        output = {"arm": arm, "label": labels[arm], "attempts": len(rows)}
        for k in ("valid_ms", "gap_400_deg", "gap_24mm_deg", "down_final_mm_s"):
            vals = [r[k] for r in rows if r[k] is not None]
            output[k] = np.mean(vals) if vals else None
            output[k + "_n"] = len(vals)
        for k in ("reached", "brake", "turn", "success"):
            output[k] = sum(int(r[k]) for r in rows)
        yield output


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
