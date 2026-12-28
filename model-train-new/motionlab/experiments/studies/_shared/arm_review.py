"""Arm review utilities shared by archived studies."""

import json

import numpy as np
import torch

from motionlab.experiments.studies._shared.bilateral import SharedAgent
from motionlab.experiments.studies._shared.cycle_plan import load_policy
from motionlab.experiments.studies._shared.mix_plan import (
    CORE,
    LABELS,
    SEEDS,
    UPDATES,
    manifest,
)
from motionlab.experiments.studies._shared.network import Agent, synergy
from motionlab.experiments.studies._shared.optim import assess
from motionlab.experiments.studies._shared.tracking import read_info
from motionlab.experiments.studies._shared.turns import GOALS, measure, response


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
