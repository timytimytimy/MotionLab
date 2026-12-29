"""Audit the paired logs without loading any weights or running physics."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from motionlab.infra.storage import digest

from .compare import ARMS, CATALOGUE, RECIPE, SEEDS


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, records):
    with path.open("x", newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        table.writeheader()
        table.writerows(records)


def collect(root):
    results, curves, limits = [], [], []
    inputs = set()
    for seed in SEEDS:
        first, baseline = {}, None
        for arm, (ms, early) in ARMS.items():
            src = root / f"79-{arm}-{seed}"

            def require(value, msg, src=src):
                if not value:
                    raise ValueError(f"{src}: {msg}")

            config = json.loads((src / "config.json").read_text())
            summary = json.loads((src / "summary.json").read_text())
            checks = {
                "arm": arm,
                "seed": seed,
                "slots": list(range(10)),
                "split": "train",
                "library": CATALOGUE,
                "recipe": RECIPE,
                "model_initialization": "fresh",
                "decision_ms": ms,
                "tick_ms": 10,
                "steps_per_tick": 5,
                "goal_lookahead_ms": 40,
                "history_ms": 160,
                "latent_ms": 40,
                "tick_budget": 80,
                "updates": 4,
                "qualified": 49,
                "screening_physics_steps": 1000,
            }
            require(checks.items() <= config.items(), "dataset, schedule or budget")
            options = config["options"].copy()
            for k, v in {
                "control_ms": ms,
                "early_feedback": early,
                "seed": seed,
                "lattice_period": 40 // ms,
                "lattice_learn": "both",
                "epochs": 2,
                "device": "native",
            }.items():
                require(options.pop(k) == v, k)
            inputs.add(
                (
                    config["git"],
                    config["donor"],
                    json.dumps(options, sort_keys=True),
                    digest(src / "qualification.csv"),
                )
            )
            require(
                summary["arm"] == arm
                and summary["seed"] == seed
                and summary["verified"]
                and summary["init"] == config["initial"] != summary["actor"],
                "policy or reload",
            )
            if (src / "retention.json").exists():
                receipt = json.loads((src / "retention.json").read_text())
                for name, sha in receipt["records"].items():
                    require(digest(src / name) == sha, name)
                require(
                    receipt["weights"]["policy.pt"] == summary["policy"],
                    "retired policy",
                )
            else:
                require(digest(src / "policy.pt") == summary["policy"], "saved policy")
            attempts = rows(src / "attempts.csv")
            live = [r for r in attempts if r["censored"] == "False"]
            standing = [r for r in live if r["phase"] == "standing"]
            require({int(r["slot"]) for r in live} == set(range(10)), "training slots")
            deck = [r for r in live if r["step"] == "1"]
            first[arm] = [
                (r["slot"], r["phase"], r["key"], r["first_sha256"]) for r in deck
            ]
            if arm == "A":
                baseline = (summary["init"], [r["ticks"] for r in deck])
            require(summary["init"] == baseline[0], "different initial actors")
            if arm == "B":
                require(
                    first[arm] == first["A"]
                    and [r["ticks"] for r in deck] == baseline[1],
                    "feedback changed first-batch rollout",
                )
            data = [
                json.loads(line)
                for line in (src / "curve.jsonl").read_text().splitlines()
            ]
            require([r["step"] for r in data] == [1, 2, 3, 4], "missing update")
            for item in data:
                block = [r for r in attempts if int(r["step"]) == item["step"]]
                require(
                    5 * sum(int(r["ticks"]) for r in block)
                    == item["physical_substeps"]
                    == 400,
                    "integration budget",
                )
                block = [r for r in block if r["censored"] == "False"]
                require(
                    5 * sum(int(r["ticks"]) for r in block) == item["credited_substeps"]
                    and sum(int(r["decisions"]) for r in block) == item["decisions"]
                    and len(block) == item["attempts"],
                    "credited samples",
                )
                curves.append(dict(arm=arm, seed=seed, **item))
            for k in (
                "physical_substeps",
                "credited_substeps",
                "attempts",
                "accepted",
                "decisions",
            ):
                require(sum(r[k] for r in data) == summary[k], k)
            pre, post = [rows(src / k) for k in ("before-native.csv", "evaluation.csv")]
            for table in (pre, post):
                require(
                    [int(r["slot"]) for r in table] == list(range(10))
                    and all(
                        r["split"] == "train" and r["with_goal"] == "True"
                        for r in table
                    ),
                    "evaluation split or order",
                )
            require(
                summary["native_steps"] == 5 * sum(int(r["ticks"]) for r in pre + post),
                "evaluation steps",
            )
            require(
                summary["after40"] == sum(int(r["valid_ticks"]) >= 4 for r in post)
                and summary["full"] == sum(r["full_period"] == "True" for r in post),
                "outcomes",
            )
            diff = []
            for a, b in zip(pre, post, strict=True):
                old, new = (
                    int(r["first_limit_ms"]) if r["first_limit_ms"] else None
                    for r in (a, b)
                )
                if old is not None and new is not None:
                    diff.append(new - old)
                limits.append(
                    {
                        "arm": arm,
                        "seed": seed,
                        "slot": b["slot"],
                        "before_ms": old,
                        "after_ms": new,
                        "simultaneous": b["simultaneous"],
                        "first_excess_deg": b["excess_deg"],
                        "valid_ms": 10 * int(b["valid_ticks"]),
                        "full": b["full_period"],
                        "returned": b["returned"],
                    }
                )
            results.append(
                dict(
                    arm=arm,
                    seed=seed,
                    ms=ms,
                    early=early,
                    standing=len(standing),
                    standing_failed=sum(r["failed"] == "True" for r in standing),
                    standing_second=sum(int(r["decisions"]) > 1 for r in standing),
                    standing40=sum(int(r["valid_ticks"]) >= 4 for r in standing),
                    all40=sum(int(r["valid_ticks"]) >= 4 for r in live),
                    all80=sum(int(r["valid_ticks"]) >= 8 for r in live),
                    all160=sum(int(r["valid_ticks"]) >= 16 for r in live),
                    paired_limits=len(diff),
                    mean_delta_ms=mean(diff) if diff else None,
                    later=sum(d > 0 for d in diff),
                    earlier=sum(d < 0 for d in diff),
                    returned=sum(r["returned"] == "True" for r in post),
                    **{
                        k: v
                        for k, v in summary.items()
                        if k not in ("arm", "seed", "tracked")
                    },
                )
            )
        for common in zip(*first.values()):
            if len(set(common)) != 1:
                raise ValueError(f"Unpaired first muscle command for seed {seed}")
    if len(inputs) != 1:
        raise ValueError("Different revision, physics inputs, starts or shared options")
    return results, curves, limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    opt = parser.parse_args()
    tables = collect(opt.root)
    opt.out.mkdir(exist_ok=True, parents=True)
    for name, table in zip(("results", "curve", "limits"), tables, strict=True):
        write(opt.out / f"{name}.csv", table)
        print(name, len(table))


if __name__ == "__main__":
    main()
