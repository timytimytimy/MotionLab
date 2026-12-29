"""Audit the predeclared 6 x 3 short PPO panel. Read only, CSV on stdout."""

import argparse
import csv
import json
import math
import statistics
import sys
from hashlib import file_digest
from pathlib import Path

from .train_compare import ARMS


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def records(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def verify(root, arm, seed, starts, identities):
    run = root / f"78-{arm}-{seed}"

    def require(condition, message):
        if not condition:
            raise ValueError(f"{run}: {message}")

    c = json.loads((run / "config.json").read_text())
    summary = json.loads((run / "summary.json").read_text())
    opts = c["options"]
    require(
        c["arm"] == arm == summary["arm"]
        and seed == c["seed"] == opts["seed"] == summary["seed"],
        "mislabelled run",
    )
    require(
        c["split"] == "train"
        and c["slots"] == list(range(18))
        and c["model_initialization"] == "fresh",
        "training data or initial policy changed",
    )
    require(
        (c["tick_budget"], c["updates"], c["tick_ms"], c["steps_per_tick"])
        == (80, 4, 10, 5),
        "different physical budget",
    )
    require(
        (
            opts["sigma"],
            opts.get("lattice_share", 0),
            opts.get("lattice_period", 1),
            opts.get("lattice_center", False),
        )
        == ARMS[arm],
        "unexpected exploration law",
    )
    require(
        opts["epochs"] == 2 and opts["goal"] and opts["match"] and not opts["adaptive"],
        "unexpected learning settings",
    )
    require(
        summary["verified"] and c["initial"] == summary["init"] != summary["actor"],
        "missing update or restoration check",
    )
    if (run / "policy.pt").exists():
        require(digest(run / "policy.pt") == summary["policy"], "changed policy")
    else:
        receipt = json.loads((run / "retention.json").read_text())
        require(
            receipt["weights"]["policy.pt"] == summary["policy"]
            and all(digest(run / k) == v for k, v in receipt["records"].items()),
            "invalid retention record",
        )
    identity = [
        c[k] for k in ("library", "donor", "recipe", "torch", "mujoco", "numpy")
    ]
    identity += [
        c["initial"],
        digest(run / "before-native.csv"),
        digest(run / "qualification.csv"),
        {k: v for k, v in opts.items() if not k.startswith("lattice") and k != "sigma"},
    ]
    require(
        identities.setdefault(seed, identity) == identity, "not a paired comparison"
    )
    curve = [
        json.loads(line) for line in (run / "curve.jsonl").read_text().splitlines()
    ]
    attempts = records(run / "attempts.csv")
    require([p["step"] for p in curve] == list(range(1, 5)), "incomplete curve")
    require(
        all(math.isfinite(v) for row in curve for v in row.values()), "nonfinite metric"
    )
    for p in curve:
        batch = [r for r in attempts if int(r["step"]) == p["step"]]
        require(
            [int(r["index"]) for r in batch] == list(range(len(batch))),
            "invalid trial order",
        )
        for r in batch:
            key = seed, r["step"], r["index"]
            start = tuple(r[k] for k in ("slot", "phase", "frame", "key"))
            require(
                starts.setdefault(key, start) == start,
                "unpaired condition or noise stream",
            )
        cost = sum(int(r["ticks"]) * 5 for r in batch)
        tail = sum(int(r["ticks"]) * 5 for r in batch if r["censored"] == "True")
        require(
            cost == p["physical_substeps"] == 400
            and tail == p["live_tail_substeps"] < 20
            and cost == tail + p["credited_substeps"],
            "unaccounted physics",
        )
        require(
            p["epochs"] == 2
            and p["replay_error"] <= 0.005
            and p["joint_kl"] <= opts["max_kl"],
            "failed PPO check",
        )
    live = [r for r in attempts if r["censored"] == "False"]
    standing = [r for r in live if r["phase"] == "standing"]
    require(
        len(live) == summary["attempts"]
        and sum(int(r["tracked"]) for r in live) == summary["tracked"],
        "inconsistent attempts",
    )
    for key in ("physical_substeps", "credited_substeps", "accepted", "decisions"):
        require(summary[key] == sum(p[key] for p in curve), "log mismatch: " + key)
    before, after = (records(run / k) for k in ("before-native.csv", "evaluation.csv"))
    require(len(before) == len(after) == summary["n"] == 18, "incomplete evaluation")
    for panel in (before, after):
        require(
            [int(row["slot"]) for row in panel] == c["slots"]
            and all(
                row["split"] == "train" and row["with_goal"] == "True" for row in panel
            ),
            "condition leak",
        )

    def reach(rows):
        return {r["slot"] for r in rows if int(r["valid_ticks"]) >= 4}

    a, b = reach(before), reach(after)
    require(
        (len(a), len(b)) == (summary["before40"], summary["after40"]),
        "invalid first-pass count",
    )
    misses = [r for r in after if r["first_limit_ms"]]
    out = {
        "arm": arm,
        "seed": seed,
        "starts": len(live),
        "standing": len(standing),
        "standing_pass40": sum(int(r["tracked"]) > 0 for r in standing),
        "standing_minus_one": sum(float(r["reward"]) == -1 for r in standing),
        "pass40": sum(int(r["tracked"]) >= 1 for r in live),
        "pass80": sum(int(r["tracked"]) >= 2 for r in live),
        "pass160": sum(int(r["tracked"]) >= 4 for r in live),
        "native40": len(b),
        "gained": len(b - a),
        "lost": len(a - b),
        "first_limit_median_ms": statistics.median(
            int(r["first_limit_ms"]) for r in misses
        )
        if misses
        else "",
        "knee_failures": sum(r["failure"].startswith("knee_") for r in after),
        "full_period": sum(r["full_period"] == "True" for r in after),
        "returned": sum(r["returned"] == "True" for r in after),
        "historical_atg": sum(r["historic_atg"] == "True" for r in after),
        "kl_max": round(max(r["joint_kl"] for r in curve), 8),
        "replay_error_max": round(max(r["replay_error"] for r in curve), 8),
    }
    for key in (
        "decisions",
        "accepted",
        "physical_substeps",
        "credited_substeps",
        "native_steps",
        "prepare_s",
        "rollout_s",
        "update_s",
        "native_s",
        "wall_s",
    ):
        out[key] = round(summary[key], 4)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", nargs="?", type=Path, default=Path("runs/experiments"))
    p.add_argument("--seeds", nargs="+", type=int, default=[7, 19, 31])
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    args = p.parse_args()
    starts, identities = {}, {}
    rows = [
        verify(args.root, arm, seed, starts, identities)
        for arm in args.arms
        for seed in args.seeds
    ]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
