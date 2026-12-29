"""Publish both arms only after independent replays and retention checks."""

import argparse
import json
from pathlib import Path
from statistics import mean

from motionlab.infra.storage import digest

from .collect import check, evaluate, number, rows, save, trace
from .diagnostics import first_actions, paired


def load(path):
    return json.loads(path.read_text())


def provenance(root):
    receipt = load(root / "retention.json")
    meta = load(root / "paired.json")
    summary = load(root / "summary.json")
    keep = set(receipt["weights"]) - set(receipt["remove"])
    check(
        all(digest(root / name) == sha for name, sha in receipt["records"].items()),
        "Run journal changed",
    )
    check(
        all(not (root / name).exists() for name in receipt["remove"]),
        "Unretired snapshots",
    )
    check(
        all(digest(root / name) == receipt["weights"][name] for name in keep),
        "Missing saved candidate",
    )
    check(
        summary["verified"]
        and summary["decisions"] == 40960
        and summary["qualified"] == 1007,
        "Incomplete run",
    )
    check(
        receipt["weights"]["policy.pt"] == summary["policy"], "Mismatched last weight"
    )
    decision = load(root / "decision.json")
    check(decision["revision"] == meta["revision"], "Revision mismatch")
    return meta, summary, receipt


def summaries(root, arm):
    meta, summary, receipt = provenance(root)
    check(meta["arm"] == arm, "Unexpected arm")
    trajectory, attempts, starts = trace(root)
    panels = evaluate(root)
    stages = list(paired(root, root / "strict"))
    # Only compare first scores accrued over the same complete control period.
    complete = [r for r in attempts if int(r["ticks"]) >= 4]
    ranking = [dict(arm=arm, **row) for row in first_actions(complete)]
    check(
        [r["step"] for r in trajectory] == list(range(1, 21))
        and len(panels) == 50
        and len(stages) == 10,
        "Partial time series",
    )
    check(
        sum(r["physical_substeps"] for r in trajectory) == summary["physical_substeps"],
        "Unaccounted physics",
    )
    raw = [json.loads(r) for r in (root / "curve.jsonl").read_text().splitlines()]
    for r, b in zip(trajectory, raw, strict=True):
        r.update(
            arm=arm,
            command_fraction_zero=b.get("command_fraction_zero", ""),
            command_fraction_one=b.get("command_fraction_one", ""),
        )
    where = root / "strict" / "standing-laws.csv"
    if not where.exists():
        where = root.with_name(root.name + "-law.csv")
    laws = rows(where)
    check(
        sorted((int(r["step"]), int(r["slot"])) for r in laws)
        == [(i, j) for i in (0, 20) for j in range(10)],
        "Partial first-action table",
    )
    for row in panels + stages + laws:
        row.update(arm=arm)
    profile = number(
        {
            "arm": arm,
            "revision": meta["revision"],
            "params": summary["params"],
            "decisions": summary["decisions"],
            "substeps": summary["physical_substeps"],
            "training_s": summary["wall_s"],
            "rollout_s": summary["rollout_s"],
            "update_s": summary["update_s"],
            "snapshot_eval_s": sum(r["native_s"] for r in summary["evaluations"]),
            "preparation_s": summary["preparation_s"],
            "all_starts_s": meta["strict_s"],
            "total_s": meta["training_s"] + meta["strict_s"],
            "max_rss_mib": meta["process_maxrss"] / 2**20,
            "removed_mib": (summary["rotated_bytes"] + sum(receipt["bytes"].values()))
            / 2**20,
            "retained_weights": len(receipt["weights"]) - len(receipt["remove"]),
            "attempts": len(attempts),
            "short_first_actions": len(attempts) - len(complete),
            "unique_starts": trajectory[-1]["cumulative_starts"],
            "real_standing": sum(r["standing"] for r in trajectory),
            "noisy_standing40": sum(r["strict40"] for r in trajectory),
            "post_failure": sum(r["extra_decisions"] for r in trajectory),
            "updates": sum(r["accepted"] for r in trajectory),
            "first4": mean(r["mean_reward"] for r in trajectory[:4]),
            "last4": mean(r["mean_reward"] for r in trajectory[-4:]),
            "replay_error_max": max(r["replay_error"] for r in trajectory),
        }
    )
    return {
        "training": trajectory,
        "standing": panels,
        "stages": stages,
        "first_actions": ranking,
        "distribution": laws,
        "profile": [profile],
    }, starts


def match(a, b):
    cfg = load(a / "config.json")
    other = load(b / "config.json")
    for key in (
        "library",
        "recipe",
        "donor",
        "markers",
        "phase_order",
        "dt_s",
        "decision_s",
        "mujoco",
        "torch",
        "numpy",
    ):
        check(cfg[key] == other[key], f"Unequal {key}")
    for key in (
        "device",
        "seed",
        "lanes",
        "threads",
        "horizon",
        "decisions_per_batch",
        "control_ms",
        "early_feedback",
        "goal",
        "match",
        "training_score",
        "training_stop",
        "reset_activation",
        "standing",
        "adaptive",
        "candidates",
        "slots",
    ):
        check(cfg["options"][key] == other["options"][key], f"Unequal {key}")
    check(
        cfg["options"].get("expert", "transformer") == "transformer"
        and other["options"]["expert"] == "kinesis",
        "Wrong experts",
    )
    check(
        cfg["options"]["epochs"] == 2 and other["options"]["epochs"] == 10,
        "Wrong PPO budget",
    )
    left, s0 = summaries(a, "A")
    right, s1 = summaries(b, "BC")
    check(s0 == s1 and len(s0) == 1007, "Different qualified conditions")
    for x, y in zip(left["standing"], right["standing"], strict=True):
        for k in ("step", "slot", "goal_mm"):
            check(x[k] == y[k], "Unpaired standing conditions")
    return {k: left[k] + right[k] for k in left}


def speed(previous, fast):
    """Compare recorded histories without replaying or adding a third arm."""
    config = load(fast / "config.json")
    check(config["options"].pop("metal_attention") is True, "Tiled replica missing")
    check(
        config == load(previous / "config.json"), "Different baseline options or inputs"
    )
    check(
        digest(previous / "qualification.csv") == digest(fast / "qualification.csv"),
        "Different screening",
    )
    baseline, accelerated = (trace(r)[0] for r in (previous, fast))
    same = (
        "slot",
        "phase",
        "frame",
        "decisions",
        "ticks",
        "failed",
        "finished_reference",
        "truncated",
        "stop_reason",
    )
    diagnostic = ("strict_ticks", "first_strict_ms", "strict_first_limit")

    def changed(left, right, fields):
        return sum(
            any(a[k] != b[k] for k in fields) for a, b in zip(left, right, strict=True)
        )

    for x, y in zip(baseline, accelerated, strict=True):
        step = x["step"]
        name = f"attempts-{step:06}.csv"
        left, right = rows(previous / name), rows(fast / name)
        yield number(
            {
                "step": step,
                "attempts": len(left),
                "original_sampling_s": x["rollout_s"],
                "original_update_s": x["update_s"],
                "tiled_sampling_s": y["rollout_s"],
                "tiled_update_s": y["update_s"],
                "changed_start_or_end": changed(left, right, same),
                "changed_strict_window_or_cause": changed(left, right, diagnostic),
                "same_accepted_scales": x["scales"] == y["scales"],
                "absolute_reward_difference": abs(x["mean_reward"] - y["mean_reward"]),
            }
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("a", type=Path)
    p.add_argument("bc", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--previous",
        type=Path,
        help="Optional completed original Transformer for timing audit only",
    )
    opts = p.parse_args()
    tables = match(opts.a, opts.bc)
    if opts.previous:
        tables["speed"] = list(speed(opts.previous, opts.a))
    opts.out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        save(opts.out, name + ".csv", table)
    print(json.dumps(tables["profile"], indent=2))


if __name__ == "__main__":
    main()
