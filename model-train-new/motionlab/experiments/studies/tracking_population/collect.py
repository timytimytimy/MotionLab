"""Recompute pilot outcomes from completed records only. No model or simulation."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean


def rows(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def save(folder, name, records):
    with (folder / name).open("w", newline="") as f:
        out = csv.DictWriter(f, list(records[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(records)


def number(row):
    return {k: round(v, 7) if isinstance(v, float) else v for k, v in row.items()}


def trace(run):
    """Count each actual decision exactly once, including a terminal action."""
    expert = json.loads((run / "config.json").read_text())["options"].get("expert")
    screened = rows(run / "qualification.csv")
    starts = {
        (r["slot"], r["phase"], r["step"]) for r in screened if r["passed"] == "True"
    }
    seen = set()
    curve, attempts = [], []
    for step, line in enumerate((run / "curve.jsonl").read_text().splitlines(), 1):
        batch = json.loads(line)
        sample = rows(run / f"attempts-{step:06}.csv")
        check(
            len(sample) == batch["attempts"] and step == batch["step"],
            "Missing episode or update",
        )
        check(
            sum(int(r["decisions"]) for r in sample) == batch["decisions"] == 2048,
            "Budget mismatch",
        )
        check(
            sum(5 * int(r["ticks"]) for r in sample) == batch["physical_substeps"],
            "Tick mismatch",
        )
        check(
            batch["replay_error"] <= 0.005
            and (
                (
                    len(batch["expert_epochs"]) == batch["accepted"] == 10
                    and batch["scales"] == [1.0] * 10
                )
                if expert == "kinesis"
                else batch["joint_kl"] <= 0.025
            ),
            "Bad PPO replay or gate",
        )
        check(len(batch["scales"]) == batch["accepted"], "Missing applied scale")
        for r in sample:
            check(
                int(r["step"]) == step
                and (int(r["ticks"]) + 3) // 4 == int(r["decisions"]),
                "Padding was counted",
            )
            check(
                sum(
                    r[k] == "True"
                    for k in ("failed", "finished_reference", "truncated")
                )
                == 1,
                "Ambiguous end",
            )
            key = r["slot"], r["phase"], r["frame"]
            check(key in starts, "Unscreened reset")
            seen.add(key)
        attempts.extend(sample)
        stand = [r for r in sample if r["frame"] == "0"]
        failed = [r for r in sample if r["failed"] == "True"]
        check(
            all(0 <= float(r["last_score"]) <= 1.000001 for r in failed),
            "Unexpected terminal score",
        )
        check(
            abs(
                sum(float(r["reward_sum"]) for r in sample) / 2048
                - batch["mean_reward"]
            )
            < 1e-6,
            "Missing reward",
        )
        check(
            len(stand) == batch["standing"]
            and sum(int(r["strict_ticks"]) >= 4 for r in stand) == batch["strict40"],
            "Strict count",
        )
        row = {
            k: batch[k]
            for k in (
                "step",
                "decisions",
                "physical_substeps",
                "attempts",
                "unique_starts",
                "standing",
                "strict40",
                "tracking40",
                "tracking80",
                "tracking160",
                "tracking400",
                "tracking_finish",
                "max_stand_ms",
                "terminal",
                "bootstrap_count",
                "mean_reward",
                "value_before",
                "value_after",
                "joint_kl",
                "clip_fraction",
                "replay_error",
                "accepted",
                "lattice_share_after",
                "rollout_s",
                "update_s",
            )
        }
        uncensored = [r for r in stand if r["truncated"] == "False"]
        row.update(
            scales="|".join(map(str, batch["scales"])),
            cumulative_starts=len(seen),
            stand_uncensored=len(uncensored),
            stand_first_score=mean(float(r["first_score"]) for r in stand),
            stand_first_error_mm=mean(float(r["first_error_mm"]) for r in stand),
            stand_peak_mm=mean(max(0.0, float(r["max_depth_mm"])) for r in uncensored),
            stand_ms=mean(10 * int(r["ticks"]) for r in uncensored),
            stand_min_margin_deg=mean(float(r["min_margin_deg"]) for r in uncensored),
            failed=len(failed),
            avg_failed_score=mean(float(r["last_score"]) for r in failed)
            if failed
            else "",
            extra_decisions=sum(
                int(r["decisions"]) - (int(r["strict_ticks"]) // 4 + 1)
                for r in sample
                if r["first_strict_ms"]
            ),
        )
        curve.append(number(row))
    return curve, attempts, starts


def evaluate(run):
    result = []
    for p in sorted(run.glob("eval-*.json")):
        panel = json.loads(p.read_text())
        step = panel["summary"]["step"]
        for slot in range(10):
            a = {r["activation"]: r for r in panel["rows"] if r["slot"] == slot}
            z, b = a["zero"], a["recruit"]
            check(
                min(z["valid_ticks"], z["training_ticks"])
                == z["training_strict_ticks"],
                "Strict and training paths disagree before the first failure",
            )
            result.append(
                number(
                    {
                        "step": step,
                        "slot": slot,
                        "goal_mm": z["reference_mm"],
                        "zero_strict40": z["strict40"],
                        "recruit_strict40": b["strict40"],
                        "zero_first_limit_ms": z["first_limit_ms"],
                        "recruit_first_limit_ms": b["first_limit_ms"],
                        "zero_first_excess_deg": z["excess_deg"],
                        "recruit_first_excess_deg": b["excess_deg"],
                        "zero_stop_window_excess_deg": z["max_excess_deg"],
                        "recruit_reached_returned": b["reached_and_returned"],
                        "first_joint": z["simultaneous"],
                        "strict_valid_ticks": z["valid_ticks"],
                        "strict_depth_mm": z["depth_mm"],
                        "tracking_ms": z["training_ticks"] * 10,
                        "tracking_reward_sum": z["training_reward_sum"],
                        "tracking_decisions": z["training_decisions"],
                        "tracking_end_error_mm": z["training_end_error_mm"],
                        "tracking_finish": z["training_finished_reference"],
                        "tracking_peak_mm": max(0.0, z["training_max_depth_mm"]),
                        "tracking_first_score": z["training_first_score"],
                        "tracking_first_err_mm": z["training_first_error_mm"],
                        "tracking_min_margin_deg": z["training_min_margin_deg"],
                        "stop": z["training_stop_reason"],
                        "full": z["full_period"],
                        "reached_returned": z["reached_and_returned"],
                        "historic_atg": z["historic_atg"],
                    }
                )
            )
    return result


def coverage(attempts, starts):
    seen = Counter((r["slot"], r["phase"], r["frame"]) for r in attempts)
    for slot, phase in sorted(
        {(s, p) for s, p, _ in starts}, key=lambda x: (int(x[0]), x[1])
    ):
        subset = [r for r in attempts if (r["slot"], r["phase"]) == (slot, phase)]
        keys = [k for k in starts if k[:2] == (slot, phase)]
        yield {
            "slot": slot,
            "phase": phase,
            "available": len(keys),
            "sampled": sum(seen[k] > 0 for k in keys),
            "attempts": len(subset),
            "decisions": sum(int(r["decisions"]) for r in subset),
            "failed": sum(r["failed"] == "True" for r in subset),
            "truncated": sum(r["truncated"] == "True" for r in subset),
            "finished_suffix": sum(r["finished_reference"] == "True" for r in subset),
            "strict40": sum(int(r["strict_ticks"]) >= 4 for r in subset),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--export", type=Path)
    a = p.parse_args()
    curve, attempts, starts = trace(a.run)
    native = evaluate(a.run)
    if a.export:
        check(len(curve) == 20 and len(native) == 50, "Only publish a complete pilot")
        save(a.export, "curve.csv", curve)
        save(a.export, "standing.csv", native)
        save(a.export, "coverage.csv", list(coverage(attempts, starts)))
    print(
        json.dumps(
            {
                "latest": curve[-1],
                "total_attempts": len(attempts),
                "panels": len(native) // 10,
                "proposal_scales": Counter(
                    k for row in curve for k in row["scales"].split("|") if k
                ),
            }
        )
    )


if __name__ == "__main__":
    main()
