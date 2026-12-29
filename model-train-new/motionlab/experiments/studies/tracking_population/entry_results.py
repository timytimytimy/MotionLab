"""Extract a small, repeatable report from the first-action and scale checks."""

import argparse
import json
import subprocess
from collections import defaultdict
from math import exp, sqrt
from pathlib import Path
from statistics import mean

from motionlab.infra.storage import digest

from .collect import check, evaluate, number, rows, save, trace
from .diagnostics import first_actions, paired
from .run import INPUTS, close


def load(path):
    return json.loads(path.read_text())


def compare_prefix(run, previous, working=False):
    first = run if working else run / "entry20"
    check(all(digest(Path(k)) == sha for k, sha in INPUTS.items()), "Inputs changed")
    for name in [
        "config.json",
        "qualification.csv",
        *(f"attempts-{i:06}.csv" for i in range(1, 21)),
    ]:
        check(
            digest(run / name) == digest(previous / name),
            "Baseline mismatch in " + name,
        )
    check(
        digest(first / "evaluation.csv") == digest(previous / "evaluation.csv"),
        "Different standing results",
    )
    start = load(first / "summary.json")
    check(
        start["verified"]
        and start["decisions"] == 40960
        and start["policy"] == load(run / "entry20" / "audit.json")["runs"][0]["stamp"],
        "Unaudited baseline",
    )
    return start


def archive(run, previous):
    """Keep the first report under entry20 before the writer publishes a new table."""
    import shutil

    active = run / ".active"
    check(not active.exists(), "Writer active")
    compare_prefix(run, previous, working=True)
    target = run / "entry20"
    check(
        all(
            not (target / f).exists()
            for f in ("curve.jsonl", "summary.json", "evaluation.csv")
        ),
        "Already archived",
    )
    for name in ("curve.jsonl", "summary.json"):
        shutil.copyfile(run / name, target / name)
        check(digest(run / name) == digest(target / name), "Incomplete first report")
    (run / "evaluation.csv").rename(target / "evaluation.csv")


def fixed_cases(panel):
    for step in sorted({r["step"] for r in panel}):
        current = [r for r in panel if r["step"] == step]
        check(len(current) == 10, "Missing paired case")
        limits = [
            r["zero_first_limit_ms"]
            for r in current
            if r["zero_first_limit_ms"] is not None
        ]
        yield number(
            {
                "step": step,
                **{
                    k: sum(r[k] for r in current)
                    for k in (
                        "zero_strict40",
                        "recruit_strict40",
                        "tracking_finish",
                        "reached_returned",
                        "recruit_reached_returned",
                        "historic_atg",
                    )
                },
                "limits_seen": len(limits),
                "first_limit_when_seen_ms": mean(limits) if limits else None,
                **{
                    k: mean(r[k] for r in current)
                    for k in (
                        "strict_valid_ticks",
                        "tracking_ms",
                        "tracking_reward_sum",
                        "tracking_peak_mm",
                        "tracking_first_score",
                        "tracking_min_margin_deg",
                    )
                },
            }
        )


def draw_stats(data):
    return number(
        {
            "step": int(data[0]["step"]),
            "count": len(data),
            **{
                k: sum(r[k] == "True" for r in data)
                for k in ("strict40", "strict80", "recovery40", "first_micro")
            },
            "with_knee_event": sum(bool(r["knee_first_ms"]) for r in data),
            "knees_back": sum(bool(r["knees_back_ms"]) for r in data),
            "max_valid_ms": max(int(r["valid_ms"]) for r in data),
            "min_mean_excitation": min(float(r["mean_excitation"]) for r in data),
            "max_mean_excitation": max(float(r["mean_excitation"]) for r in data),
            **{
                k: mean(float(r[k]) for r in data)
                for k in (
                    "mean_excitation",
                    "first_score",
                    "edge",
                    "rms_to_screen",
                    "peak40_deg",
                )
            },
        }
    )


def windows(curve, attempts):
    for start in range(0, len(curve), 20):
        block = curve[start : start + 20]
        batch = [x for x in attempts if start < int(x["step"]) <= start + 20]
        stands = [x for x in batch if x["frame"] == "0"]
        finished_late = [
            x for x in batch if x["frame"] != "0" and x["finished_reference"] == "True"
        ]
        check(
            len(stands) == sum(x["standing"] for x in block),
            "Incomplete standing sample",
        )
        wins = [x for x in stands if int(x["strict_ticks"]) >= 4]
        check(len(wins) == sum(row["strict40"] for row in block), "Unpaired counts")
        yield number(
            {
                "first": start + 1,
                "last": block[-1]["step"],
                **{
                    k: sum(x[k] for x in block)
                    for k in (
                        "decisions",
                        "physical_substeps",
                        "attempts",
                        "standing",
                        "strict40",
                        "tracking_finish",
                        "extra_decisions",
                        "accepted",
                        "rollout_s",
                        "update_s",
                    )
                },
                "strict80": sum(int(x["strict_ticks"]) >= 8 for x in stands),
                "max_valid_ms": max(int(x["strict_ticks"]) for x in stands) * 10,
                "passing_slots": len({x["slot"] for x in wins}),
                "standing_decisions": sum(int(x["decisions"]) for x in stands),
                "standing_after_failure": sum(
                    int(x["decisions"]) - 1 - int(x["strict_ticks"]) // 4
                    for x in stands
                    if x["first_strict_ms"]
                ),
                "midway_reference_end": len(finished_late),
                "midway_end_strict": sum(
                    not x["first_strict_ms"] for x in finished_late
                ),
                "midway_end_ascent": sum(x["phase"] == "ascent" for x in finished_late),
                "midway_end_early_exit": sum(
                    int(x["strict_ticks"]) < 4 for x in finished_late
                ),
                "standing_first_cut": sum(
                    x["truncated"] == "True" and int(x["ticks"]) == 4 for x in wins
                ),
                **{
                    k: mean(x[k] for x in block)
                    for k in ("mean_reward", "clip_fraction", "joint_kl")
                },
            }
        )


def paired_scores(attempts):
    """Keep the policy, start and first-action observation length fixed."""
    groups = defaultdict(list)
    for r in attempts:
        if r["frame"] == "0" and int(r["ticks"]) >= 4:
            groups[int(r["step"]), int(r["slot"])].append(r)
    for (step, slot), group in sorted(groups.items()):
        passed = [r for r in group if int(r["strict_ticks"]) >= 4]
        failed = [r for r in group if int(r["strict_ticks"]) < 4]
        first = [
            float(p["first_score"]) - float(f["first_score"])
            for p in passed
            for f in failed
        ]
        whole = [
            float(p["reward_sum"]) - float(f["reward_sum"])
            for p in passed
            for f in failed
            if p["truncated"] == f["truncated"] == "False"
        ]
        yield number(
            {
                "step": step,
                "slot": slot,
                "n": len(group),
                "strict40": len(passed),
                "strict80": sum(int(p["strict_ticks"]) >= 8 for p in passed),
                "first_pairs": len(first),
                "better_first": sum(d > 0 for d in first),
                "first_ties": sum(d == 0 for d in first),
                "mean_first_difference": mean(first) if first else None,
                "complete_pairs": len(whole),
                "higher_total": sum(d > 0 for d in whole),
                "mean_total_difference": mean(whole) if whole else None,
            }
        )


def knee_peaks(history):
    """Per subject, use the worse knee at each 2 ms sample before averaging subjects."""
    traces = defaultdict(dict)
    for row in history:
        ms = int(row["ms"])
        if not 0 < ms <= 40:
            continue
        trace = traces[row["slot"], row["initial"]]
        check(ms not in trace, "Duplicate knee sample")
        trace[ms] = min(float(row["left_deg"]), float(row["right_deg"]))
    check(
        traces and all(sorted(t) == list(range(2, 41, 2)) for t in traces.values()),
        "Missing knee substep",
    )
    return {key: max(0.0, -min(t.values())) for key, t in traces.items()}


def support_parts(held, support):
    """Reconstruct the logged tracking score, without changing the reward or the actions."""
    probes = {(r["initial"], r["slot"], r["probe"]): r for r in held}
    for r in support:
        key = (r["initial"], r["slot"])
        probe = r["probe"]
        check(probe in {"off", "screen"}, "Need the zero or screening command")
        action = probes[key + (probe,)]
        score = float(r["first_score"])
        check(abs(float(action["first_score"]) - score) < 1e-6, "Different first score")
        # Legal nonnegative commands. RMS(off - screen) gives RMS(screen).
        l1 = 354 * float(action["mean_excitation"])
        l2 = (
            sqrt(354) * float(probes[key + ("off",)]["rms_to_screen"])
            if probe == "screen"
            else 0.0
        )
        effort_term = 0.1 * exp(-0.05 * (l1 + l2))
        yield number(
            {
                **r,
                "first_effort_term": effort_term,
                "first_other_terms": score - effort_term,
            }
        )


def verified(run):
    history = [json.loads(s) for s in (run / "space.jsonl").read_text().splitlines()]
    check(
        [r["step"] for r in history if r["event"] == "checkpoint"]
        == list(range(1, 101)),
        "Missing or duplicated committed snapshot",
    )
    hashes = {r["step"]: r["sha256"] for r in history if r["event"] == "checkpoint"}
    hashes[0] = "seed-7"
    tables = defaultdict(list)
    counts = {"native_substeps": 0, "direct_substeps": 0, "seconds": 0}
    for sub, expected in (
        ("entry", [0]),
        ("entry20", [20]),
        ("more", [40, 60, 80, 100]),
    ):
        directory = run / sub
        items = load(directory / "audit.json")["runs"]
        check([item["step"] for item in items] == expected, "Mismatched audit steps")
        for item in items:
            step = item["step"]
            check(hashes[step] == item["stamp"], "Unexpected replay weights")
            for name, sha in item["records"].items():
                check(digest(directory / name) == sha, "Modified " + name)
            tables["commands"].extend(rows(directory / f"summary-{step}.csv"))
            history_rows = rows(directory / f"history-{step}.csv")
            peaks = knee_peaks(history_rows)
            closed = rows(directory / f"closed-{step}.csv")
            check(len(closed) == len(peaks) == 20, "Incomplete paired knee traces")
            for row in closed:
                value = peaks[row["slot"], row["initial"]]
                check(
                    value <= float(row["peak40_deg"]) + 1e-6,
                    "Contradictory joint margins",
                )
                row["peak_knee40_deg"] = value
            tables["closed"].extend(closed)
            # Publish aggregate knee traces only, no private states or commands.
            traces = defaultdict(list)
            for r in history_rows:
                if r["initial"] == "zero" and int(r["ms"]) <= 80:
                    traces[int(r["ms"])].append(
                        (float(r["left_deg"]) + float(r["right_deg"])) / 2
                    )
            for ms, v in sorted(traces.items()):
                tables["knee"].append(
                    number(
                        {
                            "step": step,
                            "ms": ms,
                            "n": len(v),
                            "mean_deg": mean(v),
                            "min_deg": min(v),
                            "max_deg": max(v),
                        }
                    )
                )
            counts["native_substeps"] += (
                item["closed_substeps"] + item["probe_substeps"]
            )
            counts["seconds"] += item["elapsed_s"]
    for step in (0, 40, 100):
        path = run / "noise" / f"draws-{step}.csv"
        info = load(path.with_suffix(".json"))
        check(
            info["stamp"] == hashes[step] and info["table"] == digest(path),
            "Different noise record",
        )
        sample = rows(path)
        check(
            len(sample) == len({(r["draw"], r["slot"]) for r in sample}) == 640,
            "Missing draws",
        )
        tables["noise"].append(draw_stats(sample))
        for k in ("native_substeps", "direct_substeps"):
            counts[k] += info[k]
        counts["seconds"] += info["elapsed_s"]
    support = run / "support" / "support.csv"
    info = load(support.with_suffix(".json"))
    check(info["table"] == digest(support), "Support table changed")
    tables["support"] = list(
        support_parts(rows(run / "entry20" / "held-20.csv"), rows(support))
    )
    for k in ("native_substeps", "direct_substeps"):
        counts[k] += info[k]
    counts["seconds"] += info["elapsed_s"]
    check(
        len(tables["closed"]) == 120
        and len(tables["commands"]) == 228
        and len(tables["knee"]) == 240
        and all(r["n"] == 10 for r in tables["knee"])
        and len(tables["support"]) == 40,
        "Incomplete audit",
    )
    return tables, counts


def transitions(before, after):
    """Keep the exact first crossing, including simultaneous limits and non-limit failures."""
    keys = ("slot", "frame", "phase")
    for old, new in zip(before, after, strict=True):
        check(all(old[k] == new[k] for k in keys), "Mismatched starting point")
        a, b = (10 * int(r["strict_ticks"]) for r in (old, new))
        yield {
            **{k: new[k] for k in keys},
            "initial_valid_ms": a,
            "trained_valid_ms": b,
            "change40": int(b >= 40) - int(a >= 40),
            "initial_cause": old["cause"],
            "initial_joint": old["simultaneous"],
            "trained_cause": new["cause"],
            "trained_joint": new["simultaneous"],
        }


def export(run, previous, out):
    prefix = compare_prefix(run, previous)
    summary = load(run / "summary.json")
    check(
        summary["verified"] and summary["resumed"] and summary["updates"] == 100,
        "Incomplete extension",
    )
    curve, episodes, _ = trace(run)
    standing = evaluate(run)
    check(
        len(curve) == 100
        and len(standing) == 210
        and sorted({r["step"] for r in standing}) == list(range(0, 101, 5)),
        "Incomplete training or panel",
    )
    check(
        all(
            summary[key] == sum(batch[key] for batch in curve)
            for key in ("physical_substeps", "decisions")
        ),
        "Incorrect execution budget",
    )
    first_curve = (run / "entry20" / "curve.jsonl").read_bytes()
    check(
        len(first_curve.splitlines()) == 20
        and (run / "curve.jsonl").read_bytes().startswith(first_curve),
        "Training prefix changed after resuming",
    )
    tables, cost = verified(run)
    tables["training"] = list(windows(curve, episodes))
    tables["signal"] = list(paired_scores(episodes))
    tables["standing"] = list(fixed_cases(standing))
    tables["cases"] = standing
    tables["stages"] = list(paired(run, run / "strict"))
    check(len(tables["stages"]) == 10, "Missing intermediate resets")
    tables["transitions"] = list(
        transitions(
            rows(run / "strict" / "strict-00.csv"),
            rows(run / "strict" / "strict-100.csv"),
        )
    )
    tables["first_actions"] = list(
        first_actions([r for r in episodes if int(r["ticks"]) >= 4])
    )
    phases = [load(run / "strict" / f"strict-{i:02}.json") for i in (0, 100)]
    tables["budget"] = [
        number(
            {
                "first20_s": prefix["wall_s"],
                "next80_s": summary["wall_s"],
                "training_s": prefix["wall_s"] + summary["wall_s"],
                "preparation_s": prefix["preparation_s"] + summary["preparation_s"],
                "stand_replay_s": sum(x["native_s"] for x in summary["evaluations"]),
                **{
                    k: summary[k]
                    for k in (
                        "updates",
                        "decisions",
                        "physical_substeps",
                        "rollout_s",
                        "update_s",
                    )
                },
                "diagnostic_substeps": cost["native_substeps"]
                + cost["direct_substeps"],
                "all_start_substeps": sum(r["physical_steps"] for r in phases),
                "all_start_replay_s": sum(r["elapsed_s"] for r in phases),
                "diagnostic_compute_s": cost["seconds"],
            }
        )
    ]
    out.mkdir(exist_ok=True)
    for name, values in tables.items():
        save(out, name + ".csv", values)
    return tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--previous", type=Path, default=Path("runs/experiments/81-BC"))
    p.add_argument(
        "--out", type=Path, default=Path(__file__).with_name("entry-results")
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--archive20", action="store_true")
    mode.add_argument("--close", action="store_true")
    opts = p.parse_args()
    if opts.archive20:
        archive(opts.run, opts.previous)
        return
    tables = export(opts.run, opts.previous, opts.out)
    print(tables["budget"], tables["standing"][-1], flush=True)
    if opts.close:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
        close(
            opts.run,
            revision,
            command="See motionlab/experiments/studies/tracking_population/ENTRY.md for fresh 20, archive, resume and independent audits.",
            expected_updates=100,
        )


if __name__ == "__main__":
    main()
