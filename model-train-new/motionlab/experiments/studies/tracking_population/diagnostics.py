"""Read-only checks for reference motion and exactly matched, noise-free resets."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from motionlab.data.clip_store import catalogue, load_record
from motionlab.infra.storage import digest

from .collect import check, number, rows, save, trace


def first_actions(attempts):
    """Compare noisy first actions only within an identical reset and policy.

    The attempt log stores the first failing 10 ms window, not the first 2 ms
    crossing. Equal window counts need not imply identical dynamics.
    """
    groups = defaultdict(list)
    for r in attempts:
        # Each credited action in this pilot lasted all four ticks. If this
        # changes, avoid ranking scores computed against different target times.
        check(int(r["ticks"]) >= 4, "Partial first action")
        key = r["phase"], r["step"], r["slot"], r["frame"]
        groups[key].append((min(4, int(r["strict_ticks"])), float(r["first_score"])))
    for phase in sorted({k[0] for k in groups}):
        repeated = different = boundary = pairs = ordered = tied = ranked = 0
        for key, observations in groups.items():
            if key[0] != phase or len(observations) < 2:
                continue
            repeated += 1
            ticks = [t for t, _ in observations]
            different += min(ticks) != max(ticks)
            boundary += min(ticks) < 4 and max(ticks) == 4
            for (a, x), (b, y) in combinations(observations, 2):
                pairs += 1
                if a == b:
                    continue
                ranked += 1
                ordered += (a - b) * (x - y) > 0
                tied += x == y
        yield {
            "phase": phase,
            "repeated_groups": repeated,
            "different_windows": different,
            "mixed_pass40": boundary,
            "pairs": pairs,
            "different_pairs": ranked,
            "higher_score_longer": ordered,
            "score_ties": tied,
        }


def static_scores(root, config):
    """Score hypothetical unchanged marker positions; no dynamic simulation."""
    check(
        digest(root / "catalogue.json") == config["library"], "Different reference set"
    )
    references = [load_record(root, r) for r in catalogue(root)]
    check(len(references) == 10, "Expected 10 approved clips")
    for ms in range(40, 1001, 40):
        i = ms // 2
        depth = np.array([r["depth_mm"][i] for r in references])
        delta = np.stack([r["points_m"][i] - r["points_m"][0] for r in references])
        vel = np.stack([r["velocity_mps"][i] for r in references])
        motion = np.linalg.norm(delta, axis=-1).max(1) * 1000
        pos = 0.6 * np.exp(-200 * (delta**2).mean((1, 2)))
        speed = 0.2 * np.exp(-5 * (vel**2).mean((1, 2)))
        yield number(
            {
                "ms": ms,
                "depth_mm": depth.mean(),
                "max_point_mean_mm": motion.mean(),
                "max_point_worst_mm": motion.max(),
                "still_position": pos.mean(),
                "still_velocity": speed.mean(),
                "still_subtotal": (pos + speed).mean(),
                "above150": int((motion > 150).sum()),
            }
        )


def paired(run, out):
    base = None
    log = [json.loads(line) for line in (run / "space.jsonl").read_text().splitlines()]
    snapshots = {r["step"]: r["sha256"] for r in log if r["event"] == "checkpoint"}
    snapshots[0] = "seed-7"

    def key(r):
        return r["slot"], r["frame"], r["phase"]

    expected_keys = {
        (r["slot"], r["step"], r["phase"])
        for r in rows(run / "qualification.csv")
        if r["passed"] == "True"
    }
    for table in sorted(out.glob("strict-*.csv")):
        info = json.loads(table.with_suffix(".json").read_text())
        step = info["step"]
        data = rows(table)
        check(info["checkpoint"] == snapshots[step], "Unexpected model")
        check(
            5 * sum(int(r["ticks"]) for r in data) == info["physical_steps"],
            "Incomplete physics",
        )
        used = {
            key(row)
            for i in range(1, step + 1)
            for row in rows(run / f"attempts-{i:06}.csv")
        }
        check(
            digest(table) == info["table"]
            and len(data) == len(expected_keys) == 1007
            and set(map(key, data)) == expected_keys
            and table.name == f"strict-{step:02}.csv",
            "Partial or mismatched stage table",
        )
        check(
            all(r["truncated"] == "False" and int(r["step"]) == step for r in data),
            "Truncated replay",
        )
        if step == 0:
            base = data

        check(
            base is not None and list(map(key, base)) == list(map(key, data)),
            "Non-matching resets",
        )
        panel = json.loads((run / f"eval-{step:06}.json").read_text())
        expected = {
            str(r["slot"]): r for r in panel["rows"] if r["activation"] == "zero"
        }
        for r in data:
            if r["frame"] == "0":
                a = expected[r["slot"]]
                check(
                    int(r["strict_ticks"]) == a["valid_ticks"]
                    and r["first_limit_ms"] == str(a["first_limit_ms"] or ""),
                    "Different strict start",
                )
        for phase in ("standing", "descent", "braking", "bottom", "ascent"):
            group = [r for r in data if r["phase"] == phase]
            ticks = np.array([int(r["strict_ticks"]) for r in group])
            old = np.array(
                [int(r["strict_ticks"]) for r in base if r["phase"] == phase]
            )
            causes = Counter(r["cause"] for r in group)
            seen = np.array([key(r) in used for r in group])
            yield {
                "step": step,
                "phase": phase,
                "N": len(group),
                "drawn_as_start": int(seen.sum()),
                "passed40": int(sum(ticks >= 4)),
                "gained40": int(sum((old < 4) & (ticks >= 4))),
                "lost40": int(sum((old >= 4) & (ticks < 4))),
                "gained40_drawn": int(sum((old < 4) & (ticks >= 4) & seen)),
                "lost40_drawn": int(sum((old >= 4) & (ticks < 4) & seen)),
                "passed80": int(sum(ticks >= 8)),
                "gained80": int(sum((old < 8) & (ticks >= 8))),
                "lost80": int(sum((old >= 8) & (ticks < 8))),
                "passed160": int(sum(ticks >= 16)),
                "longer": int(sum(ticks > old)),
                "shorter": int(sum(ticks < old)),
                "total_valid_ms": int(ticks.sum()) * 10,
                "largest_gain_ms": max(0, int((ticks - old).max()) * 10),
                "max_valid_ms": int(ticks.max() * 10),
                "first_limit": causes["limit"],
                "first_support": causes["support"],
                "first_contact": causes["contact"],
                "first_balance": causes["balance"],
                "completed": causes["end"],
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("stages", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--partial", action="store_true", help="Inspect an ongoing pilot")
    p.add_argument(
        "--library", type=Path, default=Path("runs/teacher-balanced-pilot-10")
    )
    opt = p.parse_args()
    config = json.loads((opt.run / "config.json").read_text())
    stages = list(paired(opt.run, opt.stages))
    curve, attempts, _ = trace(opt.run)
    if not opt.partial:
        check(
            len(curve) == 20
            and Counter(r["step"] for r in stages) == {0: 5, 10: 5, 20: 5},
            "Only export a complete comparison",
        )
    actions = list(first_actions(attempts))
    save(opt.out, "stationary.csv", list(static_scores(opt.library, config)))
    save(opt.out, "stages.csv", stages)
    save(opt.out, "first-actions.csv", actions)
