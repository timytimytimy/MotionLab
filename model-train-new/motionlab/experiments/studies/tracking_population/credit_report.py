"""Check realized budgets and publish numerical study 83 results only."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

from .collect import check, rows, save, number
from .run import REFERENCES


def read(path):
    return json.loads(path.read_text())


def first_ranking(group):
    """Same snapshot and reset, different real on-policy draws.

    These pairwise comparisons are descriptive. One draw can occur more than
    once. GAE is recorded before batch normalization on the training samples.
    """
    buckets = defaultdict(list)
    for r in group:
        buckets[r["step"], r["slot"], r["frame"]].append(r)
    n = wins = gae = boundary = ordered = matched = 0
    for bucket in buckets.values():
        ok = [r for r in bucket if int(r["strict_ticks"]) >= 4]
        fail = [r for r in bucket if int(r["strict_ticks"]) < 4]
        matched += bool(ok and fail)
        for a in ok:
            for b in fail:
                n += 1
                wins += float(a["first_score"]) > float(b["first_score"])
                higher = float(a["first_gae"]) > float(b["first_gae"])
                gae += higher
                if a["first_strict_ms"] == "50" and b["first_strict_ms"] == "40":
                    boundary += 1
                    ordered += higher
    return dict(
        mixed_resets=matched,
        pairs=n,
        higher_score=wins,
        higher_gae=gae,
        boundary_pairs=boundary,
        boundary_higher_gae=ordered,
    )


def trace(p, updates):
    history = [
        json.loads(line) for line in (p / "curve.jsonl").read_text().splitlines()
    ][:updates]
    check(len(history) == updates, "Wrong duration")
    samples = []
    for i, h in enumerate(history, 1):
        a = rows(p / f"attempts-{i:06}.csv")
        check(
            h["step"] == i
            and len(a) == h["attempts"]
            and sum(int(x["decisions"]) for x in a) == h["decisions"] == 2048
            and sum(int(x["ticks"]) * 5 for x in a) == h["physical_substeps"] == 40960,
            "Decision and physical budgets must match",
        )
        check(
            h["replay_error"] <= 0.005
            and len(h["expert_epochs"]) == 10
            and h["accepted"] == sum(v > 0 for v in h["scales"]),
            "Invalid PPO record",
        )
        check(
            abs(sum(float(x["reward_sum"]) for x in a) / 2048 - h["mean_reward"])
            < 1e-5,
            "Reward ledger mismatch",
        )
        samples.extend(a)
    return history, samples


def count(group):
    n = sum(int(r["decisions"]) for r in group)
    intact = sum(int(r["strict_ticks"]) // 4 for r in group)
    terminal = sum(bool(r["first_strict_ms"]) for r in group)
    post = sum(
        int(r["decisions"]) - 1 - int(r["strict_ticks"]) // 4
        for r in group
        if r["first_strict_ms"]
    )
    check(intact + terminal + post == n, "Prefix accounting mismatch")
    return dict(
        decisions=n, strict_whole=intact, first_breach=terminal, after_breach=post
    )


def collect(p, updates):
    cfg = read(p / "config.json")
    opt = cfg["options"]
    rec = read(p / f"credit-{updates}.json")
    check(
        cfg["dt_s"] == 0.002
        and cfg["decision_s"] == 0.04
        and opt["goal"]
        and opt["expert"] == "kinesis"
        and opt["epochs"] == 10,
        "Unexpected expert",
    )
    div = read(p / f"divergence-{updates}.json")
    check(
        all(g["checkpoint"] == div["current"] for g in rec["panels"]),
        "Unmatched KL report",
    )
    key = dict(arm=rec["arm"], seed=opt["seed"], rounds=updates)
    history, a = trace(p, updates)
    if "expert_kl" in opt:
        check(
            max(h["joint_kl"] for h in history) <= opt["expert_kl"] + 1e-8,
            "Guard violated",
        )
    if opt["training_stop"] == "prefix":
        check(count(a)["after_breach"] == 0, "A failed action had a successor")
    s = [r for r in a if r["frame"] == "0"]
    check(
        all(r["phase"] == "standing" for r in s)
        and len(s) == sum(h["standing"] for h in history),
        "Inconsistent start counts",
    )
    ledger = dict(
        **key,
        **count(a),
        starts=len(a),
        from_stand=len(s),
        stand40=sum(int(r["strict_ticks"]) >= 4 for r in s),
        stand80=sum(int(r["strict_ticks"]) >= 8 for r in s),
        stand_post=count(s)["after_breach"],
        stand_intact_ms=10 * mean(int(r["strict_ticks"]) for r in s),
        stand_pairs=first_ranking(s)["pairs"],
        **first_ranking(a),
        kl=mean(r["joint_kl"] for r in history),
        last_kl=div["joint_kl"],
        last_noise=div["noise_kl"],
        last_mean=div["mean_kl"],
        shared=history[-1]["lattice_share_after"],
        edge=mean(
            r["command_fraction_zero"] + r["command_fraction_one"] for r in history
        ),
        outside_clip=mean(r["clip_fraction"] for r in history),
        accepted=sum(r["accepted"] for r in history),
        policy_step_sum=sum(sum(r["scales"]) for r in history),
        critic_steps=sum(h.get("critic_epochs", h["epochs"]) for h in history),
        rollout_s=sum(r["rollout_s"] for r in history),
        update_s=sum(r["update_s"] for r in history),
        batch_wall_s=rec["training_s"],
        full_wall_s=rec["total_s"],
    )
    cases = read(Path(REFERENCES) / "catalogue.json")["records"]
    subject = {str(t["case"]["slot"]): t["case"]["subject"] for t in cases}
    panels = []
    individuals = []
    stages = []
    for group in rec["panels"]:
        activation = group["activation"]
        phase = rows(p / f"phase-{updates}-{activation}.csv")
        noisy = rows(p / f"draws-{updates}-{activation}.csv")
        ev = [
            r
            for r in read(p / f"eval-{updates:06}.json")["rows"]
            if r["activation"] == activation
        ]
        stand = [r for r in phase if r["frame"] == "0"]
        mid = [r for r in phase if r["frame"] != "0"]
        check(
            (len(noisy), len(stand), len(mid), len(ev)) == (640, 10, 997, 10),
            "Incomplete independent panel",
        )
        actual = {r["slot"]: int(r["strict_ticks"]) for r in stand}
        check(
            actual == {str(r["slot"]): r["valid_ticks"] for r in ev},
            "Standalone native standing mismatch",
        )
        for label, part in (("stand", stand), ("mid", mid)):
            for ms in (40, 80, 160, 400):
                check(
                    sum(int(r["strict_ticks"]) * 10 >= ms for r in part)
                    == group[label + str(ms)],
                    "Invalid strict count",
                )
        for ms in (40, 80):
            check(
                sum(r["strict" + str(ms)] == "True" for r in noisy)
                == group["noise" + str(ms)],
                "Invalid diagnostic count",
            )
        hits = Counter(r["simultaneous"] for r in stand if int(r["strict_ticks"]) < 4)
        paired = dict(key, activation=activation)
        for phase_name in sorted({r["phase"] for r in phase}):
            subset = [r for r in phase if r["phase"] == phase_name]
            stages.append(
                dict(
                    **paired,
                    phase=phase_name,
                    starts=len(subset),
                    intact_ms=sum(int(r["strict_ticks"]) * 10 for r in subset),
                    **{
                        "pass" + str(ms): sum(
                            int(r["strict_ticks"]) * 10 >= ms for r in subset
                        )
                        for ms in (40, 80, 160, 400)
                    },
                )
            )
        panels.append(
            number(
                dict(
                    **paired,
                    **{
                        k: v
                        for k, v in group.items()
                        if k.startswith(("stand", "mid", "noise"))
                    },
                    stand_mean_valid_ms=mean(x * 10 for x in actual.values()),
                    stand_first_limit_ms=mean(
                        r["first_limit_ms"]
                        for r in ev
                        if r["first_limit_ms"] is not None
                    )
                    if any(r["first_limit_ms"] is not None for r in ev)
                    else None,
                    stand_max_ms=max(actual.values()) * 10,
                    stand_mean_fail_window_deg=mean(
                        r["max_excess_deg"] or 0 for r in ev
                    ),
                    both_knees_first=hits["knee_angle_r|knee_angle_l"],
                    full_return=sum(r["reached_and_returned"] for r in ev),
                    historic_atg=sum(r["historic_atg"] for r in ev),
                    mid_total_ms=10 * sum(int(r["strict_ticks"]) for r in mid),
                    mid_peak_ms=10 * max(int(r["strict_ticks"]) for r in mid),
                    evaluation_s=group["elapsed_s"],
                )
            )
        )
        for r in ev:
            lab = str(r["slot"])
            mids = [x for x in mid if x["slot"] == lab]
            individuals.append(
                number(
                    dict(
                        **paired,
                        slot=int(lab),
                        subject=subject[lab],
                        reference_mm=r["reference_mm"],
                        valid_ms=10 * actual[lab],
                        first_limit_ms=r["first_limit_ms"],
                        failure=r["simultaneous"] or r["failure"],
                        reached_returned=r["reached_and_returned"],
                        mid_n=len(mids),
                        mid40=sum(int(t["strict_ticks"]) >= 4 for t in mids),
                        mid80=sum(int(t["strict_ticks"]) >= 8 for t in mids),
                        noise40=sum(
                            t["strict40"] == "True" for t in noisy if t["slot"] == lab
                        ),
                    )
                )
            )
    curve = []
    for h in history:
        row = {
            k: h[k]
            for k in (
                "step",
                "standing",
                "strict40",
                "mean_reward",
                "accepted",
                "joint_kl",
                "clip_fraction",
                "lattice_share_after",
                "value_after",
            )
        }
        curve.append(number(dict(**key, **row)))
    return {
        "training": [number(ledger)],
        "panels": panels,
        "slots": individuals,
        "stages": stages,
        "curve": curve,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--updates", type=int, default=20)
    opt = ap.parse_args()
    data = defaultdict(list)
    for p in opt.runs:
        for k, v in collect(p, opt.updates).items():
            data[k].extend(v)
    opt.out.mkdir(exist_ok=True, parents=True)
    for k, v in data.items():
        save(opt.out, k + ".csv", v)


if __name__ == "__main__":
    main()
