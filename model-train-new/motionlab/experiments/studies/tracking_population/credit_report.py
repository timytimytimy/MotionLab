"""Check realized budgets and publish numerical study 83 results only."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from statistics import mean, median

from .collect import check, rows, save, number
from .run import REFERENCES


def read(path):
    return json.loads(path.read_text())


# Audit the resolved settings, independently of the launcher's CLI switches.
FULL_SETTINGS = {
    "prefix": ("training_stop", "prefix"),
    "progress": ("training_score", "progress"),
    "gamma": ("gamma", 0.90),
    "recruit": ("reset_activation", "recruit"),
    "shared": ("expert_shared", 0.5),
    "rms": ("expert_rms", 0.20),
    "guard": ("expert_kl", 0.03),
    "mirror": ("mirror_weight", 0.10),
}


def check_settings(arm, record, baseline):
    """Permit precisely the planned changes, including for negative results."""
    base = baseline["options"]
    expected = dict(base)
    for name, (field, value) in FULL_SETTINGS.items():
        if arm not in {"base", "without-" + name}:
            expected[field] = value
    if arm in {"fixed", "combined"}:
        expected["fixed_exploration_basis"] = True
    if arm in {"continuous", "combined"}:
        expected["training_score"] = "continuous"
    if arm in {"onset", "combined"}:
        expected["onset_severity"] = True
    check(
        arm in {"base", "full", "fixed", "continuous", "onset", "combined"}
        or arm in {"without-" + name for name in FULL_SETTINGS},
        "Unregistered group",
    )
    check(record == dict(baseline, options=expected), f"Unpaired settings in {arm}")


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


def failed_standing(group):
    """Compare failed one-action starts only, never a longer attempt's peak.

    The events are reported in 10 ms bins. The 40 ms worst joint margin
    is descriptive only, never a reward or an additional control signal.
    """
    bins = defaultdict(list)
    for r in group:
        if (
            r["frame"] == "0"
            and r["ticks"] == "4"
            and r["strict_first_limit"] == "True"
            and int(r["strict_ticks"]) < 4
        ):
            bins[r["step"], r["slot"]].append(
                (
                    int(r["strict_ticks"]),
                    float(r["min_margin_deg"]),
                    float(r["first_score"]),
                    float(r["first_gae"]),
                )
            )
    n = mixed = score = gae = both = favorable = 0
    for attempts in bins.values():
        mixed += len({r[0] for r in attempts}) > 1
        for later, earlier in combinations(attempts, 2):
            if later[0] == earlier[0]:
                continue
            if later[0] < earlier[0]:
                later, earlier = earlier, later
            n += 1
            score += later[2] > earlier[2]
            gae += later[3] > earlier[3]
            if later[1] > earlier[1]:
                both += 1
                favorable += later[3] > earlier[3]
    return dict(
        start_buckets=len(bins),
        mixed_buckets=mixed,
        failed_pairs=n,
        later_higher_score=score,
        later_higher_gae=gae,
        later_milder_pairs=both,
        later_milder_higher_gae=favorable,
    )


def knee_checks(draws):
    """The diagnostic alone follows each standing draw for two full commands.

    The minimum of left/right knee flexion is negative in extension beyond
    neutral. Report the measured value at 40 ms separately from the first
    crossing and recovery. Do not impute a recovery beyond the 80 ms window.
    """
    early = [r for r in draws if r["knee_first_ms"] and int(r["knee_first_ms"]) <= 40]
    extension = [max(0.0, -float(r["knee40_min_deg"])) for r in draws]
    return dict(
        draws=len(draws),
        knee_by_40=len(early),
        knee_at_first_limit=sum(
            r["knee_first_ms"] == r["first_limit_ms"] for r in early
        ),
        both_back_by_80=sum(bool(r["knees_back_ms"]) for r in early),
        recovered_40=sum(r["recovery40"] == "True" for r in draws),
        over_at_40=sum(d > 0 for d in extension),
        extension_min_deg=min(extension),
        extension_median_deg=median(extension),
        extension_max_deg=max(extension),
        actuator_10_ms_mean_nm=mean(float(r["mean_actuator10_nm"]) for r in draws),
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


def compare(p, anchor, updates):
    """Use identical body, demonstration, phase and reset times for each pair."""
    cfg = read(p / "config.json")
    prior = read(anchor / "config.json")
    for field in ("library", "donor", "recipe", "dt_s", "decision_s", "markers"):
        check(cfg[field] == prior[field], "Different reference or body")
    check(
        cfg["options"]["seed"] == prior["options"]["seed"]
        and (p / "qualification.csv").read_bytes()
        == (anchor / "qualification.csv").read_bytes(),
        "Different seeds or initial states",
    )
    key = dict(
        arm=read(p / f"credit-{updates}.json")["arm"],
        against=read(anchor / f"credit-{updates}.json")["arm"],
        seed=cfg["options"]["seed"],
        rounds=updates,
    )
    # Extra studies differ only in reward or which *later* parameter updates
    # affect the Lattice projection. Their first untrained rollout is identical.
    if key["against"] == "full" and key["arm"] in {
        "fixed",
        "continuous",
        "onset",
        "combined",
        "without-guard",
        "without-mirror",
        "without-gamma",
    }:

        def physical(folder):
            return [
                {
                    k: v
                    for k, v in sample.items()
                    if k not in {"first_gae", "first_score", "last_score", "reward_sum"}
                }
                for sample in rows(folder / "attempts-000001.csv")
            ]

        check(
            physical(p) == physical(anchor), "Unmatched first batch before actor update"
        )
    for activation in ("zero", "recruit"):

        def panel(path):
            return {
                (r["slot"], r["phase"], r["frame"]): int(r["strict_ticks"]) * 10
                for r in rows(path / f"phase-{updates}-{activation}.csv")
                if r["frame"] != "0"
            }

        a, b = panel(p), panel(anchor)
        check(len(a) == 997 and a.keys() == b.keys(), "Unpaired frames")
        for duration in (40, 80, 160):
            now = {k for k, t in a.items() if t >= duration}
            was = {k for k, t in b.items() if t >= duration}
            yield dict(
                **key,
                activation=activation,
                threshold_ms=duration,
                starts=len(a),
                retained=len(now & was),
                gained=len(now - was),
                lost=len(was - now),
                neither=len(a) - len(now | was),
            )


def collect(p, updates):
    cfg = read(p / "config.json")
    opt = cfg["options"]
    rec = read(p / f"credit-{updates}.json")
    check(
        cfg["dt_s"] == 0.002
        and opt["control_ms"] == 40
        and opt["device"] == "native"
        and not opt["adaptive"]
        and opt["match"]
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
    knees = []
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
            (len(noisy), len(stand), len(mid), len(ev)) == (640, 10, 997, 10)
            and len({(r["slot"], r["draw"]) for r in noisy}) == 640
            and all(r["split"] == "train" and r["with_goal"] for r in ev),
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
        knees.append(number(dict(**paired, **knee_checks(noisy))))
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
                    draw40_peak_deg=mean(float(r["peak40_deg"]) for r in noisy),
                    draw40_muscle_mean=mean(float(r["mean_excitation"]) for r in noisy),
                    draw40_knee_deg=mean(float(r["mean_knee40"]) for r in noisy),
                    draw40_scalar_max_deg=max(
                        float(r["scalar_knee_delta_deg"])
                        for r in noisy
                        if r["scalar_knee_delta_deg"]
                    ),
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
    checkpoints = []
    milestones = [0, *range(5, updates, 5), updates]
    for step in milestones:
        records = read(p / f"eval-{step:06}.json")["rows"]
        for name in ("zero", "recruit"):
            subset = [r for r in records if r["activation"] == name]
            check(
                len(subset) == 10 and len({r["slot"] for r in subset}) == 10,
                "Missing standing checks",
            )
            # First violation is located at the 2 ms sample for limits,
            # otherwise at the 10 ms check. Cap each case at one control period.
            times = [min(40, r["first_limit_ms"] or 10 * r["ticks"]) for r in subset]
            checkpoints.append(
                number(
                    dict(
                        **key,
                        step=step,
                        activation=name,
                        first_event_capped_ms=mean(times),
                        stand40=sum(r["strict40"] for r in subset),
                        stand80=sum(r["valid_ticks"] >= 8 for r in subset),
                        full_return=sum(r["reached_and_returned"] for r in subset),
                    )
                )
            )
    first = [r for r in a if r["step"] == "1"]
    return {
        "training": [number(ledger)],
        "first_batch": [
            dict(
                **key,
                attempts=len(first),
                **first_ranking(first),
                **failed_standing(first),
            )
        ],
        "checkpoints": checkpoints,
        "standing_credit": [dict(**key, **failed_standing(s))],
        "panels": panels,
        "knees": knees,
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
    groups = {}
    for p in opt.runs:
        current = collect(p, opt.updates)
        row = current["training"][0]
        group = groups.setdefault(row["seed"], {})
        check(row["arm"] not in group, "Duplicate arm and seed")
        group[row["arm"]] = p
        for step in (0, opt.updates):
            file = p / f"response-{step}.csv"
            if not step and not file.exists():
                continue
            response = rows(file)
            check(
                len(response) == 2
                and {r["activation"] for r in response} == {"zero", "recruit"}
                and all(int(r["rows"]) == 1007 for r in response),
                "Missing response evidence",
            )
            for item in response:
                data["response"].append(
                    dict(
                        seed=row["seed"],
                        arm=row["arm"] if step else "initial",
                        rounds=step,
                        **item,
                    )
                )
        for k, v in current.items():
            data[k].extend(v)
    for group in groups.values():
        if "base" in group:
            baseline = read(group["base"] / "config.json")
            for arm, p in group.items():
                settings = read(p / "config.json")
                check_settings(arm, settings, baseline)
                header = read(p / f"credit-{opt.updates}.json")
                opts = settings["options"]
                data["settings"].append(
                    dict(
                        arm=arm,
                        seed=opts["seed"],
                        rounds=opt.updates,
                        revision=header["revision"],
                        **{
                            k: opts.get(k)
                            for k in (
                                "training_stop",
                                "training_score",
                                "gamma",
                                "reset_activation",
                                "expert_shared",
                                "expert_rms",
                                "expert_kl",
                                "mirror_weight",
                                "fixed_exploration_basis",
                                "onset_severity",
                            )
                        },
                    )
                )
        for anchor in ("base", "full"):
            if anchor in group:
                for arm, p in group.items():
                    if arm != anchor:
                        data["paired"].extend(compare(p, group[anchor], opt.updates))
    opt.out.mkdir(exist_ok=True, parents=True)
    for k, v in data.items():
        save(opt.out, k + ".csv", v)


if __name__ == "__main__":
    main()
