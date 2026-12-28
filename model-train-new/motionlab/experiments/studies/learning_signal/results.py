"""Rebuild aggregate evidence from retained logs, even after candidate deletion."""

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean, pstdev

BASE = [
    "s56-focus",
    "s56-mix",
    "s56b-value",
    "s56b-forecast",
    "s56b-zero",
    "s56b-pair-return",
    "s56b-value-mix",
    "s56n-smooth",
    "s56n-synergy",
]
REPEAT = [
    f"s56r-{seed}-{arm}"
    for seed in (19, 42)
    for arm in ("focus", "mix", "value", "forecast")
]
COVER = [
    f"s56c-{seed}-{arm}"
    for seed in (7, 19, 42)
    for arm in ("focus", "unguarded", "mix")
]


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def number(field):
    return float(field) if field else None


def load(path):
    return json.loads(path.read_text())


def table(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(
            {k: round(v, 7) if isinstance(v, float) else v for k, v in r.items()}
            for r in rows
        )


def clean(rows):
    assert all(float(r["sigma"]) == 0 and int(r["feedback"]) for r in rows)
    assert len({r["case"] for r in rows}) == len(rows)
    return {r["case"] for r in rows if int(r["success"])}


def fixed(path, target):
    for name in (
        "independent0",
        "independent160",
        "independent720",
        "modes0",
        "modes160",
        "modes720",
    ):
        all_rows = read(path / "fixed" / (name + ".csv"))
        q = [r for r in all_rows if r["case"] == target]
        assert len(q) == 192 and len(all_rows) == 1536

        def values(k, q=q):
            return [float(r[k]) for r in q if r[k]]

        yield dict(
            noise=name,
            hits=int(sum(values("hit"))),
            attempts=len(q),
            all_hits=sum(int(float(r["hit"])) for r in all_rows),
            actual_rms=fmean(values("rms")),
            lag1=fmean(values("lag")),
            measured_1800ms=len(values("hip")),
            **{
                k + "_sd": pstdev(values(k))
                for k in ("hip", "knee", "ankle", "drop", "speed", "peak_ms")
            },
            **{
                "seed" + str(s): sum(
                    int(float(r["hit"])) for r in q if int(r["seed"]) == s
                )
                for s in (7, 19, 42)
            },
        )


def report(path, out, arms, partial=False):
    if not __debug__:
        raise RuntimeError("Evidence checks must not be disabled")
    base = read(path / "base548.csv")
    ids = [r["case"] for r in base]
    retained = clean(base[:256])
    assert len(base) == 548 and len(retained) == 94 and not clean(base[256:])
    teacher = {r["case"] for r in base if int(r["trained"])}
    assert len(teacher) == 68 and teacher <= retained
    target = load(path / "s56-focus/config.json")["objective"]["target"]
    assert target not in retained
    out.mkdir(parents=True, exist_ok=True)
    table(out / "study56-exploration.csv", list(fixed(path, target)))
    summaries, curves, stages, diffs = [], [], [], []
    specs = set()
    for a in arms:
        d = path / a
        if partial and not (d / "audit.json").exists():
            continue
        config = load(d / "config.json")
        summary = load(d / "summary.json")
        pane = read(d / "evaluation.csv")
        specs.add(
            tuple(
                str(config[k])
                for k in (
                    "student",
                    "cohort",
                    "pairs",
                    "updates",
                    "epochs",
                    "sigma",
                    "error",
                    "goal",
                    "period",
                    "block",
                    "max_kl",
                    "lr",
                    "layerwise",
                    "acceleration",
                    "trainable",
                    "mujoco",
                    "torch",
                    "recover_limits",
                )
            )
        )
        assert len(specs) == 1 and config["error"] == 0 and not config["recover_limits"]
        assert [r["case"] for r in pane] == ids
        expected_seed = int(a.split("-")[1]) if a in REPEAT + COVER else 7
        assert config["seed"] == expected_seed
        allowed = (
            (retained | {target})
            if a in COVER
            else set(load(path / "s56-focus/config.json")["cases"])
        )
        assert len(config["cases"]) == len(allowed) and set(config["cases"]) == allowed
        assert allowed.issubset(set(ids[:256]))
        assert config["objective"]["target"] == target and config["pairs"] == 256
        assert (
            config["sigma"] == 0.0006 and config["block"] == 4 and config["goal"] == 400
        )
        assert config["epochs"] == 2 and config["max_kl"] == 0.025
        assert config["objective"]["scope"] == (
            "mix" if a.endswith("-mix") else "focus"
        )
        assert bool(config["objective"]["anchor_weight"]) == ("unguarded" not in a)
        passed = clean(pane)
        kept = passed & retained
        new = passed - retained
        digest = load(d / "audit.json")
        assert digest["sha256"] == summary["policy"]
        assert len(passed) == digest["hits"] and len(kept) == digest["retained"]
        rows = list(map(json.loads, (d / "curve.jsonl").read_text().splitlines()))
        assert len(rows) == 16 and summary["episodes"] == 8192
        assert summary["scheduled_ticks"] == 8192 * 461
        for i, r in enumerate(rows):
            names = [config["cases"][x] for x in r["condition_ids"]]
            assert r["target_n"] == 64 and [
                j for j, k in enumerate(names) if k == target
            ] == list(range(0, 256, 8))
            assert set(names) == set(config["cases"])
            assert (
                sum(
                    n for k, n in zip(names, r["pair_hits"], strict=True) if k == target
                )
                == r["target_hits"]
            )
            assert r["update"] == i + 1 and r["kl"] <= config["max_kl"] + 1e-6
            data = {
                k: r.get(k)
                for k in (
                    "update",
                    "target_n",
                    "target_hits",
                    "target_valid",
                    "target_peak",
                    "target_return",
                    "hits",
                    "valid_ticks",
                    "physical_ticks",
                    "loss",
                    "kl",
                    "epochs_accepted",
                    "command_rms",
                    "value_ev",
                    "value_rmse",
                    "value_target_rmse",
                    "critic_before",
                    "critic_after",
                    "aux_before",
                    "aux_after",
                    "rollout_s",
                    "update_s",
                )
            }
            curves.append(dict(name=a, seed=config["seed"], **data))
            for phase, (n, dl, adv) in r["log_probability"].items():
                stages.append(
                    {
                        "name": a,
                        "seed": config["seed"],
                        "update": i + 1,
                        "phase": phase,
                        "n": n,
                        "log_ratio": dl,
                        "advantage": adv,
                    }
                )
        ck = {}
        for step, tag in ((4, "step4"), (8, "step8"), (16, "policy")):
            check = read(d / ("control-" + tag + ".csv"))
            assert len(check) == 8 and {r["case"] for r in check} == set(
                load(path / "s56-focus/config.json")["cases"]
            )
            q = next(r for r in check if r["case"] == target)
            audit = d / ("retention-" + tag + ".csv")
            early = (
                pane[:256] if step == 16 else (read(audit) if audit.exists() else None)
            )
            if early is not None:
                assert [r["case"] for r in early] == ids[:256]
                wins = clean(early)
                if step != 16:
                    audit_early = load(d / ("audit-" + tag + ".json"))
                    assert (
                        len(wins) == audit_early["hits"]
                        and len(retained & wins) == audit_early["retained"]
                    )
                assert clean(check) == wins & {r["case"] for r in check}
                ck[f"old{step}"] = len(retained & wins)
                ck[f"all{step}"] = len(wins)
                ck[f"demo{step}"] = len(teacher & wins)
            else:
                if not partial:
                    raise ValueError("Missing intermediate retention " + str(audit))
                ck[f"old{step}"] = ck[f"all{step}"] = ck[f"demo{step}"] = None
            ck[f"target{step}"] = int(q["success"])
        for before, after in zip(base, pane, strict=True):
            if before["success"] != after["success"] or after["case"] == target:
                diffs.append(
                    {
                        "name": a,
                        "case_id": after["case"],
                        "before": before["success"],
                        "after": after["success"],
                        "reason": after["first_failure"],
                        "prefix": after["uninterrupted_ticks"],
                        "depth_mm": float(after["physical_prefix_peak_mm"]),
                        "knee_deg": number(after["knee_return_deg"]),
                        "joint_excess_deg": float(after["independent_excess_deg"]),
                    }
                )

        def count(lo, hi, passed=passed):
            return len(set(ids[lo:hi]) & passed)

        coverage = "protective_cohort" in config["objective"]
        first = (d / "config.json").stat().st_mtime
        completed = [
            (d / f).stat().st_mtime
            for f in ("evaluation.csv", "retention-step4.csv", "retention-step8.csv")
            if (d / f).is_file()
        ]
        if not partial and len(completed) != 3:
            raise ValueError(a)
        summaries.append(
            dict(
                name=a,
                seed=config["seed"],
                training_cases=len(config["cases"]),
                exposure=1024,
                train_hits=sum(r["target_hits"] for r in rows),
                first4=sum(r["target_hits"] for r in rows[:4]),
                last4=sum(r["target_hits"] for r in rows[-4:]),
                **ck,
                lost=len(retained - kept),
                added_inner=len(new & set(ids[:256])),
                broad256=count(256, 512),
                dev16=count(512, 528),
                new_width4=count(528, 532),
                both_new16=count(532, 548),
                prefix=int(q["uninterrupted_ticks"]),
                depth=float(q["physical_prefix_peak_mm"]),
                knee_deg=number(q["knee_return_deg"]),
                joint_excess_deg=float(q["independent_excess_deg"]),
                failure=q["first_failure"],
                init_cosine=rows[0]["direction"]["cosine"]
                if a not in ("s56n-smooth", "s56n-synergy")
                else None,
                protected_covered=(94 if coverage else 3)
                if config["objective"]["anchor_weight"]
                else 0,
                accepted=summary["epochs_accepted"],
                useful_decisions=summary["useful_decisions"],
                ticks=summary["physical_ticks"],
                scheduled_ticks=summary["scheduled_ticks"],
                setup_s=config["setup_s"],
                rollout_diagnostics_s=summary["rollout_s"],
                update_diagnostics_s=summary["update_s"],
                train_s=summary["wall_s"],
                attempts_per_min=60 * summary["episodes"] / summary["wall_s"],
                panel_ready_s=round(completed[0] - first),
                all_ready_s=round(max(completed) - first)
                if len(completed) == 3
                else None,
                native548_s=digest["seconds"],
                sha256=summary["policy"],
            )
        )
    for name, rows in (
        ("arms", summaries),
        ("curves", curves),
        ("changes", diffs),
        ("probability", stages),
    ):
        table(out / f"study56-{name}.csv", rows)
    print(f"{len(summaries)} final panels / {len(curves)} training rounds")
    return summaries


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    report(a.data, a.out, BASE + REPEAT + COVER, a.partial)
