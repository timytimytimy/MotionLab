"""Audit paired forecast / PPO trials, keeping training seeds and noise streams separate."""

import argparse
from pathlib import Path

import numpy as np

from motionlab.evaluation.replay import write_csv
from motionlab.experiments.studies._shared.comparisons import (
    HELD,
    PALETTE,
    complete,
    layout,
    recovery,
    table,
)
from motionlab.experiments.studies.deep_squat.deep_summary import training_log


def paired(rows, expected):
    """Require one result per stream and condition, with disjoint test rounds."""
    keys = {}
    streams = {}
    for row in rows:
        batch = row["batch"]
        seed = int(row["noise_seed"])
        key = (int(row["predictive"]), int(row["ppo_seed"]))
        group = keys.setdefault(batch, {}).setdefault(key, set())
        if seed in group or streams.setdefault(seed, batch) != batch:
            raise ValueError("Duplicate execution stream or reused test data")
        group.add(seed)
    for cases in keys.values():
        if set(cases) != expected or len({frozenset(x) for x in cases.values()}) != 1:
            raise ValueError("Unpaired evaluation")
    if not keys:
        raise ValueError("No tests")
    return keys


def compare(root, seeds):
    old, new = root / "rl", root / "rlforecast"
    steps = []
    specs = set()
    weights = [set(), set()]
    for flag, folder in enumerate((old, new)):
        for seed in seeds:
            cfg, events = training_log(folder, seed, "window-scalar")
            weights[flag].add(cfg["weights"])
            specs.add(
                tuple(
                    sorted(
                        (k, v)
                        for k, v in cfg.items()
                        if k not in ("weights", "seed", "initial_peak_mm", "threads")
                    )
                )
            )
            steps.extend({"predictive": flag, **e} for e in events)
    if len(specs) != 1 or any(len(w) != 1 for w in weights) or weights[0] & weights[1]:
        raise ValueError("Expected two different warm starts and the same PPO settings")
    rows = []

    def add(path, flag, batch, baseline, *, only=None):
        for r in table(path):
            if only is not None and r["group"] != only:
                continue
            if float(r["motor_noise"]) != 0.0015:
                continue
            if "baseline" in r:
                if int(r["baseline"]) != baseline or r["weights"] != "policy":
                    raise ValueError("Expected the final policy or its frozen body")
            elif (
                not baseline
                or r["network"] not in weights[flag]
                or r["precision"] != "float32"
            ):
                raise ValueError("Wrong warm-start network")
            seed = 0 if baseline else int(r["group"].split("-")[0])
            if not baseline and (
                r["group"] != f"{seed}-window-scalar" or seed not in seeds
            ):
                raise ValueError("Unexpected PPO variant")
            rows.append(
                {
                    "batch": batch,
                    "predictive": flag,
                    "ppo_seed": seed,
                    "noise_seed": int(r["noise_seed"]),
                    "passed": int(r["pass"]),
                    "valid": int(r["uninterrupted_ticks"]),
                    "reason": r["first_failure"],
                    "peak_mm": float(r["physical_prefix_peak_mm"]),
                }
            )

    for seed in seeds:
        for batch, name in [("initial", "test"), ("additional", "extra")]:
            # Each original verification also contains other PPO arms.
            path = old / f"{name}-{seed}.csv"
            add(path, 0, batch, False, only=f"{seed}-window-scalar")
    for batch, orig, forecast, trained in [
        ("initial", "starting", "original", "matched"),
        ("additional", "extra-baseline", "extended", "extra"),
    ]:
        add(old / f"{orig}.csv", 0, batch, True)
        add(new / f"{forecast}.csv", 1, batch, True)
        add(new / f"{trained}.csv", 1, batch, False)
    for flag, name in enumerate(("rl", "rlforecast")):
        add(new / f"{name}-control.csv", flag, "held", True)
        add(new / f"{name}-new.csv", flag, "held", False)
    groups = paired(rows, {(f, k) for f in (0, 1) for k in (0, *seeds)})
    if [len(groups[b][0, 0]) for b in ("initial", "additional", "held")] != [6, 12, 12]:
        raise ValueError("Unfinished noisy reviews")
    return steps, rows


def prediction_checks(folder, seeds):
    """One vote per uninterrupted multi-repetition run, never per frame."""
    raw = table(folder / "recheck.csv")
    for seed in seeds[1:]:
        for name in ("base", "forecast"):
            raw.extend(table(folder / f"predict{seed}" / name / "score.csv"))
    cases = []
    expect = set()
    ident = set()
    for seed in seeds:
        for name in ("base", "forecast"):
            subset = [
                r for r in raw if r["group"] == name and int(r["training_seed"]) == seed
            ]
            if len({r["network"] for r in subset}) != 1:
                raise ValueError("Missing or ambiguous body policy")
            for row in subset:
                ident.add(
                    tuple(
                        row[k]
                        for k in (
                            "teacher_hash",
                            "width",
                            "requested",
                            "measurement_steps",
                            "visit_steps",
                            "precision",
                        )
                    )
                )
            scores = complete(subset)
            if len(scores) != 7 or sum(s["sigma"] == 0 for s in scores) != 1:
                raise ValueError("Expected one unperturbed and six perturbed runs")
            for result in scores:
                sigma = result["sigma"]
                noise = result["seed"]
                if sigma not in (0, 0.001) or (noise == 0) != (sigma == 0):
                    raise ValueError("Inconsistent perturbation")
                expect.add((name, seed, noise))
                parts = [r for r in subset if int(r["noise_seed"]) == noise]
                n = sum(int(p["pass"]) for p in parts)
                if any(int(p["pass"]) != (i < n) for i, p in enumerate(parts)):
                    raise ValueError("Success after a failed repetition")
                cases.append(
                    dict(
                        training_seed=seed,
                        **result,
                        completed=n,
                        valid=sum(
                            int(p["uninterrupted_ticks"]) for p in parts[: n + 1]
                        ),
                        failure=parts[n]["first_failure"] if n < len(parts) else "",
                    )
                )
    if (
        len(ident) != 1
        or next(iter(ident))[-1] != "float32"
        or len(expect) != len(cases)
        or len({k[-1] for k in expect}) != 7
    ):
        raise ValueError("Unmatched multi-repetition comparison")
    return cases, raw


def report(root, out, seeds=(7, 19, 42)):
    steps, rows = compare(root, seeds)
    cases, raw = prediction_checks(root / "third-band", seeds)
    flat = []
    for seed in seeds:
        group = table(root / "third-band" / f"predict{seed}" / "forecast" / "flat.csv")
        if len(complete(group)) != 1 or any(
            int(r["training_seed"]) != seed
            or r["teacher_hash"] != raw[0]["teacher_hash"]
            or r["mode"] != "encoded_flat"
            or float(r["motor_noise"]) != 0
            or r["precision"] != "float32"
            for r in group
        ):
            raise ValueError("Unmatched no-feedback trial")
        flat.extend(group)
    fig, (a, b, c, d) = layout(
        "400 mm 蹲起　|　预测下一步和 PPO 分别带来了什么",
        "上排为单蹲训练。下排为关闭探索后重新载入网络的物理复验。三个初始化共享相同的执行误差序列。",
        "执行误差加在肌肉兴奋上。单蹲标准差 0.0015，三蹲 0.001。三蹲使用单独训练的网络，未做 PPO 微调。",
        [
            "带探索的单蹲完成率　(%)",
            "首次物理违例前的有效采样占比　(%)",
            "单蹲独立复验　(%)　点为各 PPO 训练种子",
            "三蹲独立复验　每个初始化通过的序列数",
        ],
    )
    for flag, (label, color) in enumerate(zip(("原反馈", "增加预测"), PALETTE[:2])):
        runs = [
            [r for r in steps if r["training_seed"] == s and r["predictive"] == flag]
            for s in seeds
        ]
        x = np.array([r["steps"] / 1000 for r in runs[0]])
        for ax, key in ((a, "successes"), (b, "valid")):
            den = np.diff(np.r_[0, x]) * 1000 if ax == b else runs[0][0]["episodes"]
            y = 100 * np.array([[r[key] for r in run] for run in runs]) / den
            ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.15)
            ax.plot(x, y.mean(0), color=color, label=label, lw=2)
            ax.set_xlim(0, x[-1] + 2)
            ax.set_ylim(0, 105)
            ax.set_xlabel("累计仿真控制步（千）")
        for tuned in (0, 1):
            for j, batch in enumerate(("initial", "additional", "held")):
                values = []
                for seed in seeds if tuned else [0]:
                    group = [
                        r["passed"]
                        for r in rows
                        if r["batch"] == batch
                        and r["predictive"] == flag
                        and r["ppo_seed"] == seed
                    ]
                    values.append(100 * np.mean(group))
                x0 = j + (2 * flag + tuned - 1.5) * 0.19
                c.bar(
                    x0,
                    np.mean(values),
                    width=0.175,
                    color=color,
                    alpha=1 if tuned else 0.48,
                    label=(label + (" + PPO" if tuned else "")) if not j else None,
                )
                if tuned:
                    c.scatter(
                        x0 + np.linspace(-0.045, 0.045, len(seeds)),
                        values,
                        color="#253847",
                        s=10,
                        zorder=3,
                    )
        counts = [
            sum(
                r["passed"]
                for r in cases
                if r["group"] == ("forecast" if flag else "base")
                and r["training_seed"] == s
                and r["sigma"] == 0.001
            )
            for s in seeds
        ]
        bars = d.bar(
            np.arange(len(seeds)) + (flag - 0.5) * 0.33,
            counts,
            0.32,
            color=color,
            label=label,
        )
        d.bar_label(bars, labels=[f"{n}/6" for n in counts], padding=3)
    a.legend(ncol=2, loc="lower right", frameon=False)
    c.set_xticks(range(3), ["初测 6 条", "复测 12 条", "留出 12 条"])
    c.set_ylim(0, 138)
    c.set_yticks([0, 25, 50, 75, 100])
    c.legend(ncol=2, fontsize=9.5, frameon=False, loc="upper center")
    d.set_xticks(range(len(seeds)), [f"种子 {s}" for s in seeds])
    d.set_yticks(range(7))
    d.set_ylim(0, 7.8)
    d.legend(ncol=2, frameon=False, loc="upper center")
    fig.savefig(out / "deep-paired.png", dpi=155)
    for name, data in [
        ("tests", rows),
        ("steps", steps),
        ("triple", cases),
        ("triple-raw", raw),
        ("flat", flat),
    ]:
        write_csv(out / f"deep-paired-{name}.csv", data)


FRESH = (
    61001,
    62207,
    63389,
    64513,
    65633,
    66739,
    67891,
    68963,
    70079,
    71147,
    72269,
    73379,
)


def matched_repetitions(rows):
    """Validate all trials before revealing paired gains and regressions."""
    expected = {0, *HELD, *FRESH}
    if len(rows) != len(expected) or {int(r["noise_seed"]) for r in rows} != expected:
        raise ValueError("Unmatched test streams")
    results = {}
    for r in rows:
        seed = int(r["noise_seed"])
        if (
            float(r["motor_noise"]) != (0.0015 if seed else 0.0)
            or r["weights"] != "policy"
            or int(r["requested"]) != 2
            or int(r["pass"]) != int(int(r["completed"]) == 2)
            or int(r["full_depth"]) != int(int(r["pass"]) and r["bilateral"] == "1|1")
        ):
            raise ValueError("Unexpected evaluation settings")
        results[seed] = int(r["full_depth"])
    return results


def continuous_results(root, seeds):
    specs, steps, data, summary = set(), [], [], []
    labels = [("baseline", 0)] + [(g, s) for g in ("scalar", "vector") for s in seeds]
    for g, s in labels:
        name = f"{s}-{g}" if s else g
        if s:
            cfg, log = training_log(root, s, g)
            if (
                cfg.get("reps") != 2
                or cfg["period"] != 461
                or cfg["goal"] != 400
                or log[-1]["steps"] != 118016
            ):
                raise ValueError("Expected the two-squat training budget")
            specs.add(
                tuple(
                    sorted(
                        (k, v)
                        for k, v in cfg.items()
                        if k not in ("seed", "threads", "scalar")
                    )
                )
            )
            steps.extend(log)
        rows = table(root / f"{name}.csv")
        hits = matched_repetitions(rows)
        if any(
            int(r["baseline"]) != int(not s)
            or (s and r["group"] != name)
            or int(r["modes"]) != (31 if g == "vector" else 1)
            or int(r["interval"]) != 4
            for r in rows
        ):
            raise ValueError("Wrong evaluation condition")
        if not s:
            original = hits
        data.extend({**r, "arm": g, "ppo_seed": s} for r in rows)
        for part, batch in (("nominal", [0]), ("previous", HELD), ("fresh", FRESH)):
            subset = [r for r in rows if int(r["noise_seed"]) in batch]
            summary.append(
                {
                    "arm": g,
                    "seed": s,
                    "batch": part,
                    "n": len(batch),
                    "passed": sum(int(r["pass"]) for r in subset),
                    "both": sum(hits[n] for n in batch),
                    "first": sum(int(int(r["completed"]) >= 1) for r in subset),
                    "gained": sum(hits[n] > original[n] for n in batch),
                    "lost": sum(hits[n] < original[n] for n in batch),
                    "duration": np.mean([int(r["uninterrupted_ticks"]) for r in subset])
                    / 100,
                }
            )
    if len(specs) != 1:
        raise ValueError("Unmatched weights or training budgets")
    return steps, data, summary


def continuous(root, out):
    seeds = (7, 19, 42)
    steps, data, summary = continuous_results(root, seeds)
    fig, (a, b, c, d) = layout(
        "连续两蹲　/　PPO 是否改善 400 mm 回站",
        "每个配置训练 118,016 个控制步，三次初始化。细线为各次训练，粗线为均值。独立复验只看最后一次更新。",
        "复验从同一站姿开始，肌肉指令误差标准差为 0.0015。须连续两次通过全部验收且双髋低于膝。各组共用同一批误差序列。",
        [
            "训练　带探索的双蹲通过率 (%)",
            "训练　首次物理违例前的步数比例 (%)",
            "独立复验　两蹲成功次数 (共 12 条新序列)",
            "新序列中相对原网络的变化 (次)",
        ],
    )
    for i, (name, label, color) in enumerate(
        zip(("scalar", "vector"), ("统一调节", "31 个方向"), PALETTE[1:3], strict=True)
    ):
        runs = [
            [r for r in steps if r["group"] == name and r["training_seed"] == s]
            for s in seeds
        ]
        for ax, key, div in [(a, "successes", 16), (b, "valid", 16 * 922)]:
            traces = np.array([[r[key] for r in trial] for trial in runs]) * 100 / div
            x = [r["steps"] / 10000 for r in runs[0]]
            ax.plot(x, traces.T, alpha=0.23, lw=1.25, c=color)
            ax.plot(x, traces.mean(0), label=label, c=color, marker="o", ms=4)
            ax.set_xlabel("物理控制步 (万)")
            ax.set_ylim(0, 105)
        fresh = [r for r in summary if r["batch"] == "fresh" and r["arm"] == name]
        bars = c.bar(
            np.arange(3) + (i - 0.5) * 0.32,
            [r["both"] for r in fresh],
            0.315,
            color=color,
            label=label,
        )
        c.bar_label(bars, padding=3)
        for key, sign in (("gained", 1), ("lost", -1)):
            vals = np.array([r[key] for r in fresh]) * sign
            d.bar(
                np.arange(3) + (i - 0.5) * 0.32,
                vals,
                0.315,
                color=color,
                alpha=1 if sign == 1 else 0.6,
            )
    base = next(r for r in summary if r["batch"] == "fresh" and r["arm"] == "baseline")
    c.axhline(
        base["both"],
        color=PALETTE[0],
        ls="--",
        label=f"更新前 {base['both']}/12",
        lw=1.5,
    )
    c.set_ylim(0, 14)
    c.set_yticks(range(0, 13, 2))
    d.axhline(0, color=PALETTE[0], lw=1)
    d.margins(y=0.22)
    d.set_ylabel("新增成功 (+)　丢失成功 (−)")
    for ax in (c, d):
        ax.set_xticks(range(3), [f"种子 {s}" for s in seeds])
    for ax in (a, c):
        ax.legend(loc="upper center", frameon=False, ncol=3, fontsize=10)
    fig.savefig(out / "deep-continuous.png", dpi=155)
    for label, rows in (("steps", steps), ("raw", data), ("pairs", summary)):
        write_csv(out / f"deep-continuous-{label}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    analysis = p.add_mutually_exclusive_group()
    analysis.add_argument("--recovery", action="store_true")
    analysis.add_argument("--continuous", action="store_true")
    args = p.parse_args()
    handler = continuous if args.continuous else recovery if args.recovery else report
    handler(args.root, args.out)
