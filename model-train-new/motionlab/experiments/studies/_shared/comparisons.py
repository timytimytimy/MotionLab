"""Comparisons utilities shared by archived studies."""

import csv
from collections import defaultdict

import numpy as np

from motionlab.evaluation.replay import write_csv


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def setup():
    import matplotlib as mpl
    from matplotlib.font_manager import FontProperties, fontManager

    from motionlab.experiments.studies._shared.graphics import FONT

    fontManager.addfont(FONT)
    mpl.rcParams.update(
        {
            "font.family": FontProperties(fname=FONT).get_name(),
            "axes.unicode_minus": False,
            "font.size": 11,
            "axes.labelcolor": "#415468",
            "xtick.color": "#415468",
            "ytick.color": "#415468",
            "text.color": "#11283e",
            "axes.edgecolor": "#d2dce6",
            "lines.linewidth": 2.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


PALETTE = ("#51657f", "#007b70", "#ba542d", "#6656ae", "#1d6db3")


def complete(rows):
    """Count full episodes even when some trials end before the requested rep."""
    grouped = defaultdict(list)
    for row in rows:
        key = (
            row["network"],
            row["precision"],
            float(row["motor_noise"]),
            int(row["noise_seed"]),
        )
        grouped[key].append(row)
    results = []
    for (_, _, level, seed), batch in grouped.items():
        request = int(batch[0].get("requested", 1))
        ids = [int(row.get("rep", 1)) for row in batch]
        if (
            request < 1
            or ids != list(range(1, len(batch) + 1))
            or len(ids) > request
            or any(int(row.get("requested", 1)) != request for row in batch)
        ):
            raise ValueError("Not a single ordered verification episode")
        ok = len(batch) == request and all(int(row["pass"]) for row in batch)
        results.append(
            {
                "group": batch[0]["group"],
                "sigma": level,
                "seed": seed,
                "passed": int(ok),
                "requested": request,
            }
        )
    return results


def layout(title, subtitle, footnote, panels):
    import matplotlib.pyplot as plt

    setup()
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2))
    fig.subplots_adjust(
        left=0.076, right=0.96, top=0.813, bottom=0.134, hspace=0.50, wspace=0.245
    )
    fig.text(0.051, 0.94, title, fontsize=21, weight="bold")
    fig.text(0.051, 0.883, subtitle, fontsize=12)
    fig.text(0.051, 0.043, footnote, fontsize=11, color="#415468")
    for ax, panel in zip(axes.flat, panels, strict=True):
        ax.set_title(panel, loc="left", pad=12, fontsize=14)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e0e9ef", lw=0.8)
    return fig, axes.flat


SIGNALS = ("direct", "residual", "robust")


LABELS = ("双路独立拟合", "联合拟合", "联合拟合＋大偏差保护")


PILOT = (1117, 2251, 3229, 4657, 5807, 6337)


HELD = (51061, 52711, 53593, 54217, 55717, 56299, 57839, 59113)


def whole_trials(rows):
    """Score each uninterrupted attempt once, including early stops."""
    results = []
    for item in complete(rows):
        part = [
            r
            for r in rows
            if float(r["motor_noise"]) == item["sigma"]
            and int(r["noise_seed"]) == item["seed"]
        ]
        ok = sum(int(r["pass"]) for r in part)
        if any(int(r["pass"]) != int(i < ok) for i, r in enumerate(part)) or (
            ok == len(part) < item["requested"]
        ):
            raise ValueError("Unaccounted tail or apparent recovery after termination")
        checked = part[: ok + 1]
        strict = sum(int(r["hips_below_knees"]) for r in part[:ok])
        results.append(
            dict(
                **item,
                completed=ok,
                full_depth=int(strict == item["requested"]),
                valid_ticks=sum(int(r["uninterrupted_ticks"]) for r in checked),
                failure=part[ok]["first_failure"] if ok < len(part) else "",
            )
        )
    return results


def signal_cases(root, seeds=(7, 19, 42)):
    """Verify matching streams, physics, training cost and frozen networks."""
    raw, outcomes, budgets, digests = [], [], set(), {}

    def add(data, batch, seed, group):
        feedback = batch != "flat"
        schedule = {"pilot": [0.001, 0.0015], "held": [0.0015], "flat": []}[batch]
        streams = HELD if batch == "held" else PILOT
        expected = {(sigma, n) for sigma in schedule for n in streams} | {(0, 0)}
        for row in data:
            if (
                int(row["training_seed"]) != seed
                or row["precision"] != "float32"
                or (row["mode"] != ("encoded" if feedback else "encoded_flat"))
                or row["group"]
                not in (group, "forecast" if group == "direct" else group)
            ):
                raise ValueError("Wrong network variant")
            signature = tuple(
                row[k]
                for k in (
                    "teacher_hash",
                    "width",
                    "requested",
                    "goal_mm",
                    "period_ticks",
                    "measurement_steps",
                    "visit_steps",
                    "history",
                    "block",
                    "joint_code",
                    "adapt_encoder",
                    "adapt_transition",
                )
            )
            budgets.add(signature)
            key = (seed, group, feedback)
            if digests.setdefault(key, row["network"]) != row["network"]:
                raise ValueError("A network changed between tests")
            raw.append(dict(batch=batch, variant=group, **row))
        scores = whole_trials(data)
        if {(s["sigma"], s["seed"]) for s in scores} != expected or len(scores) != len(
            expected
        ):
            raise ValueError("Missing or repeated independent test")
        for item in scores:
            outcomes.append(
                dict(batch=batch, training_seed=seed, variant=group, **item)
            )

    seed7 = table(root / "held7.csv")
    for seed in seeds:
        for group in SIGNALS:
            path = root / f"signal{seed}" / group
            # The original first-squat forecast predates the unified trial layout.
            if seed == 7 and group == "direct" and not path.exists():
                path = root / "learned" / "forecast"
            if seed == 7:
                add(table(path / "score.csv"), "pilot", seed, group)
                held = [r for r in seed7 if r["group"] == path.name]
            else:
                held = table(path / "score.csv")
            add(held, "held", seed, group)
            f = path / "flat.csv"
            flat = [
                r
                for r in table(f if f.exists() else path / "nominal.csv")
                if r["mode"] == "encoded_flat"
            ]
            add(flat, "flat", seed, group)
    if len(budgets) != 1 or set(PILOT) & set(HELD):
        raise ValueError("Unmatched conditions or execution streams")
    return outcomes, raw


def recovery(root, out):
    scores, raw = signal_cases(root)
    n = int(raw[0]["requested"])
    end = n * float(raw[0]["period_ticks"]) / 100
    fig, (a, b, c, d) = layout(
        "400 mm 深蹲　/　" + ("单次蹲起" if n == 1 else f"连续 {n} 次蹲起"),
        "同一人体、示范、网络宽度与两轮纠错数据。每列只改变观测编码和预测分支的拟合方式。每次都从站立开始。",
        "一次成功必须全程通过接触、平衡、回站和 400–405 mm 验收，且每蹲最低点双髋均低于膝。三种初始化共用八条留出误差序列。",
        [
            "初测　各 6 条误差序列，成功次数",
            "初测　出现首次违例前的平均时长 (s)",
            "留出复验　标准差 0.0015，各 8 条新序列",
            "关闭实时纠偏　无额外误差时有效时长 (s)",
        ],
    )
    seeds = sorted({r["training_seed"] for r in scores})
    for j, group in enumerate(SIGNALS):
        dx = (j - 1) * 0.248
        opts = {"color": PALETTE[(0, 3, 1)[j]], "width": 0.23, "label": LABELS[j]}

        def select(batch, seed, sigma, group=group):
            return [
                r
                for r in scores
                if r["variant"] == group
                and r["batch"] == batch
                and r["training_seed"] == seed
                and r["sigma"] == sigma
            ]

        for ax, batch, params in [
            (a, "pilot", [(7, 0.001), (7, 0.0015)]),
            (c, "held", [(s, 0.0015) for s in seeds]),
        ]:
            values = [
                sum(r["full_depth"] for r in select(batch, s, v)) for s, v in params
            ]
            bars = ax.bar(np.arange(len(params)) + dx, values, **opts)
            ax.bar_label(bars, padding=3)
        for ax, batch, params in [
            (b, "pilot", [(7, 0.001), (7, 0.0015)]),
            (d, "flat", [(s, 0.0) for s in seeds]),
        ]:
            values = [
                np.mean([r["valid_ticks"] for r in select(batch, s, v)]) / 100
                for s, v in params
            ]
            bars = ax.bar(np.arange(len(params)) + dx, values, **opts)
            ax.bar_label(bars, padding=3, fmt="%.2f", fontsize=10)
    for ax in (a, b):
        ax.set_xticks([0, 1], ["标准差 0.001", "标准差 0.0015"])
    for ax in (c, d):
        ax.set_xticks(range(len(seeds)), [f"初始化 {s}" for s in seeds])
    for ax in (b, d):
        ax.axhline(end, color="#659e96", lw=1, ls="--")
        ax.set_ylim(0, end * 1.22)
    a.set_ylim(0, 8.8)
    c.set_ylim(0, 9.7)
    c.set_yticks([0, 2, 4, 6, 8])
    a.legend(
        frameon=False,
        ncol=3,
        loc="upper center",
        fontsize=9.1,
        columnspacing=1,
        handlelength=1.4,
    )
    dest = out / f"deep-recovery-{n}"
    fig.savefig(dest.with_suffix(".png"), dpi=155)
    write_csv(dest.with_suffix(".csv"), scores)
    write_csv(out / f"{dest.name}-raw.csv", raw)
