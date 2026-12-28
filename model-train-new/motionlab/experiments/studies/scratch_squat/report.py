"""Check matched exposure, then export independent native and per-update results."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from motionlab.data.artifacts import write_csv


def read(folder):
    config = json.loads((folder / "config.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    curve = [
        json.loads(line) for line in (folder / "curve.jsonl").read_text().splitlines()
    ]
    with (folder / "evaluation.csv").open() as f:
        native = list(csv.DictReader(f))
    if [r["update"] for r in curve] != list(range(1, 17)) or [
        int(r["update"]) for r in native
    ] != [0, 4, 8, 16]:
        raise ValueError("Missing update or evaluation")
    for i, r in enumerate(curve, 1):
        if (
            r["steps"] + r["budget_carry"] * 5 != i * 327680
            or not 0 <= r["budget_carry"] < 4
            or r["kl"] > 0.025
            or not r["ratio_initial_error"] <= 0.001
            or r["decisions"] + r["padding"] != r["slots"] // 4
        ):
            raise ValueError("Invalid timing, KL or likelihood")
    if (
        summary["steps"] != 5242880
        or curve[-1]["steps"] != 5242880
        or sum(r["batch_steps"] for r in curve) != 5242880
    ):
        raise ValueError("Incomplete integration budget")
    for row in native:
        u = int(row["update"])
        if int(row["steps"]) != (curve[u - 1]["steps"] if u else 0):
            raise ValueError("Evaluation and training steps disagree")
    return config, summary, curve, native


def compare(a, b):
    cfg_a, _, train_a, native_a = a
    cfg_b, _, train_b, native_b = b

    def remove(row, *keys):
        return {k: v for k, v in row.items() if k not in keys}

    if (
        cfg_a["inputs"]["reference"] is not None
        or not cfg_b["inputs"]["reference"]
        or remove(cfg_a["inputs"], "reference") != remove(cfg_b["inputs"], "reference")
        or remove(cfg_a["options"], "out", "reference")
        != remove(cfg_b["options"], "out", "reference")
        or remove(cfg_a, "options", "inputs") != remove(cfg_b, "options", "inputs")
    ):
        raise ValueError("Different settings or initial models")
    if remove(native_a[0], "wall_s") != remove(native_b[0], "wall_s"):
        raise ValueError("Different untrained deterministic rollouts")
    sampled = (
        "steps",
        "attempts",
        "hits",
        "noise_rms",
        "gates",
        "mean_peak_mm",
        "peak_sd_mm",
        "mean_ticks",
        "max_peak_mm",
        "mean_rise_mm",
        "decisions",
        "boundary_fraction",
    )
    if any(train_a[0][k] != train_b[0][k] for k in sampled):
        raise ValueError("Different physical trajectories before the first update")


def tables(arms, out):
    evaluations = []
    updates = []
    results = []
    for arm, (_, summary, curve, native) in arms.items():
        evaluations.extend(dict(arm=arm, **r) for r in native)

        def total(key):
            return sum(r[key] for r in curve)

        t = summary["timing"]
        results.append(
            dict(
                arm=arm,
                steps=summary["steps"],
                decisions=total("decisions"),
                attempts=total("attempts"),
                reached=total("reached"),
                hits=total("hits"),
                limit=sum(r["gates"]["limit"] for r in curve),
                best_exploration_mm=max(r["max_peak_mm"] for r in curve),
                deterministic_mm=native[-1]["physical_prefix_peak_mm"],
                valid_ms=10 * int(native[-1]["uninterrupted_ticks"]),
                scalar_success=native[-1]["success"],
                elapsed_s=summary["elapsed_s"],
                steps_per_sampling_s=summary["steps"] / t["sampling"],
                **t,
            )
        )
        for r in curve:
            scalars = {k: v for k, v in r.items() if not isinstance(v, (dict, list))}
            terms = (
                "down_reward",
                "brake_reward",
                "rise_reward",
                "hold_reward",
                "success_reward",
                "failure_reward",
            )
            updates.append(
                dict(
                    arm=arm,
                    **scalars,
                    **r["gates"],
                    **dict(zip(terms, r["rewards"], strict=True)),
                    step_1=r["accepted"][0],
                    step_2=r["accepted"][1],
                )
            )
    for name, rows in [("native", evaluations), ("curve", updates), ("arms", results)]:
        write_csv(out / f"study57-{name}.csv", rows)
    print(json.dumps(results, indent=2))


def chart(arms, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    candidates = ("Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei", "SimHei")
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    family = next((f for f in candidates if f in fonts), None)
    if family is None:
        raise RuntimeError("Install a supported CJK font to draw the report")
    plt.rcParams.update(
        {
            "font.family": family,
            "axes.unicode_minus": False,
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#cbd5df",
            "axes.labelcolor": "#374458",
            "text.color": "#17283F",
            "xtick.color": "#435466",
            "ytick.color": "#435466",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.8), dpi=145)
    fig.subplots_adjust(
        left=0.075, right=0.972, top=0.79, bottom=0.12, wspace=0.16, hspace=0.52
    )
    fig.text(
        0.075,
        0.925,
        "从零学习深蹲     |     任务进度与模仿奖励对照",
        size=19,
        weight="bold",
    )
    fig.text(
        0.075,
        0.872,
        "标准人体   /   350 mm 跟距   /   目标下降 400–405 mm 并稳定回站   /   种子 7",
        size=11,
        color="#51667D",
    )
    titles = [
        "关闭探索 · 首次失效前最深下降 (mm)",
        "关闭探索 · 有效动作时间 (ms)",
        "训练探索 · 完结尝试的平均下降 (mm)",
        "训练探索 · 完结尝试的平均回升 (mm)",
    ]
    for ax, title in zip(axes.flat, titles, strict=True):
        ax.set_title(title, loc="left", fontsize=12, pad=12)
        ax.grid(axis="y", c="#DFE6EB", lw=0.8)
        ax.tick_params(length=0, pad=7)
        ax.set_xlim(-0.45, 16.55)
        ax.set_xticks([0, 4, 8, 12, 16])
        ax.set_xlabel("PPO 更新轮次")
    for arm, (_, _, curve, native) in arms.items():
        base = arm == "task"
        x = [int(r["update"]) for r in native]
        y = [r["update"] for r in curve]
        label = "A   任务进度" if base else "B   进度 + 示范质量"
        style = dict(
            c="#166694" if base else "#C3561D",
            label=label,
            lw=2.15,
            ls="-" if base else "--",
            marker="o" if base else "s",
            markersize=6 if base else 4.5,
            markerfacecolor="white",
        )
        axes[0, 0].plot(
            x, [float(r["physical_prefix_peak_mm"]) for r in native], **style
        )
        axes[0, 1].plot(
            x, [10 * int(r["uninterrupted_ticks"]) for r in native], **style
        )
        for ax, key in zip(axes[1], ("mean_peak_mm", "mean_rise_mm"), strict=True):
            ax.plot(y, [r[key] for r in curve], **style)
    for ax in axes.flat:
        ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
    axes[0, 0].set_ylim(0, 420)
    axes[0, 0].axhline(400, color="#778898", linestyle=":", lw=1)
    axes[0, 0].text(15.9, 374, "400 mm", ha="right", color="#586778", size=10)
    axes[0, 0].set_yticks(np.arange(0, 401, 100))
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.977, 0.96),
        frameon=False,
    )
    fig.text(
        0.075,
        0.028,
        "每组 5,242,880 个 2 ms 积分步。训练平均值按已结束的尝试计算，跨更新的未结束尝试留到结束时统计。",
        size=10,
        color="#51667D",
    )
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", type=Path)
    p.add_argument("mimic", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--plot", action="store_true")
    opt = p.parse_args()
    arms = {k: read(getattr(opt, k)) for k in ("task", "mimic")}
    compare(*arms.values())
    opt.out.mkdir(parents=True, exist_ok=True)
    tables(arms, opt.out)
    if opt.plot:
        chart(arms, opt.out / "study57.png")


if __name__ == "__main__":
    main()
