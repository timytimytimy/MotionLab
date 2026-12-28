"""Render saved neural squat trials and real training logs. No policy or integration."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from motionlab.evaluation import first_violation
from motionlab.experiments.studies._shared.graphics import (
    FONT,
)
from motionlab.experiments.studies._shared.replay import (
    COLORS,
    NAMES,
    Attempt,
    frames,
    in_band,
    progress,
    replay,
)

__all__ = [
    "COLORS",
    "KEYS",
    "NAMES",
    "Attempt",
    "export",
    "first_violation",
    "frames",
    "in_band",
    "main",
    "progress",
    "replay",
    "training",
]


KEYS = ("baseline", "warm", "final")


def export(runs, out):
    rows = []
    for key, r in zip(KEYS, runs, strict=True):
        for row, recovered in zip(r.cycles, r.recovered, strict=True):
            rows.append(
                {
                    "stage": key,
                    "goal_mm": r.goal,
                    "completed": row["frames"] == r.period,
                    "recovered": recovered["passed"],
                    "in_band": in_band(row, r.goal),
                    "run_first_violation_s": r.violation / 500 if r.reason else "",
                    "run_valid_depth_mm": float(
                        r.values[: (r.violation - 1) // 5 + 1, 2].max()
                    ),
                    "run_event": r.reason,
                    **row,
                }
            )
    with (out / "cycles.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def training(source, out, runs):
    """Use raw, unsmoothed logs, with different x units for the two stages."""
    from matplotlib import font_manager
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    if not (source / "train.jsonl").is_file():
        return
    rows = [
        json.loads(line)
        for line in (source / "train.jsonl").read_text().splitlines()
        if line.strip()
    ]
    font_manager.fontManager.addfont(FONT)
    plt.rcParams.update(
        {
            "font.family": font_manager.FontProperties(fname=FONT).get_name(),
            "font.size": 11,
            "axes.unicode_minus": False,
        }
    )
    ink, muted, warm, ppo, contrast = (
        "#193344",
        "#546D7A",
        "#047D70",
        "#2865A9",
        "#BA512E",
    )
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    fig.subplots_adjust(
        top=0.82, bottom=0.096, left=0.079, right=0.956, wspace=0.32, hspace=0.62
    )
    fig.text(
        0.043, 0.934, "MotionLab    /    徒手蹲起的神经网络训练", fontsize=21, color=ink
    )
    fig.text(
        0.956,
        0.934,
        "354 路肌肉    ·    原始记录，未平滑",
        ha="right",
        fontsize=12,
        color=muted,
    )
    fig.text(
        0.044,
        0.888,
        "01     预测预训练    /    横轴为优化步数",
        fontsize=13,
        color=warm,
    )
    fig.text(
        0.044,
        0.608,
        "02     PPO    /    横轴为累计采样控制步数",
        fontsize=13,
        color=ppo,
    )

    def plot(ax, phase, title, keys):
        ax.set_title(title, loc="left", fontsize=12, pad=10, color=ink)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=10, colors=muted)
        ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.3g}"))
        ax.grid(axis="y", color="#DCE7EB", lw=0.8)
        for j, key in enumerate(keys):
            points = [
                (row["step"], row[key])
                for row in rows
                if row["phase"] == phase
                and row.get(key) is not None
                and np.isfinite(row[key])
            ]
            if not points:
                continue
            col = contrast if j else (warm if phase == "warm" else ppo)
            x, y = zip(*points)
            ax.plot(x, y, lw=1.7, c=col, label="留出" if j else "训练")
            ax.scatter(x[-1], y[-1], c=col, s=18, zorder=3)
        if not ax.lines:
            ax.text(0.5, 0.5, "未记录", ha="center", va="center", color=muted)
            ax.axis("off")
        elif len(keys) > 1:
            ax.legend(
                frameon=False,
                ncol=2,
                fontsize=10,
                loc="lower right",
                bbox_to_anchor=(1.025, 1.005),
                handlelength=1.3,
                columnspacing=1,
            )

    for ax, (title, keys) in zip(
        axes[0],
        [
            ("预训练总损失", ["loss"]),
            ("未来状态预测损失", ["pred_loss", "val_pred_loss"]),
            ("目标动作监督损失", ["intent_loss"]),
        ],
        strict=True,
    ):
        plot(ax, "warm", title, keys)
    for ax, (title, key) in zip(
        axes[1:].flat[:5],
        [
            ("策略损失", "actor_loss"),
            ("价值损失", "critic_loss"),
            ("预测损失", "pred_loss"),
            ("每控制步平均奖励", "reward"),
            ("策略 KL 散度", "kl"),
        ],
        strict=True,
    ):
        plot(ax, "ppo", title, [key])
    summary = axes[-1, -1]
    summary.axis("off")
    summary.set_title(
        f"闭环复验    /    目标 {runs[0].goal:g} mm",
        fontsize=12,
        loc="left",
        pad=10,
        color=ink,
    )
    for i, (name, r) in enumerate(zip(NAMES, runs, strict=True)):
        y = 0.83 - 0.25 * i
        summary.text(0, y, name, va="center", color=ink)
        summary.text(
            0.72,
            y,
            f"达标 {sum(c['passed'] for c in r.cycles)} 次",
            ha="right",
            va="center",
            color=ink,
        )
        summary.text(1, y, f"{r.n / 100:.2f} s", ha="right", va="center", color=muted)
    summary.text(0, 0.045, "时长包含已记录的失稳段。", fontsize=10, color=muted)
    fig.text(
        0.044,
        0.024,
        "达标要求目标深度、双脚持续支撑、足位和重心合规、完整回站并稳定保持。提前结束的周期不计达标。",
        fontsize=11,
        color=muted,
    )
    fig.savefig(out / "learning.png", dpi=145)
    plt.close(fig)


def main(source, out, goal, charts_only):
    runs = [Attempt(source / f"{k}.npz", goal) for k in KEYS]
    out.mkdir(parents=True, exist_ok=True)
    export(runs, out)
    training(source, out, runs)
    if not charts_only:
        replay(runs, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--goal", type=float, default=160)
    parser.add_argument("--charts-only", action="store_true")
    main(**vars(parser.parse_args()))
