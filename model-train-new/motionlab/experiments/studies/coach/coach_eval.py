"""Paired noise-free validation for experiment 06. Run from model-train-new."""

import argparse
from pathlib import Path

import numpy as np
import torch

from motionlab.experiments.studies._shared.tracking import compare, read_info, save

NAMES = {
    "sign": "A 方向基线",
    "B": "B 加协同",
    "C": "C 加制动起身",
    "D": "D 加纠错课程",
    "persist": "连续噪声",
    "matched": "连续等量",
    "dynamic": "动态协同",
    "combined": "连续和动态",
    "joint": "D 联合探索",
}


def braking_plot(out, plt, ink, muted, teal, line):
    """Align the valid prefixes at their first goal crossing. No post-failure frames."""
    import csv

    with (out / "standing.csv").open() as f:
        runs = list(csv.DictReader(f))
    stats, traces = [], []
    for row in runs:
        n = round(float(row["prefix_s"]) * 100)
        tag = "{seed}_{arm}_{goal_mm}.npz".format(**row)
        with np.load(out / tag) as saved:
            drop = saved["metrics"][:n, 2]
        offset = drop - float(row["goal_mm"])
        hits = np.flatnonzero(offset >= 0)
        if not len(hits):
            continue
        i = hits[0]
        t = (np.arange(n) - i) * 10
        down = 100 * np.diff(drop, prepend=0.0)
        stats.append(
            {
                "arm": row["arm"],
                "seed": row["seed"],
                "goal_mm": row["goal_mm"],
                "entry_ms": (i + 1) * 10,
                "valid_after_ms": t[-1],
                "entry_down_mm_s": down[i],
                "last_down_mm_s": down[-1],
                "last_offset_mm": offset[-1],
                "event": row["event"],
            }
        )
        traces.append((t, offset, down))
    if not traces:
        return
    save(out / "braking.csv", stats)
    end = max(200, 50 * np.ceil(max(t[-1] for t, _, _ in traces) / 50))
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.8))
    fig.subplots_adjust(left=0.081, right=0.962, top=0.695, bottom=0.235, wspace=0.25)
    fig.text(
        0.055,
        0.882,
        "达到目标深度后，身体往哪儿走？",
        fontsize=21,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.055,
        0.799,
        f"从站立出发 {len(runs)} 次，其中 {len(stats)} 次在失稳前达到目标深度。每条线代表一次尝试，橙点是最后一个合格时刻。",
        color=muted,
        fontsize=12,
    )
    for ax, label, j in zip(axes, ["超过目标的深度（mm）", "下降速度（mm/s）"], [1, 2]):
        ax.set_title(label, loc="left", fontsize=13, color=ink, pad=13)
        ax.grid(axis="y", color=line)
        ax.axvline(0, color=muted, ls="--", lw=1)
        ax.axhline(0, color=ink, lw=1)
        for seq in traces:
            x, y = seq[0], seq[j]
            ax.plot(x, y, color=teal, lw=1.35, alpha=0.48)
            ax.scatter(x[-1], y[-1], s=19, color="#D8652B", alpha=0.83, zorder=4)
        ax.set_xlim(-200, end + 10)
        ax.set_xticks(np.arange(-200, end + 1, 100))
        ax.set_xlabel("相对首次达标深度的时间（ms）", color=muted, labelpad=9)
        ax.tick_params(length=0, pad=6, colors=muted)
        ax.spines[:].set_visible(False)

    def med(k):
        return np.median([s[k] for s in stats])

    count = sum(s["last_down_mm_s"] > 0 for s in stats)
    fig.text(
        0.055,
        0.083,
        f"下降速度中位数从 {med('entry_down_mm_s'):.0f} mm/s 变到 {med('last_down_mm_s'):.0f} mm/s。最后一个合格时刻仍在下降的有 {count}/{len(stats)} 次。",
        color=ink,
        fontsize=12,
    )
    fig.text(
        0.055,
        0.025,
        "以重心下降为正，按过去 10 ms 的位移估算速度。各次末帧时间不同，未拼接或延长失稳后的轨迹。",
        fontsize=10,
        color=muted,
    )
    fig.savefig(out / "braking.png", dpi=150)
    plt.close(fig)


def chart(out, summary, curves, seeds, budget):
    from matplotlib import font_manager
    from matplotlib import pyplot as plt

    from motionlab.experiments.studies._shared.graphics import FONT

    font_manager.fontManager.addfont(FONT)
    plt.rcParams.update(
        {
            "font.family": font_manager.FontProperties(fname=FONT).get_name(),
            "font.size": 11,
            "axes.unicode_minus": False,
        }
    )
    ink = "#163348"
    muted = "#516C82"
    teal = "#007A73"
    line = "#DAE4EB"
    braking_plot(out, plt, ink, muted, teal, line)
    count = len(summary)
    width = max(13, count * 1.8)
    height = 6.4 + 0.39 * count
    fig = plt.figure(figsize=(width, height))
    fig.text(
        0.046,
        0.933,
        "徒手深蹲   /   站立出发与底部反向",
        fontsize=21,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.954,
        0.942,
        f"每组 {seeds} 个种子   ·   每个种子 {budget:,} 步   ·   无探索噪声复验",
        ha="right",
        fontsize=12,
        color=muted,
    )
    fig.text(
        0.046, 0.865, "160 mm 目标下首次失稳前的时长（秒）", fontsize=14, color=ink
    )
    fig.text(
        0.954,
        0.868,
        "横轴为训练步数（千步）   ·   细线为各个种子，粗线为均值",
        ha="right",
        color=muted,
    )
    y0 = 0.865 - 2.48 / height
    panels = fig.add_gridspec(
        1, count, left=0.069, right=0.952, top=0.798, bottom=y0, wspace=0.20
    )
    vals = [r["prefix_s"] for r in curves]
    bottom = max(0, min(vals, default=0) - 0.04)
    top = max(max(vals, default=1) + 0.04, bottom + 0.14)
    for col, row in enumerate(summary):
        ax = fig.add_subplot(panels[0, col])
        arm = row["arm"]
        color = "#996131" if arm == "sign" else teal
        obs = [r for r in curves if r["arm"] == arm]
        xs = sorted({r["step"] for r in obs})
        ys = []
        for seed in sorted({r["seed"] for r in obs}):
            linepts = {r["step"]: r["prefix_s"] for r in obs if r["seed"] == seed}
            ys.append([linepts.get(step, np.nan) for step in xs])
        x = np.array(xs) / 1000
        if ys:
            for y in ys:
                ax.plot(x, y, color=muted, alpha=0.32, lw=1.4, marker=".", markersize=4)
            ax.plot(
                x, np.mean(ys, axis=0), color=color, marker="o", lw=2.7, markersize=4
            )
            ax.set_xticks(np.unique([x[0], x[-1]]))
            ax.margins(x=0.13)
        else:
            ax.text(
                0.5, 0.5, "无中间复验", transform=ax.transAxes, ha="center", color=muted
            )
            ax.set_xticks([])
        ax.set_title(
            NAMES.get(arm, arm), color=color, pad=6, fontsize=12, weight="bold"
        )
        ax.set_ylim(bottom, top)
        ax.set_yticks(np.linspace(bottom, top, 4))
        ax.yaxis.set_major_formatter("{x:.2f}")
        ax.tick_params(
            length=0, labelleft=(col == 0), colors=muted, pad=5, labelsize=10
        )
        ax.grid(axis="y", color=line)
        ax.spines[:].set_visible(False)
    ty = y0 - 0.82 / height
    fig.text(
        0.046,
        ty,
        "最终权重   /   从站立出发的四档口令与从底部出发的 200 ms 局部测试",
        fontsize=14,
        color=ink,
    )
    axis = fig.add_axes([0.045, 0.135, 0.91, ty - 0.155])
    axis.set_axis_off()
    headers = [
        "组别",
        "站立完成",
        "留出完成",
        "关节同向率",
        "底部有效",
        "重心上升 mm",
        "伸膝 °",
        "伸双膝并上升",
        "伸双髋双膝并上升",
    ]

    def value(x, fmt):
        return format(x, fmt) if x is not None else "—"

    data = []
    for r in summary:
        d = r["bottom_200_n"]
        data.append(
            [
                NAMES.get(r["arm"], r["arm"]),
                f"{r['complete']}/{r['n']}",
                f"{r['held_complete']}/{r['held_n']}",
                value(r["hit50"], ".1%"),
                f"{r['bottom_200_valid']}/{d}",
                value(r["bottom_200_rise_mm"], "+.2f"),
                value(r["bottom_200_knee_extension_deg"], "+.2f"),
                f"{r['bottom_200_knees_up']}/{d}",
                f"{r['bottom_200_hips_knees_up']}/{d}",
            ]
        )
    table = axis.table(
        cellText=data,
        colLabels=headers,
        colWidths=[0.12, 0.09, 0.09, 0.108, 0.098, 0.125, 0.089, 0.12, 0.16],
        cellLoc="center",
        bbox=(0, 0, 1, 1),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.get_text().set_color(ink if i else "white")
        cell.set_facecolor(
            (
                ("#F1F5F8" if i % 2 else "#FAFCFD")
                if j < 4
                else ("#E7F5F2" if i % 2 else "#F4FAF9")
            )
            if i
            else (ink if j < 4 else teal)
        )
    fig.text(
        0.046,
        0.078,
        "站立目标为 60、80、160、180 mm，留出 80、180 mm。同向率取前 0.50 秒，按 50 ms 净变化计算，仅统计可配对时间窗。",
        color=muted,
        fontsize=10.5,
    )
    fig.text(
        0.046,
        0.038,
        "底部测试每种子 15 个起点，正值表示上升或伸展。位移和角度取有效均值，成功数以全部尝试为分母。局部反向不计完整回站。",
        color=muted,
        fontsize=10.5,
    )
    fig.savefig(out / "comparison.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--replay", nargs=3, help="Three arms at first seed, 160 mm")
    args = parser.parse_args()
    if args.replay and not set(args.replay) <= set(args.arms):
        parser.error("Replay groups must also be in --arms")
    torch.set_num_threads(1)
    report = compare(args.out, args.roots, args.arms)
    chart(args.out, *report)

    if args.replay:
        from motionlab.experiments.studies._shared.replay import Attempt, replay

        seed = read_info(args.roots[0], args.arms[0])["seed"]
        attempts = [
            Attempt(args.out / f"{seed}_{arm}_160.npz", 160) for arm in args.replay
        ]
        replay(attempts, args.out, [NAMES.get(a, a) for a in args.replay])
