"""Experiment 11. Compare ablations against the full reward on matched trials."""

from pathlib import Path

import numpy as np

from motionlab.experiments.studies._shared.graphics import FONT
from motionlab.experiments.studies._shared.turns import _gap


def _index(rows, labels, seeds, field, values):
    data = {(r["arm"], r["seed"], r[field]): r for r in rows}
    expected = {(a, s, v) for a in labels for s in seeds for v in values}
    if len(data) != len(rows) or set(data) != expected:
        raise ValueError(f"Missing, duplicate or unmatched {field} records")
    return data


def _summary(arm, tests):
    gaps = np.array([_gap(r) for r in tests])
    gaps = gaps[np.isfinite(gaps)]
    n = len(tests)
    counts = [
        sum(int(r[key]) for r in tests)
        for key in ("reached", "brake", "turn", "success")
    ]
    time = np.mean([r["valid_ms"] for r in tests])
    cells = [
        arm,
        f"{time:.1f}",
        f"{gaps.mean():.2f}°" if len(gaps) else "—",
        f"{len(gaps)}/{n}",
        *(f"{k}/{n}" for k in counts),
    ]
    return cells, np.array([time, counts[1], counts[2]])


def render(
    out: Path,
    curves: list[dict],
    tests: list[dict],
    labels: dict[str, str],
    *,
    heading="徒手深蹲    /    奖励与探索消融对照",
    compare_name="完整组合",
):
    """Labels are ordered baseline, full combination, and individual omissions."""
    from matplotlib import font_manager, rc_context
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    seeds = sorted({r["seed"] for r in curves})
    steps = sorted({r["steps"] for r in curves})
    goals = (60, 80, 160, 180)
    if len(labels) < 2 or not steps or any(r["goal_mm"] != 160 for r in curves):
        raise ValueError("Expected matched 160 mm checkpoints for baseline and full")
    if any(r["steps"] != steps[-1] for r in tests):
        raise ValueError("Tests must use the final checkpoint")
    data = _index(curves, labels, seeds, "steps", steps)
    final = _index(tests, labels, seeds, "goal_mm", goals)
    summaries = [
        _summary(name, [final[a, s, g] for s in seeds for g in goals])
        for a, name in labels.items()
    ]
    n = len(labels)
    ink, muted, teal, warm = "#173548", "#4E697E", "#00766C", "#A34524"
    family = font_manager.FontProperties(fname=FONT)
    font_manager.fontManager.addfont(FONT)
    with rc_context(
        {"font.family": family.get_name(), "font.size": 11, "axes.unicode_minus": False}
    ):
        height = 8.7 + 0.36 * n
        fig = Figure(figsize=(max(15, n * 2.36), height))

        def title(y, text, note, main=False):
            fig.text(
                0.039, 1 - y / height, text, color=ink, fontsize=21 if main else 14
            )
            fig.text(0.96, 1 - y / height, note, ha="right", fontsize=11, color=muted)

        title(
            0.58,
            heading,
            f"每组 {len(seeds)} 个种子    ·    每个种子 {steps[-1]:,.0f} 步    ·    从站立出发，关闭探索噪声",
            True,
        )
        title(
            1.2,
            "训练中测评    /    目标 160 mm",
            "横轴为累计训练千步    ·    灰线为各个种子，彩线为均值",
        )
        axes = fig.subplots(2, n, sharey="row", sharex=True)
        fig.subplots_adjust(
            left=0.12,
            right=0.956,
            top=1 - 2 / height,
            bottom=1 - 5.52 / height,
            wspace=0.18,
            hspace=0.28,
        )
        for i, label in enumerate(("有效时长\n（ms）", "重心降幅\n（mm）")):
            fig.text(
                0.037,
                1 - (2.76 + i * 1.98) / height,
                label,
                fontsize=12,
                color=ink,
                va="center",
            )
        x = np.array(steps) / 1000
        for j, (arm, name) in enumerate(labels.items()):
            color = [warm, teal][j] if j < 2 else "#365F98"
            axes[0, j].set_title(name, color=color, pad=10, fontsize=12)
            for ax, metric in zip(axes[:, j], ("valid_ms", "peak_mm"), strict=True):
                y = np.array([[data[arm, s, t][metric] for s in seeds] for t in steps])
                ax.plot(x, y, color=muted, alpha=0.36, lw=1.2, marker=".", markersize=4)
                ax.plot(
                    x, y.mean(axis=1), color=color, lw=2.2, marker="o", markersize=4
                )
                ax.spines[:].set_visible(False)
                ax.grid(axis="y", color="#DFE8ED")
                ax.set_xticks(x if len(x) <= 3 else x[[0, (len(x) - 1) // 2, -1]])
                ax.yaxis.set_major_locator(MaxNLocator(4))
                ax.tick_params(length=0, pad=6, labelsize=10, colors=muted)
        axes[1, 0].set_ylim(bottom=0)

        title(
            6.25,
            "最终策略    /    四档口令复验",
            f"每种子测 60、80、160、180 mm    ·    右侧三列为该组减去{compare_name}，正值表示增加",
        )
        box = fig.add_axes([0.039, 1.24 / height, 0.921, 1 - 7.78 / height])
        box.set_axis_off()
        changes = np.array([m for _, m in summaries]) - summaries[1][1]
        table_data = []
        for i, (row, _) in enumerate(summaries):
            diff = [
                format(value, fmt) if value else "0"
                for value, fmt in zip(changes[i], ("+.1f", "+.0f", "+.0f"), strict=True)
            ]
            table_data.append(row + (["基准"] * 3 if i == 1 else diff))
        table = box.table(
            cellText=table_data,
            cellLoc="center",
            bbox=(0, 0, 1, 1),
            colLabels=[
                "组别",
                "时长 ms",
                "400 ms 膝差",
                "可测",
                "达深",
                "制动",
                "反向",
                "完整成功",
                "时长差 ms",
                "制动差 次",
                "反向差 次",
            ],
            colWidths=[
                0.167,
                0.082,
                0.104,
                0.062,
                0.064,
                0.064,
                0.064,
                0.093,
                0.101,
                0.1,
                0.099,
            ],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        for (i, j), cell in table.get_celld().items():
            cell.set_edgecolor("white")
            bg = (
                (ink if j < 8 else teal)
                if not i
                else ("#F1F6F8" if i % 2 else "#FBFCFD")
            )
            fg = ink if i else "white"
            if i and j >= 8 and i != 2:
                change = changes[i - 1, j - 8]
                if change:
                    bg, fg = ("#E0F4EC", teal) if change > 0 else ("#FCEBE2", warm)
            cell.set_facecolor(bg)
            cell.get_text().set_color(fg)
        for y, text in (
            (
                0.78,
                "时长和降幅只统计首次失稳前的动作。表中膝差为 400 ms 时左右膝屈曲增量之差的绝对值，按可测次数取均值，缺测不补零。",
            ),
            (
                0.35,
                "达到深度、制动、反向和完整蹲起分别计数。完整成功要求稳定回站。差值仅描述本轮配对测评中的变化。",
            ),
        ):
            fig.text(0.039, y / height, text, color=muted, fontsize=11)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "ablation.png", dpi=145)
