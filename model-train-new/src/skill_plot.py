"""Experiment 10. Paired deterministic checks at each PPO checkpoint."""

from pathlib import Path

import numpy as np

from graphics import FONT

GROUPS = {
    "A": "原网络 · 原奖励",
    "B": "原网络 · 新奖励",
    "C": "共享腿部网络 · 原奖励",
    "D": "共享腿部网络 · 新奖励",
}


def _gap(row):
    gap = row["gap_400_deg"]
    return np.nan if gap is None or row["valid_ms"] < 400 else float(gap)


def _index(rows, seeds, column, values):
    keys = [(r["arm"], r["seed"], r[column]) for r in rows]
    expected = {(a, s, v) for a in GROUPS for s in seeds for v in values}
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError(f"Missing, duplicate or unpaired {column} in evaluation")
    return dict(zip(keys, rows, strict=True))


def _summary(arm, trials):
    gap = np.array([_gap(r) for r in trials])
    available = gap[np.isfinite(gap)]
    n = len(trials)
    return [
        f"{arm}    {GROUPS[arm]}",
        f"{np.mean([r['valid_ms'] for r in trials]):.0f}",
        f"{available.mean():.2f}" if available.size else "—",
        f"{available.size}/{n}",
        *(
            f"{sum(int(r[k]) for r in trials)}/{n}"
            for k in ("reached", "brake", "turn", "success")
        ),
    ]


def render(out: Path, curves: list[dict], tests: list[dict]):
    """Plot training progress and final outcomes, preserving missing observations."""
    from matplotlib import font_manager, rc_context
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    seeds = sorted({r["seed"] for r in curves})
    steps = sorted({r["steps"] for r in curves})
    goals = (60, 80, 160, 180)
    if not steps or any(r["goal_mm"] != 160 for r in curves):
        raise ValueError("Expected 160 mm checkpoint evaluations")
    if any(r["steps"] != steps[-1] for r in tests):
        raise ValueError("Final evaluations must use the last checkpoint")
    data = _index(curves, seeds, "steps", steps)
    final = _index(tests, seeds, "goal_mm", goals)
    x = np.asarray(steps) / 1000
    ink, muted, grid = "#173548", "#506C80", "#DFE8ED"
    original, updated = "#A34620", "#00766C"
    font_manager.fontManager.addfont(FONT)
    family = font_manager.FontProperties(fname=FONT).get_name()
    with rc_context(
        {"font.family": family, "font.size": 11, "axes.unicode_minus": False}
    ):
        fig = Figure(figsize=(15, 10))
        axes = fig.subplots(2, 4, sharey="row")
        fig.subplots_adjust(
            left=0.124, right=0.954, top=0.801, bottom=0.45, wspace=0.18, hspace=0.44
        )

        def label(x, y, text, size=11, color=ink, align="left"):
            fig.text(x, y, text, ha=align, va="center", color=color, fontsize=size)

        label(0.042, 0.947, "徒手深蹲    /    腿部网络与奖励的四组对照", 21)
        label(
            0.956,
            0.947,
            f"每组 {len(seeds)} 个种子    ·    每个种子训练 {steps[-1]:,.0f} 步",
            12,
            muted,
            "right",
        )
        label(0.042, 0.881, "训练过程中从站立出发的无噪声测评    /    目标 160 mm", 14)
        label(
            0.956,
            0.881,
            "横轴为累计训练千步    ·    灰线为各个种子，彩线为可测种子的均值",
            11,
            muted,
            "right",
        )
        label(0.042, 0.733, "有效时长\n（ms）", 12)
        label(0.042, 0.522, "双膝差\n（°）", 12)
        label(0.042, 0.425, "可测种子数", 10, muted)

        table_data = []
        for j, arm in enumerate(GROUPS):
            color = original if arm in ("A", "C") else updated
            axes[0, j].set_title(
                f"{arm}    {GROUPS[arm]}", color=color, fontsize=12, pad=9
            )
            rows = [[data[arm, s, t] for t in steps] for s in seeds]
            for i, ax in enumerate(axes[:, j]):
                y = np.array(
                    [[_gap(r) if i else r["valid_ms"] for r in seq] for seq in rows]
                )
                n = np.isfinite(y).sum(axis=0)
                avg = np.full(len(x), np.nan)
                np.divide(np.nansum(y, axis=0), n, out=avg, where=n > 0)
                ax.plot(
                    x, y.T, color=muted, alpha=0.4, lw=1.1, marker=".", markersize=4
                )
                ax.plot(x, avg, color=color, lw=2.3, marker="o", markersize=4)
                ax.set_xticks(x[[0, (len(x) - 1) // 2, -1]] if not i else [])
                ax.yaxis.set_major_locator(MaxNLocator(4))
                ax.grid(axis="y", color=grid)
                ax.spines[:].set_visible(False)
                ax.tick_params(length=0, colors=muted, pad=6, labelsize=10)
                if i:
                    ax.set_xlim(axes[0, j].get_xlim())
                    for t, k in zip(x, n, strict=True):
                        ax.text(
                            t,
                            -0.17,
                            f"{k}",
                            ha="center",
                            va="center",
                            fontsize=10,
                            color=muted if k == len(seeds) else original,
                            transform=ax.get_xaxis_transform(),
                        )
                    if not n.any():
                        ax.text(
                            0.5,
                            0.5,
                            "无可测记录",
                            ha="center",
                            color=muted,
                            transform=ax.transAxes,
                        )
            trials = [final[arm, s, g] for s in seeds for g in goals]
            table_data.append(_summary(arm, trials))
        if any(np.isfinite(_gap(r)) for r in curves):
            axes[1, 0].set_ylim(bottom=0)
        else:
            axes[1, 0].set_yticks([])

        label(0.042, 0.363, "最终策略    /    从站立出发的四档口令", 14)
        label(
            0.956,
            0.363,
            "每个种子分别测试 60、80、160、180 mm    ·    计数分母包括全部尝试",
            11,
            muted,
            "right",
        )
        box = fig.add_axes([0.042, 0.142, 0.915, 0.188])
        box.set_axis_off()
        table = box.table(
            cellText=table_data,
            colLabels=[
                "组别",
                "有效时长 ms",
                "双膝差 °",
                "可测次数",
                "达到深度",
                "制动",
                "反向",
                "完整成功",
            ],
            colWidths=[0.237, 0.126, 0.104, 0.107, 0.116, 0.096, 0.096, 0.118],
            cellLoc="center",
            bbox=(0, 0, 1, 1),
        )
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        for (i, j), cell in table.get_celld().items():
            cell.set_edgecolor("white")
            cell.get_text().set_color(ink if i else "white")
            cell.set_facecolor(
                (updated if j == 7 else ink)
                if not i
                else ("#EFF5F7" if i % 2 else "#FAFCFC")
            )
        label(
            0.042,
            0.093,
            "双膝差取 400 ms 时左右膝屈曲增量之差的绝对值。提前失稳的尝试不补零，图下数字表示该检查点有几次可测。",
            11,
            muted,
        )
        label(
            0.042,
            0.048,
            "表内时长与角度为均值。达到目标深度、制动、反向及完整蹲起分别计数，完整成功还要求稳定回站。",
            11,
            muted,
        )
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "skill.png", dpi=145)
