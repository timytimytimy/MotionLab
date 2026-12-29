"""Render the exported tables only, without loading a checkpoint or a scene."""

from pathlib import Path
from statistics import mean

from matplotlib import font_manager
from matplotlib.figure import Figure

from motionlab.experiments.studies._shared.graphics import FONT

from .collect import rows

BASE = Path(__file__).parent
INK, MUTED, TEAL, AMBER = "#162b42", "#50657b", "#047366", "#ad4e16"


def render(directory=BASE):
    curve = rows(directory / "curve.csv")
    native = rows(directory / "standing.csv")
    epochs = sorted({int(r["step"]) for r in native})
    panels = [[r for r in native if int(r["step"]) == i] for i in epochs]
    steps = [int(r["step"]) for r in curve]
    if (
        steps != list(range(1, 21))
        or epochs != list(range(0, 21, 5))
        or any(len(a) != 10 for a in panels)
    ):
        raise ValueError("Incomplete tables")
    font = font_manager.FontProperties(fname=FONT)
    fig = Figure(figsize=(13, 8), facecolor="white")

    def title(x, y, s, size=13, col=INK):
        fig.text(x, y, s, fontsize=size, fontproperties=font, color=col)

    title(0.06, 0.931, "从站立到第一步    /    第 80 组 PPO 跟踪试验", 22)
    title(
        0.06,
        0.876,
        "固定 10 个站姿，零激活、关噪复验。左下图使用全部训练起点，每轮 2,048 次决策，含中途起步。",
        12,
        MUTED,
    )
    axes = fig.subplots(2, 2).flatten()
    fig.subplots_adjust(
        left=0.08, right=0.96, bottom=0.128, top=0.76, wspace=0.23, hspace=0.65
    )
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e0e8ed")
        ax.tick_params(colors=MUTED, length=0, pad=8, labelsize=10)
        ax.set_xlim(-0.2, 20.2)
        ax.set_xticks(epochs)

    def panel(ax, label, x, y, color, fmt):
        ax.set_title(
            label, loc="left", fontproperties=font, fontsize=13, pad=13, color=INK
        )
        ax.set_title(
            f"{y[0]:{fmt}} → {y[-1]:{fmt}}",
            loc="right",
            fontsize=12,
            fontweight="bold",
            pad=13,
            color=color,
        )
        ax.plot(x, y, lw=2.5, color=color, marker="o", markersize=4.5)

    def values(field):
        return [mean(float(r[field]) for r in p) for p in panels]

    # These two paired means are defined only when all trials crossed a limit.
    if any(not r["zero_first_limit_ms"] for r in native):
        raise ValueError("Handle censored first-limit times before plotting")
    ax = axes[0]
    panel(
        ax, "首次越界时间  ·  毫秒", epochs, values("zero_first_limit_ms"), AMBER, ".1f"
    )
    ax.axhline(40, lw=1.4, color=MUTED, ls="--")
    ax.text(0.2, 37, "首个控制周期 40 ms", color=MUTED, va="top", fontproperties=font)
    ax.set_ylim(0, max(44, 1.15 * max(values("zero_first_limit_ms"))))
    panel(
        axes[1],
        "首次越界幅度  ·  度",
        epochs,
        values("zero_first_excess_deg"),
        TEAL,
        ".3f",
    )
    axes[1].set_ylim(0, max(values("zero_first_excess_deg")) * 1.2)
    rewards = [float(r["mean_reward"]) for r in curve]
    returns = values("tracking_reward_sum")
    panel(axes[2], "带噪训练  ·  每步平均奖励", steps, rewards, INK, ".4f")
    panel(axes[3], "站立复验  ·  平均累计奖励", epochs, returns, INK, ".3f")
    for ax, series in zip(axes[2:], (rewards, returns), strict=True):
        pad = 0.025 * mean(series)
        ax.set_ylim(min(series) - pad, max(series) + pad)
    last = panels[-1]
    start = sum(r["zero_strict40"] == "True" for r in last)
    squat = sum(r["reached_returned"] == "True" for r in last)
    title(
        0.06,
        0.036,
        f"横轴为更新轮次，第 0 轮为训练前。第 20 轮严格通过 40 ms 的有 {start}/10，达到示范深度并回站的有 {squat}/10。",
        12,
        MUTED,
    )
    fig.savefig(directory / "curve.png", dpi=144)


if __name__ == "__main__":
    render()
