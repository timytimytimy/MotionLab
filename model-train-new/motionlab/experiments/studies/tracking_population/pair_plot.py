"""Render training, no-noise verification and measured time from the two-arm CSVs."""

from itertools import accumulate
from pathlib import Path
from statistics import mean

from matplotlib import font_manager
from matplotlib.figure import Figure

from motionlab.experiments.studies._shared.graphics import FONT

from .collect import check, rows

INK = "#132e3e"
MUTED = "#486475"
STYLES = {"A": ("#036b77", "o"), "BC": ("#c95117", "s")}


def render(directory):
    training = rows(directory / "training.csv")
    panels = rows(directory / "standing.csv")
    font = font_manager.FontProperties(fname=FONT)
    fig = Figure(figsize=(13.5, 8.4), facecolor="white")

    def label(x, y, t, size=13, color=INK):
        fig.text(x, y, t, fontproperties=font, fontsize=size, color=color)

    def strict_limit(r):
        if r["zero_first_limit_ms"]:
            return min(40, float(r["zero_first_limit_ms"]))
        check(
            r["zero_strict40"] == "True",
            "A censored standing event needs a different summary",
        )
        return 40.0

    points = [0, 5, 10, 15, 20]
    axes = fig.subplots(2, 2).flatten()
    fig.subplots_adjust(
        left=0.076, right=0.96, top=0.788, bottom=0.14, wspace=0.25, hspace=0.58
    )
    label(0.075, 0.932, "十条深蹲示范    /    两组跟踪专家", 22)
    label(
        0.075,
        0.883,
        "同一组人体与目标，每轮 2,048 次决策。关噪复验从站立开始，使用相同的十个起点。",
        12,
        MUTED,
    )
    label(0.632, 0.938, "●   A    Transformer", 14, STYLES["A"][0])
    label(0.796, 0.938, "■   B+C    六层 MLP", 14, STYLES["BC"][0])
    titles = [
        "从站立到首次越界    /    毫秒",
        "关噪跟踪累计分    /    从站立开始",
        "带噪训练每步平均奖励    /    全部起点",
        "累计采样与 PPO 更新    /    分钟",
    ]
    for ax, title in zip(axes, titles, strict=True):
        ax.set_title(
            title, loc="left", fontproperties=font, fontsize=13, pad=13, color=INK
        )
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#cad8df")
        ax.tick_params(colors=MUTED, length=0, pad=6, labelsize=10)
        ax.grid(axis="y", color="#dfe8ec", linewidth=0.9)
        ax.set_axisbelow(True)
        ax.set_xlim(-0.3, 20.4)
        ax.set_xticks(points)
        ax.set_xlabel(
            "训练轮次", fontproperties=font, color=MUTED, labelpad=5, fontsize=10
        )
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    for name, (color, marker) in STYLES.items():
        arm = [r for r in training if r["arm"] == name]
        groups = [
            [r for r in panels if r["arm"] == name and int(r["step"]) == i]
            for i in points
        ]
        steps = [int(r["step"]) for r in arm]
        check(
            steps == list(range(1, 21)) and all(len(x) == 10 for x in groups),
            "Pair is incomplete",
        )
        data = [
            (points, [mean(map(strict_limit, x)) for x in groups]),
            (
                points,
                [mean(float(r["tracking_reward_sum"]) for r in x) for x in groups],
            ),
            (steps, [float(r["mean_reward"]) for r in arm]),
            (
                [0, *steps],
                [
                    0,
                    *accumulate(
                        (float(r["update_s"]) + float(r["rollout_s"])) / 60 for r in arm
                    ),
                ],
            ),
        ]
        for i, (ax, (x, y)) in enumerate(zip(axes, data, strict=True)):
            ax.plot(
                x,
                y,
                color=color,
                linewidth=2.25,
                ls="-" if name == "A" else "--",
                marker=marker,
                markersize=(7 if name == "A" else 4.5) if i < 2 else 3.2,
                markerfacecolor="white" if name == "A" else color,
                markeredgewidth=1.6,
            )
    axes[0].axhline(40, ls=":", lw=1.4, color=MUTED)
    axes[0].set_ylim(0, 44)
    axes[0].text(
        0.2, 36, "首个控制周期 40 ms", fontproperties=font, color=MUTED, fontsize=10
    )
    axes[3].set_ylim(bottom=0)
    label(
        0.075,
        0.047,
        "越界时间在 40 ms 截止。累计分使用训练停止条件，不能替代严格蹲起验收。计时不含初始化、存盘和独立复验。",
        11,
        MUTED,
    )
    fig.savefig(directory / "curves.png", dpi=150)


if __name__ == "__main__":
    render(Path(__file__).with_name("paired-results"))
