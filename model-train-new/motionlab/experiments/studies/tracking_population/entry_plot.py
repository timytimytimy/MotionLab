"""Report the same ten standing conditions at every audit, without learning or simulation."""

from pathlib import Path
from statistics import mean

from matplotlib import font_manager
from matplotlib.figure import Figure

from motionlab.experiments.studies._shared.graphics import FONT

from .collect import check, rows

INK = "#142f45"
GREY = "#536d7d"
TEAL = "#00736d"
RUST = "#bd491b"


def render(folder):
    data = rows(folder / "standing.csv")
    closed = [r for r in rows(folder / "closed.csv") if r["initial"] == "zero"]
    training = rows(folder / "training.csv")
    x = [int(r["step"]) for r in data]
    y = list(range(0, 101, 20))
    groups = [[r for r in closed if int(r["step"]) == s] for s in y]
    check(
        x == list(range(0, 101, 5))
        and all(len(g) == 10 for g in groups)
        and len(training) == 5,
        "Incomplete standing panels",
    )
    font = font_manager.FontProperties(fname=FONT)
    fig = Figure(figsize=(12.6, 8.3), facecolor="white")

    def label(x, y, msg, size, color=INK):
        fig.text(x, y, msg, fontproperties=font, fontsize=size, color=color)

    label(0.065, 0.931, "从站立开始，训练 100 轮后改变了什么？", 22)
    label(
        0.066,
        0.882,
        "同一组 10 个站姿   /   每轮 2,048 次决策   /   原生物理每 2 毫秒积分，策略每 40 毫秒决策",
        12,
        GREY,
    )
    axes = fig.subplots(2, 2).flat
    fig.subplots_adjust(
        left=0.07, right=0.96, bottom=0.15, top=0.785, wspace=0.23, hspace=0.61
    )
    titles = [
        "关噪跟踪累计分   /   含严格失败后的得分",
        "首个 40 毫秒最大越界   /   度，逐人取峰值再平均",
        "关噪通过首个 40 毫秒   /   共 10 个站姿",
        "带噪站立通过首个 40 毫秒   /   按 20 轮分组",
    ]
    for i, ax in enumerate(axes):
        ax.set_title(
            titles[i], loc="left", fontproperties=font, fontsize=13, color=INK, pad=13
        )
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#cbdbde")
        ax.grid(axis="y", color="#dfebef")
        ax.tick_params(colors=GREY, length=0, pad=6, labelsize=10)
        ax.set_axisbelow(True)
        if i < 3:
            ax.set_xticks(y)
            ax.set_xlim(-2, 102)
            ax.set_xlabel(
                "训练轮次", fontproperties=font, color=GREY, fontsize=10, labelpad=5
            )
    a, b, c, d = fig.axes

    def line(ax, t, v, color, legend="", top=True):
        ax.plot(
            t,
            v,
            color=color,
            lw=2.3,
            ls="-" if top else "--",
            marker="o" if top else "s",
            markersize=4.5 if top else 6.5,
            markerfacecolor=color if top else "white",
            markeredgewidth=1.5,
            label=legend,
            zorder=4 if top else 3,
        )

    line(a, x, [float(r["tracking_reward_sum"]) for r in data], TEAL)
    a.set_ylim(bottom=0)
    line(
        b,
        y,
        [mean(float(r["peak40_deg"]) for r in g) for g in groups],
        RUST,
        "全身最严重关节",
        False,
    )
    line(
        b,
        y,
        [mean(float(r["peak_knee40_deg"]) for r in g) for g in groups],
        TEAL,
        "双膝中较严重的一侧",
    )
    b.set_ylim(bottom=0, top=6.25)
    line(c, x, [int(r["recruit_strict40"]) for r in data], RUST, "募集激活起步", False)
    line(c, x, [int(r["zero_strict40"]) for r in data], TEAL, "零激活起步（训练设置）")
    c.set_ylim(-0.46, 10.25)
    c.set_yticks([0, 2, 4, 6, 8, 10])
    for ax in (b, c):
        ax.legend(loc="upper right", prop=font, frameon=False, labelcolor=INK)
    pct = [100 * int(r["strict40"]) / int(r["standing"]) for r in training]
    bars = d.bar(range(len(pct)), pct, width=0.61, color=TEAL)
    d.set_xticks(range(len(pct)), [f"{r['first']}–{r['last']}" for r in training])
    d.set_xlabel("训练轮次", fontproperties=font, fontsize=10, color=GREY, labelpad=5)
    d.yaxis.set_major_formatter("{x:g}%")
    d.set_ylim(0, max(1, max(pct) * 1.27))
    d.bar_label(
        bars,
        [f"{r['strict40']} / {r['standing']}" for r in training],
        padding=6,
        color=INK,
        fontsize=10,
    )
    label(
        0.068,
        0.052,
        "跟踪分按示范点偏差判停。严格复验同时检查关节限位、支撑等条件。带噪首步通过只代表一次尝试，不能视作完成蹲起。",
        11,
        GREY,
    )
    fig.savefig(folder / "curves.png", dpi=150)


if __name__ == "__main__":
    render(Path(__file__).with_name("entry-results"))
