"""Draw the public summary from numerical results. No weights or cloud access."""

import argparse
import csv
from pathlib import Path
from statistics import fmean

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm


def read(root, table):
    with (root / f"study56-{table}.csv").open() as f:
        return list(csv.DictReader(f))


def draw(src, out, font):
    if font:
        fm.fontManager.addfont(font)
        mpl.rcParams["font.family"] = fm.FontProperties(fname=font).get_name()
    mpl.rcParams.update(
        {
            "axes.unicode_minus": False,
            "font.size": 11,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.edgecolor": "#B9CED5",
            "xtick.color": "#45616F",
            "ytick.color": "#45616F",
            "text.color": "#132E3B",
            "axes.labelcolor": "#45616F",
            "axes.axisbelow": True,
        }
    )
    base, trace, noise = [read(src, x) for x in ("arms", "curves", "exploration")]
    green, blue, amber, plum = "#007A68", "#245CB7", "#B95610", "#75538B"
    titles = [
        "集中学习",
        "混合学习",
        "价值网络",
        "价值网络＋身体预测",
        "集中学习＋保护 94 项",
        "集中学习＋关闭保护",
        "混合学习＋保护 94 项",
    ]
    labels = ("focus", "mix", "value", "forecast", "focus", "unguarded", "mix")
    groups = []
    for index, label in enumerate(labels):
        group = [
            r
            for r in base
            if r["name"].endswith("-" + label)
            and r["name"] != "s56b-value-mix"
            and (r["name"].startswith("s56c-") == (index >= 4))
        ]
        groups.append(sorted(group, key=lambda r: int(r["seed"])))
    if not all(len(g) == 3 for g in groups):
        raise ValueError("Need all three seeds per arm")
    fig = plt.figure(figsize=(14.6, 9.3), facecolor="white")
    fig.text(
        0.056,
        0.931,
        "学会一个新站距后，原来的动作还能保留多少？",
        size=23,
        weight="bold",
    )
    fig.text(
        0.057,
        0.884,
        "原版 354 路肌肉人体    /    目标站距 260 mm    /    每组 8,192 次尝试，其中目标 1,024 次    /    三个独立训练种子",
        color="#46606D",
        size=12,
    )

    def panel(x, y, w, h, title):
        a = fig.add_axes([x, y, w, h])
        a.tick_params(length=0, pad=6)
        a.grid(axis="y", color="#DEEAED", lw=1)
        fig.text(x - 0.02, y + h + 0.034, title, size=14, weight="bold")
        return a

    def learning(group):
        ids = {r["name"] for r in group}
        return [r for r in trace if r["name"] in ids]

    a = panel(0.078, 0.545, 0.35, 0.244, "训练时的目标动作成功率（含探索）")
    for i, color in [(4, green), (1, blue), (2, amber), (3, plum)]:
        lines = learning(groups[i])
        rate = [
            100
            * fmean(
                int(r["target_hits"]) / 64
                for r in lines
                if k <= int(r["update"]) < k + 4
            )
            for k in (1, 5, 9, 13)
        ]
        a.plot(range(4), rate, "o-", lw=2.5, ms=6, color=color, label=titles[i])
    a.set_xticks(range(4), ["1–4 轮", "5–8 轮", "9–12 轮", "13–16 轮"])
    a.set_yticks([20, 30, 40, 50, 60], ["20%", "30%", "40%", "50%", "60%"])
    a.set_ylim(20, 63)
    a.set_xlim(-0.1, 3.12)
    a.legend(
        loc="lower left",
        bbox_to_anchor=(-0.02, -0.40),
        frameon=False,
        ncol=2,
        fontsize=9.7,
        columnspacing=1.3,
    )
    b = panel(0.078, 0.135, 0.35, 0.224, "固定策略只换探索方式（目标条件）")
    b.set_yticks([0, 20, 40, 60, 80])
    b.set_ylim(0, 84)
    b.set_ylabel("成功次数 / 192")
    for j, title in enumerate(["独立肌肉方向", "协同＋独立残差"]):
        heights = [int(r["hits"]) for r in noise[3 * j : 3 * j + 3]]
        bars = b.bar(
            np.arange(3) + (j - 0.5) * 0.34,
            heights,
            0.31,
            color=[blue, amber][j],
            label=title,
        )
        b.bar_label(bars, padding=3, size=11)
    b.set_xticks(range(3), ["逐次独立", "相关 160 ms", "相关 720 ms"])
    b.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.36),
        frameon=False,
        ncol=2,
        fontsize=10,
    )
    fig.text(0.48, 0.823, "关闭噪声后的独立复验", size=14, weight="bold")
    fig.text(
        0.48,
        0.779,
        "每列对应一个种子。总分为原 256 项中成功的条件数。",
        size=11,
        color="#46606D",
    )
    cols = [0.695, 0.758, 0.821, 0.922]
    fig.text(0.48, 0.726, "学习方案", color="#4E6472", size=10.7)
    for x, s in zip(cols, ["种子 7", "种子 19", "种子 42", "目标通过"], strict=True):
        fig.text(x, 0.726, s, ha="center", color="#4E6472", size=10.7)
    entries = [("原学生基线", [94] * 3, 0)] + [
        (t, [int(r["all16"]) for r in g], sum(int(r["target16"]) for r in g))
        for t, g in zip(titles, groups, strict=True)
    ]
    for j, (label, scores, hits) in enumerate(entries):
        y = 0.665 - 0.061 * j
        fig.add_artist(
            mpl.patches.Rectangle(
                (0.47, y - 0.019),
                0.491,
                0.056,
                facecolor=(
                    "#E3F6EF" if j == 5 else "#F3F7F9" if j % 2 == 0 else "white"
                ),
                edgecolor="none",
                transform=fig.transFigure,
            )
        )
        fig.text(0.48, y, label, size=11.2, weight="bold" if j in (0, 5) else "regular")
        for x, n in zip(cols[:3], scores, strict=True):
            fig.text(x, y, str(n), ha="center", size=13)
        fig.text(
            cols[-1],
            y,
            f"{hits}/3" if j else "未通过",
            ha="center",
            size=11.5,
            color=green if hits else "#637A84",
            weight="bold" if hits else "normal",
        )
    fig.text(0.48, 0.163, "目标通过指从站立蹲到 400–405 mm 并稳定回站。", size=11)
    fig.text(
        0.48,
        0.121,
        "未标明保护范围的组只覆盖本次采到的 3 个原成功条件。",
        size=10.5,
        color="#46606D",
    )
    fig.text(
        0.48,
        0.082,
        "左图曲线按四轮合并，每点汇总三个种子的 768 次目标尝试。",
        size=10.5,
        color="#46606D",
    )
    fig.savefig(out, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--font", type=Path)
    a = p.parse_args()
    draw(a.src, a.out, a.font)
