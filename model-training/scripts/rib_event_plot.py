"""Render accepted control windows and rejected candidate sweeps separately."""

import os
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from balance_review import load
from matplotlib.font_manager import FontProperties, fontManager


def plot(src, target):
    path = os.getenv(
        "SQUAT_FONT", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )
    fontManager.addfont(path)
    mpl.rcParams.update(
        {
            "font.family": FontProperties(fname=path).get_name(),
            "axes.unicode_minus": False,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#AEC1CB",
            "axes.labelcolor": "#37546A",
            "xtick.color": "#456071",
            "ytick.color": "#456071",
            "font.size": 12,
        }
    )
    w = load(src, "witness")
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.2), dpi=135)
    fig.subplots_adjust(top=0.71, bottom=0.23, left=0.07, right=0.97, wspace=0.23)
    navy = "#142E46"
    red = "#C34E33"
    blue = "#2760B3"
    teal = "#00836C"
    fig.text(
        0.043,
        0.9,
        "徒手浅蹲   /   右肩胛与胸廓何时相交",
        color=navy,
        size=23,
        weight="bold",
    )
    fig.text(
        0.045,
        0.831,
        "438 路肌肉驱动     ·     原始仿真记录     ·     两个步长的候选位姿均被拒绝",
        size=13,
        color="#486375",
    )
    a, b = axes
    for ax in axes:
        ax.grid(axis="y", color="#E1E9EF")
        ax.set_axisbelow(True)
    a.set_title("已接受的控制窗   ·   右侧间隙（mm）", loc="left", color=navy, pad=16)
    dataset = load(src, "ablate-free0.5")
    for key, label, c in (
        ("only", "只改变肩带指令", blue),
        ("omit", "肩带保持初值", teal),
        ("all", "原全身指令", red),
    ):
        v = np.array(dataset[key]["trace"])
        a.plot(v[:, 0], v[:, 3], label=label, color=c, lw=2.3)
        a.scatter(*v[-1, [0, 3]], color=c, s=32, zorder=3)
    a.set(xlabel="时间（ms）", xlim=(0, 240), ylim=(0, None))
    a.legend(frameon=False, fontsize=10, loc="best")
    b.set_title(
        "未执行的候选子步   ·   右侧间隙（微米）", loc="left", color=navy, pad=16
    )
    for key, label, c in (("free0.25", "0.25 ms", blue), ("free0.5", "0.5 ms", red)):
        d = w[key]
        v = np.array(d["trace"])
        x = 100 * np.mean(d["contact_fraction"])
        before = v[:, 0] * 100 < x
        b.plot(
            [*(100 * v[before, 0]), x],
            [*(1000 * v[before, 2]), 0],
            color=c,
            label=label,
            lw=2.5,
        )
        b.scatter(x, 0, color=c, s=48, zorder=3)
        b.text(x + 1, 0.37, f"{x:.1f}%", color=c, size=12)
    b.legend(frameon=False)
    b.set(xlabel="从子步起点到候选姿态的插值比例（%）", xlim=(-1, 100), ylim=(-0.28, 8))
    b.axhline(0, color="#8195A3", lw=1)
    fig.text(
        0.044,
        0.081,
        "左图使用 0.5 ms 步长。肩带保持初值时，右胸锁关节先越界。只改变肩带时，重心仅下降约 0.9 mm。",
        color=navy,
        size=11,
    )
    fig.text(
        0.044,
        0.034,
        "右图展示原全身指令的几何插值。零点标记网格开始相交的位置，不能据此推断实际穿透深度。",
        color=navy,
        size=11,
    )
    fig.savefig(target)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]), Path(sys.argv[2]))
