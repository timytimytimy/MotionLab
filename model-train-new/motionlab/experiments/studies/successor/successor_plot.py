"""Plot verified trajectories, training-window outcomes, and consecutive counts."""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties, fontManager

from motionlab.experiments.studies._shared.course import log, read, table
from motionlab.experiments.studies._shared.environment import PERIOD
from motionlab.experiments.studies._shared.graphics import FONT
from motionlab.experiments.studies.successor.successor_report import (
    cycles,
    policy_report,
)


def coverage(out, name):
    """Show all commanded depths, including every failure and unscored cycle."""
    grid = read(out / f"{name}-grid.csv")
    if not grid or not all(int(r["requested_cycles"]) == 3 for r in grid):
        return
    goals = np.array([int(float(r["goal_mm"])) for r in grid])
    counts = np.array([int(float(r["consecutive"])) for r in grid])
    first = np.array([float(r["first_error_mm"]) for r in grid])
    ok = np.arange(1, 4)[:, None] <= counts[None, :]
    failed_here = np.arange(3)[:, None] == counts[None, :]
    fig, (a, b) = plt.subplots(2, 1, figsize=(13.5, 6.6), height_ratios=(0.75, 1))
    fig.subplots_adjust(left=0.092, bottom=0.154, right=0.916, top=0.781, hspace=0.47)
    fig.text(
        0.042,
        0.919,
        f"连续控制范围    /    {len(goals)} 个深度口令中，{ok[-1].sum()} 个连续完成三蹲",
        fontsize=20,
        color="#102d47",
    )
    fig.text(
        0.042,
        0.851,
        "一个格子代表一个口令的一次动作。绿色为通过，橙色为首次失败，灰色为之后不再计入的动作。",
        fontsize=11,
        color="#526e82",
    )
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.set(xlim=(goals[0] - 0.5, goals[-1] + 0.5), xticks=goals[::5])
        ax.tick_params(length=0, pad=8, labelsize=10)
    col = np.where(ok, "#008676", np.where(failed_here, "#db602d", "#e5ecf1"))
    for k in range(3):
        a.bar(goals, 0.92, bottom=2.05 - k, color=col[k], width=0.92)
        a.text(
            1.012,
            (2.5 - k) / 3,
            f"{ok[k].sum()}/{len(goals)}",
            fontsize=12,
            va="center",
            transform=a.transAxes,
        )
    a.set(
        ylim=(0, 3),
        yticks=[2.5, 1.5, 0.5],
        yticklabels=["第 1 蹲", "第 2 蹲", "第 3 蹲"],
    )
    a.tick_params(labelbottom=False)
    b.axhspan(0, 5, color="#edf6fb")
    b.plot(goals, first, color="#3078b0", lw=1.6)
    for idx, label, color, marker in (
        (goals % 20 != 0, "其余口令", "#3078b0", "o"),
        (goals % 20 == 0, "最初五档", "#23405e", "D"),
    ):
        b.scatter(
            goals[idx],
            first[idx],
            s=15 if marker == "o" else 40,
            color=color,
            label=label,
            marker=marker,
            zorder=3,
        )
    b.set(
        ylim=(min(0, first.min()) - 0.1, max(5, first.max()) + 0.1),
        yticks=np.arange(6),
        ylabel="首蹲实测值减口令（mm）",
        xlabel="目标重心下降量（mm）",
    )
    b.legend(loc="upper right", ncol=2, frameon=False)
    fig.text(
        0.043,
        0.031,
        "固定标准人体，每个口令从同一站姿独立开始。三次动作之间不重置。首蹲允许高于口令 0 至 5 mm，各次均须通过完整物理验收。",
        fontsize=10,
        color="#526e82",
    )
    fig.savefig(out / f"{name}-coverage.png", dpi=160, facecolor="white")
    plt.close(fig)


def plot(root, out, name):
    fontManager.addfont(FONT)
    mpl.rcParams.update(
        {
            "font.family": FontProperties(fname=FONT).get_name(),
            "axes.unicode_minus": False,
            "font.size": 11,
            "text.color": "#152f45",
            "axes.labelcolor": "#465d6e",
            "axes.edgecolor": "#c5d3dd",
            "xtick.color": "#506779",
            "ytick.color": "#506779",
            "lines.linewidth": 2.1,
        }
    )
    clean = root / name / "check"
    previous = root / "group-fixed/grid"
    before = {r["goal_mm"]: r for r in table(previous)}
    after = {r["goal_mm"]: r for r in table(clean)}
    goals = [g for g in [120, 140, 160, 180, 200] if after[g]["consecutive"] >= 3]
    if goals[:3] != [120, 140, 160]:
        raise ValueError("Need three validated commands")
    colors = ["#2269AF", "#00856c", "#d05724", "#7049BA", "#BD3568"]
    grey = "#9aaeBD"
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.9))
    fig.subplots_adjust(
        left=0.076, right=0.965, top=0.823, bottom=0.15, hspace=0.615, wspace=0.235
    )
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dbe7ee", linewidth=0.8)
        ax.set_axisbelow(True)
    fig.text(
        0.04,
        0.94,
        f"同一套 354 路肌肉网络    /    {len(goals)} 个深度口令各连续完成三蹲",
        fontsize=21,
    )
    fig.text(
        0.04,
        0.898,
        "固定站姿，关闭探索。每档连续运行 7.83 秒，中间不重置。实测轨迹来自重新加载权重后的独立物理验证。",
        color="#4f697a",
        fontsize=12.1,
    )

    def title(a, s):
        a.set_title(s, loc="left", pad=15, fontsize=14)

    def depth(folder, g):
        with np.load(folder / f"{g}.npz", allow_pickle=False) as data:
            return data["metrics"][:, 2]

    a, b, c, d = axes.flat
    title(a, "01    三次下蹲、起身与回站")
    for j, g in enumerate(goals):
        path = clean / f"{g}.npz"
        if sum(r["strict"] for r in cycles(path, g)) < 3:
            raise ValueError("Independent validation failed")
        z = np.r_[0.0, depth(clean, g)[: 3 * PERIOD]]
        a.plot(np.arange(len(z)) * 0.01, z, c=colors[j], label=f"{g} mm")
    for x in [2.61, 5.22]:
        a.axvline(x, color=grey, lw=1.0, ls=":")
    a.set(
        xlim=(0, 7.83),
        xticks=[0, 1, 2.61, 4, 5.22, 6.5, 7.83],
        xlabel="连续仿真时间（秒）",
        ylabel="重心下降量（mm）",
        ylim=(-5, goals[-1] + 38),
    )
    a.legend(
        ncol=len(goals),
        loc="upper left",
        frameon=False,
        fontsize=9,
        borderaxespad=0,
        handlelength=1.3,
        columnspacing=1.1,
    )
    title(b, "02    160 mm 的第二蹲能否跟上第一蹲")
    for folder, color, label in [
        (previous, "#B95739", "训练前"),
        (clean, "#007b69", "训练后"),
    ]:
        z = depth(folder, 160)
        err = z[PERIOD : PERIOD + 120] - z[:120]
        b.plot(np.arange(1, 121) * 0.01, err, color=color, label=label)
        if folder == previous:
            i = err.argmin()
            b.plot((i + 1) * 0.01, err[i], "o", color=color)
            b.annotate(
                f"{err[i]:.1f} mm",
                ((i + 1) * 0.01, err[i]),
                xytext=(0, 22),
                ha="center",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
                textcoords="offset points",
                color=color,
            )
    b.set(
        xlim=(0, 1.2),
        xticks=np.arange(0, 1.21, 0.2),
        xlabel="第二蹲开始后（秒）",
        ylabel="第二蹲下降量减第一蹲（mm）",
    )
    b.legend(loc="upper left", frameon=False, ncol=2, fontsize=10)
    title(c, "03    第二蹲与第三蹲的实际训练过程")
    for k, g in enumerate(goals[1:]):
        for j, run in enumerate(["recur", "triple"]):
            records = log(root / f"{run}{g}")
            x = np.array([r["steps"] for r in records]) / 1.0e4
            e = np.array([r["zerr"] for r in records])
            c.plot(
                x,
                e,
                "o-" if j == 0 else "s--",
                ms=3.8,
                c=colors[k + 1],
                label=f"{g} mm 第{j + 2}蹲",
            )
    c.set(
        xlabel="每段累计训练控制步（万）",
        ylabel="窗口内重心下降量最大偏差（mm）",
        ylim=(-1, None),
        xlim=(0, None),
    )
    c.legend(loc="upper right", ncol=2, fontsize=9, frameon=False)
    title(d, "04    同一起点连续通过几蹲，最多三次")
    keys = [120, 140, 160, 180, 200]
    xx = np.arange(len(keys))
    for i, group in enumerate([before, after]):
        v = [group[k]["consecutive"] for k in keys]
        bars = d.bar(
            xx + (0.2 if i else -0.2),
            v,
            0.36,
            label=("训练后" if i else "训练前"),
            color=("#007b69" if i else "#adc8e0"),
        )
        d.bar_label(bars, fmt="%d", padding=3, fontsize=10)
    d.set(
        xlabel="目标深度（mm）",
        xticks=xx,
        xticklabels=keys,
        yticks=range(4),
        ylim=(0, 3.9),
        ylabel="连续通过次数",
    )
    d.legend(frameon=False, ncol=2, loc="upper right", fontsize=10)
    fig.text(
        0.048,
        0.070,
        "第三图按各自的实际仿真步数绘制。训练窗口由 0.65 秒逐步延至 2.61 秒，偏差相对于自身首蹲。短窗口不能当成完整动作。",
        fontsize=10,
        color="#506779",
    )
    fig.text(
        0.048,
        0.039,
        "通过要求包括达到目标且超出不超过 5 mm，双脚持续承重，脚部与重心水平位移均小于 30 mm，独立关节无越界，末段完成回站。",
        fontsize=10,
        color="#506779",
    )
    fig.savefig(out / f"{name}-training.png", dpi=160, facecolor="white")
    plt.close(fig)
    if (root / name / "other/nominal.csv").is_file():
        policy_report(root, out, name)
        coverage(out, name)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("root", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("name")
    plot(**vars(a.parse_args()))
