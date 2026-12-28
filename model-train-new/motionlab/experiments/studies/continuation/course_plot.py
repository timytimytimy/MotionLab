"""Plot real serial trials and policy search history, never extrapolated success."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties, fontManager

from motionlab.experiments.studies._shared.course import log, read, save, table
from motionlab.experiments.studies._shared.graphics import FONT


def data(root, out, *, final=False):
    verified, extra = (
        (root / "group-fixed/grid", root / "group-fixed/extra")
        if final
        else (root / "grid200", root / "extra200")
    )
    groups = [json.loads((p / "verified.json").read_text()) for p in (verified, extra)]
    if len({g["sha256"] for g in groups}) != 1 or groups[0]["reps"] < 3:
        raise ValueError(
            "The dense command grid must come from a single frozen checkpoint"
        )
    rows = sorted(table(verified) + table(extra), key=lambda e: e["goal_mm"])
    if [r["goal_mm"] for r in rows] != list(range(120, 201)):
        raise ValueError("Incomplete grid")
    for r in rows:
        r["cycles_requested"] = groups[0 if r["goal_mm"] % 5 == 0 else 1]["reps"]
    save(out / ("goal-final.csv" if final else "goal-grid.csv"), rows)
    return rows


def chart(root, out):
    out.mkdir(exist_ok=True, parents=True)
    before = data(root, out)
    rows = data(root, out, final=True)
    fontManager.addfont(FONT)
    mpl.rcParams.update(
        {
            "font.family": FontProperties(fname=FONT).get_name(),
            "axes.unicode_minus": False,
            "font.size": 11,
            "axes.labelcolor": "#425569",
            "xtick.color": "#425569",
            "ytick.color": "#425569",
            "text.color": "#11283e",
            "axes.edgecolor": "#d2dce6",
            "lines.linewidth": 2.1,
        }
    )
    green, blue, rust, light = "#008475", "#3467b2", "#bf4c22", "#c6daed"
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.2))
    fig.subplots_adjust(
        left=0.074, right=0.96, bottom=0.134, top=0.826, hspace=0.62, wspace=0.265
    )

    def field(k):
        return np.array([float(row[k]) for row in rows])

    g = field("goal_mm")
    ok = field("accurate").astype(bool)
    fig.text(
        0.04,
        0.94,
        f"120–200 mm 蹲幅控制     /     {ok.sum()} 个口令通过，共 {len(rows)} 个",
        fontsize=21,
    )
    fig.text(
        0.04,
        0.893,
        "同一份肌肉网络，固定身材与站姿。各口令分别从站立起步，关闭探索，检查整次蹲起与回站。",
        fontsize=12,
        color="#4c657a",
    )
    a, b, c, d = axes.flat
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e1e9f0")

    def title(ax, caption):
        ax.set_title(caption, loc="left", fontsize=14, pad=13)

    title(a, "01    首次从 160 加深至 200 mm 的过程")
    r = log(root / "advance-proof")
    z0 = log(root / "hold-proof")[-1]["depth"]
    t = np.r_[0.0, [p["steps"] for p in r]] / 1e4
    peaks = np.r_[z0, [p["depth"] for p in r]]
    a.axhspan(200, 205, color="#e0f2eb")
    a.plot(t, peaks, "o-", color=green, ms=4)
    a.set(xlabel="本段累计控制步数（万）", ylabel="下降量（mm）", ylim=(157, 210))
    a.annotate(
        f"{peaks[-1]:.2f} mm",
        xy=(t[-1], peaks[-1]),
        xytext=(-5, 9),
        textcoords="offset points",
        ha="right",
        color=green,
    )
    title(b, "02    口令与实测蹲幅之差，间隔 1 mm")
    err = field("first_error_mm")
    b.axhspan(0, 5, color="#ecf6f2")
    b.axhline(0, c="#649a8c", lw=1)
    b.axhline(5, c="#649a8c", lw=1)
    b.scatter(g[ok], err[ok], color=green, s=13, label="严格通过", zorder=5)
    misses = [r for r in before if not r["accurate"]]
    if misses:
        b.scatter(
            [r["goal_mm"] for r in misses],
            [r["first_error_mm"] for r in misses],
            s=36,
            marker="x",
            color=rust,
            label="联合训练前的失败点",
            zorder=6,
        )
    if (~ok).any():
        b.scatter(
            g[~ok],
            err[~ok],
            color=rust,
            s=42,
            marker="x",
            lw=2,
            label="未通过",
            zorder=6,
        )
    b.set(
        xlabel="目标蹲幅（mm）",
        ylabel="实测减目标（mm）",
        xlim=(117, 203),
        ylim=(min(-1, err.min() - 0.4), max(6, err.max() + 0.4)),
    )
    b.legend(loc="lower left", ncol=2, fontsize=10, frameon=False)
    title(c, "03    蹲得更深时，水平漂移接近上限")
    c.plot(g, field("drift_mm"), color=blue, label="重心最大水平偏移")
    c.plot(g, field("foot_mm"), color=green, label="足部最大位移")
    c.axhline(30, color=rust, ls="--", lw=1.5)
    c.text(120, 31, "验收上限 30 mm", fontsize=10, color=rust)
    c.set(xlim=(117, 203), ylim=(0, 35), xlabel="目标蹲幅（mm）", ylabel="位移（mm）")
    c.legend(loc="upper left", bbox_to_anchor=(0, 0.84), fontsize=10, frameon=False)
    title(d, "04    160 mm 的独立肌肉兴奋误差试验")
    noise = read(out / "goal-recovery.csv")
    idx = np.arange(3)
    for j, (fieldname, name, color) in enumerate(
        [("controlled", "稳定回站", light), ("strict_hits", "严格命中", green)]
    ):
        vals = [
            int(
                next(
                    r
                    for r in noise
                    if r["procedure"] == meth and r["noise_seed"] == "111017"
                )[fieldname]
            )
            for meth in ("ppo", "margin", "hold")
        ]
        d.bar(idx + (j - 0.5) * 0.34, vals, width=0.32, color=color, label=name)
        for i, v in enumerate(vals):
            d.text(i + (j - 0.5) * 0.34, v + 0.9, str(v), ha="center", size=11)
    d.set(
        xticks=idx,
        xticklabels=["整蹲 PPO", "常规余量优化", "回站强化"],
        ylabel="64 次中通过的次数",
        ylim=(0, 52),
    )
    d.legend(loc="upper left", fontsize=10, frameon=False)
    fig.text(
        0.04,
        0.05,
        "严格命中要求双脚承重、无独立关节越界、完成回站且实测在目标至目标 + 5 mm 内。稳定回站不要求深度。",
        fontsize=10.5,
        color="#4c657a",
    )
    fig.text(
        0.04,
        0.022,
        "同一训练种子的结果。加深曲线含全部候选试验成本，未计入前序训练。口令覆盖只统计首蹲，不代表能连续完成。",
        fontsize=10.5,
        color="#4c657a",
    )
    fig.savefig(out / "course.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    chart(**vars(p.parse_args()))
