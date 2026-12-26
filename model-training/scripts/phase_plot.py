"""Render the real matched 40 mm rollout summary. No private body files required."""

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
from phase_review import validate


def render(source, dest):
    report = json.loads(Path(source).read_text())
    summary = validate(report)
    font = os.getenv(
        "SQUAT_FONT", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )
    font_manager.fontManager.addfont(font)
    ink = "#132F46"
    muted = "#486276"
    plt.rcParams.update(
        {
            "font.family": font_manager.FontProperties(fname=font).get_name(),
            "font.size": 12,
            "text.color": ink,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.spines.bottom": False,
            "xtick.color": muted,
            "ytick.color": muted,
        }
    )
    fig = plt.figure(figsize=(14, 8.2), facecolor="#F5F8FA")
    fig.text(
        0.055,
        0.926,
        "徒手蹲起  /  同样的推力，在哪个阶段最难恢复？",
        fontsize=23,
        weight="bold",
    )
    fig.text(
        0.055,
        0.87,
        f"40 mm 小幅蹲起    ·    躯干水平推力 ±20 N，持续 50 ms    ·    同一初始策略与噪声    ·    种子 {report['seed']}    ·    未训练",
        color=muted,
        fontsize=13,
    )
    rows = report["rows"]
    by = {(r["force_N"], r["start_ms"]): r for r in rows}
    times = sorted({t for f, t in by if f})
    ax = fig.add_axes([0.145, 0.615, 0.81, 0.18], facecolor="none")
    data = np.array(rows[0]["trace"])
    ax.plot(data[:, 0], -data[:, 1], color=ink, lw=2.5)
    ax.fill_between(data[:, 0], -data[:, 1], 0, color="#DEEAF1")
    ax.set(
        xticks=[0, 200, 400, 600, 800, 1000, 1200, 1400],
        yticks=[0, -20, -40],
        xlim=(0, 1500),
        ylim=(-47, 5),
    )
    ax.tick_params(length=0, pad=6)
    fig.text(0.055, 0.72, "无推力", fontsize=13, weight="bold")
    fig.text(0.055, 0.678, "重心高度", fontsize=12)
    fig.text(0.055, 0.64, "变化 / mm", fontsize=11, color=muted)
    for t in times:
        ax.axvline(t, linestyle=":", lw=1, color="#758FA2")
        ax.scatter(
            [t],
            [-data[t // 10 - 1, 1]],
            s=44,
            zorder=5,
            color="#24728A",
            edgecolor="white",
        )
    ax.text(1490, -29, "时间 / ms", ha="right", color=muted)
    ax.axhline(-40, c="#839AAA", ls="--", lw=1)
    ax = fig.add_axes([0.045, 0.16, 0.91, 0.36], facecolor="none")
    ax.axis("off")
    ax.set(xlim=(-0.74, len(times)), ylim=(-0.05, 2.64))
    for j, t in enumerate(times):
        ax.text(j + 0.5, 2.30, f"{t} ms", ha="center", fontsize=14, weight="bold")
    ax.text(-0.68, 2.30, "起推时间", color=muted)
    for i, force in enumerate((20, -20)):
        ax.text(
            -0.65,
            1.5 - i,
            "向前推" if force > 0 else "向后推",
            va="center",
            fontsize=14,
        )
        for j, t in enumerate(times):
            r = by[force, t]
            if r["success"]:
                label, detail, c, bg = (
                    "恢复",
                    f"{r['steps'] * 0.01:.2f} s 完成",
                    "#106850",
                    "#DBF0E7",
                )
            elif r["valid"]:
                label, detail, c, bg = (
                    "超时" if r["cut"] else "跌倒",
                    f"最长站稳 {max(x[4] for x in r['trace']) * 10:.0f} ms",
                    "#894B0D",
                    "#FBEACA",
                )
            else:
                label, detail, c, bg = (
                    "关节越界" if r["reason"].startswith("joint_range") else "物理拒绝",
                    f"第 {r['steps']} 窗排除整段",
                    "#A23139",
                    "#FBE0DF",
                )
            ax.add_patch(
                FancyBboxPatch(
                    (j + 0.034, 1 - i + 0.06),
                    0.932,
                    0.88,
                    boxstyle="round,pad=0.008,rounding_size=0.05",
                    fc=bg,
                    ec="none",
                )
            )
            ax.text(
                j + 0.5,
                1.61 - i,
                label,
                fontsize=14,
                color=c,
                ha="center",
                va="center",
                weight="bold",
            )
            ax.text(
                j + 0.5,
                1.29 - i,
                detail,
                fontsize=10.8,
                color=c,
                ha="center",
                va="center",
            )
    fig.text(
        0.055,
        0.097,
        f"恢复要求达深、起身并连续站稳 500 ms。{len(rows)} 条轨迹含无推力对照，{summary['accepted']} 条有效，合计 {summary['steps']:,} 步。",
        fontsize=12,
    )
    fig.text(
        0.055,
        0.051,
        "蓝点标出施力时刻。上图只画无扰动对照。单次仿真用于检查采样，不代表真人表现或策略成功率。",
        fontsize=11.5,
        color=muted,
    )
    fig.savefig(dest, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    render(*sys.argv[1:])
