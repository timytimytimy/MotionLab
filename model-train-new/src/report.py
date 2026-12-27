"""Render saved neural squat trials and real training logs. No policy or integration."""

import argparse
import csv
import ctypes as ct
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from graphics import (
    BG,
    BLUE,
    FONT,
    GOLD,
    GREY,
    GRID,
    PINK,
    TEAL,
    WHITE,
    Scene,
    cameras,
    text,
    video,
    views,
)
from physics import model
from validation import score

KEYS = ("baseline", "warm", "final")
NAMES = ("初始网络", "预测预训练后", "联合训练后")
COLORS = (GOLD, TEAL, BLUE, "#CEB2FF")


def first_violation(metrics, loads):
    """Check all physics substeps for support, including ones between video frames."""
    tests = (
        (loads[:, :, 0] <= 0, 1, "右脚失去支撑"),
        (loads[:, :, 1] <= 0, 1, "左脚失去支撑"),
        (loads[:, :, 2] >= 1, 1, "其他部位触地"),
        (metrics[:, 3] >= 30, 5, "足部位移超标"),
        (abs(metrics[:, :2]).max(1) >= 30, 5, "重心水平位移超标"),
    )
    return min(
        (
            ((int(mask.argmax()) + 1) * stride, label)
            for mask, stride, label in tests
            if mask.any()
        ),
        default=(5 * len(metrics) + 1, ""),
    )


class Attempt:
    def __init__(self, path, goal):
        with np.load(path, allow_pickle=False) as archive:
            run = dict(archive)
        self.period = int(run["period"])
        self.goal = goal
        self.n = len(run["metrics"])
        self.states = run["states"]
        if (
            self.n < 1
            or self.period <= 50
            or not all(
                np.isfinite(run[key]).all()
                for key in ("states", "loads", "metrics", "joints")
            )
            or self.states.shape != (self.n + 1, 531)
            or run["loads"].shape != (self.n, 5, 3)
        ):
            raise ValueError(f"Invalid trial data in {path}")
        self.violation, self.reason = first_violation(run["metrics"], run["loads"])
        self.values = np.vstack((np.zeros(4), run["metrics"][:, :4]))
        self.force = run["loads"][:, :, :2].mean(1)
        self.cycles = score(run, goal)
        self.recovered = score(run, 0.01)


def in_band(row, goal):
    return row["passed"] and row["depth_mm"] <= goal + 5


def export(runs, out):
    rows = []
    for key, r in zip(KEYS, runs, strict=True):
        for row, recovered in zip(r.cycles, r.recovered, strict=True):
            rows.append(
                {
                    "stage": key,
                    "goal_mm": r.goal,
                    "completed": row["frames"] == r.period,
                    "recovered": recovered["passed"],
                    "in_band": in_band(row, r.goal),
                    "run_first_violation_s": r.violation / 500 if r.reason else "",
                    "run_valid_depth_mm": float(
                        r.values[: (r.violation - 1) // 5 + 1, 2].max()
                    ),
                    "run_event": r.reason,
                    **row,
                }
            )
    with (out / "cycles.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def progress(r, i):
    if r.reason and 5 * i >= r.violation:
        return f"{r.violation / 500:.3f} s   {r.reason}", PINK
    if i == r.n and i % r.period:
        return "提前结束，周期未完成", PINK
    n = i // r.period
    if not n:
        return "首个周期进行中", GREY
    reached = sum(row["passed"] for row in r.cycles[:n])
    exact = sum(in_band(row, r.goal) for row in r.cycles[:n])
    return (
        f"达标 {reached}/{n}    ·    目标区间内 {exact}/{n}",
        TEAL if reached == n else PINK,
    )


def frames(
    scene,
    runs,
    snapshot,
    names=NAMES,
    *,
    search=False,
    caption=None,
    snapshot_step=None,
    policy_comparison=False,
):
    width = 28 + 524 * len(runs)
    stride = 1 if search else 4
    total = max(r.n for r in runs)
    indices = [*range(0, total, stride), total]
    origins = cameras(scene, runs, indices)
    ref = runs[-1]
    bottom = ref.values[
        : min(ref.period, ref.n, (ref.violation - 1) // 5) + 1, 2
    ].argmax()
    if not bottom:
        bottom = min(ref.n, ref.period // 3)
    if snapshot_step is not None:
        bottom = snapshot_step
    snap = min(indices[1:], key=lambda i: abs(i - bottom))
    low = min(r.values[:, 2].min() for r in runs)
    high = max(max(r.values[:, 2].max(), r.goal) for r in runs)
    last = [None] * len(runs)
    for tick in indices:
        image = Image.new("RGB", (width, 1000), BG)
        g = ImageDraw.Draw(image)
        text(
            g,
            40,
            42,
            "MotionLab    /    肌肉指令搜索    /    局部反向慢放"
            if search and not policy_comparison
            else "MotionLab    /    徒手蹲起    /    354 路肌肉闭环复验",
            31,
            WHITE,
            "lm",
        )
        text(
            g,
            width - 45,
            42,
            f"{stride / 4:g}×    {tick / 100:.2f}  /  {total / 100:.2f} s",
            24,
            GREY,
            "rm",
        )
        g.line((40, 77, width - 42, 77), fill=GRID, width=3)
        g.line((40, 77, 40 + (width - 82) * tick / total, 77), fill=TEAL, width=3)
        for k, r in enumerate(runs):
            left = 36 + k * 524
            i = min(tick, r.n)
            color = COLORS[k]
            if k:
                g.line((left - 22, 104, left - 22, 925), fill=GRID)
            text(g, left, 116, names[k], 25, color, "lm")
            label = (
                f"{r.n / 100:.2f} s 末帧保持" if tick > r.n else f"目标 {r.goal:g} mm"
            )
            text(g, left + 480, 116, label, 21, WHITE, "rm")
            if last[k] is None or tick - stride < r.n:
                last[k] = views(scene, r.states[i], origins)
            image.paste(last[k], (left - 10, 136))
            depth, foot = r.values[i, 2:4]
            valid = min(i, (r.violation - 1) // 5)
            peak = r.values[: valid + 1, 2].max()
            text(g, left, 677, f"下降  {depth:.1f} mm", 23, color, "lm")
            text(g, left + 480, 677, f"越线前降幅  {peak:.1f} mm", 20, WHITE, "rm")

            # Use one common time and height scale. Pink shows motion after a breach.
            def py(value):
                return 714 + (value - low) * 64 / (high - low)

            goal_y = py(r.goal)
            g.line((left, py(0), left + 480, py(0)), fill=GRID)
            for x in range(left, left + 480, 14):
                g.line((x, goal_y, x + 8, goal_y), fill=GREY)
            xy = list(
                zip(left + np.arange(i + 1) * 480 / total, py(r.values[: i + 1, 2]))
            )
            if valid:
                g.line(xy[: valid + 1], fill=color, width=3)
            if i > valid:
                g.line(xy[valid:], fill=PINK, width=3)
            x, y = xy[-1]
            g.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color if i == valid else PINK)
            text(g, left, 816, f"后移  {r.values[i, 0]:+.1f} mm", 20, WHITE, "lm")
            text(g, left + 480, 816, f"足部位移  {foot:.1f} mm", 20, WHITE, "rm")
            loads = [f"{v:.0f} N" for v in r.force[i - 1]] if i else ["—", "—"]
            text(g, left, 854, f"右脚支撑  {loads[0]}", 20, GREY, "lm")
            text(g, left + 480, 854, f"左脚支撑  {loads[1]}", 20, GREY, "rm")
            status, c = progress(r, i)
            text(g, left + 240, 904, status, 22, c, "mm")
        g.line((40, 939, width - 42, 939), fill=GRID)
        text(
            g,
            width // 2,
            967,
            caption
            or "百分比为分叉深度    /    只在分叉后的前 80 ms 探索    /    虚线为目标深度    /    每列在首次失稳时停帧"
            if search
            else "虚线为目标深度    /    深度在目标至目标 +5 mm 间计入区间    /    红色为首次违规后的轨迹    /    支撑力取 10 ms 均值，逐 2 ms 检查",
            19,
            GREY,
            "mm",
        )
        if tick == snap:
            image.save(snapshot)
        yield image
    # Label the 2 s hold explicitly. A 100 ms failed trial remains visible.
    image = image.copy()
    g = ImageDraw.Draw(image)
    g.rectangle((0, 0, width - 1, 78), fill=BG)
    text(g, 40, 42, "MotionLab    /    轨迹结束    /    静态复验结果", 31, WHITE, "lm")
    text(
        g,
        width - 46,
        42,
        f"目标 {runs[0].goal:g} mm     最长记录  {total / 100:.2f} s",
        24,
        GREY,
        "rm",
    )
    for k, r in enumerate(runs):
        x = 36 + 524 * k
        g.rectangle((x + 205, 85, x + 481, 135), fill=BG)
        good = sum(row["passed"] for row in r.cycles)
        text(
            g,
            x + 480,
            116,
            f"记录 {r.n / 100:.2f} s    达标 {good} 次",
            20,
            WHITE,
            "rm",
        )
    for _ in range(50):
        yield image


def replay(
    runs,
    out,
    names=NAMES,
    *,
    search=False,
    caption=None,
    snapshot_step=None,
    policy_comparison=False,
):
    if search:
        import copy

        runs = [copy.copy(r) for r in runs]
        for r in runs:
            r.n = min(r.n, (r.violation + 4) // 5)
            r.values = r.values[: r.n + 1]
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        lib = Path(tmp) / "raster.so"
        subprocess.run(
            [
                "cc",
                "-O3",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("raster.c")),
                "-o",
                str(lib),
                "-lm",
            ],
            check=True,
        )
        scene = Scene(model(), ct.CDLL(str(lib)))
        video(
            out / "replay.mp4",
            frames(
                scene,
                runs,
                out / "replay.png",
                names,
                search=search,
                caption=caption,
                snapshot_step=snapshot_step,
                policy_comparison=policy_comparison,
            ),
            width=28 + 524 * len(runs),
        )


def training(source, out, runs):
    """Use raw, unsmoothed logs, with different x units for the two stages."""
    from matplotlib import font_manager
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    if not (source / "train.jsonl").is_file():
        return
    rows = [
        json.loads(line)
        for line in (source / "train.jsonl").read_text().splitlines()
        if line.strip()
    ]
    font_manager.fontManager.addfont(FONT)
    plt.rcParams.update(
        {
            "font.family": font_manager.FontProperties(fname=FONT).get_name(),
            "font.size": 11,
            "axes.unicode_minus": False,
        }
    )
    ink, muted, warm, ppo, contrast = (
        "#193344",
        "#546D7A",
        "#047D70",
        "#2865A9",
        "#BA512E",
    )
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    fig.subplots_adjust(
        top=0.82, bottom=0.096, left=0.079, right=0.956, wspace=0.32, hspace=0.62
    )
    fig.text(
        0.043, 0.934, "MotionLab    /    徒手蹲起的神经网络训练", fontsize=21, color=ink
    )
    fig.text(
        0.956,
        0.934,
        "354 路肌肉    ·    原始记录，未平滑",
        ha="right",
        fontsize=12,
        color=muted,
    )
    fig.text(
        0.044,
        0.888,
        "01     预测预训练    /    横轴为优化步数",
        fontsize=13,
        color=warm,
    )
    fig.text(
        0.044,
        0.608,
        "02     PPO    /    横轴为累计采样控制步数",
        fontsize=13,
        color=ppo,
    )

    def plot(ax, phase, title, keys):
        ax.set_title(title, loc="left", fontsize=12, pad=10, color=ink)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=10, colors=muted)
        ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.3g}"))
        ax.grid(axis="y", color="#DCE7EB", lw=0.8)
        for j, key in enumerate(keys):
            points = [
                (row["step"], row[key])
                for row in rows
                if row["phase"] == phase
                and row.get(key) is not None
                and np.isfinite(row[key])
            ]
            if not points:
                continue
            col = contrast if j else (warm if phase == "warm" else ppo)
            x, y = zip(*points)
            ax.plot(x, y, lw=1.7, c=col, label="留出" if j else "训练")
            ax.scatter(x[-1], y[-1], c=col, s=18, zorder=3)
        if not ax.lines:
            ax.text(0.5, 0.5, "未记录", ha="center", va="center", color=muted)
            ax.axis("off")
        elif len(keys) > 1:
            ax.legend(
                frameon=False,
                ncol=2,
                fontsize=10,
                loc="lower right",
                bbox_to_anchor=(1.025, 1.005),
                handlelength=1.3,
                columnspacing=1,
            )

    for ax, (title, keys) in zip(
        axes[0],
        [
            ("预训练总损失", ["loss"]),
            ("未来状态预测损失", ["pred_loss", "val_pred_loss"]),
            ("目标动作监督损失", ["intent_loss"]),
        ],
        strict=True,
    ):
        plot(ax, "warm", title, keys)
    for ax, (title, key) in zip(
        axes[1:].flat[:5],
        [
            ("策略损失", "actor_loss"),
            ("价值损失", "critic_loss"),
            ("预测损失", "pred_loss"),
            ("每控制步平均奖励", "reward"),
            ("策略 KL 散度", "kl"),
        ],
        strict=True,
    ):
        plot(ax, "ppo", title, [key])
    summary = axes[-1, -1]
    summary.axis("off")
    summary.set_title(
        f"闭环复验    /    目标 {runs[0].goal:g} mm",
        fontsize=12,
        loc="left",
        pad=10,
        color=ink,
    )
    for i, (name, r) in enumerate(zip(NAMES, runs, strict=True)):
        y = 0.83 - 0.25 * i
        summary.text(0, y, name, va="center", color=ink)
        summary.text(
            0.72,
            y,
            f"达标 {sum(c['passed'] for c in r.cycles)} 次",
            ha="right",
            va="center",
            color=ink,
        )
        summary.text(1, y, f"{r.n / 100:.2f} s", ha="right", va="center", color=muted)
    summary.text(0, 0.045, "时长包含已记录的失稳段。", fontsize=10, color=muted)
    fig.text(
        0.044,
        0.024,
        "达标要求目标深度、双脚持续支撑、足位和重心合规、完整回站并稳定保持。提前结束的周期不计达标。",
        fontsize=11,
        color=muted,
    )
    fig.savefig(out / "learning.png", dpi=145)
    plt.close(fig)


def main(source, out, goal, charts_only):
    runs = [Attempt(source / f"{k}.npz", goal) for k in KEYS]
    out.mkdir(parents=True, exist_ok=True)
    export(runs, out)
    training(source, out, runs)
    if not charts_only:
        replay(runs, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--goal", type=float, default=160)
    parser.add_argument("--charts-only", action="store_true")
    main(**vars(parser.parse_args()))
