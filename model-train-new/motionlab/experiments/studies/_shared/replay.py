"""Replay utilities shared by archived studies."""

import ctypes as ct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from motionlab.body.physics import model
from motionlab.evaluation import first_violation
from motionlab.evaluation.validation import score
from motionlab.experiments.studies._shared.graphics import (
    BG,
    BLUE,
    GOLD,
    GREY,
    GRID,
    PINK,
    RASTER,
    TEAL,
    WHITE,
    Scene,
    cameras,
    text,
    video,
    views,
)

NAMES = ("初始网络", "预测预训练后", "联合训练后")


COLORS = (GOLD, TEAL, BLUE, "#CEB2FF")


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
                str(RASTER),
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


def plot(g, x, y, w, h, data, mark, k, limit, color):
    top, bottom = limit
    X = x + np.arange(len(data)) * w / (len(data) - 1)
    Y = y + (data - top) * h / (bottom - top)
    mid = y + (mark - top) * h / (bottom - top)
    for a in np.arange(x, x + w - 4, 12):
        g.line((a, mid, a + 5, mid), fill=GREY)
    if k:
        g.line(list(zip(X[: k + 1], Y[: k + 1])), fill=color, width=4)
    g.ellipse([X[k] - 5, Y[k] - 5, X[k] + 5, Y[k] + 5], fill=color)
    g.line((x, y + h + 6, x + w, y + h + 6), fill=GRID, width=2)
