"""Compare recorded 354-channel squat attempts without stepping or loading a policy."""

import argparse
import ctypes as ct
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from kit_squat import mj, model
from kit_student import score
from PIL import Image, ImageDraw
from squat_view import BG, BLUE, GOLD, GREY, PINK, TEAL, WHITE, Scene, text, video

LABELS = ("160 mm 基线", "A  调整前馈", "B  调整前馈与反馈")
COLORS = (GOLD, TEAL, BLUE)
GRID = "#294052"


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
            or self.states.shape != (self.n + 1, 531)
            or run["loads"].shape != (self.n, 5, 3)
        ):
            raise ValueError(f"Expected kit_student.evaluate output in {path}")
        self.violation, self.reason = first_violation(run["metrics"], run["loads"])
        self.values = np.vstack((np.zeros(4), run["metrics"][:, :4]))
        self.force = run["loads"][:, :, :2].mean(1)
        # The earliest trace.npz predates these report-only fields.
        for key in ("coupled_deg", "coupled_mm"):
            run.setdefault(key, np.full(self.n, np.nan))
        self.cycles = score(run, goal)
        self.recovered = score(run, 0.01)

    def status(self, i):
        if 5 * i >= self.violation:
            return f"{self.violation / 500:.3f} s  {self.reason}", PINK
        if i == self.n and i % self.period:
            return "周期未完成", PINK
        completed = i // self.period
        if completed == 0:
            return "首个周期进行中", GREY
        passed = sum(r["passed"] for r in self.cycles[:completed])
        if passed == completed:
            return f"已完成 {passed} 次达标蹲起", TEAL
        cause = "深度不足" if self.recovered[completed - 1]["passed"] else "未稳定完成"
        if self.cycles[completed - 1]["passed"]:
            cause = "本次达标"
        return f"{passed}/{completed} 次达标  ·  {cause}", PINK


def cameras(scene, runs, indices):
    """Fit both cameras once, including hands and the COM callout in failed attempts."""
    m, d = scene.m, scene.d
    low = np.zeros(2)
    high = np.zeros(2)
    com = np.zeros(2)
    for run in runs:
        for i in indices:
            d.qpos[:] = run.states[min(i, run.n), : m.nq]
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            low = np.minimum(low, d.xipos[:, :2].min(0) - 0.07)
            high = np.maximum(high, d.xipos[:, :2].max(0) + 0.07)
            com = np.maximum(com, d.subtree_com[1, :2])
    scene.size = (250, 520)
    scene.scale = min(264.0, 246 / (high - low).max(), 138 / (com - low).max())
    return np.clip(
        125,
        2 - low * scene.scale,
        np.minimum(248 - high * scene.scale, 140 - com * scene.scale),
    )


def views(scene, state, origins):
    """Use fixed world-space cameras. The state is read only for mesh placement."""
    m, d = scene.m, scene.d
    pose = state[: m.nq]
    d.qpos[:] = pose
    mj.mj_kinematics(m, d)
    mj.mj_comPos(m, d)
    com = d.subtree_com[1].copy()
    image = Image.new("RGB", (500, 520), BG)
    for x, az in ((0, 0), (250, 90)):
        scene.origin = np.array([origins[x // 250], 250 + 0.87 * scene.scale, 0.0])
        image.paste(scene.render(pose, state[-m.nu :], com, [], az), (x, 0))
    return image


def depth_chart(g, left, attempt, idx, total, high, color):
    # Depth increases downwards, in sync with the visible descent.
    xs = left + np.arange(idx + 1) * 480 / total
    ys = 720 + 64 * attempt.values[: idx + 1, 2] / high
    goal_y = 720 + 64 * attempt.goal / high
    g.line((left, 720, left + 480, 720), fill=GRID)
    for x in range(left, left + 480, 14):
        g.line((x, goal_y, x + 8, goal_y), fill=GREY)
    if idx:
        g.line(list(zip(xs, ys)), fill=color, width=3, joint="curve")
    x, y = xs[-1], ys[-1]
    g.ellipse((x - 5, y - 5, x + 5, y + 5), color)


def frames(scene, runs, kind, preview):
    period = runs[0].period
    if any(r.period != period for r in runs):
        raise ValueError("Periods must match")
    total = min(runs[0].n, max(r.n for r in runs[1:]))
    high = max(max(r.goal, r.values[: total + 1, 2].max()) for r in runs)
    indices = [*range(0, total, 4), total]
    origins = cameras(scene, runs, indices)
    bottom = runs[0].values[: min(period, total) + 1, 2].argmax()
    snapshot = min(indices, key=lambda i: abs(i - bottom))
    title = "探索候选" if kind == "candidate" else "更新后中心策略"
    last = [None] * len(runs)
    for i in indices:
        image = Image.new("RGB", (1600, 1000), BG)
        g = ImageDraw.Draw(image)
        text(g, 40, 39, f"MotionLab    /    徒手蹲起    /    {title}", 32, WHITE, "lm")
        text(
            g, 1554, 39, f"1×    {i / 100:.2f}  /  {total / 100:.2f} s", 25, GREY, "rm"
        )
        g.line((40, 74, 1558, 74), fill=GRID, width=3)
        g.line((40, 74, 40 + 1518 * i / total, 74), fill=TEAL, width=3)
        for k, r in enumerate(runs):
            left = 36 + k * 524
            idx = min(r.n, i)
            color = COLORS[k]
            if k:
                g.line((left - 22, 100, left - 22, 923), fill=GRID)
            text(g, left, 113, LABELS[k], 24, color, "lm")
            text(g, left + 480, 113, f"目标 {r.goal:g} mm", 21, WHITE, "rm")
            if last[k] is None or i - 4 < r.n:
                last[k] = views(scene, r.states[idx], origins)
            image.paste(last[k], (left - 10, 140))
            rear, _, depth, foot = r.values[idx]
            text(g, left, 683, f"重心下降  {depth:.1f} mm", 23, color, "lm")
            peak = r.values[: idx + 1, 2].max()
            text(g, left + 480, 683, f"最深  {peak:.1f} mm", 21, WHITE, "rm")
            depth_chart(g, left, r, idx, total, high, color)
            text(g, left, 820, f"后移  {rear:+.1f} mm", 20, WHITE, "lm")
            text(g, left + 480, 820, f"足部位移  {foot:.1f} mm", 20, WHITE, "rm")
            force = [f"{v:.0f} N" for v in r.force[idx - 1]] if idx else ["—", "—"]
            text(g, left, 857, f"右脚支撑  {force[0]}", 20, GREY, "lm")
            text(g, left + 480, 857, f"左脚支撑  {force[1]}", 20, GREY, "rm")
            status, col = r.status(idx)
            if i > r.n:
                status += "  ·  末帧保持"
            text(g, left + 240, 907, status, 22, col, "mm")
        g.line((40, 939, 1558, 939), fill=GRID)
        text(
            g,
            800,
            967,
            "原版 354 路肌肉    /    金色圆点为重心    /    虚线为目标深度    /    支撑力取 10 ms 均值，逐 2 ms 检查",
            19,
            GREY,
            "mm",
        )
        if i == snapshot:
            image.save(preview)
        yield image


def render(base, a, b, output, kind, goal):
    runs = [Attempt(base, 160), Attempt(a, goal), Attempt(b, goal)]
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "render.so"
        source = Path(__file__).with_name("squat_raster.c")
        subprocess.run(
            ["cc", "-O3", "-shared", "-fPIC", str(source), "-o", str(lib), "-lm"],
            check=True,
        )
        m = model()
        scene = Scene(
            SimpleNamespace(m=m, d=mj.MjData(m)),
            ct.CDLL(str(lib)),
            [m.actuator(i).name for i in range(m.nu)],
        )
        video(output, frames(scene, runs, kind, output.with_suffix(".png")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "a", "b", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--kind", choices=("candidate", "center"), default="center")
    parser.add_argument("--goal", type=float, default=180)
    render(**vars(parser.parse_args()))
