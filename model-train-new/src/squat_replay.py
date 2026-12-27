"""Two fixed-camera views of one verified, uninterrupted muscle rollout."""

import argparse
import ctypes as ct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from graphics import BG, BLUE, GREY, GRID, TEAL, WHITE, Scene, text, video
from physics import mj, model
from validation import score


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


def frames(scene, run, goal, out, *, source="network", noise=0.0):
    rep = score(run, goal)
    if not rep or not all(
        r["passed"] and r["independent_excess_deg"] == 0.0 and r["depth_mm"] <= goal + 5
        for r in rep
    ):
        raise ValueError("Expected an uninterrupted run of successful repetitions")
    continuous = len(rep) > 1
    if source not in ("network", "search"):
        raise ValueError("Unknown control source")
    title = "浅蹲" if goal <= 220 else "深蹲"
    label = "神经网络独立控制" if source == "network" else "肌肉兴奋序列独立复验"
    states = run["states"]
    depth = np.r_[0, run["metrics"][:, 2]]
    bottom = int(np.argmax(depth))
    forces = run["loads"][:, :, :2].mean(1)
    total = forces.sum(1)
    weight = scene.m.body_mass.sum() * abs(scene.m.opt.gravity[2])
    bw = total / weight
    knee = np.array([scene.m.joint("knee_angle_" + s).qposadr[0] for s in "rl"])
    knees = np.degrees(states[:, knee])
    hip = np.degrees(
        states[:, [scene.m.joint("hip_flexion_" + s).qposadr[0] for s in "rl"]]
    )
    ankle = np.degrees(
        states[:, [scene.m.joint("ankle_angle_" + s).qposadr[0] for s in "rl"]]
    )
    period = int(run["period"])
    if not 0 <= noise <= 1 or (noise and source != "network"):
        raise ValueError("Invalid network noise annotation")
    note = "肌肉颜色反映模拟激活    /    金点为全身重心    /    双脚支撑力取 10 ms 均值"
    if noise:
        note += f"    /    肌肉兴奋噪声 σ = {noise:g}"
    elif continuous:
        note += "    /    全程未重置"
    n = len(depth) - 1
    scene.size = (472, 766)
    scene.scale = 369.0
    cache = {}

    def frame(i, slow):
        a = Image.new("RGB", (1600, 1000), BG)
        g = ImageDraw.Draw(a)
        text(g, 40, 51, "MotionLab", 36, TEAL, "lm")
        text(
            g,
            266,
            51,
            (
                f"连续{title}  {min(max(i - 1, 0) // period + 1, len(rep))} / {len(rep)}"
                if continuous
                else f"徒手{title}"
            )
            + f"    /    354 路肌肉    /    {label}",
            29,
            WHITE,
            "lm",
        )
        text(
            g,
            1558,
            50,
            ("0.5×  慢放" if slow else "1×  原速")
            + f"       {i / 100:.2f}  /  {n / 100:.2f} s",
            24,
            WHITE,
            "rm",
        )
        g.line((40, 95, 1560, 95), fill=GRID, width=3)
        g.line((40, 95, 40 + 1520 * i / n, 95), fill=TEAL, width=3)
        if i not in cache:
            scene.d.qpos[:] = states[i, : scene.m.nq]
            mj.mj_fwdPosition(scene.m, scene.d)
            c = scene.d.subtree_com[1].copy()
            pics = []
            for az, origin in ((0, 226), (90, 230)):
                scene.origin = np.array([origin, 718.0, 0.0])
                pics.append(scene.render(states[i, -354:].clip(0, 1), c, az))
            if not slow and not continuous:
                cache[i] = pics
        else:
            pics = cache.pop(i)
        for j, (name, pic) in enumerate(zip(("侧面", "正面"), pics, strict=True)):
            a.paste(pic, (12 + 482 * j, 140))
            text(g, 246 + 482 * j, 140, name, 22, GREY, "mm")
        g.line((982, 130, 982, 899), fill=GRID, width=2)
        left, right = 1030, 1550
        text(g, left, 154, "重心下降", 25, WHITE, "lm")
        text(g, right, 154, f"{depth[i]:.1f} mm", 34, TEAL, "rm")
        plot(
            g,
            left,
            213,
            518,
            145,
            depth,
            goal,
            i,
            (-5, max(depth.max() + 10, goal + 10)),
            TEAL,
        )
        text(g, left, 389, f"目标 {goal} mm  ·  虚线", 20, GREY, "lm")
        first = max(i - 1, 0) // period * period
        text(
            g,
            right,
            389,
            f"本次最深 {depth[first : i + 1].max():.1f} mm",
            20,
            TEAL,
            "rm",
        )
        text(g, left, 462, "双脚竖直支撑力", 25, WHITE, "lm")
        text(g, right, 462, f"{total[i - 1]:.0f} N" if i else "—", 32, BLUE, "rm")
        plot(
            g,
            left,
            519,
            518,
            112,
            np.r_[bw[0], bw],
            1.0,
            i,
            (max(1.15, bw.max() + 0.02), min(0.85, bw.min() - 0.02)),
            BLUE,
        )
        text(g, left, 667, f"体重 {weight:.0f} N  ·  虚线", 20, GREY, "lm")
        if i:
            text(g, right, 667, f"{bw[i - 1]:.2f} 倍体重", 20, BLUE, "rm")
        g.line((left, 712, right, 712), fill=GRID, width=2)
        for y, name, angle in [
            (742, "髋屈", hip),
            (786, "膝屈", knees),
            (830, "踝背屈", ankle),
        ]:
            text(g, left, y, f"双侧平均{name}角", 23, GREY, "lm")
            text(g, right, y, f"{angle[i].mean():.1f}°", 28, WHITE, "rm")
        text(g, left, 874, "足部最大水平位移", 23, GREY, "lm")
        text(
            g,
            right,
            874,
            f"{run['metrics'][:i, 3].max(initial=0):.1f} mm",
            28,
            WHITE,
            "rm",
        )
        g.line((40, 920, 1560, 920), fill=GRID, width=2)
        text(
            g,
            40,
            959,
            note,
            21,
            GREY,
            "lm",
        )
        text(g, 1558, 959, "MuJoCo   ·   500 Hz", 22, TEAL, "rm")
        return a

    speeds = [(False, 4)] if continuous else [(False, 4), (True, 2)]
    for slow, stride in speeds:
        for i in [*range(0, n, stride), n]:
            img = frame(i, slow)
            if (slow or continuous) and i == stride * round(bottom / stride):
                img.save(out / "bottom.png")
            yield img
        for _ in range(29 if slow or continuous else 9):
            yield img


def render(path, out, goal=120, source="network", noise=0.0):
    out.mkdir(exist_ok=True, parents=True)
    with np.load(path, allow_pickle=False) as data:
        run = dict(data)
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
            out / "squat.mp4", frames(scene, run, goal, out, source=source, noise=noise)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--goal", type=int, default=120)
    parser.add_argument("--source", choices=("network", "search"), default="network")
    parser.add_argument(
        "--noise",
        type=float,
        default=0.0,
        help="Standard deviation used when recording the loaded trajectory",
    )
    render(**vars(parser.parse_args()))
