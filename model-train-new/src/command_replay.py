"""Three simultaneous views of measured, independently verified control episodes."""

import argparse
import ctypes as ct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from graphics import BG, BLUE, GOLD, GREY, GRID, TEAL, WHITE, Scene, text, video
from physics import mj, model
from squat_replay import plot
from validation import score


def read_first(path, goal):
    with np.load(path, allow_pickle=False) as data:
        r = dict(data)
    k = int(r["period"])
    trial = {
        name: (a[: k + int(name == "states")] if a.ndim else a) for name, a in r.items()
    }
    row = score(trial, goal)[0]
    if not (
        row["passed"]
        and row["independent_excess_deg"] == 0
        and row["depth_mm"] <= goal + 5
    ):
        raise ValueError(f"No verified on-command squat at {goal} mm")
    return trial


def frames(scene, runs, goals, out):
    n = int(runs[0]["period"])
    if len(goals) != 3 or any(int(r["period"]) != n for r in runs):
        raise ValueError("Use three complete, synchronized first repetitions")
    depth = np.stack([np.r_[0.0, r["metrics"][:, 2]] for r in runs])
    scale = max(goals) + 13.0
    scene.size = (510, 554)
    scene.scale = 272
    scene.origin = np.array([258, 526, 0.0])
    for side, stride in ((True, 4), (False, 2)):
        for i in [*range(0, n, stride), n]:
            canvas = Image.new("RGB", (1600, 1000), BG)
            g = ImageDraw.Draw(canvas)
            text(g, 38, 43, "MotionLab", 33, TEAL, "lm")
            text(g, 255, 43, "同一套神经网络  /  三个深度口令", 30, WHITE, "lm")
            text(
                g,
                1556,
                43,
                ("侧面  1×" if side else "斜前方  0.5×") + f"     {i / 100:.2f} s",
                24,
                WHITE,
                "rm",
            )
            g.line((38, 85, 1562, 85), fill=GRID, width=3)
            g.line((38, 85, 38 + 1524 * i / n, 85), fill=TEAL, width=3)
            for j, (r, goal, color) in enumerate(
                zip(runs, goals, (BLUE, TEAL, GOLD), strict=True)
            ):
                q = r["states"][i]
                scene.d.qpos[:] = q[: scene.m.nq]
                mj.mj_fwdPosition(scene.m, scene.d)
                image = scene.render(
                    q[-scene.m.nu :].clip(0, 1),
                    scene.d.subtree_com[1],
                    0 if side else 50,
                )
                x = 10 + 528 * j
                canvas.paste(image, (x, 159))
                if j:
                    g.line((x - 10, 106, x - 10, 904), fill=GRID, width=2)
                text(g, x + 28, 135, f"目标 {goal} mm", 27, WHITE, "lm")
                text(g, x + 482, 135, f"{depth[j, i]:.1f} mm", 32, color, "rm")
                plot(g, x + 28, 735, 450, 104, depth[j], goal, i, (-5, scale), color)
                text(g, x + 28, 881, "重心下降峰值", 20, GREY, "lm")
                text(
                    g,
                    x + 480,
                    881,
                    f"{depth[j, : i + 1].max():.1f} mm",
                    25,
                    color,
                    "rm",
                )
            g.line((38, 919, 1562, 919), fill=GRID, width=2)
            text(
                g,
                38,
                958,
                "同一站姿分别起步    /    金点为重心，虚线为目标    /    肌肉颜色表示模拟激活",
                21,
                GREY,
                "lm",
            )
            text(g, 1562, 958, "354 路肌肉  ·  MuJoCo", 22, TEAL, "rm")
            if side and i == 4 * round(np.argmax(depth[-1]) / 4):
                canvas.save(out / "commands.png")
            yield canvas
        for _ in range(10 if side else 25):
            yield canvas


def render(root, goals):
    runs = [read_first(root / f"{g}.npz", g) for g in goals]
    with tempfile.TemporaryDirectory(dir=root) as td:
        lib = Path(td) / "raster.so"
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
        video(root / "commands.mp4", frames(scene, runs, goals, root))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--goals", type=int, nargs=3, default=[120, 140, 160])
    render(**vars(p.parse_args()))
