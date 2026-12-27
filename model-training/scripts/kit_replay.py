"""Render the recorded physics states. The policy and the IK data are never read."""

import argparse
import ctypes as ct
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from kit_squat import mj, model
from PIL import Image, ImageDraw
from squat_view import BG, BLUE, GOLD, GREY, TEAL, WHITE, Scene, text, video


def frames(scene, run, preview):
    x = run["states"]
    period = int(run["period"])
    depth = np.r_[0, run["metrics"][:, 2]]
    knee = run["joints"][:, [1, 4]]
    force = run["loads"][:, :, :2].mean(1)
    series = [depth[:, None], np.vstack([knee[0], knee]), np.vstack([force[0], force])]
    maximum = [
        max(150, np.ceil(depth.max() / 50) * 50),
        max(90, np.ceil(knee.max() / 30) * 30),
        max(550, np.ceil(force.max() / 50) * 50),
    ]
    duration = (len(x) - 1) * 0.01
    for i in [*range(0, len(x) - 1, 4), len(x) - 1]:
        frame = Image.new("RGB", (1600, 1000), BG)
        g = ImageDraw.Draw(frame)
        d = scene.d
        d.qpos[:] = x[i, : scene.m.nq]
        mj.mj_forward(scene.m, d)
        az = 8 + 35 * (1 - np.cos(2 * np.pi * i / (5 * period)))
        frame.paste(
            scene.render(
                d.qpos.copy(), x[i, -scene.m.nu :], d.subtree_com[1].copy(), [], az
            ),
            (12, 105),
        )
        text(g, 48, 38, "MotionLab     /     连续徒手蹲起", 39)
        text(
            g, 1538, 49, f"{i * 0.01:05.2f} s    /    {duration:.2f} s", 28, WHITE, "ra"
        )
        text(
            g,
            48,
            925,
            "原版 354 路肌肉    ·    金色圆点为重心    ·    肌肉颜色随模拟激活变化",
            21,
            GREY,
        )
        text(g, 810, 151, f"已运行 {i // period} 个周期", 32)
        text(g, 1540, 157, "全程无重置   /   1×", 23, GREY, "ra")
        for k, (data, high, label, unit) in enumerate(
            zip(
                series,
                maximum,
                ["重心下降", "屈膝角度", "足地竖直力"],
                ["mm", "°", "N"],
                strict=True,
            )
        ):
            y = 244 + 228 * k
            text(g, 810, y, label, 26, WHITE)
            for j, value in enumerate(data[i]):
                color = [TEAL, BLUE][j] if k else GOLD
                text(
                    g,
                    1540 - 182 * (data.shape[1] - j - 1),
                    y,
                    ("右 " if j == 0 else "左 " if j else "") + f"{value:.0f} {unit}"
                    if k
                    else f"{value:.1f} {unit}",
                    26,
                    color,
                    "ra",
                )
                line = np.column_stack(
                    [np.linspace(811, 1540, len(x)), y + 177 - data[:, j] * 125 / high]
                )
                if not j:
                    for offset in [0, 62, 125]:
                        g.line(
                            (810, y + 177 - offset, 1540, y + 177 - offset),
                            fill="#223749",
                            width=2,
                        )
                    for off in range(0, len(x), period):
                        a = line[off, 0]
                        g.line((a, y + 52, a, y + 177), fill="#223749", width=1)
                g.line([tuple(p) for p in line], fill="#344c61", width=2)
                g.line([tuple(p) for p in line[: i + 1]], fill=color, width=3)
                a, b = line[i]
                g.ellipse((a - 5, b - 5, a + 5, b + 5), fill=color)
        text(
            g,
            811,
            925,
            "MuJoCo   /   500 Hz 物理仿真     100 Hz 反馈     25 fps 回放",
            21,
            GREY,
        )
        if i == 4 * round(np.argmax(depth[:period]) / 4):
            frame.save(preview)
        yield frame


def render(trace, out):
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "render.so"
        subprocess.run(
            [
                "cc",
                "-O3",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("squat_raster.c")),
                "-o",
                str(lib),
                "-lm",
            ],
            check=True,
        )
        m = model()
        scene = Scene(
            SimpleNamespace(m=m, d=mj.MjData(m)),
            ct.CDLL(str(lib)),
            [m.actuator(i).name for i in range(m.nu)],
        )
        scene.size = (765, 810)
        scene.origin = np.array([395.0, 731.0, 0.0])
        scene.scale = 398
        video(out, frames(scene, dict(np.load(trace)), out.with_suffix(".png")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trace", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    render(args.trace, args.output)
