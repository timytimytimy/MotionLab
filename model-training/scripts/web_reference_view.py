"""Render synchronized IK clips without inferring activation from a pose."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from squat_view import BG, GREY, TEAL, text, video
from whole_body_replay import renderer


def frames(scene, clips):
    last = len(clips[0]["qpos"]) - 1
    for i in range(0, last + 1, 2):
        canvas = Image.new("RGB", (1600, 1000), BG)
        d = ImageDraw.Draw(canvas)
        text(d, 48, 36, "MotionLab     /     徒手深蹲    ·    三档参考动作", 36)
        text(d, 1550, 44, "28 cm   ·   15°   /   0 kg", 24, GREY, "ra")
        for j, c in enumerate(clips):
            x = 272 + 528 * j
            q = c["qpos"][i]
            com = c["com"][i]
            drop = (c["com"][0, 2] - com[2]) * 1000
            pic = scene.render(q, np.zeros(416), com, [], 22)
            canvas.paste(
                pic.resize((520, 589), Image.Resampling.LANCZOS), (x - 260, 158)
            )
            text(d, x, 113, f"目标   {int(c['goal_mm'])} mm", 26, TEAL, "ma")
            text(d, x, 740, f"{drop:.1f} mm", 32, TEAL, "ma")
            xy = [
                (x - 195 + 390 * k / last, 800 + 100 * (c["com"][0, 2] - v[2]) / 0.321)
                for k, v in enumerate(c["com"])
            ]
            d.line(xy, fill=GREY, width=2)
            if i:
                d.line(xy[: i + 1], fill=TEAL, width=4)
        text(
            d,
            48,
            932,
            "Web 几何参考   /   逆运动学重建   ·   不代表策略已学会   ·   未估算肌肉激活",
            24,
            GREY,
        )
        text(d, 1550, 932, f"{i / 100:.2f} s    /    半速", 24, GREY, "ra")
        yield canvas


def run(bank, source, out):
    with np.load(source) as a:
        names = a["names"]
    clips = []
    for goal in (40, 120, 321):
        with np.load(bank / f"280-15-35-{goal}.npz") as a:
            clips.append(dict(a))
    with renderer(names) as scene:
        video(out, frames(scene, clips))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
