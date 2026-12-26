"""Compare reloaded policies on the same clock, holding the last accepted state."""

import argparse
import ctypes as ct
import os
import subprocess
import tempfile
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from squat_body import physical_frames
from squat_view import BG, GOLD, GREY, PINK, TEAL, Scene, Source, text, video


def frames(scene, runs, step):
    for stance, label in (("165-0", "16.5 cm   /   0°"), ("520-15", "52 cm   /   15°")):
        pair = [runs[arm, stance] for arm in "AB"]
        last = max(len(a["depth"]) for a in pair)
        for t in range(last + 31):
            image = Image.new("RGB", (1600, 1000), BG)
            draw = ImageDraw.Draw(image)
            text(draw, 48, 26, "MotionLab    /    徒手深蹲    ·    主干微调对照", 32)
            text(
                draw,
                1550,
                32,
                f"站距与脚尖外转    {label}      |      {step:,} 次决策",
                23,
                GREY,
                "ra",
            )
            for k, (a, title, color) in enumerate(
                zip(
                    pair,
                    ("A    冻结主干", "B    解冻编码器与解码器末层"),
                    (TEAL, GOLD),
                    strict=True,
                )
            ):
                x = 54 + k * 800
                i = min(t, len(a["depth"]))
                q = a["qpos"][i]
                scene.d.qpos[:] = q
                mj.mj_kinematics(scene.m, scene.d)
                mj.mj_comPos(scene.m, scene.d)
                pic = scene.render(
                    q,
                    a["act"][i, :416],
                    scene.d.subtree_com[1].copy(),
                    [],
                    25 + 55 * max(0, t - last) / 30,
                )
                reason = str(a["reason"])
                ended = i == len(a["depth"])
                status = "最后有效帧" if ended else "跟踪中"
                if ended and reason.startswith("joint_range "):
                    name = reason.split()[-1]
                    u, v = scene.xy(scene.d.xanchor[scene.m.joint(name).id])
                    ImageDraw.Draw(pic).ellipse(
                        (u - 19, v - 19, u + 19, v + 19), outline=PINK, width=4
                    )
                    status = "下一窗越界  " + name
                image.paste(pic, (x, 112))
                text(draw, x, 82, title, 26, color)
                text(draw, x + 690, 85, f"{10 * i} ms", 22, GREY, "ra")
                if i:
                    text(
                        draw,
                        x,
                        834,
                        f"重心下降   {a['depth'][i - 1]:.2f} mm      足部支撑   {a['support'][i - 1]:.0f} N",
                        24,
                    )
                text(draw, x, 880, status, 22, PINK if ended else color)
            draw.line((800, 84, 800, 914), fill="#294158", width=2)
            draw.line((50, 929, 1550, 929), fill="#294158", width=2)
            text(
                draw,
                50,
                948,
                "8 倍慢放    /    圆圈标出下一窗越界关节    /    终止后定格旋转视角，未回放越界姿态",
                21,
                GREY,
            )
            yield image
            yield image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--step", type=int, default=2000)
    args = parser.parse_args()
    runs = {}
    for arm in "AB":
        for stance in ("165-0", "520-15"):
            with np.load(args.folder / arm / f"{args.step}-{stance}.npz") as a:
                runs[arm, stance] = dict(a)
    names = runs["A", "165-0"]["names"]
    for a in runs.values():
        np.testing.assert_array_equal(a["names"], names)
        if len(a["qpos"]) != len(a["depth"]) + 1:
            raise ValueError("invalid timeline")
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
        scene = Scene(
            Source(Path(os.environ["TSM_DIR"])), ct.CDLL(str(lib)), names[:416]
        )
        physical_frames(scene.m)
        video(args.output, frames(scene, runs, args.step))


if __name__ == "__main__":
    main()
