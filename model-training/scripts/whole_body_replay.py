"""Compare reloaded policies on the same clock, holding the last accepted state."""

import argparse
import ctypes as ct
import json
import os
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from squat_body import physical_frames
from squat_view import BG, GOLD, GREY, PINK, TEAL, Scene, Source, text, video


def frames(scene, runs, step, mode="teacher"):
    heading, titles, detail = {
        "teacher": (
            "主干微调对照",
            ("A    冻结主干", "B    解冻编码器与解码器末层"),
            f"{step:,} 次决策",
        ),
        "contact": (
            "肩胛与胸廓接触",
            ("原环境    碰撞前截断", "新环境    求解法向反力"),
            "同一 B 组权重",
        ),
        "course": (
            "PPO 奖励对照",
            ("原任务奖励", "渐进式奖励"),
            f"续训 {step:,} 次决策",
        ),
    }[mode]
    reasons = {
        "fall": "摔倒",
        "invalid predicted shoulder gap": "预测肩胛与胸廓相交",
        "lumbar_stop": "腰椎限位保护",
        "lumbar_domain": "腰椎运动范围保护",
        "timeout": "达到时间上限",
        "recovered": "起身并站稳",
        "budget": "短测窗口结束，未完成蹲起",
        "contact geometry did not converge": "接触求解未收敛",
    }
    for stance, label in (("165-0", "16.5 cm   /   0°"), ("520-15", "52 cm   /   15°")):
        pair = [runs[arm, stance] for arm in "AB"]
        last = max(len(a["depth"]) for a in pair)
        for t in range(last + 31):
            image = Image.new("RGB", (1600, 1000), BG)
            draw = ImageDraw.Draw(image)
            text(draw, 48, 26, f"MotionLab    /    徒手深蹲    ·    {heading}", 32)
            text(
                draw,
                1550,
                32,
                f"站距与脚尖外转    {label}      |      {detail}",
                23,
                GREY,
                "ra",
            )
            for k, (a, title, color) in enumerate(
                zip(
                    pair,
                    titles,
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
                status = reasons.get(reason, reason) if ended else "跟踪中"
                if (
                    mode == "contact"
                    and k == 1
                    and not ended
                    and i > len(pair[0]["depth"])
                ):
                    status = "触碰后继续运动"
                if ended and reason.startswith("joint_range "):
                    name = reason.split()[-1]
                    u, v = scene.xy(scene.d.xanchor[scene.m.joint(name).id])
                    ImageDraw.Draw(pic).ellipse(
                        (u - 19, v - 19, u + 19, v + 19), outline=PINK, width=4
                    )
                    status = "下一窗越界  " + name
                image.paste(pic, (x, 112))
                if mode == "course":
                    goal = a["goal_mm"]
                    text(draw, x + 12, 163, f"目标下降 {goal} mm", 21, GREY)
                    y0 = 255
                    draw.line((x + 14, y0, x + 175, y0), fill=GREY, width=1)
                    if i >= 2:
                        draw.line(
                            [
                                (
                                    x + 14 + 160 * j / last,
                                    y0 + (float(a["depth"][j]) - goal) * 0.55,
                                )
                                for j in range(i)
                            ],
                            fill=color,
                            width=3,
                        )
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
                "8 倍慢放    /    仅回放有效姿态，结束后定格旋转视角    /    重心下降不代表完成蹲起",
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
    parser.add_argument(
        "--mode", choices=["teacher", "contact", "course"], default="teacher"
    )
    parser.add_argument("--before", type=Path)
    args = parser.parse_args()
    if args.mode == "contact" and args.before is None:
        parser.error("--before is required for contact comparison")
    runs = {}
    for arm in "AB":
        for stance in ("165-0", "520-15"):
            root = args.folder / arm
            if args.mode == "course":
                root = args.folder / ("base" if arm == "A" else "progress")
            if args.mode == "contact":
                root = (args.before if arm == "A" else args.folder) / "B"
            with np.load(root / f"{args.step}-{stance}.npz") as a:
                runs[arm, stance] = dict(a)
            if args.mode == "course":
                rows = [
                    json.loads(row)
                    for row in (root / "curve.jsonl").read_text().splitlines()
                ]
                runs[arm, stance]["goal_mm"] = next(
                    r["goal_mm"]
                    for r in rows
                    if r.get("eval") == args.step and r["stance"] == stance
                )
    names = runs["A", "165-0"]["names"]
    for a in runs.values():
        np.testing.assert_array_equal(a["names"], names)
        if len(a["qpos"]) != len(a["depth"]) + 1:
            raise ValueError("invalid timeline")
    with renderer(names) as scene:
        video(args.output, frames(scene, runs, args.step, args.mode))


@contextmanager
def renderer(names):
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
        yield scene


if __name__ == "__main__":
    main()
