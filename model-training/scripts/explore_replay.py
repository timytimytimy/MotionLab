"""Fixed comparisons of the first noisy episode and held-out policy means."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from squat_view import BG, BLUE, GOLD, GREY, PINK, TEAL, WHITE, text, video
from whole_body_replay import renderer

COLUMNS = [
    ("prior", "0.091%  独立", GREY),
    ("i01", "1%  独立", TEAL),
    ("t100", "1%  连续 100 ms", GOLD),
    ("s64", "1%  协同 64 维", BLUE),
]


def frames(scene, root, names, columns=COLUMNS, cases=None, target=40):
    for filename, title, stance in cases or [
        ("train-0-0", "01   加噪探索  /  首次采样", "28 cm   ·   15°"),
        ("eval-2", "02   关闭噪声  /  训练 200 次决策后", "16.5 cm   ·   0°"),
    ]:
        runs = []
        for arm, _, _ in columns:
            file = (
                root / arm / (filename + ".npz") if filename else root / (arm + ".npz")
            )
            with np.load(file) as a:
                np.testing.assert_array_equal(a["names"], names)
                runs.append(dict(a))
        last = max(len(a["depth"]) for a in runs)
        for t in range(0, last + 23, 2):
            frame = Image.new("RGB", (1600, 1000), BG)
            d = ImageDraw.Draw(frame)
            text(d, 48, 36, "MotionLab     /     " + title, 34)
            text(d, 1545, 39, stance, 26, GREY, "ra")
            for j, (a, (_, label, color)) in enumerate(zip(runs, columns, strict=True)):
                x = j * 400 + 200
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
                    24 + 2 * max(0, t - last),
                )
                frame.paste(
                    pic.resize((396, 449), Image.Resampling.LANCZOS), (x - 198, 176)
                )
                text(d, x, 117, label, 26, color, "ma")
                depth = np.r_[a.get("start_depth", 0.0), a["depth"]]
                text(d, x, 617, f"{depth[i]:.1f} mm", 30, color, "ma")
                ended = i == len(depth) - 1
                text(
                    d,
                    x,
                    667,
                    f"{10 * i} ms   "
                    + (
                        "摔倒"
                        if ended and str(a["reason"]) == "fall"
                        else "成功恢复"
                        if ended and str(a["reason"]) == "recovered"
                        else "采样结束"
                        if ended
                        else "运动中"
                    ),
                    22,
                    PINK if ended else GREY,
                    "ma",
                )
                line_y = 735 + target * 0.425
                d.line((x - 154, line_y, x + 154, line_y), fill=GREY, width=2)
                if i:
                    d.line(
                        [
                            (x - 154 + 308 * k / last, 735 + depth[k] * 0.425)
                            for k in range(i + 1)
                        ],
                        fill=color,
                        width=4,
                    )
            text(
                d,
                45,
                937,
                f"8 倍慢放    /    曲线向下表示重心下降，横线为 {target} mm 目标    /    结束后定格旋转视角",
                23,
                WHITE,
            )
            for _ in range(4):
                yield frame


if __name__ == "__main__":
    root = Path(sys.argv[1])
    with np.load(root / "prior/train-0-0.npz") as a:
        names = a["names"]
    with renderer(names) as scene:
        video(root / "explore.mp4", frames(scene, root, names))
