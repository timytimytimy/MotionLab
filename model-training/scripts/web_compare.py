"""Compare source motion, independently replayed excitation and state-only policy."""

import argparse
import csv
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from squat_view import BG, BLUE, GOLD, GREY, PINK, TEAL, WHITE, text, video
from web_technique import measure
from whole_body_replay import renderer


def frames(scene, runs, goal, out):
    m = scene.m
    cols = [m.joint("hip_flexion_" + s).qposadr[0] for s in "rl"]
    end = max(len(a["qpos"]) for a in runs) - 1
    labels = ["Web 参考  ·  仅运动学", "438 路兴奋独立重放", "BC  ·  无动作参考"]
    peak = int(runs[0]["depth"].argmax())
    for t in [*range(0, end, 4), end, *range(end + 1, end + 36)]:
        frame = Image.new("RGB", (1600, 1000), BG)
        draw = ImageDraw.Draw(frame)
        text(draw, 48, 38, f"MotionLab    /    徒手蹲起    ·    {goal} mm", 35)
        text(
            draw,
            1548,
            46,
            f"{min(t, end) * 0.01:.2f} s    /    3 倍慢放",
            24,
            GREY,
            "ra",
        )
        for j, (a, label, color) in enumerate(
            zip(runs, labels, [BLUE, GOLD, TEAL], strict=True)
        ):
            x = 275 + 525 * j
            i = min(t, len(a["qpos"]) - 1)
            q = a["qpos"][i]
            scene.d.qpos[:] = q
            mj.mj_kinematics(m, scene.d)
            mj.mj_comPos(m, scene.d)
            pic = scene.render(
                q,
                a["act"][i, :416] if j else np.zeros(416),
                scene.d.subtree_com[1].copy(),
                [],
                5 + max(t - end, 0) * 2,
            )
            frame.paste(
                pic.resize((480, 544), Image.Resampling.LANCZOS), (x - 240, 165)
            )
            text(draw, x, 121, label, 28, color, "ma")
            hip = np.rad2deg((q - a["qpos"][0])[cols]).mean()
            text(
                draw,
                x,
                700,
                f"屈髋 {hip:+.1f}°    /    下降 {a['depth'][i]:.1f} mm",
                26,
                color,
                "ma",
            )
            line = [
                (x - 200 + 400 * k / end, 760 + 130 * d / max(80, goal))
                for k, d in enumerate(a["depth"][: i + 1])
            ]
            if len(line) > 1:
                draw.line(line, color, width=4)
            if i == len(a["qpos"]) - 1 and j:
                ok = str(a["reason"]) == "recovered"
                text(
                    draw,
                    x,
                    885,
                    "恢复站稳" if ok else "未通过",
                    23,
                    TEAL if ok else PINK,
                    "ma",
                )
        text(
            draw,
            46,
            941,
            "角度相对各自站姿，双侧取平均。曲线向下代表重心下降。结束后定格旋转。",
            22,
            WHITE,
        )
        if t == 4 * round(peak / 4):
            frame.save(out / "bottom.png")
        for _ in range(3 if t <= end else 1):
            yield frame


def main(root, out, goal, style=35):
    runs = []
    for path in [
        root / f"native/native-{style}-{goal}.npz",
        out / "verified.npz",
        out / "bc.npz",
    ]:
        with np.load(path) as f:
            runs.append(dict(f))
    ref = runs[0]
    with renderer(runs[1]["names"]) as scene, (out / "metrics.csv").open("w") as file:
        writer = None
        for name, a in zip(("web", "replay", "bc"), runs, strict=True):
            if name != "web" and str(a["reason"]) != "recovered":
                continue
            r, _, _ = measure(scene.m, scene.d, a)
            if writer is None:
                writer = csv.DictWriter(file, ["run", *r], lineterminator="\n")
                writer.writeheader()
            writer.writerow(dict(run=name, **r))
        ref["depth"] = 1000 * (ref["com"][0, 2] - ref["com"][:, 2])
        for a in runs[1:]:
            np.testing.assert_array_equal(a["names"], runs[1]["names"])
            a["depth"] = np.r_[0, a["depth"]]
        video(out / "compare.mp4", frames(scene, runs, goal, out))


def failure_view(root):
    from explore_replay import frames

    cols = [
        ("deep31", "模板 31", BLUE),
        ("h321", "模板 35", GOLD),
        ("deep39", "模板 39", TEAL),
        ("cent35", "模板 35 + 重心目标", PINK),
    ]
    with np.load(root / "h321.npz") as f, renderer(f["names"]) as scene:
        video(
            root / "failures.mp4",
            frames(
                scene,
                root,
                f["names"],
                cols,
                [(None, "321 mm    /    未通过的物理候选", "未进入行为克隆")],
                321,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("goal", type=int)
    p.add_argument("--style", type=int, default=35)
    p.add_argument("--failures", action="store_true")
    args = vars(p.parse_args())
    if args.pop("failures"):
        failure_view(args["root"])
    else:
        main(**args)
