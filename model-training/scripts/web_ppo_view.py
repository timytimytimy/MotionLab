"""Synchronized anatomical replay of complete state-only rollouts, including failures."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from high_knee import check_model
from PIL import Image, ImageDraw
from rib_backward import DiscreteTrial
from squat_view import BG, GOLD, GREY, PINK, TEAL, WHITE, Scene, text, video
from whole_body_replay import renderer


def frames(scene, runs, labels, heading="无动作参考"):
    m, d = scene.m, scene.d
    scene.size = (510, 640)
    scene.origin = np.array([245.0, 555.0, 0])
    scene.scale = 306
    end = max(len(r["depth"]) for r in runs)
    ids = [
        [m.joint(j + "_" + s).qposadr[0] for s in "rl"]
        for j in ["hip_flexion", "knee_angle", "ankle_angle"]
    ]
    outcomes = {
        "invalid": "物理无效",
        "fall": "跌倒",
        "timeout": "超时",
        "recovered": "站稳",
    }
    for t in [*range(0, end, 2), *[end] * 16]:
        out = Image.new("RGB", (1600, 1000), BG)
        g = ImageDraw.Draw(out)
        text(g, 44, 29, f"MotionLab    /    438 路肌肉驱动    ·    {heading}", 31)
        text(
            g,
            1550,
            38,
            f"{t / 100:.2f} s    /    半速    ·    回合结束后定格",
            25,
            GREY,
            "ra",
        )
        for col, (r, label) in enumerate(zip(runs, labels, strict=True)):
            i = min(t, len(r["depth"]))
            x = 275 + 525 * col
            q = r["qpos"][i]
            d.qpos[:] = q
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            img = scene.render(
                q, np.clip(r["act"][i, :416], 0, 1), d.subtree_com[1].copy(), [], 35
            )
            out.paste(img, (x - 255, 145))
            text(g, x, 115, label, 28, TEAL, "mm")
            reason = str(r["reason"])
            finished = i == len(r["depth"])
            status = outcomes[reason] if finished else "进行中"
            depth = r["depth"][i - 1] if i else 0
            text(
                g,
                x,
                798,
                f"重心下降 {depth:.0f} mm    ·    {status}",
                26,
                PINK if finished and reason != "recovered" else GOLD,
                "mm",
            )
            hip, knee, ankle = np.degrees(q[ids])
            text(
                g,
                x,
                847,
                f"右 / 左髋屈    {hip[0]:.1f}° / {hip[1]:.1f}°",
                23,
                WHITE,
                "mm",
            )
            text(
                g,
                x,
                887,
                f"膝屈 {knee.mean():.1f}°    ·    踝背屈 {ankle.mean():.1f}°",
                22,
                GREY,
                "mm",
            )
            if i:
                g.line(
                    [
                        (x - 195 + j * 390 / end, 930 + v * 0.109)
                        for j, v in enumerate(np.r_[0, r["depth"][:i]])
                    ],
                    fill=TEAL,
                    width=3,
                )
        yield out


def main(a):
    env = DiscreteTrial(task="dip", posture="girdle", ms=0.5, horizon=300)
    try:
        env.enable_contact()
        env.reset(seed=7)
        names = env.session.names
        runs = []
        for path in a.runs:
            with np.load(path) as r:
                check_model(r)
                np.testing.assert_array_equal(names, r["names"])
                run = {k: r[k] for k in ("qpos", "depth", "act", "reason")}
                if str(run["reason"]) == "invalid":
                    for key in ("qpos", "depth", "act"):
                        run[key] = run[key][:-1]
                runs.append(run)
        with renderer(names) as base:
            scene = Scene(
                SimpleNamespace(m=env.m, d=mj.MjData(env.m)), base.lib, names[:416]
            )
            video(a.out, frames(scene, runs, a.labels, a.heading))
    finally:
        env.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("runs", type=Path, nargs=3)
    cli.add_argument("--labels", nargs=3, required=True)
    cli.add_argument("--heading", default="无动作参考")
    main(cli.parse_args())
