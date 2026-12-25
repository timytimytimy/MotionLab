"""Kinematic knee sweep, dynamic grip and active-leg stance telemetry."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import json
import subprocess
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from knee_frames import candidate
from mechanics import build, project
from PIL import Image, ImageDraw
from render_floor import capture, font
from wrist_control import control, model, run


def knee_frames(folder):
    m = candidate(folder / "raj.osim")
    original = build(False)
    d = mj.MjData(m)
    base = mj.MjData(original)
    cam = mj.MjvCamera()
    cam.azimuth = 90
    cam.elevation = -9
    cam.distance = 0.64
    m.vis.global_.offwidth = 640
    m.vis.global_.offheight = 360
    m.vis.quality.offsamples = 2
    m.vis.headlight.ambient[:] = 0.6
    m.vis.headlight.diffuse[:] = 0.6
    with mj.Renderer(m, height=340, width=630) as renderer:
        for j in range(100):
            angle = 120 * min(j / 90, 1.0)
            for host, data in [(m, d), (original, base)]:
                data.joint("knee_angle_r").qpos[0] = np.deg2rad(angle)
                project(host, data)
            cam.lookat[:] = d.body("tibia_r").xpos + [0.0, 0.0, -0.022]
            renderer.update_scene(d, camera=cam)
            sc = renderer.scene
            sc.ngeom = 0
            sc.flags[mj.mjtRndFlag.mjRND_SKYBOX] = 0

            def add(kind, size, pos, rot, col):
                g = sc.geoms[sc.ngeom]
                mj.mjv_initGeom(
                    g,
                    kind,
                    np.array(size, float),
                    np.array(pos, float),
                    rot.flatten(),
                    np.array([*col, 1], np.float32),
                )
                sc.ngeom += 1
                return g

            for i in range(m.ngeom):
                g = m.geom(i)
                if g.type[0] != mj.mjtGeom.mjGEOM_MESH or m.body(
                    g.bodyid[0]
                ).name not in ["femur_r", "tibia_r", "patella_r"]:
                    continue
                obj = add(
                    g.type[0],
                    g.size,
                    d.geom_xpos[i],
                    d.geom_xmat[i],
                    [0.66, 0.77, 0.88],
                )
                obj.dataid = 2 * m.geom_dataid[i]
            for state, col in [(base, [1.0, 0.44, 0.14]), (d, [0.13, 0.97, 0.8])]:
                # Project the two origins laterally by the same amount to avoid occlusion.
                pos = state.body("tibia_r").xpos + [0, -0.074, 0]
                add(mj.mjtGeom.mjGEOM_SPHERE, [0.0035] * 3, pos, np.eye(3), col)
                end = pos + state.body("tibia_r").xmat.reshape(3, 3) @ [0, -0.110, 0]
                obj = add(mj.mjtGeom.mjGEOM_CAPSULE, [0.0015] * 3, pos, np.eye(3), col)
                mj.mjv_connector(obj, mj.mjtGeom.mjGEOM_CAPSULE, 0.0015, pos, end)
            yield (
                renderer.render(),
                angle,
                np.linalg.norm(base.body("tibia_r").xpos - d.body("tibia_r").xpos)
                * 1000,
            )


def movie(folder, data, path):
    with open(data / "active7") as f:
        trial = next(x for x in map(json.loads, f) if x["ms"] == 2 and x["kg"] == 40)
    with open(data / "knee7") as f:
        errors = [x for x in map(json.loads, f) if x["side"] == "r"]
    m = model("r", 10, wrist=True)
    hand, _ = capture(
        True,
        True,
        model=m,
        simulate=lambda m, cb: run(m, record=cb, feedback=control(m, "r")),
    )
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1340x924",
            "-r",
            "15",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "17",
            "-movflags",
            "+faststart",
            path,
        ],
        stdin=subprocess.PIPE,
    )
    orange, green = "#ffab67", "#58ebc8"
    for j, (pic, angle, dist) in enumerate(knee_frames(folder)):
        im = Image.new("RGB", (1340, 924), "#0d1624")
        dr = ImageDraw.Draw(im)

        def label(x, y, msg, size=21, col="#e1edf9"):
            dr.text((x, y), msg, font=font(size), fill=col)

        label(27, 12, "MotionLab   /   肌肉力学与关节几何复核", 31)
        label(1030, 17, f"仿真时间   {j * 0.02:.2f} s", 24, green)
        im.paste(Image.fromarray(pic), (28, 72))
        arm, row = hand[j]
        im.paste(Image.fromarray(arm), (682, 72))
        label(42, 82, "右膝扫描   /   " + f"{angle:.0f}°", 23)
        label(694, 82, "10 kg 自由腕   /   单手提杆", 23)
        label(34, 422, "● 原模型", 21, orange)
        label(160, 422, "● 恢复旋转中心", 21, green)
        label(365, 422, f"胫骨原点相距 {dist:.2f} mm")
        label(
            688,
            422,
            f"手力 {row[2]:.1f} N      地面 {row[3]:.1f} N      离地 {row[1]:.1f} mm",
        )
        for k in range(2):
            x = 28 + 654 * k
            dr.rounded_rectangle((x, 488, x + 630, 836), 14, fill="#19273a")
            label(
                x + 20,
                504,
                [
                    "胫骨相对股骨的位置误差   /   mm",
                    "40 kg 双腕等效站立   /   根部速度 m/s",
                ][k],
                23,
            )
            cap = 18 if not k else 0.12
            for i in range(4):
                y = 748 - 57 * i
                dr.line((x + 82, y, x + 593, y), fill="#41536c")
                label(
                    x + 15,
                    y - 13,
                    f"{i * cap / 3:.2f}" if k else f"{int(i * cap / 3)}",
                    17,
                )
            for i in range(5):
                label(
                    x + 70 + i * 127, 756, f"{i * 0.5:.1f} s" if k else f"{i * 30}°", 16
                )
            if k:
                sets = [([v[1] for v in trial["trace"]], green), ([0.1] * 201, orange)]
                label(
                    x + 18,
                    792,
                    f"下肢主动迁移   ·   逐步峰值 {trial['speed_peak'][1]:.4f}    /    门槛 0.10",
                    20,
                )
            else:
                sets = [
                    ([r["translation_mm"][i] for r in errors], col)
                    for i, col in enumerate([orange, green])
                ]
                label(
                    x + 18,
                    792,
                    "OpenSim 对照   ·   90° 时误差 12.751 → 0.000115 mm",
                    20,
                )
            for values, col in sets:
                idx = min(len(values) - 1, 2 * j if k else int(angle / 5))
                pts = [
                    (x + 82 + 511 * b / (len(values) - 1), 748 - v * 171 / cap)
                    for b, v in enumerate(values[: idx + 1])
                ]
                if len(pts) > 1:
                    dr.line(pts, fill=col, width=4)
                u, v = pts[-1]
                dr.ellipse((u - 4, v - 4, u + 4, v + 4), fill=col)
        label(
            30,
            862,
            "左侧为规定屈膝角的几何扫描，标线等距外移以便观察。右侧抓握与站立为两次独立动力学仿真。",
            21,
        )
        for _ in range(21 if j == 99 else 1):
            proc.stdin.write(im.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("ffmpeg")


if __name__ == "__main__":
    movie(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
