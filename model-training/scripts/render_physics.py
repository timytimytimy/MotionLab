"""Captured CPU qpos and torso perturbation comparison."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import json
import subprocess
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from exact_joints import Exact
from PIL import Image, ImageDraw
from render_grip import font


def sequence(m, path):
    data = json.loads(path.with_suffix(".json").read_text())
    poses = np.load(path.with_suffix(".npz"))["qpos"]
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = -72, -10, 0.94
    cam.lookat[:] = [0, 0, 1.41]
    m.vis.global_.offwidth = 640
    m.vis.global_.offheight = 560
    m.vis.quality.offsamples = 2
    m.vis.headlight.ambient[:] = 0.6
    m.vis.headlight.diffuse[:] = 0.55
    frames = []
    with mj.Renderer(m, height=510, width=610) as rend:

        def draw(m, d, row):
            rend.update_scene(d, camera=cam)
            sc = rend.scene
            sc.flags[mj.mjtRndFlag.mjRND_SKYBOX] = 0
            sc.ngeom = 0

            def add(kind, size, pos, rot, color, mesh=None):
                g = sc.geoms[sc.ngeom]
                mj.mjv_initGeom(
                    g,
                    kind,
                    np.array(size, dtype=float),
                    np.asarray(pos),
                    np.asarray(rot).flatten(),
                    np.array([*color, 1], np.float32),
                )
                if mesh is not None:
                    g.dataid = 2 * mesh
                sc.ngeom += 1

            for i in range(m.ngeom):
                g = m.geom(i)
                mesh = None
                if m.geom_type[i] != mj.mjtGeom.mjGEOM_MESH:
                    continue
                owner = m.body(m.geom_bodyid[i]).name
                mesh = m.geom_dataid[i]
                col = (
                    [1, 0.49, 0.11]
                    if owner.startswith("lumbar")
                    else [0.24, 0.92, 0.75]
                    if owner.startswith(("scapula", "clavicle"))
                    else [0.69, 0.82, 0.95]
                )
                add(m.geom_type[i], g.size, d.geom_xpos[i], d.geom_xmat[i], col, mesh)
            floor = [*cam.lookat[:2], -0.006]
            add(
                mj.mjtGeom.mjGEOM_BOX,
                [0.9, 0.9, 0.006],
                floor,
                np.eye(3),
                [0.14, 0.21, 0.31],
            )
            pivot = d.xanchor[m.joint("sternoclavicular_r3_r").id]
            add(
                mj.mjtGeom.mjGEOM_SPHERE,
                [0.018] * 3,
                pivot,
                np.eye(3),
                [1, 0.3, 0.06],
            )
            frames.append((rend.render(), row))

        for k, q in enumerate(poses[:-1:2]):
            d.qpos[:] = q
            mj.mj_forward(m, d)
            draw(m, d, data["direct"][2 * k])
    return frames


def movie(folder, root, dest):
    from contact_reference import slide

    m = Exact(folder, free_shoulders=True).m
    seq = sequence(m, root / "full_0_1")
    out = subprocess.Popen(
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
            "1200x660",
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
            str(dest),
        ],
        stdin=subprocess.PIPE,
    )
    teal = "#4de1c4"
    amber = "#ffad69"
    white = "#e5eef7"
    muted = "#a6b8d2"
    data = json.loads((root / "full_0_1.json").read_text())
    weights = np.array(data["direct"])[:, 7]
    sims = [np.array(list(slide(k, 1, 0.8, 1))) for k in ["cone", "corrected"]]
    for j in range(225):
        im = Image.new("RGB", (1200, 660), "#0d1624")
        dr = ImageDraw.Draw(im)

        def txt(x, y, s, n=23, c=white):
            dr.text((x, y), s, font=font(n), fill=c)

        if j < 100:
            pic, row = seq[j]
            im.paste(Image.fromarray(pic), (15, 88))
            txt(26, 16, "01   /   站立时，谁在支撑锁骨？", 32)
            txt(870, 22, f"无外推力     {row[0] * 0.001:.2f} / 2.00 s", 23, muted)
            txt(651, 111, "右胸锁关节   ·   r3 轴", 28, teal)
            txt(651, 167, f"限位反力矩    {row[7]:.2f} N·m", 30, amber)
            txt(651, 226, "每 10 ms 采样   /   N·m", 19, muted)
            for y in [0, 5, 10, 15]:
                yy = 465 - 12 * y
                dr.line((690, yy, 1150, yy), fill="#354863")
                txt(650, yy - 13, str(y), 18, muted)
            pts = [
                (690 + 2.3 * k, 465 - 12 * min(17, w))
                for k, w in enumerate(weights[: 2 * j + 1])
            ]
            if j:
                dr.line(pts, fill=amber, width=3)
            txt(683, 472, "0", 18, muted)
            txt(1113, 472, "2 s", 18, muted)
            txt(650, 520, "四个测试姿态   ·   正向力臂 0 路", 23)
            txt(650, 563, "负向力臂 5 路   ·   胸大肌与背阔肌", 23)
            txt(
                25,
                612,
                "橙色标记为右胸锁关节。图中超过 17 N·m 的峰值截顶，逐步峰值见数据表。",
                19,
                muted,
            )
        else:
            k = (j - 100) * 2 + 1
            txt(26, 16, "02   /   平地滑动为什么会弹起？", 32)
            txt(887, 22, f"单点台架     {k + 1} / 250 ms", 22, muted)
            txt(
                32,
                82,
                "1 kg 质点    ·    初速 1 m/s    ·    摩擦系数 0.8    ·    步长 1 ms    ·    无初始竖直速度",
                22,
                muted,
            )
            for i, (a, col) in enumerate(zip(sims, [amber, teal])):
                y = 313 + i * 230
                txt(32, y - 155, ["原锥约束", "法向与切向分开求解"][i], 24, col)
                txt(32, y - 100, f"离地 {a[k, 1]:.2f} mm", 24)
                txt(32, y - 56, f"峰值 {max(a[:, 1]):.2f} mm", 21, muted)
                dr.line((327, y, 1150, y), fill=muted, width=3)
                for x in range(0, 71, 10):
                    xp = 345 + 11 * x
                    dr.line((xp, y, xp, y + 7), fill=muted)
                    txt(xp - 9, y + 10, str(x), 18, muted)
                line = [(345 + 11 * x, y - 11 * z) for z, x in a[: k + 1, 1:3]]
                dr.line(line, fill=col, width=4)
                u, v = line[-1]
                dr.ellipse((u - 7, v - 7, u + 7, v + 7), fill=col)
            txt(
                31,
                612,
                "轨迹按真实位移等比例绘制，横轴单位 mm。单点验证不能代替全身多接触验收。",
                19,
                muted,
            )
        out.stdin.write(im.tobytes())
    out.stdin.close()
    if out.wait():
        raise RuntimeError("ffmpeg")


if __name__ == "__main__":
    movie(*map(Path, sys.argv[1:]))
