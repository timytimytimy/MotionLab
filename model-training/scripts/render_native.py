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


def sequence(m, data, names):
    poses = data["qpos"]
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = -72, -10, 0.83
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
            for name in names:
                t = m.tendon(name).id
                i = d.ten_wrapadr[t]
                pts = d.wrap_xpos.reshape(-1, 3)[i : i + d.ten_wrapnum[t]]
                for a, b in zip(pts, pts[1:]):
                    add(
                        mj.mjtGeom.mjGEOM_CAPSULE,
                        [0.003] * 3,
                        a,
                        np.eye(3),
                        [1.0, 0.51, 0.15],
                    )
                    mj.mjv_connector(
                        sc.geoms[sc.ngeom - 1], mj.mjtGeom.mjGEOM_CAPSULE, 0.003, a, b
                    )
            frames.append(rend.render().copy())

        for i in range(0, 501, 5):
            d.qpos[:] = poses[i]
            cam.azimuth = 70 + i * 0.24
            mj.mj_forward(m, d)
            draw(m, d, i)
    return frames


def movie(folder, root, dest):
    from chain_audit import cables
    from contact_reference import slide
    from native_contact import slider, wrist

    data = list(map(json.loads, (root / "pair14_1").read_text().splitlines()))
    seq = []
    for row in data:
        forces = {}

        def hook(spec):
            wrist(spec)
            if row["extra"]:
                forces.update(cables(spec, folder))

        m = Exact(folder, free_shoulders=True, probe_hook=hook).m
        seq.append(sequence(m, row, forces))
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
            "1280x760",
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
    cases = [
        np.array(list(slide("cone", 1, 0.8, 1))),
        np.array(list(slider(1, 0.8, 1, "pyramidal"))),
        np.array(list(slider(1, 0.8, 1, "elliptic"))),
    ]
    for j in range(226):
        im = Image.new("RGB", (1280, 760), "#0d1624")
        dr = ImageDraw.Draw(im)

        def txt(x, y, s, n=23, c=white):
            dr.text((x, y), s, font=font(n), fill=c)

        if j < 125:
            k = 2 * j + 1
            txt(30, 18, "01    水平滑动   /   原生接触对照", 34)
            txt(980, 24, f"仿真   {k + 1} / 250 ms", 24, muted)
            txt(
                30,
                82,
                "1 kg 质点    ·    初速 1 m/s    ·    摩擦系数 0.8    ·    步长 1 ms    ·    无初始竖直速度",
                22,
                muted,
            )
            for i, (a, col) in enumerate(zip(cases, [amber, teal, "#78b6ff"])):
                y = 278 + i * 186
                txt(
                    32,
                    y - 123,
                    ["旧版自写锥约束", "MuJoCo   /   棱锥", "MuJoCo   /   椭圆锥"][i],
                    24,
                    col,
                )
                txt(32, y - 75, f"最高   {max(a[:, 1]):.3f} mm", 23)
                txt(32, y - 34, f"最低   {min(a[:, 1]):.3f} mm", 21, muted)
                dr.line((360, y, 1200, y), fill=muted, width=2)
                for x in range(0, 71, 10):
                    xp = 376 + 11 * x
                    dr.line((xp, y, xp, y + 7), fill=muted)
                    txt(xp - 9, y + 10, str(x), 18, muted)
                line = [(376 + 11 * x, y - 11 * z) for z, x in a[: k + 1, 1:3]]
                dr.line(line, fill=col, width=4)
                u, v = line[-1]
                dr.ellipse((u - 7, v - 7, u + 7, v + 7), fill=col)
            txt(
                31,
                709,
                "横轴为滑动距离（mm），纵向等比例绘制。原生软接触仍有微小下沉。",
                21,
                muted,
            )
        else:
            k = j - 125
            txt(30, 16, "02    肩带肌肉   /   双侧增加 20 路", 32)
            txt(968, 22, f"仿真   {5 * k} / 500 ms", 24, muted)
            for i, row in enumerate(data):
                x = 20 + 635 * i
                txt(
                    x,
                    79,
                    ["原有 416 路", "416 路 + OpenSim 肩带肌束"][i],
                    25,
                    [muted, teal][i],
                )
                im.paste(Image.fromarray(seq[i][k]), (x, 121))
                txt(
                    x,
                    641,
                    f"右胸锁 r3 约束角冲量   {row['trace'][k * 5][8]:.3f} N·m·s",
                    24,
                    [amber, teal][i],
                )
            txt(
                20,
                705,
                "旋转视角   ·   橙线为候选肌腱路径   ·   固定初始激活，未训练策略   ·   1 ms 原生椭圆锥",
                21,
                muted,
            )
        out.stdin.write(im.tobytes())
    out.stdin.close()
    if out.wait():
        raise RuntimeError("ffmpeg")


if __name__ == "__main__":
    movie(*map(Path, sys.argv[1:]))
