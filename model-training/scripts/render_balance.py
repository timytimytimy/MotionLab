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
    data = json.loads(path.with_suffix(".cap").read_text())
    poses = np.load(path.with_suffix(".npz"))["qpos"]
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = -76, -5, 2.52
    cam.lookat[:] = [0, 0, 0.91]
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
                    if owner.startswith("scapula")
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
            pivot = d.xanchor[m.joint("T12_L1_FE").id]
            add(
                mj.mjtGeom.mjGEOM_SPHERE,
                [0.033] * 3,
                pivot + [0, -0.21, 0],
                np.eye(3),
                [1, 0.3, 0.06],
            )
            frames.append((rend.render(), row))

        for k, q in enumerate(poses[::2]):
            d.qpos[:] = q
            mj.mj_forward(m, d)
            draw(m, d, data["trace"][4 * k])
    return frames


def main(folder, root, dest):
    m = Exact(folder, free_shoulders=True).m
    seq = [
        sequence(m, root / ("free-" + mode + "-1"))
        for mode in ("recruited", "feedback")
    ]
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
            "1280x852",
            "-r",
            "12",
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
    fonts = {n: font(n) for n in (19, 21, 24, 29)}
    for j in range(101):
        im = Image.new("RGB", (1280, 852), "#0d1624")
        dr = ImageDraw.Draw(im)

        def txt(x, y, s, n=21, color="#e8f1ff"):
            dr.text((x, y), s, font=fonts[n], fill=color)

        txt(20, 10, "MotionLab    /    12      站立受扰实验", 29)
        txt(
            670,
            16,
            f"胸廓水平推力 100 N × 20 ms    /    仿真 {j * 0.02:.2f} s",
            21,
            "#a9bed5",
        )
        for i, frames in enumerate(seq):
            x = 20 + 630 * i
            col = ("#ffad69", "#52e3c2")[i]
            idx = min(j, len(frames) - 1)
            pic, r = frames[idx]
            im.paste(Image.fromarray(pic), (x, 104))
            txt(x, 63, ["固定肌肉激活", "肌肉反馈控制"][i], 24, col)
            txt(x + 245, 65, f"骨盆高度变化    {r[1]:+.1f} mm", 21)
            txt(x + 15, 120, f"T12–L1    {r[3]:+.1f}°", 21, col)
            if idx < j:
                txt(x + 15, 159, f"已终止   {r[0] / 1000:.2f} s 末帧", 19, col)
            txt(x, 628, "骨盆高度变化   /   mm", 21, col)
            for y in [0, -75, -150]:
                yy = 686 - y * 0.76
                txt(x, yy - 14, str(y), 19, "#9ab1c9")
                dr.line((x + 58, yy, x + 601, yy), fill="#354863")
            pts = [
                (x + 58 + 543 * k / 100, 686 - a[1] * 0.76)
                for k, (_, a) in enumerate(frames[: idx + 1])
            ]
            if j:
                dr.line(pts, fill=col, width=4)
            u, v = pts[-1]
            dr.ellipse((u - 5, v - 5, u + 5, v + 5), fill=col)
            txt(x + 58, 814, "0 s", 19)
            txt(x + 572, 814, "2 s", 19)
        out.stdin.write(im.tobytes())
    out.stdin.close()
    if out.wait():
        raise RuntimeError("ffmpeg")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
