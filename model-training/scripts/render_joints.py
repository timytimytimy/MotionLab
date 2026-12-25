"""Prescribed two-axis wrist motion plus independent contact telemetry."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import json
import subprocess
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from exact_joints import Exact, error, host, model, project
from PIL import Image, ImageDraw
from render_grip import font


def sequence(folder, updated):
    out = []
    ex = Exact(folder) if updated else None
    m = ex.m if updated else model(folder)
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    cam.distance = 0.48
    cam.lookat[:] = [-0.074, -0.20, 0.89]
    cam.elevation = -6
    cam.azimuth = 108
    related = {m.body("ulna_r").id}
    for i in range(m.nbody):
        if m.body_parentid[i] in related:
            related.add(i)
    renderer = None

    def draw():
        nonlocal renderer
        if renderer is None:
            m.vis.global_.offwidth = 680
            m.vis.global_.offheight = 560
            m.vis.quality.offsamples = 2
            m.vis.headlight.ambient[:] = 0.56
            m.vis.headlight.diffuse[:] = 0.55
            renderer = mj.Renderer(m, height=510, width=636)

        renderer.update_scene(d, camera=cam)
        scene = renderer.scene
        scene.flags[mj.mjtRndFlag.mjRND_SKYBOX] = 0
        scene.ngeom = 0

        def add(kind, size, pos, rot, col, mesh=None):
            geom = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(
                geom,
                kind,
                np.array(size, float),
                np.array(pos, float),
                np.array(rot).flatten(),
                np.array([*col, 1], np.float32),
            )
            if mesh is not None:
                geom.dataid = 2 * mesh
            scene.ngeom += 1

        color = [0.22, 0.96, 0.78] if updated else [1, 0.42, 0.18]
        for i in range(m.ngeom):
            kind = m.geom_type[i]
            name = m.body(m.geom_bodyid[i]).name
            if m.geom_bodyid[i] not in related or kind != mj.mjtGeom.mjGEOM_MESH:
                continue
            col = (
                color
                if name.startswith(
                    (
                        "lunate",
                        "capitate",
                        "scaphoid",
                        "triquetrum",
                        "hamate",
                        "pisiform",
                    )
                )
                else [0.98, 0.79, 0.28]
                if name.startswith("3")
                else [0.66, 0.77, 0.91]
            )
            add(
                kind,
                m.geom_size[i],
                d.geom_xpos[i],
                d.geom_xmat[i],
                col,
                m.geom_dataid[i],
            )

        out.append((renderer.render().copy(), host(d, "capitate_r"), q))

    try:
        for j in range(101):
            q = {
                "flexion_r": 0.78 * np.sin(j * np.pi / 50),
                "deviation_r": 0.131 - 0.305 * np.cos(j * np.pi / 50),
            }
            if updated:
                ex.forward(d, q)
            else:
                for n, v in q.items():
                    d.joint(n).qpos[0] = v
                project(m, d)
            draw()
    finally:
        if renderer:
            renderer.close()
    return out


def main(folder, root, dest):
    old = sequence(folder, False)
    new = sequence(folder, True)
    runs = [
        r
        for r in map(json.loads, (root / "grip10").read_text().splitlines())
        if r["side"] == "r" and r["kg"] == 10 and r["ms"] == 1
    ][0]["trace"]
    output = subprocess.Popen(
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
            "1344x850",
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
    fonts = {n: font(n) for n in (19, 21, 24, 28)}
    white = "#eff6ff"
    gray = "#acbbcd"
    colors = ["#ff9361", "#49e6bf"]
    for j in range(101):
        im = Image.new("RGB", (1344, 850), "#091321")
        dr = ImageDraw.Draw(im)

        def txt(u, v, t, n=21, col=white):
            dr.text((u, v), t, font=fonts[n], fill=col)

        mm, deg = error(old[j][1], new[j][1])
        flex, dev = np.degrees(list(old[j][2].values()))
        txt(24, 12, "MotionLab   /   10      右腕运动链对照", 28)
        txt(
            705,
            18,
            f"相同输入    屈伸 {flex:+.1f}°    偏移 {dev:+.1f}°    ·   运动学回放",
            21,
            gray,
        )
        for k, seq in enumerate((old, new)):
            x = 24 + k * 660
            im.paste(Image.fromarray(seq[j][0]), (x, 108))
            txt(
                x,
                65,
                ["宿主   /   单排转动", "候选   /   两排腕骨联动"][k],
                24,
                colors[k],
            )
        txt(40, 123, f"手部方向差   {deg:.1f}°", 24)
        txt(700, 123, f"头状骨位置差   {mm:.1f} mm", 24)
        txt(25, 633, "独立实验    /    右手提 10 kg 地面杆    ·    竖直力", 24)
        t = 250 + 7.4 * j
        txt(30, 682, f"{t:.0f} ms     重力 98.1 N", 21, gray)
        for k, key in enumerate(("ground", "hand")):
            pts = [
                (330 + (r["t"] - 250) * 1.30, 816 - 0.83 * r[key])
                for r in runs
                if r["t"] <= t
            ]
            txt(
                30,
                726 + 42 * k,
                ["地面支撑", "手部上提"][k] + f"    {runs[len(pts) - 1][key]:.1f} N",
                21,
                colors[k],
            )
            dr.line((330, 735, 1292, 735), fill=gray, width=1)
            if len(pts) > 1:
                dr.line(pts, fill=colors[k], width=4)
            x, y = pts[-1]
            dr.ellipse((x - 5, y - 5, x + 5, y + 5), fill=colors[k])
        txt(330, 820, "250 ms", 19, gray)
        txt(1220, 820, "990 ms", 19, gray)
        output.stdin.write(im.tobytes())
    output.stdin.close()
    if output.wait():
        raise RuntimeError("ffmpeg")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
