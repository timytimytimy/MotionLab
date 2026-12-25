"""Two kinematic replays and separate 40 kg wrist-load telemetry."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import json
import subprocess
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from reach_replay import frames
from render_grip import font


def sequence(folder, root, updated):
    out = []
    cam = mj.MjvCamera()
    cam.distance = 2.14
    cam.lookat[:] = [-0.06, 0, 0.70]
    cam.elevation = -12
    renderer = None

    def draw(m, d, h, gap):
        nonlocal renderer
        if renderer is None:
            m.vis.global_.offwidth = 680
            m.vis.global_.offheight = 560
            m.vis.quality.offsamples = 2
            m.vis.headlight.ambient[:] = 0.56
            m.vis.headlight.diffuse[:] = 0.55
            renderer = mj.Renderer(m, height=510, width=636)
        cam.azimuth = 160 - 62 * len(out) / 100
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
            if kind != mj.mjtGeom.mjGEOM_MESH:
                continue
            col = (
                color
                if name.startswith(("radius", "ulna"))
                else [0.98, 0.79, 0.28]
                if name.startswith("lumbar")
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
        shaft = m.geom("shaft")
        add(
            mj.mjtGeom.mjGEOM_CYLINDER,
            shaft.size,
            [shaft.pos[0], 0, h],
            d.geom("shaft").xmat,
            [0.52, 0.72, 0.95],
        )
        add(
            mj.mjtGeom.mjGEOM_BOX,
            [1, 1, 0.005],
            [0, 0, -0.005],
            np.eye(3),
            [0.13, 0.19, 0.28],
        )
        out.append((renderer.render().copy(), gap))

    try:
        list(
            frames(
                folder, root / ("refine9" if updated else "reach8"), updated, 101, draw
            )
        )
    finally:
        if renderer is not None:
            renderer.close()
    return out


def main(folder, root, dest):
    old = sequence(folder, root, False)
    new = sequence(folder, root, True)

    def trial(mode):
        return next(
            v
            for v in map(json.loads, (root / (mode + ".s9")).read_text().splitlines())
            if v["ms"] == 1 and v["kg"] == 40
        )

    runs = [trial("chart_abs"), trial("chart_work")]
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

        txt(25, 10, "MotionLab   /   09     起拉几何对照", 28)
        txt(
            725,
            16,
            f"杆高   {225 + j} mm      ·      逆运动学回放，未施加杠铃负载",
            21,
            gray,
        )
        for k, seq in enumerate((old, new)):
            x = 24 + k * 660
            pic, gap = seq[j]
            im.paste(Image.fromarray(pic), (x, 108))
            txt(
                x,
                65,
                ["原模型    /    第八轮", "腰椎坐标修复    /    避碰求解"][k],
                24,
                colors[k],
            )
            txt(
                x + 15,
                118,
                "前臂与大腿   "
                + ("重叠" if gap < 0 else "净距")
                + f"  {abs(gap):.1f} mm",
                21,
                colors[k],
            )
        txt(26, 635, "独立站立实验    ·    双腕等效负载 40 kg    ·    1 ms 步长", 24)
        txt(26, 690, "根节点速度   mm/s", 21, gray)
        for k, row in enumerate(runs):
            data = row["trace"]
            time = 2 * j / 100
            pts = [
                (391 + 450 * t, 809 - 975 * v) for t, v, *_ in data if t <= time + 1e-8
            ]
            if len(pts) > 1:
                dr.line(pts, fill=colors[k], width=3)
            if pts:
                x, y = pts[-1]
                dr.ellipse((x - 5, y - 5, x + 5, y + 5), fill=colors[k])
            status = (
                "  终止"
                if time >= row["duration_s"] and row["result"] != "held"
                else ""
            )
            txt(
                26,
                735 + 38 * k,
                ["仅重建运动链", "同步换算控制力矩"][k] + status,
                21,
                colors[k],
            )
        txt(389, 813, "0 s", 19, gray)
        txt(1256, 813, "2 s", 19, gray)
        output.stdin.write(im.tobytes())
    output.stdin.close()
    if output.wait():
        raise RuntimeError("ffmpeg")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
