"""Two synchronised CPU comparisons from live simulated geometry."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import subprocess
import sys

import floor_grip
import mujoco as mj
import numpy as np
import spine_load
from PIL import Image, ImageDraw
from render_grip import font


def capture(hand, repair, *, model=None, simulate=None):
    m = (
        model
        if model is not None
        else (floor_grip.model() if hand else spine_load.build(repair))
    )
    cam = mj.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = (
        (103, -12, 0.53) if hand else (-80, -3, 2.52)
    )
    cam.lookat[:] = [0, 0, 0.91]
    m.vis.global_.offwidth = 640
    m.vis.global_.offheight = 360
    m.vis.quality.offsamples = 2
    m.vis.headlight.ambient[:] = 0.5
    m.vis.headlight.diffuse[:] = 0.68
    frames = []
    with mj.Renderer(m, height=340, width=630) as rend:

        def draw(m, d, row):
            if hand:
                if not frames:
                    cam.lookat[:] = [*d.geom("rod").xpos[:2], 0.151]
                cam.lookat[2] = 0.151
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
                if hand:
                    if g.name == "rod":
                        col = [1, 0.53, 0.12]
                    elif g.name.startswith("plate"):
                        col = [0.13, 0.53, 0.72]
                    elif m.geom_contype[i] in (1, 4):
                        col = (
                            [0.18, 0.88, 0.79]
                            if "thumb" in g.name or "1mc" in g.name
                            else [0.85, 0.9, 0.98]
                        )
                    else:
                        continue
                else:
                    if m.geom_type[i] != mj.mjtGeom.mjGEOM_MESH:
                        continue
                    owner = m.body(m.geom_bodyid[i]).name
                    mesh = m.geom_dataid[i]
                    col = (
                        [1, 0.49, 0.11]
                        if owner.startswith("lumbar")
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
            if not hand:
                pivot = d.xanchor[m.joint("T12_L1_FE").id]
                add(
                    mj.mjtGeom.mjGEOM_SPHERE,
                    [0.033] * 3,
                    pivot + [0, -0.21, 0],
                    np.eye(3),
                    [1, 0.3, 0.06],
                )
            frames.append((rend.render(), row))

        if simulate:
            result = simulate(m, draw)
        elif hand:
            result = floor_grip.run(m, hard=repair, record=draw)
        else:
            result = spine_load.evaluate(m, 2, 0, record=draw)
    return frames, result


def movie(path):
    runs = [capture(hand, fixed) for hand in (True, False) for fixed in (False, True)]
    labels = [
        "落地预握   /   原生软接触",
        "落地预握   /   单边接触求解",
        "胸腰   /   独立解锁",
        "胸腰   /   分节联动",
    ]
    encode(
        path,
        runs,
        labels,
        "5 kg  地面抓握与空载站立",
        "上排为右手碰撞体，腕部按规定轨迹抬升 10 cm。下排为独立站立试验，橙点标记胸腰交界。",
    )


def encode(path, runs, labels, title, caption, extra=None):
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1340x1000",
            "-r",
            "15",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            path,
        ],
        stdin=subprocess.PIPE,
    )
    for k in range(125):
        j = min(k, 99)
        image = Image.new("RGB", (1340, 1000), "#0d1624")
        dr = ImageDraw.Draw(image)

        def label(x, y, text, size, color="#e1edf9"):
            dr.text((x, y), text, font=font(size), fill=color)

        label(28, 14, "MotionLab     /     " + title, 30)
        label(
            825,
            18,
            ("合手" if j < 15 else "提起" if j < 45 else "持握")
            + f"     {j * 0.02:.2f} s      0.3×",
            25,
            "#7dd3fc",
        )
        for i, (frames, r) in enumerate(runs):
            x, y = 28 + 652 * (i % 2), 75 + 443 * (i // 2)
            pic, row = frames[min(j, len(frames) - 1)]
            dr.rounded_rectangle((x, y, x + 630, y + 429), 14, fill="#19273a")
            label(x + 12, y + 5, labels[i], 22, "#69dfd3" if i % 2 else "#ffc980")
            image.paste(Image.fromarray(pic), (x, y + 41))
            if i >= 2:
                label(x + 20, y + 94, "根部漂移 / mm", 17)
                for mm in (0, 25, 50):
                    Y = y + 280 - 2 * mm
                    dr.line((x + 44, Y, x + 206, Y), fill="#4b596f")
                    label(x + 14, Y - 12, str(mm), 15)
                pts = [
                    (x + 44 + n * 1.6, y + 280 - 2 * a[1])
                    for n, (_, a) in enumerate(frames[: j + 1])
                ]
                if len(pts) > 1:
                    dr.line(pts, fill="#70e6de" if i == 3 else "#ff985e", width=4)
                label(x + 44, y + 290, "0                       2 s", 15)
            if extra:
                extra(i, label, x, y, r)
            if i < 2:
                info = f"最低离地  {row[1]:.1f} mm     手力  {row[2]:.1f} N     峰值穿透  {row[4]:.4f} mm"
            elif j >= len(frames):
                info = f"{r['duration_s']:.3f} 秒漂移超过 50 mm   ·   已停帧"
            else:
                info = f"根部漂移   {row[1]:.1f} mm          T12–L1 屈伸角   {row[2]:+.2f}°"
            label(x + 12, y + 388, info, 19)
        label(
            30,
            960,
            caption,
            20,
        )
        proc.stdin.write(image.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("video encode")


if __name__ == "__main__":
    movie(sys.argv[1])
