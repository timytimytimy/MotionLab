"""Headless MuJoCo collision replay. Requires Pillow, ffmpeg, EGL and Noto Sans CJK."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import subprocess
import sys
from functools import lru_cache

import mujoco as mj
import numpy as np
from grip_audit import jig, run
from PIL import Image, ImageDraw, ImageFont


@lru_cache(None)
def font(size):
    return ImageFont.truetype(
        os.environ.get(
            "CJK_FONT", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
        ),
        size,
        index=2,
    )


def captures(rend, kg, rack, solver):
    m = jig("r", kg, rack=True)
    frames = {}

    def draw(m, d, R, p, t, contacts, support, shift):
        sc = rend.scene
        sc.ngeom = 0
        B = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]) @ R.T

        def add(kind, size, pos, rot, color):
            g = sc.geoms[sc.ngeom]
            mj.mjv_initGeom(
                g,
                kind,
                np.asarray(size, dtype=float),
                B @ (pos - p),
                (B @ rot).flatten(),
                np.array([*color, 1], np.float32),
            )
            sc.ngeom += 1

        peak = 0
        rod = m.geom("rod").id
        for i in range(m.ngeom):
            if i == rod:
                color = [1, 0.51, 0.13]
            elif m.geom_contype[i] == 2 and t < 0:
                color = [0.25, 0.49, 0.7]
            elif m.geom_contype[i] == 1:
                color = (
                    [0.14, 0.75, 0.77]
                    if "thumb" in m.geom(i).name or "1mc" in m.geom(i).name
                    else [0.76, 0.85, 0.95]
                )
            else:
                continue
            add(
                m.geom_type[i],
                m.geom_size[i],
                d.geom_xpos[i],
                d.geom_xmat[i].reshape(3, 3),
                color,
            )
        for c in d.contact:
            if any(m.geom_contype[g] == 1 for g in c.geom):
                peak = max(peak, -1000 * c.dist)
        for pt in contacts:
            add(mj.mjtGeom.mjGEOM_SPHERE, [0.004] * 3, pt, np.eye(3), [1, 0.1, 0.22])
        frames[t] = (Image.fromarray(rend.render()), support, peak)

    a = run(
        m,
        "r",
        2,
        rack,
        solver,
        dedup=False,
        duration=3000 if rack else 1500,
        record=draw,
    )
    return frames, a["drop_ms"]


def movie(path):
    scene = mj.MjModel.from_xml_string(
        '<mujoco><statistic extent=".4"/><visual><global offwidth="640" offheight="360"/><quality offsamples="2"/><headlight ambient=".53 .53 .53" diffuse=".65 .65 .65"/></visual></mujoco>'
    )
    cam = mj.MjvCamera()
    cam.lookat[:] = [0, 0, -0.018]
    cam.distance = 0.30
    cam.azimuth = 235
    cam.elevation = -24
    with mj.Renderer(scene, height=296, width=600) as rend:
        rend.update_scene(mj.MjData(scene), camera=cam)
        runs = [
            captures(rend, *case)
            for case in [
                (1, False, "stock"),
                (5, False, "stock"),
                (5, True, "stock"),
                (5, True, "both"),
            ]
        ]
    labels = [
        "01    1 kg   直接接杆",
        "02    5 kg   直接接杆",
        "03    5 kg   架上预握",
        "04    5 kg   预握 + 椭圆摩擦锥 + NoSlip",
    ]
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
            "1280x920",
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
    for t in range(-300, 3400, 20):
        img = Image.new("RGB", (1280, 920), "#0e1624")
        dr = ImageDraw.Draw(img)
        dr.text(
            (30, 12),
            "MotionLab    /    抓握台架     右手 · 固定腕 · 29 mm 自由杆",
            font=font(27),
            fill="white",
        )
        dr.text(
            (1240, 12),
            f"{min(t, 3000) / 1000:+.2f} s    |    0.3×",
            font=font(27),
            fill="#7dd3fc",
            anchor="ra",
        )
        for i, (frames, drop) in enumerate(runs):
            x, y = 30 + 620 * (i % 2), 70 + 395 * (i // 2)
            dr.rounded_rectangle((x, y, x + 600, y + 383), 12, fill="#19273a")
            dr.text((x + 16, y + 5), labels[i], font=font(21), fill="white")
            at = min(max(t, min(frames)), max(frames))
            picture, F, overlap = frames[at]
            img.paste(picture, (x, y + 42))
            if t < min(frames):
                status = "等待释放"
            elif drop and t >= drop:
                status = f"{drop} ms   掉杆 · 画面停留"
            elif t > max(frames):
                status = "试验结束 · 画面停留"
            else:
                status = f"手部竖直支撑   {F:5.1f} N      接触穿透   {overlap:4.1f} mm"
            dr.text(
                (x + 14, y + 345),
                status,
                font=font(19),
                fill="#fc987e" if overlap > 5 or (drop and t >= drop) else "#b3defa",
            )
        dr.text(
            (32, 869),
            "青色为拇指，红点为可见接触。下排在 0 秒撤架。穿透过大时，杆未掉落也不能判为有效抓握。",
            font=font(21),
            fill="#cfdef0",
        )
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    movie(sys.argv[1])
