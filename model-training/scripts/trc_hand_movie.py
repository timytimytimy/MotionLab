"""Render measured state samples at 2 ms intervals. No extrapolation past termination."""

import subprocess
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from trc_grasp import hand


def font(size):
    return ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", size, index=2
    )


def scene(folder):
    m = mj.MjModel.from_binary_path(str(folder / "view.mjb"))
    m.vis.global_.offwidth = 640
    m.vis.global_.offheight = 480
    m.vis.map.znear = 0.0002
    m.vis.global_.fovy = 28
    m.vis.headlight.ambient[:] = 0.39
    m.vis.headlight.diffuse[:] = 0.65
    m.vis.headlight.specular[:] = 0.12
    m.vis.quality.offsamples = 2
    colors = {
        "2": [0.60, 0.73, 0.84],
        "3": [0.60, 0.73, 0.84],
        "4": [0.15, 0.83, 0.70],
        "5": [1, 0.43, 0.18],
    }
    for i in range(m.ngeom):
        m.geom_matid[i] = -1
        m.geom_rgba[i] = 0
        m.geom_group[i] = 0
        if hand(m, i) == "l" and m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH:
            b = m.body(m.geom_bodyid[i]).name
            m.geom_rgba[i] = [*colors.get(b[:1], [0.65, 0.76, 0.86]), 1]
    m.geom_rgba[m.geom("bar_load").id] = [0.45, 0.56, 0.69, 0.31]
    return m


def render(folder, dest):
    m = scene(folder)
    d = mj.MjData(m)
    opt = mj.MjvOption()
    opt.flags[mj.mjtVisFlag.mjVIS_TENDON] = 0
    opt.flags[mj.mjtVisFlag.mjVIS_SKIN] = 0
    opt.sitegroup[:] = 0
    opt.flags[mj.mjtVisFlag.mjVIS_STATIC] = 0
    cam = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(m, cam)
    cam.lookat[:] = [-0.02, 0.41, 0.945]
    cam.distance = 0.307
    cam.azimuth = 180
    cam.elevation = 12
    joint = m.joint("mcp5_abduction_l")
    data = []
    for name in ("old", "new"):
        with np.load(folder / (name + ".npz"), allow_pickle=False) as z:
            if z["allow_training"] or z["reason"].item() != (
                "mcp5_abduction_l" if name == "old" else ""
            ):
                raise ValueError("capture identity")
            q = z["q"]
            if len(q) != (417 if name == "old" else 501):
                raise ValueError("length")
            data.append((q, np.degrees(q[:, joint.qposadr[0]]), z["bar_mm"]))
    writer = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1280x800",
            "-r",
            "16",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "1",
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
    fg, sub, orange, green = "#EDF6FF", "#A9BFD3", "#FFA15F", "#60E6C4"
    fonts = {v: font(v) for v in (18, 20, 22, 26, 32)}
    with mj.Renderer(m, 398, 608) as rr:
        for k in range(0, 501, 4):
            im = Image.new("RGB", (1280, 800), "#08121C")
            draw = ImageDraw.Draw(im)

            def label(x, y, t, size=20, color=fg, draw=draw):
                draw.text((x, y), t, font=fonts[size], fill=color)

            label(32, 17, "左手握杆   /   20 kg", 32)
            label(374, 28, "小指", 22, orange)
            label(452, 28, "无名指", 22, green)
            label(845, 28, "同一深蹲底部    ·    固定兴奋", 20, sub)
            label(1136, 21, f"{k // 2:03d} ms", 26)
            for i, (q, angle, z) in enumerate(data):
                x = 22 + i * 630
                n = min(k, len(q) - 1)
                stop = n == 416 and i == 0
                d.qpos[:] = q[n]
                mj.mj_forward(m, d)
                rr.update_scene(d, cam, scene_option=opt)
                rr.scene.flags[mj.mjtRndFlag.mjRND_SKYBOX] = 0
                rr.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
                buf = rr.render()
                buf[~buf.any(axis=2)] = [13, 26, 39]
                im.paste(Image.fromarray(buf), (x, 126))
                label(x + 10, 77, ["原始指位", "四指联合定位"][i], 26)
                if stop:
                    label(x + 305, 82, "208 ms 已越界，画面暂停", 20, orange)
                else:
                    label(x + 362, 82, f"杆下移   {abs(z[n]):.2f} mm", 20, sub)
                label(x + 9, 527, "小指掌指关节外展角", 22)
                label(x + 402, 520, f"{angle[n]:+.2f}°", 32, orange)

                def xy(j, a, x=x):
                    return x + 68 + j * 1.04, 648 - a * 4.1

                for a in (15, 0, -15):
                    y = xy(0, a)[1]
                    draw.line(
                        (x + 65, y, x + 590, y),
                        fill="#405773" if not a else "#805745",
                        width=1,
                    )
                    label(x + 8, y - 16, f"{a}°", 18, sub)
                if n > 0:
                    draw.line(
                        [xy(j, angle[j]) for j in range(n + 1)], fill=orange, width=3
                    )
                X, Y = xy(n, angle[n])
                draw.ellipse((X - 5, Y - 5, X + 5, Y + 5), fill=orange)
                label(x + 64, 713, "0", 18, sub)
                label(x + 514, 713, "250 ms", 18, sub)
            label(
                32,
                758,
                "MotionLab    /    CPU 136    ·    第 654 帧    ·    骨网格与半透明杆    ·    仿真每 2 ms 取一帧    ·    未训练策略",
                18,
                sub,
            )
            if k in (0, 500):
                im.save(folder / f"sample{k}.png")
            writer.stdin.write(im.tobytes() * (17 if k in (0, 500) else 1))
    writer.stdin.close()
    if writer.wait():
        raise RuntimeError("encoder")


if __name__ == "__main__":
    render(*map(Path, sys.argv[1:3]))
