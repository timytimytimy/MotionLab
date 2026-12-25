"""Render real site positions, shoulder Jacobians, stress scan and replayed stance telemetry."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import json
import subprocess
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from mechanics import build, project, setup
from moving_routes import Routes
from PIL import Image, ImageDraw
from render_grip import font
from route_limits import sweep


def main(folder, log, out):
    m = build(False)
    r = Routes(m, folder / "mob7.osim")
    cam = mj.MjvCamera()
    cam.azimuth = 0
    cam.elevation = 0
    cam.distance = 0.48
    m.vis.global_.offwidth = 640
    m.vis.global_.offheight = 400
    m.vis.headlight.ambient[:] = 0.6
    m.vis.headlight.diffuse[:] = 0.55
    native = m.actuator_trnid[m.actuator("DELT2").id, 0]
    rows = list(map(json.loads, log.read_text().splitlines()))
    speed = np.array(next(x["trace"] for x in rows if x["ms"] == 1 and x["kg"] == 40))
    a, _ = setup(m, 1)
    qs = np.linspace(-0.722, -0.717, 101)
    lengths = []
    for q in qs:
        a.joint("flex_extension").qpos[0] = q
        project(m, a)
        lengths.append(1000 * a.actuator_length[m.actuator("rect_abd_r").id])
    blue = "#85c2ff"
    green = "#38ebbb"
    orange = "#ff965c"
    white = "#f3f6ff"
    muted = "#a3b6cd"
    fonts = {k: font(k) for k in (18, 20, 22, 25, 30)}
    frames = subprocess.Popen(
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
            "1360x780",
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
            str(out),
        ],
        stdin=subprocess.PIPE,
    )
    chart = [x for _, _, x in sweep(m, r)]
    with mj.Renderer(m, height=400, width=640) as renderer:
        for j, (d, p, x) in enumerate(sweep(m, r)):
            im = Image.new("RGB", (1360, 780), "#0a1422")
            draw = ImageDraw.Draw(im)

            def txt(u, v, s, size=20, color=white):
                draw.text((u, v), s, font=fonts[size], fill=color)

            def plot(left, y, w, h, arrays, lo, hi):
                for yy in (y, y + h // 2, y + h):
                    draw.line((left, yy, left + w, yy), fill="#26394b", width=1)
                for data, color in arrays:
                    line = [
                        (left + w * i / (len(data) - 1), y + h * (hi - v) / (hi - lo))
                        for i, v in enumerate(data)
                    ]
                    draw.line(line, fill=color, width=3)
                    u, v = line[round(j * (len(line) - 1) / 100)]
                    draw.ellipse((u - 6, v - 6, u + 6, v + 6), fill=color)

            txt(26, 12, "MotionLab   /   08     肌肉路径与受力验证", 30)
            txt(1026, 23, "独立实验同步回放   ·   CPU", 20, muted)
            txt(26, 76, f"01   右肩抬举   {x['deg']}°    ·    三角肌中束", 25)
            cam.lookat[:] = d.body("humerus_r").xpos + [0, 0, -0.045]
            renderer.update_scene(d, camera=cam)
            sc = renderer.scene
            sc.ngeom = 0
            sc.flags[mj.mjtRndFlag.mjRND_SKYBOX] = 0
            for i in range(m.ngeom):
                g = m.geom(i)
                if g.type[0] != mj.mjtGeom.mjGEOM_MESH or m.body(
                    g.bodyid[0]
                ).name not in ["humerus_r", "scapula_r", "clavicle_r"]:
                    continue
                obj = sc.geoms[sc.ngeom]
                mj.mjv_initGeom(
                    obj,
                    g.type[0],
                    g.size,
                    d.geom_xpos[i],
                    d.geom_xmat[i],
                    np.array([0.56, 0.68, 0.8, 1], np.float32),
                )
                obj.dataid = 2 * m.geom_dataid[i]
                sc.ngeom += 1
            im.paste(Image.fromarray(renderer.render()), (24, 122))

            def project2d(pt):
                _, y, z = pt - cam.lookat
                k = 200 / (cam.distance * np.tan(np.deg2rad(m.vis.global_.fovy / 2)))
                k *= cam.distance / (cam.distance + pt[0] - cam.lookat[0])
                return (344 - y * k, 322 - z * k)

            start = d.ten_wrapadr[native]
            stock = d.wrap_xpos.reshape(-1, 3)[start : start + d.ten_wrapnum[native]]
            for pts, mark, col in [
                (stock, d.site("DELT2_DELT2-P2").xpos, orange),
                (p, p[1], green),
            ]:
                draw.line([project2d(pt) for pt in pts], fill=col, width=5)
                u, v = project2d(mark)
                draw.ellipse(
                    (u - 7, v - 7, u + 7, v + 7), fill=col, outline=white, width=2
                )
            txt(42, 133, "●  肱骨固定点", 20, orange)
            txt(42, 164, "●  锁骨移动点", 20, green)
            txt(34, 535, "抬举力臂   mm", 22)
            for k, (key, col) in enumerate(
                [("native", orange), ("moving", green), ("source", blue)]
            ):
                txt(
                    222 + 143 * k,
                    536,
                    ["原始", "候选", "参照"][k] + f"  {1000 * x[key]:.2f}",
                    20,
                    col,
                )
            plot(
                42,
                588,
                588,
                120,
                [
                    ([1000 * v[key] for v in chart], col)
                    for key, col in [
                        ("native", orange),
                        ("source", blue),
                        ("moving", green),
                    ]
                ],
                -10,
                52,
            )
            txt(
                40,
                718,
                "10°                      候选与参照曲线接近重合                     110°",
                18,
                muted,
            )
            txt(702, 76, "02   腹直肌路径突跳   ·   参照范围外", 25)
            txt(
                702,
                125,
                f"屈伸角   {qs[j]:.5f} rad             路径长   {lengths[j]:.1f} mm",
                22,
                orange,
            )
            plot(714, 182, 589, 144, [(lengths, orange)], 210, 470)
            txt(
                705,
                337,
                "−0.722 rad                 绕行分支切换约 212 mm           −0.717 rad",
                18,
                muted,
            )
            txt(702, 408, "03   双腕等效负载 40 kg   ·   1 ms 步长", 25)
            txt(
                702,
                462,
                f"站立   {speed[2 * j, 0]:.2f} s               根节点速度   {speed[2 * j, 1] * 1000:.1f} mm/s",
                22,
                blue,
            )
            plot(714, 530, 589, 145, [(1000 * speed[:, 1], blue)], 0, 105)
            txt(
                706,
                696,
                "0 s                   仅短时站立，未抓举真实杠铃                     2 s",
                18,
                muted,
            )
            frames.stdin.write(im.tobytes())
    frames.stdin.close()
    if frames.wait():
        raise RuntimeError("ffmpeg")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
