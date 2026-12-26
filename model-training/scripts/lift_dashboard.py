"""Static MuJoCo views and measured traces from CPU 138, for private review."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from lift_review import read
from lift_station import Station
from PIL import Image, ImageDraw
from trc_grasp import hand
from trc_hand_movie import font


def render(source, out, dest):
    m = mj.MjModel.from_binary_path(str(source / "station.mjb"))
    d = mj.MjData(m)
    gear = Station(20)
    m.vis.global_.offwidth = 800
    m.vis.global_.offheight = 460
    m.vis.global_.fovy = 32
    m.vis.map.znear = 0.0001
    m.vis.headlight.ambient[:] = 0.41
    m.vis.headlight.diffuse[:] = 0.65
    m.vis.headlight.specular[:] = 0.08
    opt = mj.MjvOption()
    opt.flags[mj.mjtVisFlag.mjVIS_TENDON] = 0
    opt.flags[mj.mjtVisFlag.mjVIS_SKIN] = 0
    opt.sitegroup[:] = 0
    for i in range(m.ngeom):
        m.geom_group[i] = 0
        m.geom_matid[i] = -1
        m.geom_rgba[i] = 0
        b = m.body(m.geom_bodyid[i]).name
        if m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH:
            m.geom_rgba[i] = (
                [0.23, 0.84, 0.73, 1]
                if hand(m, i) or b.startswith("scapula_")
                else [0.72, 0.81, 0.87, 1]
            )
        if m.geom(i).name == "bench":
            m.geom_rgba[i] = [0.12, 0.55, 0.76, 0.65]
    m.geom_rgba[m.geom("bar_load").id] = [1, 0.57, 0.12, 1]
    cam = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(m, cam)
    page = Image.new("RGB", (1680, 1370), "#101c27")
    draw = ImageDraw.Draw(page)
    white = "#ebf4fa"
    muted = "#9fbdce"
    mint = "#30dfc3"
    orange = "#ffb24d"

    def write(x, y, msg, size=23, color=white):
        draw.text((x, y), msg, font=font(size), fill=color)

    write(34, 18, "MotionLab    /    20 kg 杠铃的载荷转移", 48)
    write(
        36,
        98,
        "CPU 138      原生接触力     ·     0.125 ms 步长     ·     仅绘制关节越界前的有效样本",
        27,
        muted,
    )
    with (
        np.load(out / "palm.npz", allow_pickle=False) as poses,
        mj.Renderer(m, height=460, width=800) as renderer,
    ):
        if poses["allow_training"].item() is not False:
            raise ValueError("archive")
        for i, key in enumerate(("bench_blades", "bilateral_palm")):
            q = poses[key]
            mj.mj_resetData(m, d)
            d.qpos[:] = q
            gear.select("bench", q[-7:])
            gear.place(m, d, q[:-7])
            cam.lookat[:] = [-0.08, 0, 0.68]
            cam.distance = 2.75
            cam.azimuth = 102
            cam.elevation = -11
            renderer.update_scene(d, camera=cam, scene_option=opt)
            x = 28 + 824 * i
            page.paste(Image.fromarray(renderer.render()), (x, 221))
            write(
                x + 4,
                163,
                ("卧推起点   /   十指接触", "卧推起点   /   双侧对齐并增加掌部接触")[i],
                28,
                (orange, mint)[i],
            )
    records = read(out, "refine_steps")
    for i, lines in enumerate(
        (
            [("bench_blades", 20, "十指"), ("bilateral_palm", 20, "十指与掌部")],
            [("conventional", 40, "传统硬拉"), ("sumo", 40, "相扑硬拉")],
        )
    ):
        x0 = 32 + i * 824
        write(
            x0,
            711,
            ["卧推    双手施加的竖直力  (N)", "硬拉    两个支撑中较小的间隙下界  (mm)"][
                i
            ],
            29,
        )
        x, y = x0 + 88, 856
        w, h = 641, 296
        xmin, xmax = 0, [32, 16][i]
        ymin, ymax = [(0, 220), (-0.02, 0.08)][i]

        def xy(t, f, x=x, y=y, w=w, h=h, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax):
            return (
                x + (t - xmin) / (xmax - xmin) * w,
                y + h - (f - ymin) / (ymax - ymin) * h,
            )

        for t in np.linspace(0, xmax, 5):
            a, b = xy(t, ymin)
            write(a - 9, b + 9, str(int(t)), 21, muted)
        for n in (
            [0, 50, 100, 150, 200] if i == 0 else [-0.02, 0, 0.02, 0.04, 0.06, 0.08]
        ):
            a, b = xy(0, n)
            draw.line((a, b, a + w, b), fill="#344a59", width=2)
            write(x0, b - 15, f"{n:.2f}" if i else str(n), 20, muted)
        yref = xy(0, 0 if i else 196.2)[1]
        for j in range(0, w, 16):
            draw.line((x + j, yref, x + j + 7, yref), fill=white, width=2)
        if i == 0:
            write(x + 288, yref - 40, "杠铃重力 196.2 N", 21)
        for j, (v, plan, label) in enumerate(lines):
            seq = [
                a
                for a in records
                if a["variant"] == v and int(a["plan_kg"]) == plan and not a["axes"]
            ]
            field = "end_gap_mm" if i else "human_on_bar"
            pts = [xy(float(a["ms"]), float(a[field])) for a in seq]
            color = [orange, mint][j]
            draw.line(pts, fill=color, width=4)
            a, b = pts[-1]
            draw.ellipse((a - 6, b - 6, a + 6, b + 6), fill=color)
            write(x0 + 66 + 303 * j, 778, label, 24, color)
        write(x + w + 15, y + h + 6, "ms", 22, muted)
    write(
        34,
        1231,
        "卧推两组都从头、胸廓、双肩胛和骨盆贴凳开始。实线终点代表最后一个合法样本。",
        25,
    )
    write(
        34,
        1285,
        "硬拉采用两倍静态重量对应的募集目标，实际杆重仍为 20 kg。微小离架尚不能证明稳定起杠。",
        25,
        muted,
    )
    page.save(dest)


if __name__ == "__main__":
    render(*map(Path, sys.argv[1:]))
