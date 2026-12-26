"""Static MuJoCo views and measured traces from CPU 139, for private review."""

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
                [0.23, 0.84, 0.73, 1] if hand(m, i) == "r" else [0.72, 0.81, 0.87, 1]
            )
        if m.geom(i).name == "bench":
            m.geom_rgba[i] = [0.12, 0.55, 0.76, 0.65]
        if hand(m, i) == "r" and m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH:
            if b.startswith(("firstmc", "proximal_thumb", "distal_thumb")):
                m.geom_rgba[i] = [1, 0.55, 0.12, 1]
            elif b.startswith("2"):
                m.geom_rgba[i] = [0.08, 0.8, 0.7, 1]
            else:
                m.geom_rgba[i] = [0.61, 0.68, 0.74, 1]
    m.geom_rgba[m.geom("bar_load").id] = [0.14, 0.25, 0.35, 0.49]
    cam = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(m, cam)
    page = Image.new("RGB", (1680, 1380), "#101c27")
    draw = ImageDraw.Draw(page)
    white = "#ebf4fa"
    muted = "#9fbdce"
    mint = "#30dfc3"
    orange = "#ffb24d"

    def write(x, y, msg, size=23, color=white):
        draw.text((x, y), msg, font=font(size), fill=color)

    write(36, 16, "MotionLab     /     20 kg 卧推的握姿与承重", 48)
    write(
        36,
        96,
        "CPU 139      右手初态     ·     橙色拇指与青色食指的指端接触点沿杆轴的间距",
        27,
        muted,
    )
    offsets = {
        r["variant"]: float(r["tip_offset_mm"])
        for r in read(out, "opposition")
        if r["side"] == "r"
    }
    with (
        np.load(out / "wrist.npz", allow_pickle=False) as poses,
        np.load(out / "approach.npz", allow_pickle=False) as folded,
        mj.Renderer(m, height=460, width=528) as renderer,
    ):
        if any(arr["allow_training"].item() is not False for arr in (poses, folded)):
            raise ValueError("archive")
        for i, tag in enumerate(("baseline", "index-10", "approach_index-10")):
            q = (folded if i == 2 else poses)[tag]
            mj.mj_resetData(m, d)
            d.qpos[:] = q
            gear.select("bench", q[-7:])
            gear.place(m, d, q[:-7])
            cam.lookat[:] = q[-7:-4] + np.array([0, -0.298, -0.037])
            cam.distance = 0.38
            cam.azimuth = 207
            cam.elevation = -17
            renderer.update_scene(d, camera=cam, scene_option=opt)
            x = 28 + 548 * i
            page.paste(Image.fromarray(renderer.render()), (x, 215))
            write(
                x,
                157,
                ("原握姿", "腕角 −10°，食指重定位", "两指靠近")[i]
                + f"    /    {offsets[tag]:.1f} mm",
                26,
                (orange, mint, white)[i],
            )
    records = read(out, "moments")
    write(30, 714, "左拇长屈肌    /    零激活张力", 30)
    write(30, 776, "从原握姿出发，仅替换列出的关节角度", 23, muted)
    paths = [x for x in read(out, "paths") if x["side"] == "l"]
    for i, (r, label) in enumerate(
        zip(paths, ("原姿态", "换拇指角度", "换腕角", "两处都换"), strict=True)
    ):
        v = float(r["passive_N"])
        color = orange if i < 2 else mint
        y = 860 + i * 85
        write(30, y, label, 26)
        end = 216 + v * 4.38
        draw.rounded_rectangle([216, y + 4, end, y + 36], radius=6, fill=color)
        write(end + 15, y - 1, f"{v:.1f} N", 26, color)
    write(30, 1210, "替换角度来自腕屈伸为 0° 的候选姿态。", 22, muted)
    write(30, 1254, "该对照只测肌肉长度与张力，不检验抓握。", 22, muted)
    write(854, 714, "中图握姿    /    双手对杆的向上合力 (N)", 30)
    write(854, 776, "全部接触参与募集", 23, orange)
    write(1130, 776, "逆解时不依赖食指近节", 23, mint)

    def pt(t, y):
        return 936 + t * 16.6, 1168 - y * 1.4

    for y in range(0, 201, 50):
        a, b = pt(0, y)
        draw.line([a, b, *pt(40, y)], fill="#354f62", width=2)
        write(860, b - 16, str(y), 22, muted)
    for t in range(0, 41, 10):
        x, y = pt(t, 0)
        write(x - 9, y + 16, str(t), 22, muted)
    write(1614, 1184, "ms", 21, muted)
    for x in range(936, 1598, 18):
        y = pt(0, 196.2)[1]
        draw.line((x, y, x + 9, y), fill=white, width=2)
    write(1320, 840, "杆重 196.2 N", 22, white)
    for omit, color in enumerate((orange, mint)):
        points = [
            pt(float(x["before_ms"]), float(x["human_on_bar_N"]))
            for x in records
            if x["variant"] == "index-10"
            and x["omit_plan"] == str(omit)
            and x["dt_ms"] == "0.125"
        ]
        draw.line(points, fill=color, width=5)
        x, y = points[-1]
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=color)
    write(850, 1240, "步长 0.125 ms，每约 1 ms 取样，截于越界前。", 22, muted)
    write(850, 1282, "两组仿真保留全部接触，均未稳定托住杠铃。", 22, muted)
    page.save(dest)


if __name__ == "__main__":
    render(*map(Path, sys.argv[1:]))
