"""Render actual MuJoCo meshes at the five private resets, with no pose interpolation."""

import csv
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from lift_station import VARIANTS, Station
from PIL import Image, ImageDraw
from trc_grasp import hand
from trc_hand_movie import font


def render(root, dest):
    m = mj.MjModel.from_binary_path(str(root / "station.mjb"))
    d = mj.MjData(m)
    gear = Station(20)
    m.vis.global_.offwidth = 640
    m.vis.global_.offheight = 480
    m.vis.global_.fovy = 32
    m.vis.map.znear = 0.001
    m.vis.headlight.ambient[:] = 0.42
    m.vis.headlight.diffuse[:] = 0.7
    m.vis.headlight.specular[:] = 0.1
    opt = mj.MjvOption()
    opt.flags[mj.mjtVisFlag.mjVIS_TENDON] = 0
    opt.flags[mj.mjtVisFlag.mjVIS_SKIN] = 0
    opt.sitegroup[:] = 0
    for i in range(m.ngeom):
        m.geom_group[i] = 0
        m.geom_matid[i] = -1
        m.geom_rgba[i] = 0
        if m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH:
            m.geom_rgba[i] = (
                [0.23, 0.84, 0.73, 1] if hand(m, i) else [0.72, 0.81, 0.87, 1]
            )
        if m.geom(i).name in ("bench", "block_r", "block_l"):
            m.geom_rgba[i] = [0.12, 0.51, 0.75, 1]
    m.geom_rgba[m.geom("bar_load").id] = [1, 0.57, 0.12, 1]
    m.geom_rgba[m.geom("floor").id] = [0.08, 0.12, 0.16, 1]
    cam = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(m, cam)
    page = Image.new("RGB", (1328, 1590), "#101c27")
    draw = ImageDraw.Draw(page)

    def write(x, y, msg, size, color="#e5f1fa"):
        draw.text((x, y), msg, font=font(size), fill=color)

    write(24, 15, "MotionLab   /   三大项的五个候选起点", 39)
    write(
        26,
        78,
        "CPU 137     20 kg 自由杆     ·     同一套 428 路人体     ·     静态重置，未经过策略训练",
        24,
        "#91b7ce",
    )
    with (root / "geometry.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (
        np.load(root / "station.npz", allow_pickle=False) as states,
        mj.Renderer(m, height=480, width=640) as renderer,
    ):
        if states["allow_training"].item() is not False:
            raise ValueError("identity")
        for j, (v, label) in enumerate(
            zip(
                (*VARIANTS[:3], "sumo", "conventional", "sumo"),
                (
                    "深蹲  /  偏高杠位",
                    "深蹲  /  偏低杠位",
                    "卧推  /  胸廓和骨盆支撑",
                    "相扑硬拉  /  正面",
                    "传统硬拉  /  侧前方",
                    "相扑硬拉  /  侧前方",
                ),
            )
        ):
            mj.mj_resetData(m, d)
            q = states[v]
            d.qpos[:] = q
            gear.select(v, q[-7:])
            gear.place(m, d, q[:-7])
            cam.distance = [3.1, 3.1, 3.22, 3.12, 3.06, 3.06][j]
            cam.lookat[:] = [0, 0, 0.62 if j < 3 else 0.44]
            cam.azimuth = [138, 138, 97, 180, 133, 133][j]
            cam.elevation = -22 if j != 2 else -24
            renderer.update_scene(d, camera=cam, scene_option=opt)
            x = 16 + j % 2 * 656
            y = 135 + j // 2 * 480
            page.paste(Image.fromarray(renderer.render()), (x, y))
            row = rows[VARIANTS.index(v)]
            draw.rectangle((x, y, x + 639, y + 45), fill="#1d3344")
            write(x + 12, y + 3, label, 24)
            write(
                x + 449,
                y + 6,
                f"握距 {float(row['span_mm']) / 10:.0f} cm",
                21,
                "#ffbd65",
            )
    page.save(dest)


if __name__ == "__main__":
    render(*map(Path, sys.argv[1:]))
