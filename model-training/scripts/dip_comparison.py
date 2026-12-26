"""Private side view from the measured state at each accepted window."""

import argparse
import json
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from dip_movie import font
from PIL import Image, ImageDraw
from rib_backward import BackwardTrial


def extract(folder, keys):
    e = BackwardTrial(posture="girdle")
    try:
        e.reset(seed=7)
        for key in keys:
            with np.load(folder / (key + ".npz")) as z:
                obs = z["obs"]
            data = json.loads((folder / (key + ".json")).read_text())
            xyz = []
            ankles = []
            for x in obs[: data["valid"] + 1]:
                e.fk.qpos[:] = x[: e.m.nq]
                mj.mj_kinematics(e.m, e.fk)
                mj.mj_comPos(e.m, e.fk)
                ankles.append(
                    np.degrees([e.fk.joint("ankle_angle_" + s).qpos[0] for s in "rl"])
                )
                xyz.append(np.vstack((e.fk.xpos, e.fk.subtree_com[1])))
            np.savez_compressed(
                folder / ("side-" + key + ".npz"),
                xyz=xyz,
                ankles=ankles,
                names=[e.m.body(i).name for i in range(e.m.nbody)] + ["COM"],
            )
    finally:
        e.close()


def draw(folder, keys, labels, out, transfer=False):
    colors = ["#ff9887", "#ffce7c", "#4ce0c5"]
    if transfer:
        colors = ["#4ce0c5", "#ff9887", "#ffce7c"]
    white = "#f0f6ff"
    slate = "#aec5e2"
    bg = "#0c1526"
    sets = []
    for key in keys:
        with np.load(folder / ("side-" + key + ".npz")) as z:
            xyz = z["xyz"]
            ids = list(z["names"])
            ankle = z["ankles"] if transfer else None
        report = json.loads((folder / (key + ".json")).read_text())
        trace = np.array(report["trace"])
        if len(xyz) != 1 + len(trace):
            raise ValueError("time")
        ground = np.mean(
            [xyz[0, ids.index(n + "_" + s), 0] for s in "lr" for n in ("calcn", "toes")]
        )
        sets.append((xyz, ids, trace, report, ground, ankle))

    duration = max(len(v[2]) for v in sets)

    def frame(i):
        im = Image.new("RGB", (1440, 864), bg)
        d = ImageDraw.Draw(im)

        def text(x, y, s, n=20, c=white, a="lm"):
            d.text((x, y), s, font=font(n), fill=c, anchor=a)

        def dot(x, y, r, c):
            d.ellipse((x - r, y - r, x + r, y + r), fill=c)

        def line(points, c, w=2):
            d.line(points, fill=c, width=w, joint="curve")

        text(
            35,
            43,
            "徒手蹲起   /   从 40 mm 到 120 mm"
            if transfer
            else "同一次徒手蹲起   /   肌肉反馈对照",
            32,
        )
        text(
            1404,
            43,
            f"0.25 倍速     {i * 0.01:.2f}  /  {duration * 0.01:.2f} s",
            23,
            slate,
            "rm",
        )
        for k, (xyz, ids, data, r, ground, ankle) in enumerate(sets):
            t = min(i, len(data))
            row = data[t - 1]
            color = colors[k]
            x = 30 + 466 * k
            center = x + 275
            scale = 250
            d.rounded_rectangle((x, 91, x + 445, 797), radius=18, fill="#15263e")
            text(x + 23, 130, labels[k], 25, color)

            def point(
                name, xyz=xyz, t=t, ids=ids, center=center, scale=scale, ground=ground
            ):
                v = xyz[t, ids.index(name)]
                return center + scale * (v[0] - ground), 603 - scale * v[2]

            def seg(keys, c, w, point=point):
                pts = [point(name) for name in keys.split()]
                line(pts, c, w)
                for px, py in pts:
                    dot(px, py, w / 2, c)

            line([(x + 20, 603), (x + 425, 603)], slate)
            seg("femur_r torso lumbar1 neck head", white, 9)
            seg("head humerus_r ulna_r lunate_r 3proxph_r 3distph_r", "#7da1c0", 7)
            seg("femur_r tibia_r talus_r calcn_r toes_r", color, 10)
            seg("talus_r toes_r", color, 5)
            X, Y = point("head")
            u, v = point("torso")
            X += 0.15 * (X - u)
            Y += 0.15 * (Y - v)
            dot(X, Y, 22, white)
            dot(X + 14, Y - 2, 3, bg)
            a, b = point("COM")
            for y in np.arange(b, 596, 12):
                line([(a, y), (a, y + 6)], "#9fc5e4", 2)
            dot(a, b, 10, bg)
            dot(a, b, 7, "#f7fafc")
            dot(a, 603, 5, white)
            if transfer:
                keys_by_col = dict(zip(r["columns"], row, strict=True))
                done = t == len(data)
                status = (
                    "已达下降目标，正在恢复"
                    if keys_by_col["bottom"]
                    else "尚未达到下降目标"
                )
                if done:
                    if r["success"]:
                        status = f"已站稳 0.50 s   ·   用时 {t / 100:.2f} s"
                    elif "ankle" in r["reason"]:
                        status = f"双踝越界   ·   {r['stop_ms']:g} ms"
                    elif "shoulder gap" in r["reason"]:
                        status = "肩胛间距检查失败"
                    else:
                        status = "未完成   ·   " + str(t * 10) + " ms"
                text(
                    x + 23,
                    642,
                    status,
                    21,
                    "#4ce0c5"
                    if done and r["success"]
                    else "#ff9887"
                    if done
                    else white,
                )
                text(x + 23, 691, f"下降  {row[1]:.1f} mm", 20)
                text(
                    x + 416,
                    691,
                    f"屈膝  {keys_by_col['knee_deg']:.1f}°",
                    20,
                    white,
                    "rm",
                )
                text(
                    x + 23,
                    735,
                    f"双踝背屈    右 {ankle[t, 0]:.1f}°     左 {ankle[t, 1]:.1f}°",
                    19,
                    slate,
                )
                line([(x + 23, 768), (x + 417, 768)], "#3d5270", 8)
                line(
                    [
                        (x + 23, 768),
                        (x + 23 + 394 * np.clip(max(ankle[t]) / 30, 0, 1), 768),
                    ],
                    color,
                    8,
                )
                continue
            dot(center + scale * row[5] / 1000, 603, 6, "#eb74c6")
            txt = "下降中" if not row[20] else "已达到下降目标"
            if i >= 150 and r.get("horizon", 150) > 150:
                txt = "已过 1.50 s 原时限"
            if t == len(data):
                if not r["reason"].startswith("joint_range"):
                    txt = (
                        f"连续稳定 0.50 s  ·  用时 {t / 100:.2f} s"
                        if r["success"]
                        else f"{t / 100:.2f} s 到时未站稳"
                    )
                else:
                    why = (
                        "肘"
                        if "elbow" in r["reason"]
                        else "腰椎"
                        if "_FE" in r["reason"]
                        else "关节"
                    )
                    txt = f"{why}越界   ·   停在 {t / 100:.2f} s"
            text(x + 23, 646, txt, 21, color)
            text(x + 23, 697, f"重心下降    {row[1]:.0f} mm", 20)
            text(x + 416, 697, f"屈膝    {row[22]:.1f}°", 20, white, "rm")
            text(x + 23, 742, f"重心位置   {row[2]:+.0f} mm", 20)
            text(x + 416, 742, f"前掌    {row[12] + row[13]:.0f} N", 20, white, "rm")
        text(
            34,
            830,
            "面朝右    ·    白点为重心及投影    ·    横条表示踝背屈接近 30° 上限的程度    ·    失败后停在最后有效帧    ·    仿真估计"
            if transfer
            else "面朝右    ·    白点为重心及其投影    ·    粉点为压力中心    ·    结束后停在最后有效帧    ·    仿真估计",
            19,
            slate,
        )
        return im

    with subprocess.Popen(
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
            "1440x864",
            "-r",
            "25",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ],
        stdin=subprocess.PIPE,
    ) as proc:
        for i in range(1, duration + 1):
            proc.stdin.write(frame(i).tobytes())
    if proc.returncode:
        raise RuntimeError("render")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--keys", nargs=3, required=True)
    p.add_argument("--labels", nargs=3, required=True)
    p.add_argument("--cached", action="store_true")
    p.add_argument("--transfer", action="store_true")
    a = p.parse_args()
    if not a.cached:
        extract(a.folder, a.keys)
    draw(a.folder, a.keys, a.labels, a.out, a.transfer)
