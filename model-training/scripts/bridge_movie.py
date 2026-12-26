"""Side-by-side accepted poses and synchronized right-leg muscle measurements."""

import argparse
import ctypes as ct
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from balance_review import load
from dip_movie import font
from PIL import Image, ImageDraw
from rib_backward import DiscreteTrial
from squat_view import BG, BLUE, GREY, PINK, TEAL, WHITE, Scene, video


def frames(folder, scene, muscles, indices=None):
    trials = []
    for ms, color in ((0.5, TEAL), (0.25, BLUE)):
        key = "closed-" + str(ms)
        d = load(folder, key)
        forces = load(folder, "loads-" + key)
        with np.load(folder / (key + ".npz")) as z:
            obs = z["obs"]
            np.testing.assert_array_equal(muscles, z["names"][:416])
        n = d["valid"]
        if len(obs) != n + 1 or not n == len(forces["trace"]) == len(d["trace"]):
            raise ValueError("timeline")
        trials.append((d, np.array(d["trace"]), obs, np.array(forces["trace"]), color))
    yield from compare(scene, trials, indices)


def compare(scene, trials, indices=None, *, feedback=False, goal=80):
    duration = max(t[0]["valid"] for t in trials)
    cached = {}
    for i in indices or range(1, duration + 1):
        frame = Image.new("RGB", (1600, 1000), BG)
        g = ImageDraw.Draw(frame)

        def t(x, y, s, size=20, c=WHITE, anchor="lm", g=g):
            g.text((x, y), s, font=font(size), fill=c, anchor=anchor)

        t(46, 48, feedback or "徒手浅蹲    /    同一策略，两个物理步长", 34)
        t(
            1552,
            50,
            f"{i * 0.01:.2f}  /  {duration * 0.01:.2f} 秒      ·      0.25 倍速",
            24,
            GREY,
            "rm",
        )
        g.line((46, 93, 1552, 93), fill="#304864", width=2)
        for k, (d, data, obs, loads, color) in enumerate(trials):
            n = len(data)
            j = min(i, n)
            y = 117
            x = 36 + k * 468
            o = obs[j]
            if k not in cached or j != cached[k][0]:
                scene.d.qpos[:] = o[:136]
                mj.mj_kinematics(scene.m, scene.d)
                mj.mj_comPos(scene.m, scene.d)
                com = scene.d.subtree_com[1].copy()
                image = scene.render(o[:136], o[271:687], com, [], 23)
                cached[k] = (
                    j,
                    image.crop((111, 0, 579, 784)).resize(
                        (424, 710), Image.Resampling.LANCZOS
                    ),
                )
            frame.paste(cached[k][1], (x, y + 27))
            t(x + 10, y + 12, d.get("label", f"{d['ms']} ms"), 29, color)
            if i >= n:
                reason = d["reason"]
                status = (
                    "肩胛候选相交"
                    if "shoulder gap" in reason
                    else "胸腰关节越界"
                    if "T12_L1" in reason
                    else "已站稳"
                    if reason == "recovered"
                    else "超时"
                    if reason == "timeout"
                    else "关节越界"
                    if reason.startswith("joint_range")
                    else "跌倒"
                    if reason == "fall"
                    else "终止"
                )
                status += f"   {d['stop_ms']:g} ms"
            else:
                status = "已达深，恢复中" if data[j - 1, 14] else "下降中"
                if feedback and data[j - 1, 15] > 0:
                    status = f"连续稳定   {int(data[j - 1, 15]) * 10} / 500 ms"
                if d.get("force_N") and 20 < i <= 25:
                    status = f"躯干受力   {d['force_N']:+g} N"
                if feedback and data[j - 1, 8] == 0:
                    status = "双侧后足卸力"
                if feedback and data[j - 1, 10] == 0:
                    status = "双侧前足卸力"
            t(
                x + 425,
                y + 12,
                status,
                19,
                PINK if (i >= n and not d["success"]) or "卸力" in status else color,
                "rm",
            )
            if feedback:
                front, rear = data[j - 1, 10], data[j - 1, 8]
                split = x + 12 + 412 * rear / (front + rear)
                g.line((x + 12, 817, x + 424, 817), fill="#283848", width=8)
                if rear > 0:
                    g.line((x + 12, 817, split, 817), fill="#84acff", width=8)
                if front > 0:
                    g.line((split, 817, x + 424, 817), fill="#f9b663", width=8)
                t(x + 12, 792, f"后足 {rear:.0f} N", 16, "#84acff")
                t(x + 424, 792, f"前足 {front:.0f} N", 16, "#f9b663", "rm")
            t(x + 12, 856, f"右膝屈曲   {data[j - 1, 9]:.1f}°", 21)
            t(x + 425, 856, f"下降   {data[j - 1, 1]:.1f} mm", 21, color, "rm")
            t(x + 12, 894, f"右股外侧肌激活  {loads[j - 1, 9] * 100:.1f}%", 19, GREY)
            t(x + 425, 894, f"双足   {data[j - 1, 11]:.0f} N", 19, GREY, "rm")
        for a, (label, col, unit, force) in enumerate(
            (
                ("躯干相对初始前倾", 7, "°", False)
                if feedback
                else ("右肩胛与胸廓间隙", 7, "mm", False),
                ("胸腰交界角度", 4, "°", False),
                ("右膝肌肉合力矩（屈曲为正）", 2, "N·m", True),
                ("右股外侧肌张力", 7, "N", True),
            )
        ):
            x = 1015
            y = 139 + 195 * a
            width = 523
            series = [s[3 if force else 1][:, col] for s in trials]
            low = min(0, *[min(v) for v in series])
            high = max(0, *[max(v) for v in series])
            t(x, y, label, 22)
            t(x + width, y, unit, 19, GREY, "rm")

            def point(tt, z, x=x, y=y, low=low, high=high, width=width):
                return (
                    x + (tt - 1) * width / (duration - 1),
                    y + 57 + 96 * (high - z) / (high - low),
                )

            for v in (low, (low + high) / 2, high):
                u = point(1, v)[1]
                g.line((x, u, x + width, u), fill="#253D56", width=1)
            for k, s in enumerate(series):
                colr = trials[k][4]
                j = min(i, len(s))
                pts = [point(h, z) for h, z in enumerate(s[:j], 1)]
                if len(pts) > 1:
                    g.line(pts, fill=colr, width=3)
                u, v = pts[-1]
                g.ellipse((u - 5, v - 5, u + 5, v + 5), fill=colr)
                t(
                    x + k * 260,
                    y + 32,
                    (trials[k][0].get("label") or f"{trials[k][0]['ms']} ms")
                    + f"    {s[j - 1]:.2f}",
                    18,
                    colr,
                )
        g.line((46, 933, 1552, 933), fill="#304864", width=2)
        t(
            46,
            964,
            f"重心下降目标 {goal} mm    ·    黄点为重心    ·    肌束着色表示激活    ·    终止后停在最后有效帧    ·    仿真估计",
            20,
            GREY,
        )
        yield frame
        if i == duration and indices is None:
            for _ in range(30):
                yield frame


def render(folder, out, preview, provider=frames):
    env = DiscreteTrial(ms=0.5, task="bridge", posture="girdle", horizon=200)
    try:
        env.reset(seed=7)
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / "render.so"
            subprocess.run(
                [
                    "cc",
                    "-O3",
                    "-shared",
                    "-fPIC",
                    str(Path(__file__).with_name("squat_raster.c")),
                    "-o",
                    str(lib),
                    "-lm",
                ],
                check=True,
            )
            muscles = np.array(env.session.names[:416])
            scene = Scene(
                SimpleNamespace(m=env.m, d=env.fk), ct.CDLL(str(lib)), muscles
            )
            if preview:
                next(provider(folder, scene, muscles, [preview])).save(out)
            else:
                video(out, provider(folder, scene, muscles))
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--preview", type=int)
    a = p.parse_args()
    render(a.folder, a.out, a.preview)
