"""Render an offline anatomical replay with a software z-buffer and export SI curves."""

import csv
import ctypes as ct
import gzip
import itertools
import os
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from d0_chart import Source
from PIL import Image, ImageDraw, ImageFont

BG = "#091420"
WHITE = "#edf4f8"
GREY = "#91a9bd"
TEAL = "#4fe5c3"
GOLD = "#f9b663"
PINK = "#ff8871"
BLUE = "#84acff"
FONT = os.environ.get("SQUAT_FONT", "/System/Library/Fonts/Hiragino Sans GB.ttc")


@lru_cache(None)
def font(size):
    return ImageFont.truetype(FONT, size)


def text(draw, x, y, s, size=20, col=WHITE, anchor="la"):
    draw.text((x, y), s, font=font(size), anchor=anchor, fill=col)


def ptr(x):
    return ct.c_void_p(x.ctypes.data)


class Scene:
    def __init__(self, r, lib, muscles):
        self.m = r.m
        self.d = r.d
        self.lib = lib
        m = self.m
        self.geoms = []
        for i in np.flatnonzero(m.geom_type == mj.mjtGeom.mjGEOM_MESH):
            j = m.geom_dataid[i]
            if m.mesh_vertnum[j] != m.mesh_normalnum[j]:
                raise ValueError("mesh normals")
            self.geoms.append(
                (
                    i,
                    int(m.mesh_vertnum[j]),
                    int(m.mesh_facenum[j]),
                    ptr(m.mesh_vert[m.mesh_vertadr[j] :]),
                    ptr(m.mesh_normal[m.mesh_normaladr[j] :]),
                    ptr(m.mesh_face[m.mesh_faceadr[j] :]),
                )
            )
        self.tendons = [m.actuator(n).trnid[0] for n in muscles]
        self.radius = np.array(
            [
                0.012
                if n.startswith(
                    ("vas", "gas", "glmax", "soleus", "semim", "bflh", "recfem")
                )
                else 0.004
                for n in muscles
            ]
        )
        self.size = (692, 784)
        self.scale = 386
        self.origin = np.array([330, 677, 0.0])
        self.tmp = np.empty((len(m.mesh_vert), 4), np.float32)

    def camera(self, az):
        a = np.deg2rad(az)
        e = 0.17
        c, s = np.cos(a), np.sin(a)
        self.R = self.scale * np.array(
            [
                [c, s, 0],
                [s * np.sin(e), -c * np.sin(e), -np.cos(e)],
                [s * np.cos(e), -c * np.cos(e), np.sin(e)],
            ]
        )

    def xy(self, p):
        return tuple((self.R @ p + self.origin)[:2])

    def render(self, pose, act, com, wrench, az):
        self.camera(az)
        m, d = self.m, self.d
        d.qpos[:] = pose
        mj.mj_forward(m, d)
        screen = Image.new("RGB", self.size, BG)
        g = ImageDraw.Draw(screen)
        for k in np.arange(-1.2, 1.201, 0.2):
            for flip in [True, False]:
                g.line(
                    [self.xy([k, v, 0] if flip else [v, k, 0]) for v in [-1.2, 1.2]],
                    fill="#183348",
                )
        for sign in [1, -1]:
            g.polygon(
                [
                    self.xy([x, y * sign, 0])
                    for x, y in [
                        (-0.24, 0.08),
                        (0.32, 0.08),
                        (0.32, 0.52),
                        (-0.24, 0.52),
                    ]
                ],
                fill="#123041",
                outline="#317083",
            )
        w, h = (2 * v for v in self.size)
        arr = np.array(screen.resize((w, h)))
        z = np.full((h, w), -1e6, np.float32)
        R = 2 * self.R
        mats = R @ d.geom_xmat.reshape(-1, 3, 3)
        trans = np.ascontiguousarray(d.geom_xpos @ R.T + 2 * self.origin)
        for i, nv, nf, p, n, f in self.geoms:
            self.lib.mesh(
                w,
                h,
                ptr(arr),
                ptr(z),
                nv,
                nf,
                p,
                n,
                f,
                ptr(mats[i]),
                ptr(trans[i]),
                ct.c_double(2 * self.scale),
                ptr(self.tmp),
                ptr(self.tmp[len(self.tmp) * 3 // 4 :]),
            )
        pos = d.wrap_xpos.reshape(-1, 3) @ R.T + 2 * self.origin
        segments = []
        colors = []
        for idx, t in enumerate(self.tendons):
            j = d.ten_wrapadr[t]
            path = pos[j : j + d.ten_wrapnum[t]]
            for a, b in itertools.pairwise(path):
                segments.append((a, b))
                colors.append((2 * self.scale * self.radius[idx], np.sqrt(act[idx])))
        lines = np.array(segments, np.float32)
        scores = np.array(colors, np.float32)
        self.lib.paths(w, h, ptr(arr), ptr(z), len(lines), ptr(lines), ptr(scores))
        screen = Image.fromarray(arr).resize(self.size, Image.Resampling.LANCZOS)
        g = ImageDraw.Draw(screen)
        for p, col in zip(wrench, [TEAL, BLUE]):
            point = np.array([-p[4], p[3], 0]) / p[2]
            x, y = self.xy(point)
            u, v = self.xy(point + p[:3] * 0.00095)
            g.line((x, y, u, v), fill=col, width=4)
            g.polygon([(u, v - 6), (u - 7, v + 9), (u + 7, v + 9)], fill=col)
            g.ellipse((x - 6, y - 6, x + 6, y + 6), fill=col)
        x, y = self.xy(com)
        u, v = self.xy([com[0], com[1], 0])
        for y0 in np.arange(y, v, 12):
            g.line((x, y0, x, y0 + 5), fill=GOLD, width=2)
        g.ellipse((x - 9, y - 9, x + 9, y + 9), fill=BG, outline=GOLD, width=3)
        g.ellipse((x - 3, y - 3, x + 3, y + 3), fill=GOLD)
        g.line((x + 9, y, x + 56, y), fill=GOLD, width=2)
        text(g, x + 63, y, "COM", 17, GOLD, "lm")
        return screen


def curve(g, x, y, width, height, series, index, low=None, high=None):
    lo = min(0, np.min(series)) if low is None else low
    hi = max(0, np.max(series)) if high is None else high

    def py(a):
        return y + height * (1 - (a - lo) / (hi - lo))

    px = np.linspace(x, x + width, len(series[0]))
    for a in [lo, (lo + hi) * 0.5, hi]:
        g.line((x, py(a), x + width, py(a)), fill="#213748")
        text(g, x - 12, py(a), f"{a:.0f}", 15, GREY, "rm")
    if lo < 0:
        g.line((x, py(0), x + width, py(0)), fill="#47627b")
    g.line((px[index], y - 4, px[index], y + height + 4), fill=WHITE, width=2)
    for col, vals in zip([TEAL, BLUE, GOLD, PINK], series):
        g.line(list(zip(px, py(vals))), fill=col, width=3, joint="curve")
        X, Y = px[index], py(vals[index])
        g.ellipse((X - 5, Y - 5, X + 5, Y + 5), fill=col, outline=BG)


def panel(a, scene, i, az):
    image = Image.new("RGB", (1600, 1000), BG)
    g = ImageDraw.Draw(image)
    n = len(a["frame"])
    bottom = np.argmin(a["com"][:, 2])
    text(g, 48, 30, "MOTIONLAB   /   徒手深蹲", 30)
    text(g, 48, 80, "GroundLink   ·   无外载假设   /   0.25× 慢放", 19, GREY)
    text(g, 670, 38, f"{i / 100:.2f}  /  {(n - 1) / 100:.2f}  s", 25, TEAL, "ra")
    text(
        g,
        670,
        81,
        "下蹲" if i < bottom - 8 else "起身" if i > bottom + 8 else "最低点",
        20,
        WHITE,
        "ra",
    )
    image.paste(
        scene.render(a["qpos"][i], a["activation"][i], a["com"][i], a["wrench"][i], az),
        (10, 104),
    )
    text(g, 48, 880, f"重心高度   {a['com'][i, 2]:.2f} m", 21, GOLD)
    text(g, 353, 880, f"左膝屈曲   {np.degrees(a['pose'][i, 12]):.0f}°", 21)
    g.line((715, 34, 715, 918), fill="#284057")
    force = a["wrench"][:, :, 2]
    net = a["net"][:, [3, 6, 7, 0]]
    for j, (title, series, labels, unit) in enumerate(
        [
            ("双脚竖直地面反力   /   实测滤波", force.T, ["左", "右"], "N"),
            (
                "关节净力矩   /   逆动力学",
                net.T,
                ["左髋", "左膝", "左踝", "腰椎"],
                "N·m",
            ),
        ]
    ):
        top = 34 + j * 238
        text(g, 758, top, title, 23)
        text(g, 1545, top, unit, 19, GREY, "ra")
        for l, (s, vals, col) in enumerate(
            zip(labels, series, [TEAL, BLUE, GOLD, PINK])
        ):
            text(g, 770 + l * 193, top + 44, f"{s}   {vals[i]:.0f}", 21, col)
        curve(g, 824, top + 91, 714, 109, series, i)
    text(g, 758, 507, "关节反力模长   /   模型估计", 23)
    text(g, 1545, 507, "kN", 19, GREY, "ra")
    react = np.linalg.norm(a["reaction"][:, [1, 2, 3, 0]], axis=2) / 1000
    for l, (s, col) in enumerate(
        zip(["左髋", "左膝", "左踝", "腰椎"], [TEAL, BLUE, GOLD, PINK])
    ):
        text(g, 770 + l * 193, 549, f"{s}   {react[i, l]:.2f}", 21, col)
    curve(g, 824, 600, 714, 88, react.T, i)
    text(g, 758, 724, "左侧肌肉募集   /   模型估计", 23)
    for x, t in [(1145, "激活"), (1333, "张力 N"), (1545, "主轴力矩 N·m")]:
        text(g, x, 729, t, 18, GREY, "ra")
    for j, (name, label, k) in enumerate(
        [
            ("glmax2_l", "臀大肌中束 · 髋", 3),
            ("vaslat_l", "股外侧肌 · 膝", 6),
            ("semimem_l", "半膜肌 · 膝", 6),
            ("soleus_l", "比目鱼肌 · 踝", 7),
        ]
    ):
        y = 776 + j * 36
        z = list(a["muscles"]).index(name)
        act = a["activation"][i, z]
        text(g, 763, y, label, 18)
        g.rounded_rectangle((967, y + 6, 1076, y + 15), 4, fill="#254052")
        if act > 0.01:
            g.rounded_rectangle((967, y + 6, 967 + 109 * act, y + 15), 4, fill=PINK)
        text(g, 1145, y, f"{act:.0%}", 18, PINK, "ra")
        text(g, 1333, y, f"{a['force'][i, z]:.0f}", 19, WHITE, "ra")
        text(g, 1545, y, f"{a['contribution'][i, k, z]:+.1f}", 19, WHITE, "ra")
    g.line((45, 932, 1550, 932), fill="#284057", width=3)
    g.line((45, 932, 45 + 1505 * i / (n - 1), 932), fill=TEAL, width=3)
    rms = np.sqrt(np.mean(a["root"][:, 2] ** 2))
    text(
        g,
        48,
        951,
        f"未做个体质量标定    /    竖直力残差 RMS   {rms:.0f} N     ·     当前帧   {a['root'][i, 2]:+.0f} N",
        18,
        GOLD,
    )
    text(g, 1545, 951, "激活未经肌电验证    ·    反力不代表关节面压力", 18, GREY, "ra")
    return image


def video(path, frames):
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-s",
        "1600x1000",
        "-r",
        "25",
        "-pix_fmt",
        "rgb24",
        "-i",
        "-",
        "-vcodec",
        "libx264",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        for frame in frames:
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        if process.wait():
            raise RuntimeError("ffmpeg")


def comparison(scene, folder, muscles):
    import json

    from squat_body import physical_frames

    physical_frames(scene.m)
    results = json.loads((folder / "result.json").read_text())
    trials = []
    cases = (
        [
            ("source", "原站姿 · 固定兴奋"),
            ("girdle", "重算肩带 · 固定兴奋"),
            ("feedback", "重算肩带 · 肌肉反馈"),
        ]
        if results.get("comparison") == "stretch"
        else [
            ("extended_hold", "固定兴奋"),
            ("extended_before", "初始策略"),
            ("extended_after", "PPO 短程更新后"),
        ]
    )
    for key, title in cases:
        data = np.load(folder / (key + ".npz"))
        ids = [list(data["names"]).index(n) for n in muscles]
        trials.append((title, data["obs"], ids, results[key]))
    reasons = {
        "fall": "跌倒",
        "lumbar_domain": "腰椎超出活动域",
        "timeout": "时间截断",
        "lumbar_stop": "腰椎限位",
        "recovered": "恢复站立",
    }
    count = max(len(o) for _, o, _, _ in trials)
    for tick in range(count + 45):
        i = min(tick, count - 1)
        frame = Image.new("RGB", (1600, 1000), BG)
        draw = ImageDraw.Draw(frame)
        text(draw, 58, 40, "MOTIONLAB   /   徒手站立实验", 32)
        text(
            draw,
            1540,
            48,
            "438 路肌肉驱动    ·    100 Hz    ·    0.25× 慢放",
            22,
            TEAL,
            "ra",
        )
        for j, (title, o, ids, result) in enumerate(trials):
            x = 275 + 526 * j
            idx = min(i, len(o) - 1)
            text(draw, x, 135, title, 27, WHITE, "ma")
            d = scene.d
            d.qpos[:] = o[idx, :136]
            mj.mj_kinematics(scene.m, d)
            mj.mj_comPos(scene.m, d)
            im = scene.render(
                o[idx, :136],
                o[idx, 271 + np.array(ids)],
                d.subtree_com[1].copy(),
                [],
                29,
            )
            frame.paste(im.resize((516, 585), Image.Resampling.LANCZOS), (x - 258, 195))
            end = idx == len(o) - 1
            reason = result["reason"]
            label = (
                "非足部触地"
                if reason.startswith("nonfoot_contact")
                else reasons.get(reason, reason)
            )
            if reason.startswith("joint_range"):
                joint = reason.split()[1]
                labels = {"elbow": "肘关节", "cmc": "拇指腕掌关节", "knee": "膝关节"}
                label = labels.get(joint.split("_")[0], "关节") + "越界"
            if reason.startswith("scapula_rib"):
                label = "肩胛与肋骨相交"
            angle = np.degrees(d.joint("elbow_flex_l").qpos[0])
            text(draw, x, 174, f"左肘屈曲  {angle:.2f}°", 18, GREY, "ma")
            text(
                draw,
                x,
                800,
                (f"{result['last_substep'] * 0.5:.1f} ms   ·   " + label)
                if end
                else f"{idx * 10} ms   ·   运行中",
                24,
                PINK if end else TEAL,
                "ma",
            )
            text(
                draw,
                x,
                853,
                f"最长连续站稳    {result['longest'] / 100:.2f} s"
                if end
                else "逐物理步检查中",
                21,
                GREY,
                "ma",
            )
        draw.line((55, 910, 1545, 910), fill="#284057")
        text(
            draw,
            60,
            939,
            "严格逐步检查   /   越界即终止，画面停在首个失败帧   /   无效回合不用于训练",
            22,
            GOLD,
        )
        yield frame


def control_frames(scene, folder, muscles):
    """Compare actual PPO evaluation to the separately prompted descent."""
    import json

    from squat_body import physical_frames

    physical_frames(scene.m)
    with np.load(folder / "stand-train/after.npz") as z:
        stand = z["obs"]
        if not np.array_equal(muscles, z["names"][:416]):
            raise ValueError("different muscle order")

    def trace(name):
        return np.asarray(
            json.loads((folder / f"{name}-0.5-discrete.json").read_text())["trace"]
        )

    with np.load(folder / "dip-0.5-discrete.npz") as z:
        dip = z["obs"]
    moves, loads = trace("dip"), trace("load")
    if (
        len(stand) != 151
        or len(dip) != 151
        or not np.array_equal(moves[:, 0], loads[:, 0])
    ):
        raise ValueError("incomplete comparison")
    for tick in range(180):
        i = min(tick, 149)
        frame = Image.new("RGB", (1600, 1000), BG)
        g = ImageDraw.Draw(frame)
        text(g, 48, 36, "MOTIONLAB    /    肌肉驱动的站立与小幅蹲起", 33)
        text(
            g,
            1544,
            41,
            f"{(i + 1) / 100:.2f}  /  1.50 s      ·      0.25× 慢放",
            23,
            TEAL,
            "ra",
        )
        for j, (obs, title) in enumerate(
            [
                (stand, "站立   ·   反馈 + PPO 更新后"),
                (dip, "蹲起   ·   给定节拍的肌肉反馈"),
            ]
        ):
            x = 266 + 509 * j
            text(g, x, 136, title, 24, WHITE, "ma")
            row = obs[i + 1]
            d = scene.d
            d.qpos[:] = row[:136]
            mj.mj_kinematics(scene.m, d)
            mj.mj_comPos(scene.m, d)
            im = scene.render(row[:136], row[271:687], d.subtree_com[1].copy(), [], 24)
            frame.paste(im.resize((508, 576), Image.Resampling.LANCZOS), (x - 254, 191))
            knee = np.degrees(d.joint("knee_angle_r").qpos[0])
            text(g, x, 790, f"右膝屈曲   {knee:.1f}°", 25, TEAL, "ma")
        for j, (label, vals, unit) in enumerate(
            [
                ("重心下降", moves[:, 2], "mm"),
                ("重心相对足部前后位置", loads[:, 7], "mm"),
                ("右膝肌肉合力矩", loads[:, 2], "N·m"),
                ("右股外侧肌张力", loads[:, 4], "N"),
            ]
        ):
            y = 136 + j * 184
            text(g, 1070, y, label, 21)
            text(g, 1546, y, f"{vals[i]:.1f} {unit}", 21, TEAL, "ra")
            curve(g, 1094, y + 53, 442, 92, [vals], i)
        text(
            g,
            52,
            874,
            "右侧曲线对应给定节拍的蹲起实验。重心向后偏移，起身未恢复站稳。",
            24,
            GOLD,
        )
        g.line((48, 927, 1552, 927), fill="#284057")
        text(
            g,
            50,
            951,
            "438 路兴奋   /   肌肉力为模型估计   /   两个独立回合   /   蹲起未使用 PPO 权重",
            20,
            GREY,
        )
        yield frame


def learned_frames(scene, path, muscles, shallow=False):
    """Replay accepted transitions only. Display the actual terminal timestamp."""
    from squat_body import physical_frames

    physical_frames(scene.m)
    with np.load(path) as z:
        obs, rows = z["obs"], z["metrics"]
        np.testing.assert_array_equal(muscles, z["names"][:416])
        reason = str(z["reason"])
        transferred = bool(z.get("transfer", False))
        course = bool(z.get("course", False))
        goal = round(obs[0, -5] * 1000) if course else 120 if shallow else 40
        if len(rows) + 1 != len(obs) or not np.isclose(obs[0, -5] * 1000, goal):
            raise ValueError("task or trace mismatch")
        if reason == "recovered" and rows[-1, 5] == 50:
            outcome = "达到深度并恢复"
        elif shallow and reason in ("fall", "timeout"):
            outcome = {"fall": "跌倒，未通过", "timeout": "超时，未通过"}[reason]
        else:
            raise ValueError("unverified trial")
    n = len(rows)
    for tick in range(n + 25):
        i = min(tick, n - 1)
        frame = Image.new("RGB", (1600, 1000), BG)
        g = ImageDraw.Draw(frame)
        text(
            g,
            48,
            36,
            "MOTIONLAB    /    徒手浅蹲测试"
            if shallow
            else "MOTIONLAB    /    徒手小幅蹲起",
            35,
        )
        text(
            g,
            1544,
            41,
            f"{(i + 1) / 100:.2f}  /  {n / 100:.2f} s      ·      0.25× 慢放",
            23,
            TEAL,
            "ra",
        )
        row = obs[i + 1]
        scene.d.qpos[:] = row[:136]
        mj.mj_kinematics(scene.m, scene.d)
        mj.mj_comPos(scene.m, scene.d)
        frame.paste(
            scene.render(
                row[:136], row[271:687], scene.d.subtree_com[1].copy(), [], 18
            ),
            (32, 99),
        )
        for j, (name, values, unit) in enumerate(
            [
                ("重心下降", rows[:, 0], "mm"),
                ("右膝屈曲", rows[:, 3], "°"),
                ("双足竖直支撑力", rows[:, 6], "N"),
                ("重心相对足部前后位置", rows[:, 1], "mm"),
            ]
        ):
            y = 135 + j * 183
            text(g, 790, y, name, 22)
            text(g, 1546, y, f"{values[i]:.1f} {unit}", 22, TEAL, "ra")
            curve(g, 836, y + 53, 700, 93, [values], i)
        text(
            g,
            55,
            866,
            f"下降目标   {goal} mm      /      峰值   {rows[:, 0].max():.1f} mm",
            24,
            GOLD,
        )
        text(
            g,
            1544,
            866,
            outcome
            if i == n - 1
            else f"已达到目标   ·   连续站稳   {int(rows[i, 5]) * 10} / 500 ms"
            if rows[i, 4]
            else "尚未达到目标",
            24,
            TEAL,
            "ra",
        )
        g.line((48, 927, 1552, 927), fill="#284057")
        text(
            g,
            50,
            951,
            (
                "自动课程 · 残差 PPO"
                if course
                else "预训练迁移 + 示范学习"
                if transferred
                else "冻结候选策略"
                if shallow
                else "策略搜索初始化 + PPO 微调"
            )
            + "    /    438 路肌肉兴奋    /    曲线为仿真值    /    开发验证，非完整深蹲",
            20,
            GREY,
        )
        yield frame


def render(a, out, preview=False):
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
        scene = Scene(
            Source(Path(os.environ["TSM_DIR"])), ct.CDLL(str(lib)), a["muscles"]
        )
        if "--shallow" in sys.argv:
            path = Path(sys.argv[sys.argv.index("--shallow") + 1])
            video(
                out / "shallow.mp4",
                learned_frames(scene, path, a["muscles"], shallow=True),
            )
            return
        if "--learned" in sys.argv:
            path = Path(sys.argv[sys.argv.index("--learned") + 1])
            video(out / "dip.mp4", learned_frames(scene, path, a["muscles"]))
            return
        if "--control" in sys.argv:
            folder = Path(sys.argv[sys.argv.index("--control") + 1])
            video(out / "control.mp4", control_frames(scene, folder, a["muscles"]))
            return
        if "--ppo" in sys.argv:
            folder = Path(sys.argv[sys.argv.index("--ppo") + 1])
            video(out / "standing.mp4", comparison(scene, folder, a["muscles"]))
            return
        frame = panel(a, scene, int(np.argmin(a["com"][:, 2])), 30)
        frame.save(out / "preview.png")
        if preview:
            return
        video(
            out / "squat.mp4",
            (
                panel(a, scene, i, 30 + 18 * np.sin(i * 0.026))
                for i in range(len(a["frame"]))
            ),
        )


def export(a, out):
    import json
    from base64 import b64encode

    n = len(a["frame"])
    with open(out / "curves.csv", "w", newline="") as f:
        w = csv.writer(f)
        fields = {
            "com": ["com_" + k + "_m" for k in "xyz"],
            "wrench": [
                s + "_" + k
                for s in ("left", "right")
                for k in ["Fx_N", "Fy_N", "Fz_N", "Mx_Nm", "My_Nm", "Mz_Nm"]
            ],
            "root": [
                "residual_" + k
                for k in ["Fx_N", "Fy_N", "Fz_N", "Mx_Nm", "My_Nm", "Mz_Nm"]
            ],
            "net": [s + "_Nm" for s in a["axes"]],
            "residual": [s + "_unexplained_Nm" for s in a["axes"]],
            "reaction": [s + "_R" + k + "_N" for s in a["joints"] for k in "xyz"],
        }
        w.writerow(
            ["t_s", "source_frame"]
            + [s + "_rad" for s in a["axes"]]
            + [k for group in fields.values() for k in group]
            + [s + "_cop_" + k + "_m" for s in ["left", "right"] for k in "xy"]
        )
        for i, wr in enumerate(a["wrench"]):
            w.writerow(
                [
                    i / 100,
                    a["frame"][i],
                    *a["pose"][i, 6:],
                    *[v for k in fields for v in a[k][i].ravel()],
                    *[v for p in wr for v in [-p[4] / p[2], p[3] / p[2]]],
                ]
            )
    with gzip.open(out / "muscles.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["t_s", "name", "activation", "tension_N", "zero_activation_N"]
            + [s + "_Nm" for s in a["axes"]]
        )
        for i in range(n):
            for j, name in enumerate(a["muscles"]):
                w.writerow(
                    [
                        i / 100,
                        name,
                        a["activation"][i, j],
                        a["force"][i, j],
                        a["passive"][i, j],
                        *a["contribution"][i, :, j],
                    ]
                )
    payload = {
        k: b64encode(a[k].astype("<f4").tobytes()).decode()
        for k in ("activation", "force", "contribution")
    }
    payload.update(
        frames=n,
        bottom=int(a["com"][:, 2].argmin()),
        muscles=a["muscles"].tolist(),
        axes=a["axes"].tolist(),
        residual=a["residual"].tolist(),
    )
    html = Path(__file__).with_name("squat_player.html").read_text()
    html = html.replace("@WEIGHT@", str(round(float(a["mass"]) * 9.81))).replace(
        "@MEAN@", str(round(float(a["wrench"][:, :, 2].sum(1).mean())))
    )
    html = html.replace(
        "@DATA@", json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
    )
    (out / "squat.html").write_text(
        html.replace("@VIDEO@", b64encode((out / "squat.mp4").read_bytes()).decode())
    )


if __name__ == "__main__":
    out = Path(sys.argv[2])
    out.mkdir(exist_ok=True, parents=True)
    with np.load(sys.argv[1]) as data:
        a = dict(data)
    render(a, out, "--preview" in sys.argv)
    if (
        "--preview" not in sys.argv
        and "--ppo" not in sys.argv
        and "--control" not in sys.argv
        and "--learned" not in sys.argv
        and "--shallow" not in sys.argv
    ):
        export(a, out)
