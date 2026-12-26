"""Private 100x slow motion of the matched registration. Keep meshes outside Git."""

import argparse
import os
import subprocess
from pathlib import Path

import fcl
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rib_blade import mesh
from rib_native import RIB, RibTrial
from squat_env import SquatEnv


def capture(cls, label, private, folder):
    e = cls(posture="girdle", horizon=8)
    try:
        collect(e, label, private, folder)
    finally:
        e.close()


def collect(e, label, private, folder):
    e.reset(seed=7)
    A = np.load(private / "girdle.rejected.npz")["commands"][:, 0]
    m = e.m
    gap = e.session.clock.rib_gap
    d = gap.d
    K = [RIB, "scapula_r", "scapula_l"]
    vertices = {}
    for key in K:
        _, vs = mesh(m, d, key)
        vertices[key] = (vs - d.geom(key).xpos) @ d.geom(key).xmat.reshape(3, 3)

    np.savez_compressed(folder / "cloud.npz", **vertices)
    steps = []
    kin = []
    hit = []

    def record():
        z = fcl.DistanceResult()
        dist = fcl.distance(
            gap.objects[RIB],
            gap.objects["scapula_r"],
            fcl.DistanceRequest(enable_nearest_points=True),
            z,
        )
        g = e.session.clock.gaps[1]
        assert abs(1000 * dist - g) < 1e-7
        p, q = z.nearest_points if dist > 0 else (np.zeros(3), np.zeros(3))
        t = e.session.clock.steps * 0.5
        steps.append([t, g, *p, *q])
        kin.append([np.r_[d.geom(key).xpos, d.geom(key).xmat] for key in K])

    record()
    prev = e.session.clock.invalid

    def invalid(m, d, k):
        result = prev(m, d, k)
        record()
        return result

    e.session.clock.invalid = invalid
    for a in A:
        _, _, t, l, _info = e.step(a)
        if t or l:
            break
    if hasattr(e, "surface"):
        hit = [[t, f] for t, s, g, f, v in e.surface.rows if s == "r"]
    np.savez_compressed(folder / (label + ".npz"), steps=steps, kin=kin, hit=hit)


def draw(folder):
    def load(k):
        with np.load(folder / (k + ".npz")) as z:
            return dict(z)

    cloud = load("cloud")
    records = [load(k) for k in ["old", "new"]]
    if (
        len(records[0]["steps"]) != 93
        or len(records[1]["steps"]) != 101
        or records[0]["steps"][-1, 1] != 0
        or records[1]["steps"][-1, 1] <= 0
    ):
        raise ValueError("expected matched CPU145 study")
    palette = ["#f98d80", "#4fdfbc"]
    bone = ["#bfd1e9", "#ffce75"]
    bg = "#0c1629"
    slate = "#98aecb"
    white = "#eff7ff"
    fonts = {}

    def font(s):
        if s not in fonts:
            fonts[s] = ImageFont.truetype(
                os.environ.get(
                    "SQUAT_FONT",
                    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                ),
                s,
                index=int(os.getenv("SQUAT_FONT_INDEX", "2")),
            )
        return fonts[s]

    def text(d, x, y, t, n=20, c=white, a="lm"):
        d.text((x, y), t, c, font=font(n), anchor=a)

    def section(tri, y):
        t = tri[:, :, 1] - y
        keep = (t.min(1) < 0) & (t.max(1) >= 0)
        tri = tri[keep]
        t = t[keep]
        i, j = np.where((t >= 0) != (np.roll(t, -1, axis=1) >= 0))
        a = tri[i, j]
        b = tri[i, (j + 1) % 3]
        return (a + (b - a) * ((y - a[:, 1]) / (b[:, 1] - a[:, 1]))[:, None])[
            :, [0, 2]
        ].reshape(-1, 2, 2)

    y = records[0]["steps"][-2, 3]

    def image(i):
        im = Image.new("RGB", (1280, 800), bg)
        d = ImageDraw.Draw(im)
        text(d, 44, 46, "右肩胛与肋骨   /   同一组 438 路肌肉指令", 33)
        text(d, 1234, 45, f"{i / 2:04.1f}  /  50 ms", 28, white, "rm")
        text(d, 46, 95, "固定矢状剖面   ·   100 倍慢放   ·   每帧 0.5 ms", 19, slate)
        text(d, 869, 95, "肩胛骨", 20, bone[1])
        text(d, 975, 95, "肋骨", 20, bone[0])
        text(d, 1234, 95, "比例尺   5 mm", 19, slate, "rm")
        for k, r in enumerate(records):
            z = min(i, len(r["steps"]) - 1)
            t, g = r["steps"][z, :2]
            x = 42 + k * 610
            d.rounded_rectangle((x, 130, x + 586, 504), 18, fill="#14243a")
            text(d, x + 22, 164, ["原始模型", "单向接触实验"][k], 24, palette[k])
            text(
                d,
                x + 563,
                164,
                ("穿越，停在 46 ms" if not k and not g else f"{g:.2f} mm"),
                24,
                palette[k],
                "rm",
            )
            panel = Image.new("RGB", (1164, 528), "#14243a")
            p = ImageDraw.Draw(panel)
            for a in range(0, 1164, 176):
                p.line((a, 0, a, 528), "#203048", 1)
            for b in range(0, 528, 176):
                p.line((0, b, 1164, b), "#203048", 1)
            for j, key in enumerate(["torso_geom_13", "scapula_r"]):
                mat = r["kin"][z, j]
                world = cloud[key] @ mat[3:].reshape(3, 3).T + mat[:3]
                segs = section(world, y)
                for u in (segs - [-0.181, 1.331]) * [35200, -35200] + [582, 264]:
                    p.line(tuple(u.flatten()), bone[j], 8)
                    for a, b in u:
                        p.ellipse((a - 3, b - 3, a + 3, b + 3), fill=bone[j])
            p.line((927, 496, 1103, 496), white, 5)
            im.paste(panel.resize((582, 264), Image.Resampling.LANCZOS), (x + 2, 194))
            f = dict(r["hit"]).get(t)
            label = (
                "未设置肩胛与肋骨接触"
                if not k
                else f"法向反力   {f:.1f} N"
                if f is not None
                else "法向反力   0 N"
                if t < 33.5
                else "结束边界，未再求力"
            )
            text(d, x + 22, 480, label, 18, slate)
            text(d, x + 560, 480, "后方  ←    →  前方", 16, slate, "rm")
        text(d, 46, 542, "三维网格最小间距  /  mm", 20)
        text(d, 1234, 542, "剖面用于观察局部，间距按完整表面计算", 18, slate, "rm")
        for v in [0, 4, 8]:
            yy = 711 - v * 15
            d.line((82, yy, 1210, yy), "#334966", 1)
            text(d, 60, yy, str(v), 16, slate, "rm")
        for tt in range(0, 51, 10):
            xx = 82 + tt * 22.56
            text(d, xx, 731, str(tt), 16, slate, "mm")
        text(d, 1250, 731, "ms", 16, slate, "rm")
        for k, r in enumerate(records):
            pts = [(82 + t * 22.56, 711 - g * 15) for t, g in r["steps"][: i + 1, :2]]
            if len(pts) > 1:
                d.line(pts, palette[k], 4)
            u, v = pts[-1]
            d.ellipse((u - 5, v - 5, u + 5, v + 5), fill=palette[k])
        text(
            d,
            44,
            769,
            "MotionLab    /    CPU 145      ·      实验模型使用几何间隙代理，反力未经人体标定。",
            17,
            slate,
        )
        return im

    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-s",
            "1280x800",
            "-pix_fmt",
            "rgb24",
            "-r",
            "20",
            "-i",
            "-",
            "-vcodec",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(folder / "MotionLab-Shoulder-145.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    for i in range(101):
        frame = image(i).tobytes()
        for _ in range(40 if i == 100 else 14 if i == 0 else 1):
            proc.stdin.write(frame)
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("ffmpeg")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("private", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    for cls, key in [(SquatEnv, "old"), (RibTrial, "new")]:
        capture(cls, key, args.private, args.folder)
    draw(args.folder)
