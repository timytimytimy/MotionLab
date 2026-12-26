"""Render private preview from the two validated GroundLink inputs. No interpolation."""

import argparse
import subprocess
from pathlib import Path

import numpy as np
from ground_trial import SOURCES
from PIL import Image, ImageDraw, ImageFont
from plate_pair import paired
from squat_replay import ROOT, summary, trace

W, H = 1280, 720
INK, GRAY, LINE = "#183348", "#50687b", "#d3e1e7"
COLORS = ("#007d74", "#465eaa")


def frame(r, clip, t, font):
    im = Image.new("RGB", (W, H), "#f0f5f7")
    draw = ImageDraw.Draw(im)

    def text(x, y, label, size=20, color=INK):
        draw.text((x, y), label, fill=color, font=font[size], anchor="lm")

    def line(xy, color=LINE, width=2):
        draw.line(xy, fill=color, width=width, joint="curve")

    def dot(x, y, color, size=6):
        draw.ellipse((x - size, y - size, x + size, y + size), fill=color)

    text(42, 42, "MOTIONLAB   /   GroundLink     真人深蹲与双脚测力", 28)
    text(958, 42, r["subject"].upper() + "    第 1 次    ·    0.5 倍速", 20)
    for x1, x2 in [(34, 738), (756, 1246)]:
        draw.rounded_rectangle((x1, 90, x2, 623), radius=20, fill="white")
    points = np.asarray(clip["markers_m"][t])
    for center, angle, label in [(199, 0.0, "侧面"), (566, -np.pi / 2, "正面")]:
        text(center - 24, 126, label, 20, GRAY)
        line([(center - 145, 568), (center + 145, 568)])
        scale = 228
        xy = np.stack(
            [
                center
                + scale
                * (np.cos(angle) * points[..., 0] + np.sin(angle) * points[..., 1]),
                568 - scale * points[..., 2],
            ],
            -1,
        )
        xy = np.rint(xy).astype(int)
        for k in (0, 5):
            line([tuple(a[k]) for a in xy], GRAY, 5)
        mid = tuple(xy[:, 0].mean(0).astype(int))
        line([mid] + [tuple(xy[0, k]) for k in (11, 9, 10)], GRAY, 5)
        for k in (11, 9, 10):
            dot(*xy[0, k], GRAY)
        for side in (0, 1):
            c = COLORS[side]
            for path in ((5, 0, 1, 2, 3, 4, 2), (9, 5, 6, 7, 8)):
                line([tuple(xy[side, k]) for k in path], c, 6)
            for x, y in xy[side, :9]:
                dot(x, y, c)
    f = np.asarray(clip["force_N"])[:, :, 2]
    n = len(f)
    text(790, 130, "竖直地面反力  /  N", 24)
    for i, (side, color) in enumerate(zip(("左脚", "右脚"), COLORS)):
        text(790 + 220 * i, 186, side, 20, color)
        text(790 + 220 * i, 233, f"{f[t, i]:.1f}", 36, color)
    top = 50 * np.ceil(f.max() / 50)
    xs = np.linspace(834, 1210, n)
    ys = 511 - 222 * f / top
    for v in (0, top / 2, top):
        y = 511 - 222 * v / top
        text(779, y, f"{v:g}", 16, GRAY)
        line([(834, y), (1210, y)])
    for i, c in enumerate(COLORS):
        line(list(zip(xs.tolist(), ys[:, i].tolist())), c, 3)
    line([(xs[t], 279), (xs[t], 519)], INK)
    for i, c in enumerate(COLORS):
        dot(xs[t], ys[t, i], c)
    text(790, 564, f"动作时间    {t / 250:.3f} / {n / 250:.3f} 秒", 20)
    line([(46, 650), (1234, 650)], LINE, 5)
    line([(46, 650), (46 + 1188 * t / n, 650)], COLORS[0], 5)
    text(
        46, 684, "实测标记连线与同步力台数据    ·    不代表自主控制或肌肉激活", 18, GRAY
    )
    text(1040, 684, f"光学帧  {t + r['first']}", 18, GRAY)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ground", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--font", required=True)
    args = ap.parse_args()
    if args.dest.resolve().is_relative_to(ROOT.parent.parent) or args.dest.exists():
        raise ValueError("new private video outside Git required")
    fonts = {s: ImageFont.truetype(args.font, s) for s in (16, 18, 20, 24, 28, 36)}
    rows = summary()
    clips = []
    for i, name in enumerate(SOURCES):
        p = args.ground / name.split("_squat_")[0] / (name + ".c3d")
        a, offset, basis, origin, ids, plates, _, _ = paired(p, whole=True)
        clips.append(
            trace(a, offset, basis, origin, ids, plates, rows[i * 3 : i * 3 + 3])[0]
        )
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        "25",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(args.dest),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for r, clip in zip(rows[::3], clips, strict=True):
            for t in range(0, len(clip["force_N"]), 5):
                encoder.stdin.write(frame(r, clip, t, fonts).tobytes())
    if encoder.returncode:
        raise RuntimeError("video export")


if __name__ == "__main__":
    main()
