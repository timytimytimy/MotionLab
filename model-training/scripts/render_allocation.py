"""Simulated pre-step geometry with synchronized contact loads."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import subprocess
import sys
from pathlib import Path

from hand_allocation import test
from PIL import Image, ImageDraw
from render_floor import capture
from render_grip import font
from wrist_dynamics import Exact, Wrist, model


def sequence(ex, predict):
    chart = Wrist(ex, "r")
    m = model("r", 10, wrist=True, chart=chart)

    def simulate(m, draw):
        return test(
            ex,
            "r",
            10,
            1,
            predict,
            predict,
            release=True,
            record=draw,
            fixture=(m, chart),
        )

    return capture(True, True, model=m, simulate=simulate)[0]


def movie(folder, path):
    ex = Exact(folder)
    seq = [sequence(ex, kg) for kg in [False, True]]
    out = subprocess.Popen(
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
            "1320x704",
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
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
    fonts = {n: font(n) for n in (19, 21, 24, 29)}
    for j in range(150):
        im = Image.new("RGB", (1320, 704), "#0d1624")
        dr = ImageDraw.Draw(im)

        def txt(x, y, s, n=21, color="#e8f1ff"):
            dr.text((x, y), s, font=fonts[n], fill=color)

        txt(22, 12, "MotionLab    /    12     10 kg 单手提杆 · 2 秒松手", 29)
        txt(
            755,
            18,
            f"右手台架    ·    1 ms 步长    ·    仿真时间 {j * 0.02:.2f} s",
            21,
            "#a9bed5",
        )
        for i, runframes in enumerate(seq):
            x = 20 + 650 * i
            col = ("#52e3c2", "#ffad69")[i]
            pic, r = runframes[j]
            im.paste(Image.fromarray(pic), (x, 111))
            txt(
                x,
                69,
                f"{['原控制', '预测募集'][i]}     杆片最低点  {r[1]:.1f} mm",
                24,
                col,
            )
            txt(x + 403, 73, f"地面反力  {r[3]:.1f} N", 21)
            txt(x, 467, "下缘离地高度   /   mm", 21, col)
            for y in [0, 50, 100]:
                yy = 640 - y * 1.12
                txt(x, yy - 14, str(y), 19, "#9ab1c9")
                dr.line((x + 44, yy, x + 620, yy), fill="#354863")
            pts = [
                (x + 44 + 576 * k / 149, 640 - a[1] * 1.12)
                for k, (_, a) in enumerate(runframes[: j + 1])
            ]
            if j:
                dr.line(pts, fill=col, width=4)
            u, v = pts[-1]
            dr.ellipse((u - 5, v - 5, u + 5, v + 5), fill=col)
            txt(x + 42, 657, "0 s", 19)
            txt(x + 560, 657, "3 s", 19)
        out.stdin.write(im.tobytes())
    out.stdin.close()
    if out.wait():
        raise RuntimeError("ffmpeg")


if __name__ == "__main__":
    movie(*map(Path, sys.argv[1:]))
