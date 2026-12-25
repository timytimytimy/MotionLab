"""Direct replay of sampled states. No keyframe animation or estimated forces."""

import subprocess
import sys
from pathlib import Path

import numpy as np
from impact_probe import impact
from PIL import Image, ImageDraw
from render_grip import font
from scapula_reference import Girdle, transform

white = "#ecf4ff"
mint = "#4ae3bc"
red = "#ff956a"
grey = "#9cb1ca"


def movie(folder, dest):
    proc = subprocess.Popen(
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
            "1080x660",
            "-r",
            "20",
            "-i",
            "-",
            "-pix_fmt",
            "yuv420p",
            "-vcodec",
            "libx264",
            "-crf",
            "17",
            str(dest),
        ],
        stdin=subprocess.PIPE,
    )

    def frame(title, note):
        nonlocal im, d
        im = Image.new("RGB", (1080, 660), "#0a1424")
        d = ImageDraw.Draw(im)

        def label(x, y, msg, size=22, color=white):
            d.text((x, y), msg, font=font(size), fill=color)

        label(38, 22, "MOTIONLAB    /    CPU 15     +     PHYSICS", 17, mint)
        label(36, 54, title, 33)
        label(36, 601, note, 19, grey)
        d.rounded_rectangle((24, 126, 644, 572), 20, "#142339")
        return label

    def emit(n):
        for _ in range(n):
            proc.stdin.write(im.tobytes())

    im = d = None
    _, a = impact(100, 0.25)
    for i in (
        list(range(0, 540, 12)) + list(range(540, 790, 3)) + list(range(790, 1540, 15))
    ):
        t, gap, v, F, _ = a[i]
        txt = frame(
            "01    杠铃落地    /    10 kg 短杆，落高 100 mm",
            "MuJoCo 原生接触    ·    0.25 ms 步长    ·    触地段慢放    ·    左图按端面实测高度绘制",
        )
        y = int(529 - (gap + 100) * 1.21)
        d.line((48, 529, 621, 529), grey, 3)
        d.ellipse((142, y - 121, 384, y + 121), "#225776", mint, 4)
        d.ellipse((246, y - 17, 280, y + 17), white)
        d.line((390, y + 121, 423, y + 121), red, 3)
        d.line((418, y + 121, 418, 529), red, 2)
        txt(45, 146, f"{t:6.2f} ms", 24)
        txt(437, 451, "离地" if gap >= 0 else "压入", 21, grey)
        txt(437, 481, f"{abs(gap):.2f} mm", 27, red if gap < 0 else mint)
        txt(689, 152, "地面竖直反力", 22, grey)
        txt(688, 185, f"{F:,.0f} N", 42, mint)
        d.line((694, 394, 1030, 394), grey, 2)

        def xy(k):
            return (694 + k * 0.21, 394 - 0.081 * a[k, 3])

        d.line([xy(k) for k in range(1600)], "#465970", 3)
        if i:
            d.line([xy(k) for k in range(i + 1)], mint, 3)
        x, z = xy(i)
        d.ellipse((x - 5, z - 5, x + 5, z + 5), white)
        txt(689, 401, "0                               400 ms", 19, grey)
        txt(689, 465, "首次受力时压入    0.127 mm", 21)
        txt(689, 504, "最大压入              9.855 mm", 21, red)
        emit(1)
    g = Girdle(folder)
    for i, u in enumerate(np.linspace(0, 1, 71)):
        results = {
            r["mode"]: r["actual_Nm"]
            for r in g.solve(i, np.array([0, 0, 0, 0.08, 0.4, 0, 0, 1.2, 0]) * u)
        }
        txt = frame(
            "02    抬臂时，肩带能否抵消重力？",
            "OpenSim 右肩供体    ·    逐姿态静力求解，手部无负重    ·    线段连接真实附着点，未画绕行曲线",
        )

        def xy(p):
            return (int(140 + 590 * p[2]), int(245 - 590 * p[1]))

        pt = {b.getName(): xy(transform(b, g.s)[0]) for b in g.body}
        for n, k in [
            ("clavicle", "scapula"),
            ("scapula", "humerus"),
            ("humerus", "ulna"),
            ("ulna", "hand"),
        ]:
            d.line([pt[n], pt[k]], grey, 13)
        for j, (a, extra) in enumerate(zip(g.ms, g.extra)):
            if not extra:
                continue
            pp = a.getGeometryPath().getPathPointSet()
            d.line(
                [xy(pp.get(k).getLocationInGround(g.s).to_numpy()) for k in range(2)],
                mint,
                3,
            )
        for n in ("clavicle", "scapula", "humerus", "ulna", "hand"):
            x, y = pt[n]
            d.ellipse((x - 8, y - 8, x + 8, y + 8), white)
        txt(351, 505, "绿色为 10 路肩带肌束", 21, mint)
        txt(690, 148, "平衡残差  /  N·m", 22, grey)
        for y, key, title, c in [
            (218, "closed", "保留全部 33 路", mint),
            (366, "removed", "移除 10 路肩带肌束", red),
        ]:
            txt(689, y, title, 21)
            txt(689, y + 32, f"{results[key]:.5f}", 38, c)
            d.line((690, y + 99, 1010, y + 99), "#36485c", 9)
            d.line((690, y + 99, 690 + min(320, results[key] * 25), y + 99), c, 9)
        txt(690, 515, "越接近零，越能平衡重力", 20, grey)
        emit(2 if i < 70 else 26)
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("ffmpeg")


if __name__ == "__main__":
    movie(Path(sys.argv[1]), Path(sys.argv[2]))
