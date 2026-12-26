"""Private sagittal replay from measured body origins and replayed muscle forces."""

import argparse
import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@lru_cache
def font(n):
    return ImageFont.truetype(
        os.getenv(
            "SQUAT_FONT", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
        ),
        n,
        index=int(os.getenv("SQUAT_FONT_INDEX", "2")),
    )


def movie(root, out, balance=False, intent=False):
    suffix = "damped_motion-0.5-discrete" if balance else "0.5"
    if intent:
        balance = True
        suffix = "intent-0.5"
    with np.load(root / f"body-{suffix}.npz") as f:
        xyz = f["xyz"]
        ids = list(f["names"])

    def read(s):
        return np.array(
            json.loads((root / (s + "-" + suffix + ".json")).read_text())["trace"]
        )

    L = read("load")
    source = suffix if intent else "dip-" + suffix
    D = np.array(json.loads((root / (source + ".json")).read_text())["trace"])
    success = False
    if balance:
        r = json.loads((root / f"{source}.json").read_text())
        if not r["success"] or r["lock"] != 50:
            raise ValueError("no recovery")
        success = True
        actual = D
        D = np.zeros((len(actual), 10))
        D[:, [0, 2, 3, 5, 8, 9]] = actual[:, [0, 1, 22, 9, 20, 21]]
    n = len(D)
    if not (
        len(xyz) == n + 1
        and len(L) == n
        and 1 < n <= 150
        and np.array_equal(L[:, 0], D[:, 0])
    ):
        raise ValueError("time")
    white = "#f0f6ff"
    mint = "#5de0c4"
    amber = "#ffbf72"
    slate = "#a6bbd3"
    red = "#ff8878"
    blue = "#87bcff"

    def frame(i):
        im = Image.new("RGB", (1280, 800), "#0c1526")
        d = ImageDraw.Draw(im)

        def text(x, y, s, n=20, c=white, a="lm"):
            d.text((x, y), s, font=font(n), fill=c, anchor=a)

        def line(p, c, w=2):
            d.line(p, fill=c, width=w, joint="curve")

        def dot(x, y, r, c):
            d.ellipse((x - r, y - r, x + r, y + r), fill=c)

        def panel(x1, y1, x2, y2):
            d.rounded_rectangle((x1, y1, x2, y2), radius=18, fill="#15263e")

        t, hip, knee, ankle, force, part, act, dx, _, _, _ = L[i, :11]
        _t2, _, drop, right, _, support, *_ = D[i]
        text(
            38,
            42,
            "徒手小幅蹲起   /   按实际下降量切换动作"
            if intent
            else "徒手小幅蹲起   /   恢复站立"
            if success
            else "徒手小幅蹲起   /   起身后向后失衡",
            32,
        )
        text(
            1240,
            44,
            f"0.25 倍速      {t / 1000:.2f}  /  {n / 100:.2f} s",
            23,
            slate,
            "rm",
        )
        panel(32, 90, 492, 724)
        panel(514, 90, 1248, 342)
        panel(514, 360, 1248, 724)
        text(58, 125, "右侧视图    ·    面朝右", 21, slate)
        text(465, 125, "起点虚影", 18, "#8aabc9", "rm")
        scale = 272

        def pt(a):
            return (321 + scale * a[0], 650 - scale * a[2])

        line([(56, 650), (469, 650)], slate)

        def skeleton(j, ghost):
            def p(k):
                return xyz[j, ids.index(k)]

            def s(k):
                return pt(p(k))

            def seg(ks, col, w):
                color = "#385373" if ghost else col
                points = [s(k) for k in ks.split()]
                line(points, color, w)
                for a, b in points:
                    dot(a, b, w // 2, color)

            seg("femur_r torso lumbar1 neck head", white, 10)
            seg("head humerus_r ulna_r lunate_r 3proxph_r 3distph_r", blue, 7)
            seg("femur_r tibia_r talus_r calcn_r toes_r", mint, 11)
            seg("talus_r toes_r", mint, 6)
            h = p("head")
            x, y = pt(h + (h - p("torso")) * 0.15)
            dot(x, y, 25, "#385373" if ghost else white)
            if not ghost:
                dot(x + 15, y - 2, 3, "#0c1526")
                for k in ("femur_r", "tibia_r", "talus_r"):
                    dot(*s(k), 8, white)
                    dot(*s(k), 5, amber)

        skeleton(0, True)
        skeleton(i + 1, False)
        foot = np.mean(
            [
                xyz[i + 1, ids.index(k + "_" + s)]
                for k in ("calcn", "toes")
                for s in "rl"
            ],
            axis=0,
        )
        x = pt(foot)[0]
        cx = x + scale * dx / 1000
        line([(x, 662), (cx, 662)], amber, 3)
        dot(cx, 662, 5, amber)
        text(58, 693, f"重心距足部参考点    {dx:+.0f} mm", 20, amber)
        text(541, 124, "重心下降", 23)
        text(693, 124, f"{drop:.1f} mm", 23, mint)
        text(
            1222,
            124,
            f"{'双膝平均' if balance else '右膝屈曲'}  {right:.1f}°      地面支撑  {support:.0f} N",
            20,
            white,
            "rm",
        )

        def graph(a, y, h, lo, hi, c, goal=None):
            x0, x1 = 546, 1216

            def yy(v):
                return y + h * (hi - v) / (hi - lo)

            pts = [(x0 + (x1 - x0) * k / (n - 1), yy(v)) for k, v in enumerate(a)]
            if goal is not None:
                for x in range(x0, x1 - 6, 14):
                    line([(x, yy(goal)), (x + 7, yy(goal))], amber, 1)
            line(pts, "#436182", 3)
            if i:
                line(pts[: i + 1], c, 4)
            x, v = pts[i]
            line([(x, y), (x, y + h)], slate, 1)
            dot(x, v, 6, c)

        graph(D[:, 2], 159, 118, -3, 65, mint, 40)
        text(542, 307, "目标下降 40 mm", 18, amber)
        text(
            1222,
            307,
            "尚未达到目标"
            if not D[i, 8]
            else "恢复站立  ·  已连续稳定 0.50 s"
            if success and i == n - 1
            else "连续稳定 %.2f s" % ((i - (n - 50) + 1) / 100)
            if success and i >= n - 50
            else "到时结束，恢复失败"
            if i == n - 1
            else "已达到下降目标，尚未恢复站稳",
            20,
            mint
            if success and i >= n - 50
            else red
            if not success and t >= 880
            else white,
            "rm",
        )
        if intent:
            text(58, 173, "屈腿请求" if r["filters"][i][0] else "回到站姿", 22, mint)
            text(
                465,
                173,
                f"前掌合力  {actual[i, 12] + actual[i, 13]:.0f} N",
                19,
                amber,
                "rm",
            )
            text(542, 397, "右侧肌肉", 20)
            for hx, title in [(838, "激活"), (997, "张力 N"), (1222, "肌肉贡献 N·m")]:
                text(hx, 397, title, 18, slate, "rm")
            for j, (name, idx, joint) in enumerate(
                [
                    ("臀大肌中束", 11, "髋"),
                    ("股外侧肌", 4, "膝"),
                    ("半膜肌", 14, "膝"),
                    ("比目鱼肌", 17, "踝"),
                ]
            ):
                y = 435 + 38 * j
                tension, tau, activation = L[i, idx : idx + 3]
                text(542, y, name, 20)
                line([(674, y), (754, y)], "#436182", 8)
                line([(674, y), (674 + 80 * activation, y)], mint, 8)
                text(838, y, f"{activation:.3f}", 19, mint, "rm")
                text(997, y, f"{tension:.0f}", 20, amber, "rm")
                text(1222, y, f"{joint}   {tau:+.1f}", 20, white, "rm")
        else:
            text(541, 394, "右股外侧肌", 23)
            text(
                1222,
                394,
                f"激活  {act:.3f}       张力  {force:.0f} N       膝力矩  {part:+.1f} N·m",
                20,
                amber,
                "rm",
            )
            graph(L[:, 4], 429, 104, 0, max(1400, 1.06 * max(L[:, 4])), amber)
            for pos, tag in [
                (546, "0.01 s"),
                (881, f"{(n + 1) / 200:.2f} s"),
                (1216, f"{n / 100:.2f} s"),
            ]:
                text(pos, 559, tag, 16, slate, "mm")
        text(541, 607, "右侧各轴肌肉合力矩   /   N·m", 20, slate)
        for j, (key, value) in enumerate(
            zip(("髋", "膝", "踝"), (hip, knee, ankle), strict=True)
        ):
            text(544 + 227 * j, 649, f"{key}   {value:+.1f}", 27)
        text(
            541,
            694,
            "屈髋、屈膝、踝背屈为正    ·    张力及力矩取前 10 ms 均值",
            17,
            slate,
        )
        text(
            38,
            764,
            "MotionLab   /   438 路肌肉反馈   ·   仿真步长 0.5 ms   ·   骨段位置示意   ·   未训练策略，非真人实测",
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
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1280x800",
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
        for i in range(n):
            proc.stdin.write(frame(i).tobytes())
    if proc.returncode:
        raise RuntimeError("render")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--balance", action="store_true")
    p.add_argument("--intent", action="store_true")
    a = p.parse_args()
    movie(a.folder, a.out, a.balance, a.intent)
