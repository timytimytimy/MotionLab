"""Two dynamic trials and a separate, synchronised held-out angle sweep."""

import json
import subprocess
import sys

from floor_grip import model, run
from PIL import Image, ImageDraw
from render_floor import capture, font
from wrist_control import control


def replay(table, path):
    with open(table) as f:
        rows = [r for r in map(json.loads, f) if isinstance(r, list) and r[2] == 15]
    trials = []
    for kg in [5, 10]:
        m = model("r", kg, wrist=True)

        def simulate(m, cb):
            return run(m, record=cb, feedback=control(m, "r"), release=kg == 5)

        trials.append(capture(True, True, model=m, simulate=simulate)[0])
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1340x966",
            "-r",
            "15",
            "-i",
            "-",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-movflags",
            "+faststart",
            path,
        ],
        stdin=subprocess.PIPE,
    )
    colors = ["#76defa", "#ffab65", "#67ebba"]
    for frame in range(120):
        j = min(99, frame)
        im = Image.new("RGB", (1340, 966), "#0d1624")
        d = ImageDraw.Draw(im)

        def label(x, y, t, size=21, col="#e1edf9"):
            d.text((x, y), t, font=font(size), fill=col)

        label(30, 10, "MotionLab     /     自由腕抓握与下肢被动力审计", 31)
        label(1040, 16, f"仿真 {j * 0.02:.2f} s   /   0.3×", 22, colors[0])
        for i, trial in enumerate(trials):
            x = 28 + 652 * i
            pic, row = trial[j]
            im.paste(Image.fromarray(pic), (x, 66))
            label(
                x + 12,
                73,
                ("5 kg   /   " + ("主动松手" if j >= 60 else "抓握后提起"))
                if not i
                else "10 kg   /   一端仍在地面",
                23,
                colors[2 - i],
            )
            label(
                x + 12,
                410,
                f"离地 {row[1]:.1f} mm       手力 {row[2]:.1f} N       腕屈伸 {row[6]:+.1f}°",
            )
        label(
            30,
            464,
            "独立角度扫描    /    屈膝 15° 留出组    ·    被动力 / 最大等长力",
            24,
        )
        for i, legend in enumerate(["OpenSim 参照", "原模型", "迁移候选"]):
            label(804 + 175 * i, 465, "● " + legend, 20, colors[i])
        for i, name in enumerate(["glmax3_r", "semimem_r"]):
            x = 28 + 652 * i
            pts = [r for r in rows if r[0] == name and 0 <= r[1] <= 90]
            idx = round(j * 18 / 99)
            d.rounded_rectangle((x, 519, x + 630, 887), 14, fill="#19273a")
            label(
                x + 22,
                531,
                ["臀大肌第 3 束    /    负截距", "半膜肌    /    正截距"][i],
                23,
            )
            label(x + 458, 531, f"屈髋 {pts[idx][1]}°", 22, colors[0])
            cap = [0.6, 1.2][i]
            for a in range(4):
                y = 807 - 72 * a
                d.line((x + 82, y, x + 585, y), fill="#41536c")
                label(x + 15, y - 13, f"{cap * a / 3:.1f}", 17)
            for a in range(4):
                label(x + 70 + 168 * a, 812, str(30 * a) + "°", 16)
            d.line((x + 82 + idx * 28, 586, x + 82 + idx * 28, 807), fill="#9aacc1")
            for k, field in enumerate([4, 6, 7]):
                q = [
                    (x + 82 + b * 28, 807 - r[field] * 216 / cap)
                    for b, r in enumerate(pts)
                ]
                if k < 2:
                    d.line(q, fill=colors[k], width=4)
                for u, v in q if k == 2 else [q[idx]]:
                    d.ellipse((u - 4, v - 4, u + 4, v + 4), fill=colors[k])
                label(x + 65 + k * 172, 845, f"{pts[idx][field]:.4f}", 22, colors[k])
        label(
            31,
            906,
            "上排为规定前臂轨迹的右手台架。下排为独立的静态姿势扫描，横轴为屈髋角，与抓握时间无关。",
            21,
        )
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("ffmpeg")


if __name__ == "__main__":
    replay(*sys.argv[1:])
