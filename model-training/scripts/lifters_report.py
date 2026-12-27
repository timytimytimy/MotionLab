"""Plot real update records and deterministic, uninterrupted repeat trials."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from squat_view import BG, BLUE, GOLD, GREY, PINK, TEAL, WHITE, text


def read(folder):
    return [
        json.loads(line) for line in (folder / "curve.jsonl").read_text().splitlines()
    ]


def report(args):
    rows = [r for run in args.train for r in read(run)]
    total = 0
    for i, r in enumerate(rows, 1):
        total += r.get("used", r["steps"])
        if total != r["total"] or i != r["epoch"]:
            raise ValueError("missing or overlapping training data")
    im = Image.new("RGB", (1560, 1060), BG)
    g = ImageDraw.Draw(im)
    text(g, 55, 38, "MotionLab   /   438 路肌肉驱动    ·    全主干 PPO", 37)
    text(g, 1495, 42, f"{total:,} 步    /    {len(rows)} 次更新", 30, TEAL, "ra")
    text(
        g,
        55,
        108,
        "A800   ·   每点代表一个并行采样批次    /    横轴为累计更新样本（万步）    /    站距与目标深度轮换",
        23,
        GREY,
    )
    for col, (key, title, color) in enumerate(
        [
            ("kl", "联合 KL  /  上限 0.02", BLUE),
            ("rate", "带探索的单次起身站稳率  /  %", TEAL),
        ]
    ):
        left = 130 + 750 * col
        text(g, left - 72, 180, title, 26)
        for i in range(5):
            y = 467 - i * 52
            label = f"{i * 0.005:g}" if key == "kl" else f"{i * 25}"
            text(g, left - 12, y, label, 19, GREY, "rm")
            g.line((left, y, left + 590, y), fill="#2a4258", width=2)
        points = []
        for r in rows:
            outcomes = r["outcomes"]
            v = (
                r["ppo"]["kl"] / 0.02
                if key == "kl"
                else outcomes.get("recovered", 0)
                / (sum(outcomes.values()) - outcomes.get("invalid", 0))
            )
            x = left + 590 * r["total"] / total
            points.append((x, 467 - v * 208))
        if len(points) > 1:
            g.line(points, fill=color, width=3)
        for x, y in points:
            g.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)
        for i in range(5):
            text(g, left + 590 * i / 4, 496, f"{total * i / 40000:.1f}", 18, GREY, "mm")
    text(
        g,
        55,
        554,
        "无探索复测   /   目标下降 400 mm    ·    连续两次    ·    中途不重置",
        28,
    )
    for side, (name, title) in enumerate(
        [(args.bc, "监督冷启动"), (args.test, f"PPO 更新后  ·  {total:,} 步")]
    ):
        x0 = 57 + 750 * side
        text(g, x0, 620, title, 23, GOLD)
        for j, pct in enumerate((95, 100, 105)):
            root = Path(f"{name}-{pct}")
            tests = read(root)
            for k, width in enumerate((280, 400, 520)):
                r = next(r for r in tests if r["task"] == f"{width}-30@400")
                x = x0 + 177 + 170 * k
                y = 734 + j * 70
                if not j:
                    text(g, x + 80, 696, f"{width} mm", 20, GREY, "mm")
                if not k:
                    text(
                        g,
                        x0,
                        y + 28,
                        f"髋宽 {r['hip_spacing_mm']:.1f}",
                        20,
                        WHITE,
                        "lm",
                    )
                with np.load(root / f"episode-{r['epoch']}.npz") as a:
                    rep = int(a["metrics"][:, 8].sum())
                why = r["first"]
                label = {
                    "fall": "跌倒",
                    "invalid": "无效",
                    "timeout": "超时",
                    "recovered": "完成",
                }[why]
                g.rounded_rectangle((x, y, x + 159, y + 55), radius=7, fill="#182c40")
                text(
                    g,
                    x + 80,
                    y + 28,
                    f"{rep} 次 · {label}",
                    20,
                    TEAL if rep == 2 else GOLD if rep else PINK,
                    "mm",
                )
    text(
        g,
        55,
        973,
        "列为站距，行为双髋中心间距（mm）。每格一次确定性复测。无效表示物理检查未通过。",
        21,
        GREY,
    )
    text(
        g,
        55,
        1011,
        "完成次数按达到目标后连续站稳 0.5 秒计算。目标深度不等同于 ATG。",
        21,
        GREY,
    )
    im.save(args.out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("bc", type=Path)
    cli.add_argument("test", type=Path)
    cli.add_argument("train", type=Path, nargs="+")
    report(cli.parse_args())
