"""Render pilot evidence without treating invalid physics or missing trials as falls."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from squat_view import BG, BLUE, GOLD, GREY, PINK, TEAL, WHITE, text

ARMS = {
    "A": "A   原始",
    "B": "B   扩充",
    "C": "C   扩充 + 纠错",
    "Aplus": "A + PPO",
    "Bplus": "B + PPO",
    "Cplus": "D   C + PPO",
}
CASES = {
    "seen": "原站距",
    "narrow": "留出组合 1",
    "toe": "留出组合 2",
    "hips": "双髋间距",
    "push": "侧向扰动",
}
NOTES = ["520 / 30°", "280 / 30°", "400 / 15°", "+5%", "−5 N × 50 ms"]
COLORS = [TEAL, GOLD, BLUE]


def matrix(root):
    table = []
    im = Image.new("RGB", (1550, 990), BG)
    g = ImageDraw.Draw(im)
    text(g, 58, 34, "不同冷启动的无参考闭环表现", 40)
    text(
        g,
        58,
        103,
        "目标下降 400 mm  /  每格一次确定性测试  /  站距 mm、脚尖外转角  /  双脚支撑并站稳 50 步才计次",
        24,
        GREY,
    )
    xs = [430 + 238 * i for i in range(5)]
    for x, label, note in zip(xs, CASES.values(), NOTES, strict=True):
        text(g, x, 187, label, 25, WHITE, "mm")
        text(g, x, 224, note, 22, GREY, "mm")
    for i, (arm, label) in enumerate(ARMS.items()):
        y = 303 + i * 93 + (i >= 3) * 23
        if i == 3:
            g.line((55, y - 58, 1495, y - 58), fill=GREY, width=1)
        text(g, 60, y, label, 26, COLORS[i % 3], "lm")
        for x, case in zip(xs, CASES, strict=True):
            p = root / "matrix" / f"{arm}-{case}.json"
            g.rounded_rectangle(
                (x - 111, y - 42, x + 111, y + 42), radius=9, fill="#122638"
            )
            if not p.exists():
                text(g, x, y, "待测", 23, GREY, "mm")
                continue
            row = json.loads(p.read_text())
            if row["arm"] != arm or row["case"] != case:
                raise ValueError("wrong result")
            with np.load(p.with_suffix(".npz")) as a:
                z = a["metrics"][: row["valid"]]
            if len(z):
                j = int(z[:, 0].argmax())
                row["support_at_peak"] = int(z[j, 2])
                row["asym_rad"] = float(np.mean(z[:, 4]))
                row["ascent_mm"] = float(z[j, 0] - z[j:, 0].min())
            else:
                row.update(support_at_peak=None, asym_rad=None, ascent_mm=None)
            table.append(row)
            s = {
                "invalid": "物理无效",
                "timeout": "超时",
                "fall": "跌倒",
                "recovered": "完成两次",
            }[row["reason"]]
            if case == "push" and row["pulse_steps"] < 5:
                s = "扰动前终止" if not row["pulse_steps"] else "扰动中终止"
            if row["reps"] == 1:
                s = "一次后" + s
            depth = "—" if row["peak"] is None else f"{row['peak']:.0f} mm"
            text(g, x, y - 15, depth, 24, WHITE, "mm")
            text(
                g,
                x,
                y + 18,
                s,
                20,
                TEAL if row["reps"] else PINK if row["reason"] == "fall" else GOLD,
                "mm",
            )
    text(
        g,
        57,
        895,
        "数字为有效帧内最大重心下降，跌倒也会增大数值。物理无效时截断，保留此前已验证的完整次数。",
        22,
        GREY,
    )
    text(
        g,
        57,
        936,
        "双髋间距与扰动使用原站距。两种留出组合的单项参数可能在训练中出现，完整组合均未用于拟合。",
        22,
        GREY,
    )
    im.save(root / "matrix.png")
    if table:
        with (root / "matrix.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)


def curves(root):
    im = Image.new("RGB", (1550, 990), BG)
    g = ImageDraw.Draw(im)
    text(g, 55, 34, "从监督冷启动到短程 PPO", 41)
    text(
        g,
        56,
        107,
        "同一 MuscleMimic 主干  /  全部解冻  /  单种子 7  /  训练站距 520 mm，目标下降 400 mm",
        24,
        GREY,
    )
    series = []
    records = []
    for i, key in enumerate("ABC"):
        import ast

        stats = ast.literal_eval(
            (root / f"fit{key}.log").read_text().strip().splitlines()[-1]
        )
        logs = [
            json.loads(l)
            for l in (root / f"rl{key}/direct/curve.jsonl").read_text().splitlines()
        ]
        series.append((stats["loss"], [e["reward"] for e in logs]))
        text(
            g,
            55 + i * 475,
            175,
            f"{key}   {stats['labels']:,} 个状态   ·   {sum(e['used'] for e in logs)} 步有效",
            26,
            COLORS[i],
        )
        for e in logs:
            records.append(
                dict(
                    start=key,
                    **{
                        k: e[k]
                        for k in (
                            "chunk",
                            "attempted",
                            "used",
                            "reward",
                            "peak",
                            "reps",
                            "falls",
                            "invalid",
                            "updates",
                            "kl",
                            "elapsed",
                            "step_max_s",
                        )
                    },
                )
            )
    for j, (left, right) in enumerate([(118, 723), (878, 1483)]):
        text(
            g,
            left,
            270,
            ["BC   /   标准化动作损失", "PPO   /   每 32 步奖励之和"][j],
            27,
        )
        vals = [np.array(s[j]) for s in series]
        n = len(vals[0])
        if any(len(v) != n for v in vals):
            raise ValueError("unequal budget")
        low = min(v.min() for v in vals)
        high = max(v.max() for v in vals)
        for k in range(6):
            y = 349 + k * 83
            g.line((left, y, right, y), fill="#28445a")
            text(g, left - 14, y, f"{high - (high - low) * k / 5:.2f}", 19, GREY, "rm")
        for k in np.linspace(0, n - 1, 5).astype(int):
            text(
                g,
                left + k * (right - left) / (n - 1),
                799,
                str((k + 1) * (32 if j else 1)),
                20,
                GREY,
                "mm",
            )
        for v, col in zip(vals, COLORS, strict=True):
            pts = [
                (
                    left + i * (right - left) / (n - 1),
                    349 + 415 * (high - y) / max(high - low, 1e-12),
                )
                for i, y in enumerate(v)
            ]
            g.line(pts, fill=col, width=3)
            for x, y in pts:
                g.ellipse((x - 4, y - 4, x + 4, y + 4), fill=col)
        text(
            g,
            (left + right) / 2,
            846,
            ["梯度更新次数", "累计尝试的控制步数"][j],
            22,
            GREY,
            "mm",
        )
    text(
        g,
        55,
        919,
        "左图为回归求解前的批次损失，各组独立归一化。右图跨动作阶段和重置，短程奖励不能替代闭环成功率。",
        23,
        GREY,
    )
    im.save(root / "curves.png")
    with (root / "curves.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    a = cli.parse_args()
    matrix(a.root)
    curves(a.root)
