"""Matched checkpoint summaries. Keep incomplete arms visible without imputing scores."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from squat_view import BG, BLUE, GOLD, GREY, PINK, TEAL, WHITE, text

LABELS = {
    "prior": "原幅度 0.091%",
    "i005": "独立 0.5%",
    "i01": "独立 1%",
    "i03": "独立 3%",
    "i05": "独立 5%",
    "t50": "连续 50 ms",
    "t100": "连续 100 ms",
    "t200": "连续 200 ms",
    "s32": "协同 32 维",
    "s64": "协同 64 维",
    "s128": "协同 128 维",
    "both": "连续 100 ms + 64 维",
}


def metrics(path):
    with np.load(path) as a:
        d = a["depth"]
        if len(d) != len(a["qpos"]) - 1:
            raise ValueError("clock")
        idx = np.flatnonzero(d >= 40)
        rise = (
            float(np.max(np.maximum.accumulate(d[idx[0] :]) - d[idx[0] :]))
            if len(idx)
            else None
        )
        return (
            round(float(d[69]), 3) if len(d) >= 70 else None,
            round(rise, 4) if rise is not None else None,
            len(d) * 10,
            str(a["reason"]),
        )


def write(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(
            f, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
        )
        w.writeheader()
        w.writerows(rows)


def report(root):
    rows = []
    updates = []
    initial = metrics(root.parent / "c3full/progress/800-165-0.npz")[0]
    for arm, label in LABELS.items():
        folder = root / arm
        events = list(map(json.loads, (folder / "log.jsonl").read_text().splitlines()))
        initial_row = events[0]
        row = {
            "arm": arm,
            "label": label,
            "initial_sigma": initial_row["sigma"],
            "ms": initial_row["ms"],
            "rank": initial_row["rank"],
            "updates": 0,
        }
        for event in events:
            if "update" in event:
                n = event["update"]
                batch = [e for e in events if e.get("train") == n // 100 - 1]
                if (
                    sum(e["valid"] for e in batch) != 100
                    or not all(e["certified"] for e in batch)
                    or not 0 <= event["kl"] <= 0.02
                ):
                    raise ValueError(arm)
                row["updates"] += 1
                updates.append(
                    {
                        "arm": arm,
                        "decisions": n,
                        "reward_per_step": sum(e["return_sum"] for e in batch) / 100,
                        **{
                            k: event[k]
                            for k in [
                                "kl",
                                "proposed",
                                "fraction",
                                "offset_max",
                                "changed",
                                "sigma_channels",
                                "mix_change",
                                "log_error",
                            ]
                        },
                    }
                )
                if n == 200:
                    row["scale_changes_200"] = event["sigma_channels"]
            if event.get("eval") == 200:
                if not event["certified"]:
                    continue
                (
                    row["clean_700_mm"],
                    row["return_mm"],
                    row["duration_ms"],
                    row["outcome"],
                ) = metrics(folder / "eval-2.npz")
                row["success"] = event["success"]
        if (folder / "train-0-0.npz").exists():
            (
                row["noisy_700_mm"],
                row["noisy_return_mm"],
                row["noisy_duration_ms"],
                row["noisy_outcome"],
            ) = metrics(folder / "train-0-0.npz")
        rows.append(row)
    write(root / "comparison.csv", rows)
    write(root / "updates.csv", updates)
    im = Image.new("RGB", (1580, 1060), BG)
    d = ImageDraw.Draw(im)
    text(d, 58, 38, "MotionLab    /    探索动作与学习效果", 38)
    text(
        d,
        60,
        111,
        "重心下降量  ·  700 ms 时刻  /  目标 40 mm  /  只统计有共同检查点的组",
        23,
        GREY,
    )
    text(d, 58, 194, "首次带噪采样    ·    28 cm 站距", 26)
    text(d, 824, 194, "关噪评估    ·    16.5 cm 站距", 26)
    series = [
        r for r in rows if "clean_700_mm" in r and r.get("noisy_700_mm") is not None
    ]
    for j, r in enumerate(series):
        arm = r["arm"]
        c = (
            GOLD
            if arm.startswith("t")
            else BLUE
            if arm.startswith("s")
            else PINK
            if arm == "both"
            else TEAL
        )
        y = 275 + j * 59
        text(d, 56, y, r["label"], 20, WHITE, "lm")
        x = 300
        v = r["noisy_700_mm"]
        d.rounded_rectangle((x, y - 8, x + v * 2.15, y + 8), 6, fill=c)
        text(d, x + v * 2.15 + 10, y, f"{v:.1f}", 19, c, "lm")
        for f, b in [(0, initial), (1, r["clean_700_mm"])]:
            x = 916 + f * 345
            yy = 585 - (b - 149) * 63
            if f:
                d.line((916, 585 - (initial - 149) * 63, x, yy), fill=c, width=3)
            d.ellipse((x - 5, yy - 5, x + 5, yy + 5), fill=c)
        text(d, 1320, y, r["label"] + f"   {b:.2f}", 17, c, "lm")
    for b in (145, 147, 149, 151, 153):
        yy = 585 - (b - 149) * 63
        text(d, 884, yy, str(b), 18, GREY, "rm")
        d.line((895, yy, 1285, yy), fill="#35516b")
    text(d, 916, 891, "0", 20, GREY, "ma")
    text(d, 1261, 891, "200 次决策", 20, GREY, "ma")
    text(
        d,
        55,
        921,
        "左图比较相同初始策略在不同噪声下的动作。右图比较同一评估站姿的训练前后变化，纵轴局部放大。",
        22,
    )
    text(
        d,
        55,
        976,
        "同组两图的站姿不同。回升与完成情况见对照表，下降距离本身不代表成功。",
        21,
        GREY,
    )
    im.save(root / "learning.png")
    extended = [arm for arm in LABELS if (root / arm / "eval-4.npz").exists()]
    if len(extended) != 2:
        return
    chart = Image.new("RGB", (1520, 770), BG)
    d = ImageDraw.Draw(chart)
    text(d, 54, 40, "继续训练到 400 次决策的两组", 36)
    text(
        d, 56, 109, "单种子  ·  每 100 次决策更新一次  ·  同一奖励和初始权重", 24, GREY
    )
    colors = [TEAL, GOLD]
    for i, arm in enumerate(extended):
        text(d, 1000 + 240 * i, 55, LABELS[arm], 23, colors[i])
    points = []
    for arm in extended:
        for n in (0, 200, 400):
            path = (
                root / arm / f"eval-{n // 100}.npz"
                if n
                else root.parent / "c3full/progress/800-165-0.npz"
            )
            depth, rise, t, status = metrics(path)
            points.append(
                {
                    "arm": arm,
                    "decisions": n,
                    "depth700": depth,
                    "rise": rise,
                    "ms": t,
                    "status": status,
                }
            )
    write(root / "extended.csv", points)
    for j, (key, label) in enumerate(
        [
            ("reward_per_step", "训练    /    每次决策平均奖励"),
            ("depth700", "关噪评估    /    700 ms 重心下降量（mm）"),
        ]
    ):
        x = 55 + 734 * j
        text(d, x, 197, label, 24)
        series = [
            [
                (r["decisions"], r[key])
                for r in (updates if not j else points)
                if r["arm"] == a
            ]
            for a in extended
        ]
        vals = [v for seq in series for _, v in seq]
        low, high = min(vals), max(vals)
        pad = (high - low) * 0.14 + 0.001
        low -= pad
        high += pad

        def height(v, low=low, high=high):
            return 560 - 270 * (v - low) / (high - low)

        for v in np.linspace(low, high, 5):
            y = height(v)
            text(d, x + 86, y, f"{v:.3f}" if not j else f"{v:.1f}", 18, GREY, "rm")
            d.line((x + 100, y, x + 632, y), fill="#294158", width=2)
        for color, seq in zip(colors, series, strict=True):
            coords = [
                (x + 100 + 532 * i / (len(seq) - 1), height(v))
                for i, (_, v) in enumerate(seq)
            ]
            d.line(coords, fill=color, width=4)
            for (u, v), (n, _) in zip(coords, seq, strict=True):
                d.ellipse((u - 6, v - 6, u + 6, v + 6), fill=color)
                text(d, u, 585, str(n), 19, GREY, "ma")
    text(
        d,
        52,
        677,
        "横轴为新增决策数。训练站距交替为 28 和 40 cm，评估固定为 16.5 cm。目标下降 40 mm。",
        23,
        GREY,
    )
    chart.save(root / "curve.png")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
