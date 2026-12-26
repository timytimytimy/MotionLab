"""Summarize matched training budgets and deterministic checkpoint outcomes."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from squat_view import BG, GOLD, GREY, TEAL, WHITE, text


def plot(root):
    logs = {
        k: [json.loads(l) for l in (root / k / "curve.jsonl").read_text().splitlines()]
        for k in ("base", "progress")
    }
    times = [[r["update"] for r in rows if "update" in r] for rows in logs.values()]
    if times[0] != times[1] or not times[0]:
        raise ValueError("unmatched updates")
    for name in ("165-0", "520-15"):
        with (
            np.load(root / "base" / f"0-{name}.npz") as a,
            np.load(root / "progress" / f"0-{name}.npz") as b,
        ):
            for key in ("qpos", "act", "depth"):
                np.testing.assert_array_equal(a[key], b[key])
    diagnostics = []
    for k, rows in logs.items():
        for row in rows:
            if "update" not in row:
                continue
            if not 0 <= row["kl"] <= 0.02 or not all(
                v > 0 for v in row["change"] + row["grad"]
            ):
                raise ValueError("invalid teacher update")
            diagnostics.append(
                {
                    "arm": k,
                    **{
                        name: row[name]
                        for name in (
                            "update",
                            "kl",
                            "proposed",
                            "log_error",
                            "fraction",
                            "seconds",
                        )
                    },
                    "encoder_delta": row["change"][0],
                    "decoder_delta": row["change"][1],
                }
            )
    with (root / "updates.csv").open("w") as f:
        writer = csv.DictWriter(f, diagnostics[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(diagnostics)
    records = []
    for k, rows in logs.items():
        for r in rows:
            if "eval" in r or "train" in r:
                record = {
                    "reward": k,
                    "mode": "eval" if "eval" in r else "train",
                    "decisions": r.get("eval", r.get("train")),
                    **{
                        s: r[s]
                        for s in (
                            "stance",
                            "goal_mm",
                            "valid",
                            "steps",
                            "clip",
                            "certified",
                            "reason",
                            "return_sum",
                            "peak",
                            "rise",
                            "max_lock",
                            "success",
                            "min_gap_mm",
                            "normal_work_J",
                            "max_inverse_residual",
                        )
                    },
                }
                if "eval" in r:
                    with np.load(root / k / f"{r['eval']}-{r['stance']}.npz") as a:
                        depth = a["depth"]
                        if len(depth) != r["valid"]:
                            raise ValueError("clock")
                        if len(depth) >= 70:
                            record["overshoot_mm_at_700ms"] = float(
                                depth[69] - r["goal_mm"]
                            )
                        cross = np.flatnonzero(depth >= r["goal_mm"])
                        if len(cross):
                            record["cross_ms"] = 10 * (int(cross[0]) + 1)
                            record["rise_after_cross_mm"] = float(
                                max(
                                    0.0,
                                    np.max(
                                        np.maximum.accumulate(depth)[cross[0] :]
                                        - depth[cross[0] :]
                                    ),
                                )
                            )
                records.append(record)
    with (root / "comparison.csv").open("w") as f:
        w = csv.DictWriter(f, records[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    image = Image.new("RGB", (1500, 950), BG)
    d = ImageDraw.Draw(image)
    text(d, 64, 42, "MotionLab   /   肌肉驱动蹲起     ·     PPO 续训", 39)
    text(
        d,
        66,
        109,
        "同一 MuscleMimic 存档    /    每组新增决策数    /    两种站姿",
        24,
        GREY,
    )
    for i, (k, color) in enumerate(zip(logs, [TEAL, GOLD], strict=True)):
        text(d, 1010 + i * 210, 54, ["━   原奖励", "━   渐进奖励"][i], 26, color)

    def panel(x, y, title, data):
        text(d, x, y, title, 25, WHITE)
        vals = [v for series in data.values() for _, v in series]
        a, b = min(vals), max(vals)
        pad = max((b - a) * 0.22, 1.0 if y == 195 else 0.0001)
        a -= pad
        b += pad
        X = lambda n: x + 86 + 510 * n / times[0][-1]
        Y = lambda v: y + 220 - (v - a) * 156 / (b - a)
        for val in np.linspace(a, b, 4):
            h = Y(val)
            d.line((x + 86, h, x + 596, h), fill="#294158", width=2)
            text(
                d,
                x + 76,
                h,
                f"{val:.4f}" if max(abs(a), abs(b)) < 0.1 else f"{val:.2f}",
                17,
                GREY,
                "rm",
            )
        for n in sorted({n for pairs in data.values() for n, v in pairs}):
            text(d, X(n), y + 238, str(n), 18, GREY, "ma")
        for i, ((key, pairs), color) in enumerate(
            zip(data.items(), [TEAL, GOLD], strict=True)
        ):
            points = [(X(n), Y(v)) for n, v in pairs]
            if len(points) > 1:
                d.line(points, fill=color, width=4)
            for u, v in points:
                radius = 8 if not i else 5
                d.ellipse((u - radius, v - radius, u + radius, v + radius), fill=color)

    for i, stance in enumerate(("165-0", "520-15")):
        data = {
            k: [
                (r["decisions"], r["overshoot_mm_at_700ms"])
                for r in records
                if r["reward"] == k
                and r["stance"] == stance
                and "overshoot_mm_at_700ms" in r
            ]
            for k, rows in logs.items()
        }
        panel(
            65 + 710 * i,
            195,
            [
                "窄站距   /   700 ms 时超出目标  mm",
                "宽站距   /   700 ms 时超出目标  mm",
            ][i],
            data,
        )
    for j, (key, title) in enumerate(
        [("return_sum", "训练   /   每决策平均奖励"), ("kl", "更新   /   联合 KL 散度")]
    ):
        data = {}
        for k, rows in logs.items():
            pairs = []
            last = 0
            for r in rows:
                if "update" in r:
                    n = r["update"]
                    samples = [u for u in rows if u.get("train") == last]
                    if sum(u["n"] for u in samples) != n - last:
                        raise ValueError("budget")
                    pairs.append(
                        (
                            n,
                            sum(u[key] for u in samples) / (n - last)
                            if j == 0
                            else r[key],
                        )
                    )
                    last = n
            data[k] = pairs
        panel(65 + 710 * j, 525, title, data)
    text(
        d,
        65,
        862,
        "上排为关闭噪声后的重心下降量减去目标深度，越接近 0 越好。下排两组奖励仅比较自身变化。",
        23,
        GREY,
    )
    image.save(root / "learning.png")


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
