"""Generate matched sampling results, training curves and deterministic replays."""

import json
import sys
from pathlib import Path

import numpy as np
from explore_replay import frames
from explore_report import write
from PIL import Image, ImageDraw
from squat_sampling import score
from squat_view import BG, BLUE, GOLD, GREY, PINK, TEAL, WHITE, text, video
from whole_body_replay import renderer

GROUPS = [
    ("A", "A   站立起点", TEAL),
    ("B", "B   分阶段起点", BLUE),
    ("C", "C   加运动潜变量", GOLD),
    ("D", "D   加自适应采样", PINK),
]
CASES = [
    ("eval-0", "01   站立起点   /   关噪评估", "40 mm 目标"),
    ("eval-50", "02   下降中接手   /   关噪评估", "初始下降 61.7 mm"),
]


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def trajectory(out, logs):
    canvas = Image.new("RGB", (1600, 1030), BG)
    d = ImageDraw.Draw(canvas)
    text(d, 48, 34, "MotionLab     /     分阶段采样与运动潜变量", 40)
    text(
        d,
        48,
        105,
        "每组 1,024 次控制决策   ·   单种子   ·   下图关噪评估保留真人参考",
        25,
        GREY,
    )
    for i, (_, name, color) in enumerate(GROUPS):
        text(d, 68 + i * 380, 177, name, 26, color)
    for j, title in enumerate(
        ["训练  /  每 64 步平均奖励", "关噪  /  从站立开始", "关噪  /  下降中接手"]
    ):
        y = 265 + j * 245
        text(d, 48, y, title, 25)
        text(d, 48, y + 56, ("奖励" if not j else "重心下降 mm"), 22, GREY)
        series = []
        for key, _, color in GROUPS:
            if j:
                a = np.load(out / key / (CASES[j - 1][0] + ".npz"))
                values = np.r_[a["start_depth"], a["depth"]]
            else:
                values = np.array(
                    [r["mean_reward"] for r in logs[key] if "decisions" in r]
                )
            series.append((color, values))
        if j:
            with np.load(out.parent / "pre/A" / (CASES[j - 1][0] + ".npz")) as a:
                series.insert(0, (GREY, np.r_[a["start_depth"], a["depth"]]))
        lo = min(0, min(min(v) for _, v in series))
        hi = max(max(v) for _, v in series)
        n = max(len(v) for _, v in series) - 1

        def xy(k, val, n=n, j=j, hi=hi, lo=lo, y=y):
            return 535 + 990 * k / n, y + 155 * (
                (val - lo if j else hi - val) / (hi - lo)
            )

        for val in [0, 40, round(hi)] if j else [lo, 0, hi]:
            x, b = xy(0, val)
            d.line((x, b, 1525, b), fill=(44, 63, 82), width=2)
            text(d, 510, b, f"{val:.0f}" if j else f"{val:.2f}", 18, GREY, "rm")
        for color, values in series:
            points = [xy(k, val) for k, val in enumerate(values)]
            d.line(points, fill=color, width=3)
            for x, b in points[-1:] if j else points:
                d.ellipse((x - 4, b - 4, x + 4, b + 4), fill=color)
        for k in (0, n // 2, n):
            text(
                d,
                xy(k, 0)[0],
                y + 170,
                f"{10 * k} ms" if j else f"{64 * (k + 1)} 步",
                19,
                GREY,
                "ma",
            )
    text(
        d,
        48,
        976,
        "灰线为训练前。曲线终点为回合结束。训练起点不同，奖励仅用于观察组内波动。",
        23,
        WHITE,
    )
    canvas.save(out / "sampling.png")


def check_trace(path, row):
    with np.load(path) as recording:
        args = [recording[k] for k in ("depth", "speed", "support")]
        if (
            any(len(x) != row["n"] for x in args)
            or str(recording["reason"]) != row["reason"]
        ):
            raise ValueError(path)
        certain = score(*args, threshold=40)
        if score(*args) != {k: row[k] for k in ("brake", "reversal", "rise")}:
            raise ValueError("inconsistent episode")
        row.update(reversal40=bool(certain["reversal"]), rise40=float(certain["rise"]))


def report(out):
    logs = {k: read(out / f"{k}.log") for k, _, _ in GROUPS}
    episodes = []
    updates = []
    summary = []
    for k, rows in logs.items():
        u = [r for r in rows if "decisions" in r]
        train = [r for r in rows if "train" in r or "partial" in r]
        tests = [r for r in rows if "evaluation" in r]
        if sum(r["n"] for r in train) != 1024 or len(u) != 16 or len(tests) != 2:
            raise ValueError(f"incomplete {k}")
        if [r["evaluation"] for r in tests] != [0, 50]:
            raise ValueError("different evaluation starts")
        for i, r in enumerate(train, 1):
            check_trace(out / k / f"train-{i}.npz", r)
        for r in tests:
            check_trace(out / k / f"eval-{r['start']}.npz", r)
        episodes.extend(train + tests)
        updates.extend(
            [
                {
                    key: r[key]
                    for key in (
                        "arm",
                        "decisions",
                        "mean_reward",
                        "continued",
                        "log_error",
                        "proposed",
                        "fraction",
                        "kl",
                        "seconds",
                    )
                }
                for r in u
            ]
        )
        summary.append(
            {
                "arm": k,
                "seconds": round(u[-1]["seconds"], 2),
                "brakes": sum(r["brake"] for r in train),
                "reversals": sum(r["reversal"] for r in train),
                "reversals40": sum(r["reversal40"] for r in train),
                "successes": sum(r["success"] for r in train),
                "falls": sum(r["reason"] == "fall" for r in train),
                "standing_ms": tests[0]["n"] * 10,
                "standing_rise": round(tests[0]["rise"], 2),
                "resumed_ms": tests[1]["n"] * 10,
                "resumed_rise": round(tests[1]["rise"], 2),
            }
        )
    pre = [r for r in read(out.parent / "pre.log") if "evaluation" in r]
    if [r["evaluation"] for r in pre] != [0, 50]:
        raise ValueError("missing pretraining evaluation")
    for r in pre:
        r["arm"] = "pre"
        check_trace(out.parent / "pre/A" / f"eval-{r['start']}.npz", r)
    episodes.extend(pre)
    for name, data in [
        ("episodes", episodes),
        ("updates", updates),
        ("summary", summary),
    ]:
        write(out / f"sampling-{name}.csv", data)
    trajectory(out, logs)
    with np.load(out / "A/eval-0.npz") as a:
        names = a["names"]
    with renderer(names) as scene:
        video(out / "sampling.mp4", frames(scene, out, names, GROUPS, CASES))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
