"""Render the actual Web search candidates and the reference-free evaluations."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from explore_replay import frames
from PIL import Image, ImageDraw
from squat_view import BG, BLUE, GOLD, GREY, PINK, TEAL, WHITE, text, video
from whole_body_replay import renderer


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.startswith("{")]


def replay(out, goal, arm):
    model = out / f"{arm}{goal}"
    with np.load(model / "after.npz") as f:
        names = f["names"]
    columns = [
        (f"web{goal}/0-0", "Web 逆解直放", PINK),
        (f"warm{goal}/0-0", "旧策略辅助候选 1", GOLD),
        (f"{arm}{goal}/bc", "状态模仿", TEAL),
        (f"{arm}{goal}/after", "模仿 + PPO", BLUE),
    ]
    label = (
        "旧示范 BC，训练时渐退 Web 奖励" if arm == "fade" else "旧策略辅助搜索后训练"
    )
    with renderer(names) as scene:
        video(
            out / f"{arm}{goal}.mp4",
            frames(
                scene,
                out,
                names,
                columns,
                [(None, f"{goal} mm   ·   {label}", "关噪评估   /   无参考输入")],
                goal,
            ),
        )


def plot(out, arm):
    img = Image.new("RGB", (1450, 920), BG)
    d = ImageDraw.Draw(img)
    text(d, 52, 42, "MotionLab    /    438 路肌肉控制", 36)
    text(d, 1395, 48, "单种子   7     ·     100 Hz", 22, GREY, "ra")
    text(
        d, 52, 103, "Web 逆解与旧示范辅助搜索    /    每组两轮，每轮三条候选", 23, GREY
    )

    def chart(x, y, w, h, title, low, high, series, labels):
        text(d, x, y - 52, title, 24)

        def pos(v):
            return y + h * (high - v) / (high - low)

        for tick in np.linspace(low, high, 5):
            z = pos(tick)
            d.line((x, z, x + w, z), "#32475b", 1)
            text(d, x - 10, z, f"{tick:g}", 15, GREY, "rm")
        for i, s in enumerate(labels):
            text(d, x + w * i / (len(labels) - 1), y + h + 14, str(s), 16, GREY, "ma")
        for j, (name, c, values) in enumerate(series):
            pts = [
                (x + w * i / (len(values) - 1), pos(v)) for i, v in enumerate(values)
            ]
            d.line(pts, c, 4)
            text(d, x + j * 265, y + h + 48, name, 18, c)
            if len(values) <= 16:
                for xx, yy in pts:
                    d.ellipse((xx - 4, yy - 4, xx + 4, yy + 4), fill=c)

    for j, g in enumerate([40, 60]):
        x = 100 + 705 * j
        series = []
        for group, label, color in [
            ("web", "纯 Web", PINK),
            ("warm", "旧策略辅助", GOLD),
        ]:
            results = [r for r in rows(out / f"{group}{g}.log") if "round" in r]
            assert len(results) == 6
            series.append((label, color, [r.get("lock", 0) * 10 for r in results]))
        chart(
            x,
            223,
            550,
            166,
            f"{g} mm    /    连续站稳时长 (ms)",
            0,
            500,
            series,
            range(1, 7),
        )
    data = []
    for g, c in [(40, TEAL), (60, BLUE)]:
        arr = np.loadtxt(out / f"{arm}{g}/training.csv", skiprows=1, delimiter=",")
        assert len(arr) == 160
        data.append((f"{g} mm", c, arr))
    chart(
        100,
        567,
        550,
        180,
        "PPO 采样重心下降 (mm)",
        -20,
        max(80, 20 * np.ceil(max(a[:, 0].max() for _, _, a in data) / 20)),
        [(n, c, a[:, 0]) for n, c, a in data],
        [1, 40, 80, 120, 160],
    )
    rewards = [(n, c, a[:, 1].reshape(-1, 10).mean(1)) for n, c, a in data]
    chart(
        805,
        567,
        550,
        180,
        "PPO 每 10 步平均奖励",
        min(0, np.floor(min(min(a) for _, _, a in rewards))),
        max(2, np.ceil(max(max(a) for _, _, a in rewards))),
        rewards,
        [10, 60, 110, 160],
    )
    caption = (
        "旧示范 BC 后前 80 步渐退 Web 模仿奖励"
        if arm == "fade"
        else "旧策略辅助示范 BC 后不使用动作参考"
    )
    text(
        d,
        52,
        855,
        caption + "。每 80 步更新一次。采样含噪，跌倒和重置不能计为蹲起。",
        21,
        GREY,
    )
    img.save(out / f"{arm}-curves.png")


def tracking(out):
    """Separate reference lag from task completion and on-policy reward."""
    image = Image.new("RGB", (1450, 900), BG)
    d = ImageDraw.Draw(image)
    text(d, 60, 42, "MotionLab    /    无参考闭环评估", 36)
    text(d, 1390, 45, "旧示范 BC    ·    Web 奖励逐步撤除", 22, GREY, "ra")
    text(
        d,
        60,
        110,
        "同一起点关噪复验    /    正值为下降，负值为上升。仅展示前 1.5 秒。",
        22,
        GREY,
    )
    for j, goal in enumerate([40, 60]):
        x = 95 + 700 * j
        text(d, x, 191, f"{goal} mm   /   重心下降 (mm)", 24)

        def y(v):
            return 244 + (120 - v) * 2.35

        for v in range(-20, 121, 20):
            d.line((x, y(v), x + 580, y(v)), "#34475b", 1)
            text(d, x - 12, y(v), str(v), 16, GREY, "rm")
        for i in range(4):
            text(d, x + 580 * i / 3, 590, f"{i * 0.5:g} s", 17, GREY, "ma")
        for k, (label, path, c) in enumerate(
            [
                ("Web 参考", out / f"native/native-35-{goal}.npz", GREY),
                ("逆解直放", out / f"web{goal}/0-0.npz", PINK),
                ("PPO 160 步", out / f"fade{goal}/after.npz", TEAL),
            ]
        ):
            with np.load(path) as f:
                depth = (
                    (f["com"][0, 2] - f["com"][:, 2]) * 1000
                    if k == 0
                    else np.r_[0, f["depth"]]
                )
            points = [(x + t * 580 / 150, y(v)) for t, v in enumerate(depth[:151])]
            d.line(points, c, width=4)
            text(d, x + k * 190, 630, label, 20, c)
        logs = {r["stage"]: r for r in rows(out / f"fade{goal}.log")}
        for k, (label, key) in enumerate(
            [("BC", "bc"), ("80 步", "midpoint"), ("160 步", "after")]
        ):
            r = logs[key]
            text(d, x + k * 190, 700, label, 19, GREY)
            text(d, x + k * 190, 740, f"{r['peak']:.2f} mm", 26, WHITE)
            text(
                d,
                x + k * 190,
                784,
                "恢复站稳" if r["success"] else "未通过",
                19,
                TEAL if r["success"] else PINK,
            )
    text(
        d,
        60,
        844,
        "表内为各检查点整段最大下降。两种目标分别训练。每格一次，不能据此推断跨起点成功率。",
        20,
        GREY,
    )
    image.save(out / "tracking.png")


def table(out):
    data = []
    for g in [40, 60]:
        for arm in ["web", "warm"]:
            for r in rows(out / f"{arm}{g}.log"):
                if "round" in r:
                    data.append(dict(goal_mm=g, arm=arm, stage="candidate", **r))
                if "selected" in r:
                    data.append(dict(goal_mm=g, arm=arm, stage="replay", **r))
        for arm in ["base", "fade", "warm", "web"]:
            log = out / (
                f"{arm}{g}" + ("-train" if arm in ("warm", "web") else "") + ".log"
            )
            if log.exists():
                for r in rows(log):
                    if r["stage"] in ["bc", "after", "ppo", "midpoint"]:
                        data.append(
                            dict(
                                goal_mm=g,
                                arm=arm,
                                **{
                                    k: v
                                    for k, v in r.items()
                                    if k not in ("grad", "change", "seconds")
                                },
                            )
                        )
    with (out / "results.csv").open("w") as f:
        w = csv.DictWriter(
            f, dict.fromkeys(k for row in data for k in row), lineterminator="\n"
        )
        w.writeheader()
        w.writerows(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--arm", choices=["warm", "fade"], default="fade")
    parser.add_argument("--video", type=int, choices=[40, 60])
    args = parser.parse_args()
    if args.video:
        replay(args.out, args.video, args.arm)
    else:
        tracking(args.out)
        table(args.out)
        plot(args.out, args.arm)
