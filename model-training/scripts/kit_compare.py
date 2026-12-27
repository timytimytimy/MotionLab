"""Compare deterministic native rollouts and PPO reward curves across matched runs."""

import argparse
import csv
import ctypes as ct
import json
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from kit_squat import mj, model
from kit_student import act
from PIL import Image, ImageDraw
from squat_view import BG, BLUE, GOLD, GREY, PINK, TEAL, WHITE, Scene, text, video

LABELS = ["A    原版直接训练", "B    保留反馈，学习修正", "C    先蒸馏再训练"]
COLORS = [GOLD, TEAL, BLUE]


def logs(folder):
    return [
        json.loads(line) for line in (folder / "learn.jsonl").read_text().splitlines()
    ]


def matched(root, seed):
    dirs = [root / f"{key}-{seed}" for key in "ABC"]
    history = [logs(p) for p in dirs]
    if len({tuple(x["steps"] for x in h) for h in history}) != 1:
        raise ValueError("unequal budgets")
    return dirs, history


def diagnose(run, base):
    """Find the first loss of support or displacement violation. Include no invalid frames."""
    h = run["metrics"]
    loads = run["loads"]
    bad = (
        (loads[:, :, :2].min(axis=(1, 2)) <= 0)
        | (loads[:, :, 2].max(1) >= 1)
        | (h[:, 3] >= 30)
        | (abs(h[:, :2]).max(1) >= 30)
    )
    valid = int(bad.argmax()) if bad.any() else len(h)
    correction = ""
    if base is not None:
        period = int(base["period"])
        u0 = np.stack(
            [
                act(base, x, (j % period) / period)
                for j, x in enumerate(run["states"][:-1])
            ]
        )
        correction = round(float(np.sqrt(np.mean(np.square(u0 - run["u"])))), 8)
    return valid, round(float(h[:valid, 2].max(initial=0)), 4), correction


def table(root, seeds, out):
    with out.open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "group",
                "seed",
                "rl_steps",
                "ppo_epochs",
                "training_sec",
                "training_failures",
                "solver_rejected",
                "eval_steps",
                "passes160",
                "passes200",
                "peak_first_mm",
                "max_foot_mm",
                "last_delta_z_mm",
                "supported_prefix_steps",
                "supported_peak_mm",
                "B_residual_rms",
            ]
        )
        for seed in seeds:
            dirs, history = matched(root, seed)
            for path, curve in zip(dirs, history, strict=True):
                r = json.loads((path / "end.json").read_text())
                cycles = r["200"]
                base = (
                    dict(np.load(root.parent / "final160/policy.npz"))
                    if path.name.startswith("B-")
                    else None
                )
                diag = diagnose(dict(np.load(path / "end.npz")), base)
                w.writerow(
                    [
                        path.name.split("-")[0],
                        seed,
                        curve[-1]["steps"],
                        sum(s["epochs"] for s in curve),
                        round(curve[-1]["seconds"], 3),
                        curve[-1]["falls"],
                        curve[-1].get("rejected", 0),
                        sum(row["frames"] for row in cycles),
                        *[sum(x["passed"] for x in r[k]) for k in ("160", "200")],
                        round(cycles[0]["depth_mm"], 4),
                        round(max(x["foot_mm"] for x in cycles), 4),
                        round(cycles[-1]["end_mm"], 4),
                        *diag,
                    ]
                )


def draw_curves(root, seed, out):
    dirs, history = matched(root, seed)
    frame = Image.new("RGB", (1600, 975), BG)
    g = ImageDraw.Draw(frame)
    text(g, 62, 44, "MotionLab   /   200 mm 挑战", 41)
    text(
        g,
        64,
        111,
        f"每组 {history[0][-1]['steps']:,} 个控制步    ·    随机种子 {seed}    ·    同一原版 354 路人体",
        25,
        GREY,
    )
    for k, label in enumerate(LABELS):
        text(g, 125 + 490 * k, 178, label, 27, COLORS[k])
    traces = [np.load(p / "end.npz")["metrics"][:, 2] for p in dirs]
    for j, (title, subtitle, lo, hi, xmax) in enumerate(
        [
            (
                "训练中的平均每步奖励",
                "按累计样本计算，包含探索噪声",
                -2,
                1,
                history[0][-1]["steps"],
            ),
            ("训练后重心下降量   /   mm", "关噪实测，曲线在失稳时终止", -40, 220, 7.83),
        ]
    ):
        y = 252 + 335 * j
        text(g, 70, y, title, 28)
        text(g, 1530, y, subtitle, 23, GREY, "ra")

        def xy(x, v, xmax=xmax, y=y, lo=lo, hi=hi):
            return (156 + 1368 * x / xmax, y + 244 - (v - lo) * 176 / (hi - lo))

        for value in [-2, -1, 0, 1] if not j else [0, 80, 160, 200]:
            col = "#815338" if j and value == 200 else "#2a4153"
            a, b = xy(0, value)
            g.line((a, b, 1524, b), fill=col, width=2)
            text(g, a - 16, b, str(value), 21, GREY, "rm")
        for value in np.linspace(0, xmax, 5 if not j else 4):
            a, b = xy(value, lo)
            text(
                g, a, b + 15, f"{value:.2f} s" if j else f"{value:,.0f}", 21, GREY, "ma"
            )
        for k, h in enumerate(history):
            if j:
                points = [xy((i + 1) * 0.01, v) for i, v in enumerate(traces[k])]
            else:
                points = [
                    xy(e["steps"], v)
                    for e, v in zip(
                        h,
                        np.cumsum([t["mean_reward"] for t in h])
                        / np.arange(1, len(h) + 1),
                        strict=True,
                    )
                ]
            g.line(points, fill=COLORS[k], width=4)
            a, b = points[-1]
            g.ellipse((a - 6, b - 6, a + 6, b + 6), fill=COLORS[k])
    text(
        g,
        64,
        916,
        "重心下降须同时满足双足支撑、原地回站和稳定停留条件，才计为一次成功。",
        22,
        GREY,
    )
    frame.save(out)


def movie(root, seed, out):
    dirs, history = matched(root, seed)
    runs = [dict(np.load(p / "end.npz")) for p in dirs]

    def frames(scene):
        last = [None] * 3
        total = max(len(r["u"]) for r in runs)
        for i in [*range(0, total, 4), total]:
            image = Image.new("RGB", (1600, 1000), BG)
            g = ImageDraw.Draw(image)
            text(g, 45, 35, "原版 354 路   /   训练后连续蹲起", 40)
            text(
                g,
                1550,
                47,
                f"{history[0][-1]['steps']:,} 步 PPO   ·   种子 {seed}   ·   {i / 100:.2f} s",
                26,
                GREY,
                "ra",
            )
            for k, r in enumerate(runs):
                end = len(r["u"])
                idx = min(end, i)
                x = 18 + k * 522
                if i <= end or last[k] is None or i - 4 < end:
                    state = r["states"][idx]
                    scene.d.qpos[:] = state[: scene.m.nq]
                    mj.mj_forward(scene.m, scene.d)
                    last[k] = scene.render(
                        scene.d.qpos.copy(),
                        state[-354:],
                        scene.d.subtree_com[1].copy(),
                        [],
                        18,
                    )
                image.paste(last[k], (x, 164))
                text(g, x + 259, 133, LABELS[k], 27, COLORS[k], "mm")
                if i >= end and end < 3 * int(r["period"]):
                    msg = f"{end / 100:.2f} s 失稳，保留末帧"
                    color = PINK
                else:
                    z = 0.0 if idx == 0 else r["metrics"][idx - 1, 2]
                    msg = f"重心下降 {z:.1f} mm"
                    color = WHITE
                text(g, x + 259, 850, msg, 25, color, "mm")
            text(
                g,
                800,
                940,
                "目标 200 mm    ·    关掉探索噪声    ·    同步回放    ·    每组只初始化一次",
                25,
                GREY,
                "mm",
            )
            yield image

    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "render.so"
        subprocess.run(
            [
                "cc",
                "-O3",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("squat_raster.c")),
                "-o",
                str(lib),
                "-lm",
            ],
            check=True,
        )
        m = model()
        scene = Scene(
            SimpleNamespace(m=m, d=mj.MjData(m)),
            ct.CDLL(str(lib)),
            [m.actuator(i).name for i in range(m.nu)],
        )
        scene.size = (518, 650)
        scene.origin = np.array([248.0, 572.0, 0.0])
        scene.scale = 320
        video(out, frames(scene))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7])
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    table(args.root, args.seeds, args.root / "results.csv")
    draw_curves(args.root, args.seeds[0], args.root / "curves.png")
    if args.video:
        movie(args.root, args.seeds[0], args.root / "compare.mp4")
