"""Compare actual continuous native traces, keeping reference motion separate."""

import argparse
import csv
import ctypes as ct
import json
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from kit_compare import diagnose
from kit_squat import mj, model
from kit_student import score
from PIL import Image, ImageDraw
from squat_view import BG, BLUE, GOLD, GREY, PINK, TEAL, WHITE, Scene, text, video
from super_squat_phases import QUOTAS, ROLES


def table(cases, out):
    with out.open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "group",
                "depth_mm",
                "steps",
                "passes_of_three",
                "supported_prefix_steps",
                "supported_drop_mm",
                "foot_100ms_mm",
                "max_foot_mm",
                "peak_drop_mm",
                "end_drop_mm",
            ]
        )
        for name, folder in cases:
            for path in sorted(folder.glob("[0-9]*.npz")):
                with np.load(path) as z:
                    r = dict(z)
                n, v, _ = diagnose(r, None)
                h = r["metrics"]
                w.writerow(
                    [
                        name,
                        path.stem,
                        len(h),
                        sum(row["passed"] for row in score(r, int(path.stem))),
                        n,
                        v,
                        *np.round(
                            [h[:10, 3].max(), h[:, 3].max(), h[:, 2].max(), h[-1, 2]], 2
                        ),
                    ]
                )


def check_resets(root):
    data = json.loads((root / "phases/transfer.json").read_text())
    if data["roles"] != list(ROLES):
        raise ValueError("role order")
    worlds = np.asarray(data["world_roles"])
    expected = np.array(QUOTAS) * (len(worlds) // sum(QUOTAS))
    np.testing.assert_array_equal(np.bincount(worlds), expected)
    reset = np.array(data["reset_world_role"])
    np.testing.assert_array_equal(worlds[reset[:, 0]], reset[:, 1])
    with (root / "starts.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["world", "phase", "clip", "start_frame", "fraction"])
        for (env, role), (clip, frame) in zip(reset, data["starts"], strict=True):
            name = data["names"][clip]
            with np.load(root / "set4" / (name + ".npz")) as z:
                height = z["qpos"][:, 2]
                fraction = (height[0] - height[frame]) / (height[0] - height.min())
            w.writerow([env, ROLES[role], name, frame, round(fraction, 5)])


def segments(cases, out):
    with out.open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "group",
                "phase",
                "depth_mm",
                "start_frame",
                "steps",
                "supported_steps",
                "return_stable",
                "initial_drop_mm",
                "peak_drop_mm",
                "end_drop_mm",
                "max_foot_mm",
            ]
        )
        for label, d in cases:
            for phase in ("descent", "braking", "bottom", "ascent"):
                folder = d.parent / phase / d.name
                results = json.loads((folder / "results.json").read_text())
                for depth, rows in results.items():
                    row = rows[0]
                    with np.load(folder / f"{depth}.npz") as z:
                        h = z["metrics"]
                        valid, _, _ = diagnose(z, None)
                        initial = row["remaining_mm"] - h[-1, 2]
                        w.writerow(
                            [
                                label,
                                phase,
                                depth,
                                row.get("start_frame", 261 - int(z["period"])),
                                len(h),
                                valid,
                                row["recovered"],
                                *np.round(
                                    [
                                        initial,
                                        initial + h[:, 2].max(),
                                        row["remaining_mm"],
                                        row["foot_mm"],
                                    ],
                                    2,
                                ),
                            ]
                        )


BASE_LABELS = [("A    原版困难阶段采样", TEAL), ("B    五阶段分层采样", GOLD)]
WINDOW_LABELS = [("80 ms", TEAL), ("160 ms", GOLD), ("320 ms", PINK)]


def curves(paths, out, labels=BASE_LABELS):
    frame = Image.new("RGB", (1600, 1000), BG)
    g = ImageDraw.Draw(frame)
    text(g, 70, 52, "原版 354 路     /     全身跟踪训练", 41)
    text(
        g,
        72,
        121,
        "每组 20 个并行人体    ·    随机种子 7    ·    16 轮世界模型预热，再联合训练 48 轮",
        24,
        GREY,
    )
    for j, (label, col) in enumerate(labels):
        text(g, 78 + j * 492, 185, label, 28, col)
    limit = 0.16 if labels == WINDOW_LABELS else 1.0
    data = []
    for p in paths:
        with (p / "train_log.csv").open() as f:
            rows = list(csv.DictReader(f))
        report = json.loads((p / "transfer.json").read_text())
        probes = [
            (0, report["before"]),
            *((int(k), v) for k, v in report["probes"].items()),
        ]
        data.append(
            [[(t, r[key]) for t, r in probes] for key in ["site_mm", "contact_mae_N"]]
            + [
                [(int(r["iteration"]), float(r[key])) for r in rows]
                for key in ["sim_rew", "imag_rew"]
            ]
        )
    for j, (label, top) in enumerate(
        [
            ("80 ms 后身体位置误差   /   mm", 40),
            ("足部接触信号平均绝对误差   /   N", 160),
            ("真实仿真采样奖励   /   每步", limit),
            ("世界模型想象奖励   /   每步", limit),
        ]
    ):
        x = 137 + j % 2 * 754
        y = 306 + j // 2 * 342
        text(g, x - 60, y - 56, label, 26)
        for t in range(0, 65, 16):
            a = x + t * 9.7
            g.line((a, y, a, y + 208), fill="#21394a", width=2)
            text(g, a, y + 224, str(t), 20, GREY, "ma")
        for i in range(5):
            b = y + 208 - i * 52
            g.line((x, b, x + 621, b), fill="#304758", width=2)
            text(g, x - 15, b, f"{i * top / 4:g}", 20, GREY, "rm")
        for series, col in zip(data, [v for _, v in labels], strict=True):
            pts = [
                (x + t * 9.7, y + 208 - v * 208 / top)
                for t, v in series[j]
                if j != 3 or t > 16
            ]
            g.line(pts, fill=col, width=4)
            for a, b in pts:
                g.ellipse((a - 4, b - 4, a + 4, b + 4), fill=col)
    text(
        g,
        75,
        930,
        "横轴为训练轮次。上排使用同一批 20 个固定起点和动作序列。下排奖励不能代替连续蹲起验收。",
        23,
        GREY,
    )
    frame.save(out)


def movie(ref, paths, out, labels=BASE_LABELS):
    if len(labels) != len(paths):
        raise ValueError("missing label")
    width = 1560 // (len(paths) + 1)
    mid = width // 2
    m = model()
    with np.load(ref) as z:
        q = z["qpos"]
        period = int(z["period"])
        depth = int(z["depth_mm"])

    def segment(scene, bottom):
        start = int(q[:period, 2].argmin()) if bottom else 0
        folders = [p.parent / "bottom" / p.name for p in paths] if bottom else paths
        runs = [dict(np.load(p / f"{depth}.npz")) for p in folders]
        limit = period - start if bottom else 3 * period
        duration = min(limit, max([period - start] + [len(r["u"]) for r in runs]))
        label = "底部起身单测" if bottom else "站立起步"

        cache = [None] * (len(paths) + 1)
        for i in range(0, duration + 1, 2):
            frame = Image.new("RGB", (1600, 1000), BG)
            g = ImageDraw.Draw(frame)
            text(g, 52, 37, f"原版 354 路    /    {depth} mm {label}", 40)
            text(g, 1540, 51, f"{i / 100:.2f} s     ·     0.5 倍速", 25, GREY, "ra")
            for k, (title, color) in enumerate([("Web 运动学目标", BLUE), *labels]):
                x = 20 + k * width
                text(g, x + mid, 130, title, 27, color, "mm")
                if k == 0:
                    pose, act = q[start + i], np.zeros(354)
                    stop = False
                else:
                    run = runs[k - 1]
                    end = len(run["u"])
                    idx = min(i, end)
                    state = run["states"][idx]
                    pose, act = state[: m.nq], state[-354:]
                    stop = i >= end and end < limit
                if not stop or cache[k] is None or i - 4 < end:
                    scene.d.qpos[:] = pose
                    mj.mj_forward(m, scene.d)
                    com = scene.d.subtree_com[1].copy()
                    if not k and not i:
                        z0 = com[2]
                    cache[k] = scene.render(pose, act, com, [], 24)
                frame.paste(cache[k], (x, 159))
                if not k:
                    msg = (
                        f"目标上升 {(com[2] - z0) * 1000:.1f} mm"
                        if bottom
                        else f"目标下降 {(z0 - com[2]) * 1000:.1f} mm"
                    )
                elif stop:
                    msg = f"{end / 100:.2f} s 失稳，停在末帧"
                else:
                    mm = run["metrics"][idx - 1, 2] if idx else 0.0
                    msg = (
                        f"实际上升 {-mm:.1f} mm" if bottom else f"实际下降 {mm:.1f} mm"
                    )
                text(g, x + mid, 851, msg, 25, PINK if stop else WHITE, "mm")
            text(
                g,
                800,
                936,
                "左侧仅为参考。其余为真实肌肉驱动，同步播放，每段只初始化一次。",
                25,
                GREY,
                "mm",
            )
            if i == 92 and not bottom:
                frame.save(out.with_suffix(".png"))
            yield frame

    def frames(scene):
        yield from segment(scene, False)
        yield from segment(scene, True)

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
        scene = Scene(
            SimpleNamespace(m=m, d=mj.MjData(m)),
            ct.CDLL(str(lib)),
            [m.actuator(i).name for i in range(m.nu)],
        )
        scene.size = (width - 2, 650)
        scene.origin = np.array(
            [float(mid - (35 if len(paths) == 3 else 12)), 572.0, 0.0]
        )
        scene.scale = 265 if len(paths) == 3 else 320
        video(out, frames(scene))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--depth", type=int, default=400)
    cli.add_argument("--windows", action="store_true")
    a = cli.parse_args()
    p = a.root
    if a.windows:
        keys = ["task8", "task16", "task32"]
        runs = [p / k for k in keys]
        checkpoints = [p / (k + "test") / "model_000064" for k in keys]
        curves(runs, p / "window-curves.png", WINDOW_LABELS)
        movie(
            p / f"set4/squat-{a.depth}.npz",
            checkpoints,
            p / "windows.mp4",
            WINDOW_LABELS,
        )
        cases = [
            ("original", p / "phasetest/model_000064"),
            *zip(keys, checkpoints, strict=True),
        ]
        table(cases, p / "window-native.csv")
        segments(cases, p / "window-segments.csv")
        raise SystemExit
    cases = [
        ("KIT", p / "validation/model_016000"),
        ("A", p / "controltest/model_000064"),
        ("B", p / "phasetest/model_000064"),
        ("pilot24", p / "validation/model_000064"),
        ("start50", p / "mixtest/model_000064"),
        ("KIT-400stance", p / "holdout/model_016000"),
        ("pilot24-400stance", p / "holdout/model_000064"),
    ]
    if any(len(list(d.glob("[0-9]*.npz"))) != 6 for _, d in cases):
        raise ValueError("incomplete validation")
    check_resets(p)
    table(cases, p / "native.csv")
    with (p / "recovery.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "group",
                "depth_mm",
                "recovered",
                "steps",
                "peak_rise_mm",
                "remaining_mm",
                "max_foot_mm",
            ]
        )
        for label, d in cases[:3]:
            for depth, rows in json.loads(
                (d.parent / "bottom" / d.name / "results.json").read_text()
            ).items():
                r = rows[0]
                w.writerow(
                    [
                        label,
                        depth,
                        r["recovered"],
                        r["frames"],
                        *np.round([r["rise_mm"], r["remaining_mm"], r["foot_mm"]], 2),
                    ]
                )
    curves([p / "control", p / "phases"], p / "curves.png")
    segments(cases[1:3], p / "segments.csv")
    movie(
        p / f"set4/squat-{a.depth}.npz",
        [d for _, d in cases[1:3]],
        p / "comparison.mp4",
    )
