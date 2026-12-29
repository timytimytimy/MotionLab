"""Compare two independently re-executed neural rollouts. Stored positions are
read exclusively by the renderer after the full native verification is over.
"""

import argparse
import csv
import ctypes as ct
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import torch

from motionlab.body.physics import mj
from motionlab.data.artifacts import sha, store
from motionlab.evaluation.metrics import simulate, result
from motionlab.experiments.studies._shared import graphics as g
from .batch import pool
from .evaluation import load, panel
from .motion import anatomy_metrics


def recheck(web, archive, cache, policy, cfg, case, expected):
    matches = [
        (s, [w])
        for s, widths in panel(expected["split"], cfg)
        for w in widths
        if f"{w:g}-" + "-".join(f"{v:g}" for v in s.values()) == case
    ]
    if (
        len(matches) != 1
        or int(expected["trained"])
        or not int(expected["atg_contact"])
    ):
        raise ValueError("Only a passing, held-out evaluation row can be illustrated")
    models, starts, names, c = pool(
        web, archive, cache, matches, cfg["condition"]["pitch"]
    )
    m = models[0]
    trial = simulate(m, starts[0], policy.controller(c[0]), cfg["block"], cfg["period"])
    grade = anatomy_metrics(m, trial, result(m, trial, cfg["goal"]))
    for k, v in grade.items():
        if isinstance(v, (int, float, np.number)):
            np.testing.assert_allclose(v, float(expected[k]), atol=1e-8, rtol=0)
        elif str(v) != expected[k]:
            raise ValueError("Different decision on replay")
    if not grade["atg_contact"] or names != [case]:
        raise ValueError("Independent check failed")
    return m, trial, grade, matches[0][0], matches[0][1][0]


def panel_frame(img, scene, x, record, i, color, letter):
    m, trial, grade, shape, w = record
    draw = g.ImageDraw.Draw(img)
    row = trial["states"][i]
    scene.d.qpos[:] = row[: m.nq]
    mj.mj_fwdPosition(m, scene.d)
    com = scene.d.subtree_com[1].copy()
    for dx, width, az in ((0, 422, 0), (426, 328, 90)):
        scene.size = (width, 580)
        scene.scale = 300.0
        scene.origin = np.array([122 if az == 0 else 164, 529.0, 0.0])
        img.paste(scene.render(row[-m.nu :], com, az), (x + dx, 196))
    g.text(draw, x + 6, 116, letter + "   跟距 " + str(w) + " mm", 29, color)
    g.text(
        draw,
        x + 6,
        158,
        "    ".join(
            f"{key} {100*(v-1):+.2f}%"
            for key, v in zip(("股骨", "小腿", "腰段"), shape.values(), strict=True)
        ),
        20,
        g.GREY,
    )
    depth = np.r_[0.0, trial["metrics"][:, 2]]
    knee = np.mean([np.degrees(scene.d.joint("knee_angle_" + s).qpos[0]) for s in "rl"])
    g.text(draw, x + 10, 789, f"重心下降  {depth[i]:5.1f} mm", 24, color)
    g.text(draw, x + 360, 789, f"双膝平均屈曲  {knee:5.1f}°", 22, g.WHITE)
    path = [
        (x + 12 + 722 * j / (len(depth) - 1), 845 + 0.16 * d)
        for j, d in enumerate(depth)
    ]
    for y in (845, 845 + 0.16 * 480):
        draw.line((x + 12, y, x + 734, y), fill=g.GRID, width=2)
    draw.line(path, fill="#344956", width=3)
    if i > 0:
        draw.line(path[: i + 1], fill=color, width=4)
    px, py = path[i]
    draw.ellipse((px - 6, py - 6, px + 6, py + 6), fill=color)
    g.text(
        draw,
        x + 10,
        944,
        f'峰值 {grade["physical_prefix_peak_mm"]:.1f} mm   ·   回站末半秒最大高度偏差 {grade["hold_abs_mm"]:.1f} mm',
        19,
        g.GREY,
    )


def frame(scenes, records, i):
    img = g.Image.new("RGB", (1600, 1000), g.BG)
    d = g.ImageDraw.Draw(img)
    g.text(d, 48, 19, "同一肌肉控制网络   /   两种未训练身材的独立复验", 35, g.WHITE)
    g.text(
        d,
        48,
        71,
        "MuJoCo    ·    354 路肌肉    ·    侧面和正面同步    ·    圆点为重心    ·    长度变化相对标准人体",
        20,
        g.GREY,
    )
    g.text(d, 1551, 29, f"{i/100:.2f}  /  4.61 s", 25, g.GOLD, "ra")
    d.line((40, 104, 1560, 104), fill=g.GRID, width=2)
    d.line((800, 125, 800, 971), fill=g.GRID, width=2)
    for n, c in enumerate((g.TEAL, g.BLUE)):
        panel_frame(img, scenes[n], 40 + n * 780, records[n], i, c, ("A", "B")[n])
    return img


def main(a):
    torch.set_num_threads(1)
    policy, cfg, family = load(a.policy, a.archive)
    if not family:
        raise ValueError("Need a shared model")
    with (a.policy.parent / "evaluation.csv").open() as f:
        rows = {row["case"]: row for row in csv.DictReader(f)}
    if len(set(a.cases)) != 2:
        raise ValueError("Require two distinct conditions")
    outputs = [
        recheck(a.web, a.archive, a.cache, policy, cfg, k, rows[k]) for k in a.cases
    ]
    if outputs[0][3] == outputs[1][3]:
        raise ValueError("Pick distinct bodies")
    a.out.mkdir(exist_ok=False, parents=True)
    for case, (_, run, _, _, _) in zip(a.cases, outputs, strict=True):
        np.savez_compressed(a.out / (case + ".npz"), **run)
    with tempfile.TemporaryDirectory() as d:
        lib = Path(d) / "mesh.so"
        subprocess.run(
            ["cc", "-O3", "-shared", "-fPIC", g.RASTER, "-o", lib], check=True
        )
        scenes = [g.Scene(r[0], ct.CDLL(str(lib))) for r in outputs]
        indices = [0, outputs[0][2]["bottom_tick"], cfg["period"]]
        for i in indices:
            frame(scenes, outputs, i).save(a.out / f"frame-{i}.png")
        if not a.stills:
            # Nearest 25 Hz samples. The last frame always includes the full 461 ticks.
            ticks = np.r_[np.arange(0, cfg["period"] - 1, 4), cfg["period"]]
            g.video(a.out / "squat.mp4", (frame(scenes, outputs, i) for i in ticks))
    store(
        a.out / "verified.json",
        dict(policy=sha(a.policy), cases=a.cases, results=[out[2] for out in outputs]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("web", "archive", "policy", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--cases", nargs=2, required=True)
    p.add_argument("--cache", type=Path, default=Path("runs/experiments/65/resets"))
    p.add_argument("--stills", action="store_true")
    main(p.parse_args())
