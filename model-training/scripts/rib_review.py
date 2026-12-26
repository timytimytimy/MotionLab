"""Audit the paired public traces without loading private anatomy or policy states."""

import csv
import json
import sys
from math import isfinite
from pathlib import Path


def review(root):
    def load(name):
        return json.loads((root / (name + ".json")).read_text())

    with (root.parent / "cpu-v70" / "rib.csv").open() as f:
        rows = list(csv.DictReader(f))
    for side, mm in zip("lr", (5.07006505, 5.02982892), strict=True):
        if min(float(r["mesh_gap_mm"]) for r in rows if r["side"] == side) != mm:
            raise ValueError("reference margin")
    batches = load("batches")
    for name in ("girdle", "source"):
        for model in ("native", "elastic"):
            batch = batches[model][name]
            count = 3 if name == "source" else 4
            if (
                not batch["accepted"]
                or batch["steps"] != 16
                or batch["starts"] != [0, 8]
                or batch["diff_by_step"][:count] != [0.0] * count
            ):
                raise ValueError("frozen action prefix")
        old = load(name + "-bare-0.5-all")
        if old["reason"] != "scapula_rib r" or old["strict_pairs"][1] < 1:
            raise ValueError("missing crossing")
        for step in (0.5, 0.25):
            z = load(f"{name}-native-{step}-all")
            if (
                z["valid"] != 5
                or min(z["min_mm"]) <= 0
                or max(z["solver_max"]) > 1e-6
                or z["contact_error"] > 1e-8
            ):
                raise ValueError("normal response")
            if not z["r"]["peak_N"] > 0 or z["r"]["work_J"] >= 0:
                raise ValueError("first compression")
            if step == 0.5:
                for a, b in zip(
                    z["gap_mm"][: len(old["gap_mm"])], old["gap_mm"], strict=True
                ):
                    if a[0] <= z["r"]["onset_ms"] and a != b:
                        raise ValueError("pre-contact drift")
            print(name, step, z["r"]["peak_N"], z["min_mm"])
        for kind in ["mean", "sample"]:
            r = load(name + "-" + kind)
            if r["valid_end"] or not r["reason"].startswith("joint_range"):
                raise ValueError("frozen endpoint")
    results = []
    for label in ["0.5-bare", "0.5-native", "0.25-native"]:
        r = load("feedback-" + label)
        frames = r["trajectory"]
        if r["valid"] != len(frames) or any(
            x[0] != 10 * (i + 1) or not all(map(isfinite, x)) or min(x[2:4]) <= 0
            for i, x in enumerate(frames)
        ):
            raise ValueError("invalid window")
        if sum(x[1] for x in frames) != r["stable"] or r["completed_stand"] != (
            r["stable"] == 150 and r["reason"] == "timeout" and len(frames) == 150
        ):
            raise ValueError("standing")
        if max(r["solver_max"]) > 1e-6:
            raise ValueError("inverse")
        print(label, r["reason"], r["stable"], r["net_work_J"])
        if r["native"]:
            power = load("feedback-" + label + "-power")
            if (
                power["ticks"] != 150
                or abs(power["pre_J"] - r["net_work_J"]) > 1e-10
                or abs(power["gap_J"] - power["in_J"] - power["out_J"]) > 1e-10
                or abs(sum(z[4] for z in power["segments"]) - power["gap_J"]) > 1e-10
            ):
                raise ValueError("work replay")
            print("work_J", power["pre_J"], power["gap_J"])
        results.append(r)
    for h in (0.5, 0.25):
        layer = load(f"feedback-{h}-elastic")
        if not layer["elastic"] or layer["native"]:
            raise ValueError("mixed variants")
        if layer["completed_stand"] and (
            not (layer["valid"] == layer["stable"] == layer["terminal_streak"] == 150)
            or abs(layer["gap_J"] + layer["delta_potential_J"] - layer["defect_J"])
            > 1e-10
        ):
            raise ValueError("elastic energy")
        print("elastic", h, layer["reason"], layer.get("defect_J"))
    return results


def plot(results):
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="580" viewBox="0 0 1100 580"><rect width="1100" height="580" fill="#fbfcfe"/><g font-family="sans-serif" fill="#152741">'
    ]

    def text(x, y, v, size=17, fill="#152741", anchor="start"):
        lines.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}">{v}</text>'
        )

    def line(points, col, width=2):
        xy = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        lines.append(
            f'<polyline points="{xy}" fill="none" stroke="{col}" stroke-width="{width}"/>'
        )

    text(42, 49, "反馈控制下的站立    /    438 路肌肉兴奋", 27)
    text(
        42,
        82,
        "同一肩带起点与反馈算法   ·   100 Hz 控制   ·   每条曲线显示单次连续回合   ·   无策略更新",
        18,
    )
    colors = ["#bb4d2d", "#007968", "#445abc"]
    for i, (case, label, col) in enumerate(
        zip(
            results,
            ["无接触  0.50 ms", "单向接触  0.50 ms", "单向接触  0.25 ms"],
            colors,
            strict=True,
        )
    ):
        x = 46 + i * 346
        text(x, 130, label, 18, col)
        text(x, 165, f"{case['stable']} / 150 窗稳定", 21, col)
    for y, label, col, lo, hi in [
        (212, "肩胛与肋骨较小间距  /  mm", 2, 0, 10),
        (383, "重心高度变化  /  mm", 4, -1, 1),
    ]:
        text(42, y, label, 17)
        if col == 4:
            extent = max(
                1, max(abs(row[4]) for r in results for row in r["trajectory"])
            )
            lo, hi = -round(extent + 0.5), round(extent + 0.5)

        def position(t, v, y=y, lo=lo, hi=hi):
            return 95 + 950 * t / 1500, y + 128 - 105 * (v - lo) / (hi - lo)

        for level in [lo, (lo + hi) / 2, hi]:
            line([position(0, level), position(1500, level)], "#d5dce4", 1)
            text(76, position(0, level)[1] + 5, f"{level:g}", 15, anchor="end")
        for r, c in zip(results, colors, strict=True):
            line(
                [
                    position(z[0], min(z[2:4]) if col == 2 else z[4])
                    for z in r["trajectory"]
                ],
                c,
                2.3,
            )
    for i in range(6):
        text(95 + i * 190, 542, f"{i * 300}", 15, anchor="middle")
    text(570, 570, "回合时间   /   ms", 15, anchor="middle")
    return "".join(lines) + "</g></svg>\n"


if __name__ == "__main__":
    svg = plot(review(Path(sys.argv[1])))
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(svg)
