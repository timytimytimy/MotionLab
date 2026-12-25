"""Compare worst bilateral distances after saved-pose reconstruction."""

import csv
import sys
from pathlib import Path

import numpy as np


def load(folder, name):
    with (folder / (name + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    grid = {(d, t, s) for d in (0, 30, 60, 90) for t in (2, 4) for s in "rl"}
    data = {(int(r["chart_deg"]), int(r["level"]), r["side"]): r for r in rows}
    if len(rows) != 16 or data.keys() != grid:
        raise ValueError("coverage")
    return data


def verify(folder):
    final = load(folder, "tangent")
    replay = load(folder, "tangent_replay")
    for k, r in replay.items():
        values = [float(r[x]) for x in ("err_mm", "blade_gap_mm", "hull_gap_mm")]
        if (
            not np.isfinite(values).all()
            or min(values) < 0
            or max(values[:2]) > 0.001
            or values[2] <= 0
            or int(final[k]["success"]) != 1
        ):
            raise ValueError(k)
    return replay


def plot(folder):
    verify(folder)
    print(
        '<svg xmlns="http://www.w3.org/2000/svg" width="840" height="360"><rect width="100%" height="100%" fill="#132336"/><g fill="#eaf4fb" font-family="Noto Sans CJK SC,sans-serif" font-size="16"><text x="24" y="38" font-size="22">双手对杠与肩胛避让能否同时做到？</text>'
    )
    for i, text in enumerate(
        ["8 组几何测试", "手部最大误差", "肩胛最大间隙", "其他骨最小间隙"]
    ):
        print(f'<text x="{116 + 198 * i}" y="80" text-anchor="middle">{text}</text>')
    for i, (tag, label) in enumerate(
        zip(
            ["reset", "continuation", "joint", "tangent"],
            ["分别定位", "相邻姿态初始化", "联合避让", "联合双侧相切"],
            strict=True,
        )
    ):
        rows = list(load(folder, tag + "_replay").values())
        y = 119 + 49 * i
        print(f'<text x="116" y="{y}" text-anchor="middle">{label}</text>')
        for j, key in enumerate(["err_mm", "blade_gap_mm", "hull_gap_mm"]):
            value = (min if j == 2 else max)(float(r[key]) for r in rows)
            x = 314 + 198 * j
            color = "#a53637" if value < 0 else "#176662" if i == 3 else "#324a65"
            print(
                f'<rect x="{x - 91}" y="{y - 27}" width="182" height="38" rx="4" fill="{color}"/><text x="{x}" y="{y}" text-anchor="middle">{value:.5f}</text>'
            )
    print(
        '<text x="24" y="326">单位 mm。负值表示凸包重叠。相切仅是裸骨几何对照，不能证明软组织承重。</text></g></svg>'
    )


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
