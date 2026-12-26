"""Check five released traces and render the valid 10 ms boundaries. Standard library only."""

import json
import math
import sys
from pathlib import Path


def read(folder, pose, h):
    r = json.loads((folder / f"{pose}-{h}.json").read_text())
    rows = r["samples"]
    if (r["ms"], r["posture"], len(rows)) != (h, pose, r["valid"] + 1):
        raise ValueError("header")
    if not rows[-1][0] < r["time_ms"] <= rows[-1][0] + 10:
        raise ValueError("terminal")
    for i, x in enumerate(rows):
        if not all(map(math.isfinite, x)) or x[0] != 10 * i or min(x[1:3]) <= 0:
            raise ValueError("window")
    for v in r["first_step"]:
        reject = {
            "time_ms",
            "side",
            "diag",
            "net",
            "continuous_acc",
            "discrete_acc",
            "speed",
        }
        rhs = sum(y for k, y in v.items() if k not in reject)
        if not math.isclose(rhs, v["diag"] * v["discrete_acc"], abs_tol=1e-6):
            raise ValueError("balance")
    if pose == "source":
        if (
            not r["reason"].startswith("scapula_rib")
            or len(r["strict_pairs"]) != 2
            or min(r["strict_pairs"]) < 1
        ):
            raise ValueError("crossing")
    elif (
        not r["reason"].startswith("joint_range cmc_flexion")
        or min(r["minimum_mm"]) <= 0
    ):
        raise ValueError("thumb")
    print(pose, h, r["valid"], r["stable"], r["time_ms"], r["reason"])
    return r


def plot(folder):
    a, b, c = [read(folder, k, 0.5) for k in ("source", "girdle", "girdle_thumb")]
    for one in [a, b]:
        half = read(folder, one["posture"], 0.25)
        if (
            half["stable"] != one["stable"]
            or abs(half["time_ms"] - one["time_ms"]) > 10
        ):
            raise ValueError("step size")
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="568" viewBox="0 0 1000 568"><rect width="1000" height="568" fill="#f7f9fc"/><g font-family="sans-serif" fill="#152741">'
    ]

    def label(x, y, t, size=16, color="#152741", anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{t}</text>'
        )

    def path(p, color, w):
        coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in p)
        out.append(
            f'<polyline points="{coords}" stroke="{color}" stroke-width="{w}" fill="none"/>'
        )

    red, teal, blue = "#b64422", "#00766d", "#4752bd"
    label(38, 45, "徒手站立   /   固定肌肉兴奋，改变起始姿态", 26)
    label(
        38,
        77,
        "438 路  ·  每 0.5 ms 检查一次  ·  曲线只连接完整有效的 10 ms 窗口  ·  未做策略更新",
        16,
    )
    for i, (case, name, color) in enumerate(
        [(a, "原始肩带", red), (b, "重算肩带", teal), (c, "另改拇指", blue)]
    ):
        y = 118 + i * 36
        label(40, y, name, 17, color)
        path([(170, y - 6), (170 + case["stable"] * 5.2, y - 6)], color, 12)
        label(
            630,
            y,
            f"{10 * case['stable']} ms 稳定   /   {case['time_ms']:g} ms "
            + ("肩胛穿越" if i == 0 else "拇指越界"),
            16,
            color,
        )
    for left, title, T, ticks, series in [
        (80, "肩胛与肋骨较小间距  ·  mm", 80, [0, 5, 10], [(a, red), (b, teal)]),
        (575, "左拇指腕掌关节角度  ·  °", 840, [-45, 0, 45], [(b, teal), (c, blue)]),
    ]:
        label(left, 256, title, 18)

        def xy(t, v, x0=left, ts=T, scale=ticks):
            return x0 + 370 * t / ts, 464 - 175 * (v - scale[0]) / (
                scale[-1] - scale[0]
            )

        for v in ticks:
            path([xy(0, v), xy(T, v)], "#cbd5e1", 1)
            label(left - 12, xy(0, v)[1] + 5, v, 14, anchor="end")
        for i in range(5):
            label(xy(T * i / 4, 0)[0], 487, f"{T * i / 4:g}", 14, anchor="middle")
        for case, color in series:
            pts = [
                xy(z[0], min(z[1:3]) if T == 80 else z[5])
                for z in case["samples"]
                if z[0] <= T
            ]
            path(pts, color, 3)
        label(left + 184, 511, "时间  /  ms", 14, anchor="middle")
    label(
        38,
        549,
        "步长减半复核   ·   原始肩带和重算肩带的稳定窗口数分别仍为 7 和 74。三组均未达到 1.5 秒。",
        16,
    )
    return "".join(out) + "</g></svg>\n"


if __name__ == "__main__":
    svg = plot(Path(sys.argv[1]))
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(svg)
