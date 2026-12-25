"""Small, deterministic inline SVG made entirely from the logged samples."""

import csv
import sys
from pathlib import Path


def figure(dst):
    data = list(csv.DictReader((dst / "history.csv").open()))
    stats = [r for r in csv.DictReader((dst / "dynamic.csv").open()) if r["ms"] == "1"]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="555" viewBox="0 0 1000 555"><rect width="1000" height="555" rx="14" fill="#101d32"/><g font-family="sans-serif" fill="#e1edfc">'
    ]

    def label(x, y, msg, size=17, c="#e1edfc"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}">{msg}</text>')

    label(35, 47, "同一站姿，四种肌力分配", 27)
    label(
        35,
        80,
        "MuJoCo  ·  436 路肌肉  ·  固定激活  ·  步长 1 ms  ·  无反馈",
        17,
        "#90b0c9",
    )
    label(36, 133, "根节点竖直位移  /  mm", 19)
    label(659, 133, "肩带限位角冲量绝对值之和  /  N·m·s", 16)
    for y in range(-10, 5, 2):
        v = 235 - y * 19
        label(39, v + 6, str(y), 15)
        svg.append(f'<path d="M75 {v}H610" stroke="#394a65"/>')
    for t in range(0, 501, 100):
        label(70 + t * 1.07, 456, str(t), 15)
    label(498, 488, "时间  /  ms", 16)
    for j, (r, c, desc) in enumerate(
        zip(
            stats,
            ["#a9bace", "#4fe4d2", "#ffbc63", "#f886ae"],
            ["分步募集", "联合募集", "最小化最大用力比例", "最小化用力比例平方和"],
            strict=True,
        )
    ):
        pts = [
            (75 + float(a["t_ms"]) * 1.07, 235 - float(a["drift_mm"]) * 19)
            for a in data
            if a["method"] == r["method"]
        ]
        assert len(pts) == 101
        coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        svg.append(
            f'<polyline points="{coords}" stroke="{c}" stroke-width="3" fill="none"/>'
        )
        val = float(r["shoulder_Nms"])
        label(662, 191 + j * 75, desc, 17, c)
        label(910, 191 + j * 75, f"{val:.3f}", 17, c)
        svg.append(
            f'<rect x="662" y="{203 + j * 75}" width="{val * 103:.2f}" height="10" rx="3" fill="{c}"/>'
        )
    label(
        36,
        528,
        "静态力矩相近的联合解，在 500 ms 内出现了不同的漂移和限位受力。",
        17,
        "#a9bfd6",
    )
    svg.append("</g></svg>")
    (dst / "standing.svg").write_text("\n".join(svg) + "\n")


if __name__ == "__main__":
    figure(Path(sys.argv[1]))
