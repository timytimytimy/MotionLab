"""Dot plot of every 20 kg episode, in original frame order."""

import csv
import sys
from pathlib import Path
from xml.sax.saxutils import escape


def read(path):
    with path.open(encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def plot(out):
    rows = read(out / "comparison.csv")
    trials = [r for r in rows if r["kg"] == "20"]
    pulses = read(out / "pulse_20.csv")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="990" height="515" viewBox="0 0 990 515" font-family="Noto Sans CJK SC, Microsoft YaHei, PingFang SC, sans-serif">',
        '<rect width="100%" height="100%" fill="#f6f9fc"/>',
    ]

    def label(x, y, msg, size=16, col="#153048", bold=False):
        w = 700 if bold else 400
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{col}" font-weight="{w}">{escape(str(msg))}</text>'
        )

    label(28, 42, "20 kg 自由杆  /  每个起始姿势能维持多久？", 25, bold=True)
    label(
        28,
        72,
        "同一开发对象的五次深蹲底部   ·   时限 250 ms   ·   每个圆点代表一次回放",
        16,
        "#4e6374",
    )
    label(28, 115, "初态和指令", 16, bold=True)
    label(834, 115, "跑满时限", 16, bold=True)
    keys = ["original", "ordered", "minimum", "interior", "pulse"]
    titles = [
        "原始指位",
        "四指排序",
        "排序后最小握力",
        "兼顾角度与接触余量",
        "同上，首个 10 ms 脉冲",
    ]
    for i, (key, title) in enumerate(zip(keys, titles, strict=True)):
        y = 154 + i * 65
        group = (
            [r for r in trials if r["mode"] == key]
            if key != "pulse"
            else [r for r in pulses if r["level"] == "1"]
        )
        if [int(r["frame"]) for r in group] != [240, 654, 1080, 1496, 1911]:
            raise ValueError("ordering")
        label(28, y + 5, title, 16, bold=i >= 3)
        svg.append(
            f'<rect x="256" y="{y - 25}" width="530" height="51" rx="7" fill="#e6eef4"/>'
        )
        for t in range(0, 251, 50):
            x = 261 + 2.08 * t
            svg.append(f'<path d="M{x},{y - 25}v51" stroke="#c0d0dc"/>')
            if i == 0:
                label(x - 8, 115, t if t != 250 else "250 ms", 14, "#46647b")
        for j, row in enumerate(group):
            col = "#ba4a12" if row["reason"] else "#037d70"
            x = 261 + 2.08 * float(row["ms"])
            yy = y + (j - 2) * 9.5
            caption = f"{row['frame']} · {row['ms']} ms · {row['reason'] or '时限'}"
            svg.append(
                f'<circle cx="{x}" cy="{yy}" r="4" fill="{col}"><title>{escape(caption)}</title></circle>'
            )
        label(853, y + 7, f"{sum(not r['reason'] for r in group)} / 5", 20, bold=True)
    label(28, 481, "● 关节越界", 16, "#ba4a12")
    label(151, 481, "● 到达时限", 16, "#037d70")
    label(
        296,
        481,
        "每组从上到下为 240、654、1080、1496、1911 帧。短时接触不代表完成深蹲。",
        15,
        "#4e6374",
    )
    svg.append("</svg>")
    (out / "episodes.svg").write_text("\n".join(svg) + "\n", encoding="utf-8")


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
