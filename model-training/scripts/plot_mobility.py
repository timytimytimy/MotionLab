"""Plot measured response by inertia and contact-weight assignment."""

import csv
import sys
from pathlib import Path


def load(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        mode = r["mode"]
        out.setdefault(mode, []).append(r)
    for group in out.values():
        if [r["window"] for r in group] != ["1", "2", "3"]:
            raise ValueError("coverage")
    return out


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    runs = []
    for h in ["1", "0.25"]:
        rows = load(folder / f"native_{h}.csv")
        cross = load(folder / f"cross_{h}.csv")
        if rows["host"] != cross["host"]:
            raise ValueError("replication")
        runs.append(rows | cross)
    print(
        '<svg xmlns="http://www.w3.org/2000/svg" width="894" height="414" viewBox="0 0 894 414"><rect width="100%" height="100%" fill="#132336"/><g fill="#eaf4fb" font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif" font-size="15">'
    )
    print(
        '<text x="24" y="36" font-size="22">双脚站立 · 相同全身肌肉激励下的接触响应</text><text x="260" y="77">首 10 ms 平均支撑力 (N)</text><text x="582" y="77">30 ms 峰值接触压入 (mm)</text>'
    )
    for i, (tag, label) in enumerate(
        [
            ("host", "原模型"),
            ("floor_only", "去足部编译下限"),
            ("rotor_only", "去六轴附加惯量"),
            ("both", "两者同时去除"),
            ("host_cross", "原惯量 + 替换后接触权重"),
            ("both_cross", "替换惯量 + 原接触权重"),
        ]
    ):
        y = 114 + i * 45
        print(f'<text x="24" y="{y + 4}">{label}</text>')
        for run, offset, color in zip(
            runs, [-6, 6], ["#ffbe74", "#56d7ce"], strict=True
        ):
            f = float(run[tag][0]["support_N"])
            depth = max(float(r["peak_mm"]) for r in run[tag])
            for x, width in [(260, f * 0.23), (582, depth * 73)]:
                print(
                    f'<rect x="{x}" y="{y + offset - 4}" width="{width:.2f}" height="8" fill="{color}"/>'
                )
            if offset > 0:
                print(
                    f'<text x="497" y="{y + 5}">{f:.1f}</text><text x="819" y="{y + 5}">{depth:.3f}</text>'
                )
    print(
        '<text x="24" y="389" fill="#ffbe74">上条 1 ms</text><text x="163" y="389" fill="#56d7ce">下条及数字 0.25 ms</text><text x="430" y="389">交叉条件仅用于分离原因，不作为环境配置</text></g></svg>'
    )
