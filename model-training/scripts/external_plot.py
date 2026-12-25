"""Empirical subject percentiles, not confidence limits."""

import csv
import sys
from pathlib import Path

out = Path(sys.argv[1])
print(
    '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="468" viewBox="0 0 900 468"><rect width="900" height="468" fill="#132336"/><g fill="#eaf4fb" font-size="16" font-family="Noto Sans CJK SC,sans-serif"><text x="30" y="42" font-size="22">真人肩胛运动对照 · 右侧额状面抬臂</text><text x="30" y="79" fill="#9dbde5">蓝带　20 人第 10–90 百分位</text><text x="301" y="79">白线　样本中位数</text><text x="530" y="79" fill="#efb25c">橙点　原联动模型</text>'
)
for i, (file, label, metric, tick, scale) in enumerate(
    [
        ("comparison", "从 30° 起，肩胛相对转角", "landmark", "to_deg", 45),
        ("turns", "相邻 15° 区间，旋转轴夹角", "model", "center", 25),
    ]
):
    with (out / (file + ".csv")).open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r.get("from_deg", "30") == "30" and r.get("step", "15") == "15"
        ]
    left = 68 + 435 * i
    print(f'<text x="{left}" y="119">{label}</text>')

    def pos(k):
        return [
            (left + j * 345 / (len(rows) - 1), 363 - 210 * float(r[k]) / scale)
            for j, r in enumerate(rows)
        ]

    def line(a):
        return " ".join(f"{x:.2f},{y:.2f}" for x, y in a)

    for t in range(0, scale + 1, scale // 5):
        y = 363 - 210 * t / scale
        print(
            f'<text x="{left - 10}" y="{y + 5}" text-anchor="end">{t}°</text><path d="M{left} {y}h345" stroke="#2b445b"/>'
        )
    print(
        f'<polygon points="{line(pos("p10") + pos("p90")[::-1])}" fill="#30597e"/><polyline points="{line(pos("median"))}" fill="none" stroke="#edf4ff" stroke-width="2.5"/>'
    )
    for r, (x, y) in zip(rows, pos(metric), strict=True):
        print(
            f'<circle cx="{x}" cy="{y}" r="5" fill="#efb25c"/><text x="{x}" y="391" text-anchor="middle">{r[tick]}°</text>'
        )
print(
    '<text x="30" y="440">横轴为上臂抬举角。右图用相邻两段的中心交界角。仅核对运动学，未测接触力。</text></g></svg>'
)
