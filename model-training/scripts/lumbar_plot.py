"""Display signed joint-limit reactions after mapping to the OpenSim coordinate."""

import csv
import sys
from pathlib import Path

with (Path(sys.argv[1]) / "reactions.csv").open() as f:
    rows = list(csv.DictReader(f))
print(
    '<svg xmlns="http://www.w3.org/2000/svg" width="810" height="366"><rect width="100%" height="100%" fill="#132336"/><g fill="#eaf4fb" font-family="Noto Sans CJK SC,sans-serif" font-size="16"><text x="24" y="34" font-size="21">同一姿态下，旧限位产生的额外广义力矩（N·m）</text>'
)
for i, (key, label) in enumerate(
    [("flex_extension", "屈伸"), ("lat_bending", "侧弯"), ("axial_rotation", "旋转")]
):
    x = 35 + 260 * i
    vals = sorted(
        (float(r["source_deg"]), float(r["source_Nm"]))
        for r in rows
        if r["axis"] == key and r["mode"] == "current"
    )
    peak = max(abs(y) for _, y in vals)
    lo, hi = vals[0][0], vals[-1][0]
    points = " ".join(
        f"{x + 215 * (t - lo) / (hi - lo):.2f},{170 - 75 * y / peak:.2f}"
        for t, y in vals
    )
    print(
        f'<text x="{x}" y="73">{label}　峰值 {peak:.4g}</text><path d="M{x} 170h215" stroke="#62debd" stroke-width="2"/><polyline points="{points}" stroke="#fda269" fill="none" stroke-width="2"/><text x="{x}" y="274">{lo:.0f}°</text><text x="{x + 215}" y="274" text-anchor="end">{hi:.0f}°</text>'
    )
print(
    '<text x="25" y="312">橙线为原有限位，绿线为供体对照，三图纵轴分别按各自峰值缩放。</text><text x="25" y="341">仅计限位约束行，静止逆动力学结果不代表人体承载能力。</text></g></svg>'
)
