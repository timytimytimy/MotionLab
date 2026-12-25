"""Render signed hull gaps and unsigned disjoint facet distances."""

import csv
import sys
from pathlib import Path

out = Path(sys.argv[1])
with (out / "rib.csv").open() as f:
    rows = list(csv.DictReader(f))
print(
    '<svg xmlns="http://www.w3.org/2000/svg" width="840" height="450" viewBox="0 0 840 450"><rect width="840" height="450" fill="#132336"/><g fill="#eaf4fb" font-size="16" font-family="Noto Sans CJK SC,sans-serif"><text x="30" y="43" font-size="22">右肩胛骨与肋骨之间有间隙，整体凸包却显示重叠</text><text x="30" y="78" fill="#4dd8b3">原始三角网格间距（mm）</text><text x="350" y="78" fill="#ff9779">整块凸包有符号间距（mm）</text><line x1="30" x2="806" y1="201" y2="201" stroke="#90a5bb"/>'
)
for i, r in enumerate(t for t in rows if t["side"] == "r"):
    x = 83 + 95 * i
    for key, c in [("mesh_gap_mm", "#4dd8b3"), ("hull_gap_mm", "#ff9779")]:
        v = float(r[key])
        y = 201 - v * 8
        print(
            f'<rect x="{x - 26}" y="{min(201, y)}" width="52" height="{abs(v) * 8}" fill="{c}"/><text x="{x}" y="{y + (-8 if v > 0 else 21)}" text-anchor="middle">{v:.1f}</text>'
        )
    print(f'<text x="{x}" y="385" text-anchor="middle">{r["angle"]}°</text>')
print(
    '<text x="30" y="424">横轴为模型肩抬举角。左侧结论一致。骨面距离不能直接当作软组织厚度。</text></g></svg>'
)
