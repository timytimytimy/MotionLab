"""Comparison of feasible static solutions. Percent scale shared by both columns."""

import csv
import sys
from pathlib import Path

out = Path(sys.argv[1])
print(
    '<svg xmlns="http://www.w3.org/2000/svg" width="840" height="360" viewBox="0 0 840 360"><rect width="840" height="360" fill="#122336"/><g fill="#eaf4fb" font-size="16" font-family="Noto Sans CJK SC,sans-serif"><text x="30" y="46" font-size="22">屈膝 90° · 脚底允许摩擦后，双腿有多组静态平衡解</text><text x="30" y="92">求解目标</text><text x="195" y="92">切向力总量</text><text x="345" y="92">肌肉可用增力占比峰值</text><text x="602" y="92">摩擦上限占比峰值</text>'
)
with (out / "cone_90.csv").open() as f:
    rows = {r["objective"]: r for r in csv.DictReader(f)}
for i, (name, key) in enumerate(
    [("最小切向力", "shear"), ("两组解的中点", "midpoint"), ("最小肌力占比", "reserve")]
):
    r = rows[key]
    y = 143 + i * 57
    print(
        f'<text x="30" y="{y}">{name}</text><text x="195" y="{y}">{float(r["total_shear_N"]):.1f} N</text>'
    )
    for x, k, c in [
        (345, "peak_fraction", "#147765"),
        (602, "max_cone_ratio_loaded", "#b47436"),
    ]:
        v = float(r[k])
        print(
            f'<rect x="{x}" y="{y - 19}" width="137" height="24" fill="#354660"/><rect x="{x}" y="{y - 19}" width="{137 * v}" height="24" fill="{c}"/><text x="{x + 146}" y="{y}">{100 * v:.1f}%</text>'
        )
print(
    '<text x="30" y="303">切向力按各接触点幅值求和，合力接近零。图中肌力比例不等于神经激活。</text><text x="30" y="333">只验根部与双腿 14 轴。未验证全身平衡、动态接触或负重深蹲。</text></g></svg>'
)
