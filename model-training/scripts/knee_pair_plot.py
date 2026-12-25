"""Counts by pair family, left and right separately included."""

import csv
import sys
from pathlib import Path

out = Path(sys.argv[1])
print(
    '<svg xmlns="http://www.w3.org/2000/svg" width="820" height="424" viewBox="0 0 820 424"><rect width="820" height="424" fill="#132336"/><g fill="#edf6fb" font-family="Noto Sans CJK SC,sans-serif" font-size="17"><text x="30" y="46" font-size="23">单轴可达，两个轴同时发力还可行吗？</text><text x="30" y="82">84 轴 × 3 姿态，单轴缺口 0。下表为每个姿态 3,486 对中不可行的数量。</text>'
)
for i, t in enumerate(["空手手指", "胸腰屈伸", "肩锁关节", "髋内收与旋转", "合计"]):
    print(f'<text x="32" y="{160 + i * 44}">{t}</text>')
for j, deg in enumerate([46, 62, 90]):
    x = 300 + j * 184
    print(f'<text x="{x}" text-anchor="middle" y="118">屈膝 {deg}°</text>')
    with (out / f"pairs_{deg}.csv").open() as f:
        rows = list(csv.DictReader(f))
    counts = [
        sum(r["axis1"].startswith(p) for r in rows)
        for p in [("mp_", "mcp"), "flex_extension", "acromioclavicular", "hip_"]
    ]
    assert sum(counts) == len(rows)
    for i, n in enumerate(counts + [len(rows)]):
        y = 160 + i * 44
        c = "#345a75" if i == 4 else ("#9f473b" if n else "#263d51")
        print(
            f'<rect x="{x - 80}" y="{y - 23}" width="160" height="32" fill="{c}" rx="5"/><text x="{x}" y="{y}" text-anchor="middle">{n}</text>'
        )
print(
    '<text x="30" y="374">左右分别计数。同一组合在不同姿态重复出现。两轴可行仍可能多轴冲突。</text><text x="30" y="402">仅针对给定徒手姿态、固定支撑与当前肌路。未测试真实握杠。</text></g></svg>'
)
