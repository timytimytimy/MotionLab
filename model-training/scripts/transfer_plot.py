"""Average signed transverse force over each matched control interval."""

import sys
from pathlib import Path

from transfer_summary import load

out = Path(sys.argv[1])
print(
    '<svg xmlns="http://www.w3.org/2000/svg" width="830" height="398" viewBox="0 0 830 398"><rect width="830" height="398" fill="#132336"/><g fill="#eaf4fb" font-size="16" font-family="Noto Sans CJK SC,sans-serif"><text x="30" y="46" font-size="22">双脚能否产生相反的水平力？</text><text x="30" y="83">屈膝 90° · 物理步长 1 ms · 前 10 ms 均力 · 对照四种静态分配</text>'
)
for i, (mode, title) in enumerate(
    [
        ("fixed", "固定法向"),
        ("shear", "最小切向力"),
        ("midpoint", "两解中点"),
        ("reserve", "最小肌力占比"),
    ]
):
    data = load(out, "loaded", mode, "1")
    y = 124 + 54 * i
    print(f'<text x="30" y="{y + 6}">{title}</text>')
    for side in "lr":
        row = data[side, 0]
        for j, (key, c) in enumerate(
            [("target_y", "#76b2d8"), ("actual_y", "#42cabc")]
        ):
            v = float(row[key])
            x = 470 + 4 * v
            k = y - 17 + 19 * j
            print(
                f'<rect x="{min(470, x)}" y="{k}" width="{abs(4 * v)}" height="14" fill="{c}"/><text x="{x + (7 if side == "r" else -7)}" y="{k + 13}" text-anchor="{"start" if side == "r" else "end"}">{v:.1f}</text>'
            )
print(
    '<path d="M470 98V312" stroke="#90a5bb"/><text x="30" y="344" fill="#76b2d8">蓝色为分配目标</text><text x="210" y="344" fill="#42cabc">绿色为原生接触实测</text><text x="460" y="344">左脚 ← 0 → 右脚　单位 N</text><text x="30" y="379">只改变肌肉募集，不向脚底施加外力。横向力随目标变化，绝对值仍有偏差。</text></g></svg>'
)
