"""Same pose and parameters except the appended levators."""

import csv
import sys
from pathlib import Path

out = Path(sys.argv[1])
print(
    '<svg xmlns="http://www.w3.org/2000/svg" width="820" height="358" viewBox="0 0 820 358"><rect width="820" height="358" fill="#132336"/><g fill="#eaf4fb" font-size="16" font-family="Noto Sans CJK SC,sans-serif"><text x="30" y="42" font-size="22">加上双侧肩胛提肌后，肩带力矩缺口仍在</text><text x="30" y="80">肩带十轴联合残差下界（N·m）</text><text x="425" y="80" fill="#9cb8ee">原 436 路</text><text x="584" y="80" fill="#49d6b3">候选 438 路</text>'
)
for i, deg in enumerate((46, 62, 90)):
    with (out / f"levator_{deg}_1.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["side"] == "r"]
    y = 128 + i * 69
    print(f'<text x="30" y="{y + 8}">屈膝 {deg}°</text>')
    for j, (r, c) in enumerate(zip(rows, ["#9cb8ee", "#49d6b3"], strict=True)):
        v = float(r["girdle_bound"])
        print(
            f'<rect x="135" y="{y - 21 + j * 24}" width="{v * 45}" height="18" rx="3" fill="{c}"/><text x="{145 + v * 45}" y="{y - 6 + j * 24}">{v:.2f}</text>'
        )
print(
    '<text x="30" y="327">相同承重起点，重新求全身募集。图示为静态下界，未加入假设的肩胛支撑力。</text></g></svg>'
)
