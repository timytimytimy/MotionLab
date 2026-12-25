"""Fixed-action counterfactual, per unit of the normalized excitation direction."""

import csv
import sys
from pathlib import Path

out = Path(sys.argv[1])
print(
    '<svg xmlns="http://www.w3.org/2000/svg" width="830" height="420" viewBox="0 0 830 420"><rect width="830" height="420" fill="#122336"/><g fill="#eaf4fb" font-size="16" font-family="Noto Sans CJK SC,sans-serif"><text x="30" y="41" font-size="22">只修正臀大肌六束的初始长度，支撑力响应就恢复了</text><text x="30" y="78">首个 10 ms 双足总冲量对兴奋的方向导数（N·s / 单位兴奋）</text>'
)
for i, (name, mode) in enumerate(
    zip(
        [
            "旧初始化",
            "只改其余 410 路",
            "只改臀大肌六束",
            "改全部纤维",
            "全部重算并重新募集",
        ],
        ["legacy", "except", "only", "final", "static"],
        strict=True,
    )
):
    y = 124 + i * 49
    print(f'<text x="30" y="{y}">{name}</text>')
    for j, ms in enumerate(["1", "0.5", "0.25"]):
        with (out / f"glute_{mode}_{ms}.csv").open() as f:
            value = float(next(csv.DictReader(f))["dimpulse"])
        x = 225 + j * 194
        print(
            f'<rect x="{x}" y="{y - 19}" width="175" height="26" fill="#34485d" rx="4"/><rect x="{x}" y="{y - 19}" width="{value * 85}" height="26" fill="#146956" rx="4"/><text x="{x + 86}" y="{y}" text-anchor="middle">{value:.3f}</text>'
        )
        if not i:
            print(f'<text x="{x + 86}" y="98" text-anchor="middle">{ms} ms</text>')
print(
    '<text x="30" y="373">各列为不同物理步长。正负扰动仅施加在第一条指令，之后同序列回放。</text><text x="30" y="399">最后一行改变了初始募集。仅验证单个徒手起点，未验证负重表现。</text></g></svg>'
)
