"""Stand-only monitor. Zero physical response has no directional label."""

import csv
import sys
from pathlib import Path

out = Path(sys.argv[1])
with (out / "gradients.csv").open() as f:
    rows = list(csv.DictReader(f))
print(
    '<svg xmlns="http://www.w3.org/2000/svg" width="824" height="380"><rect width="100%" height="100%" fill="#132336"/><g fill="#eaf4fb" font-family="Noto Sans CJK SC,sans-serif" font-size="16"><text x="26" y="41" font-size="21">世界模型能否预测肌肉兴奋增加后的变化方向？</text>'
)
for i, t in enumerate(["肌群", "10 ms 高度", "10 ms 冲量", "80 ms 高度", "80 ms 冲量"]):
    print(f'<text x="{88 + 161 * i}" y="84" text-anchor="middle">{t}</text>')
for i, (g, title) in enumerate(
    zip(
        ["quadriceps", "glutes", "calf", "shoulder"],
        ["股四头肌", "臀大肌", "比目鱼肌", "前锯肌中束"],
        strict=True,
    )
):
    y = 125 + i * 47
    print(f'<text x="88" y="{y}" text-anchor="middle">{title}</text>')
    for j, (step, channel) in enumerate(
        [(1, "z"), (1, "impulse"), (8, "z"), (8, "impulse")]
    ):
        (r,) = [
            r
            for r in rows
            if r["group"] == g and int(r["tick"]) == step and r["channel"] == channel
        ]
        label, color = (
            ("无方向", "#475365")
            if float(r["physical"]) == 0
            else (("同向", "#176662") if int(r["same_sign"]) else ("反向", "#a53637"))
        )
        center = 249 + j * 161
        print(
            f'<rect x="{center - 72}" y="{y - 25}" width="144" height="37" fill="{color}" rx="5"/><text x="{center}" y="{y}" text-anchor="middle">{label}</text>'
        )
print(
    '<text x="26" y="321">单个站立起点，首步双侧扰动，后续动作相同。高度指骨盆根节点，冲量为双足合计。</text><text x="26" y="352">当前初始化下的失败诊断。未达到多起点要求，禁止用于策略更新。</text></g></svg>'
)
