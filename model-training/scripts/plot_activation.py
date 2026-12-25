"""Plot measured activation error and support spread side by side."""

import csv
import math
import sys

with open(sys.argv[1]) as f:
    data = list(csv.DictReader(f))

print(
    '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="320" viewBox="0 0 800 320"><rect width="100%" height="100%" fill="#132135"/><g fill="#e9f1ff" font-family="sans-serif" font-size="15">'
)
print(
    '<text x="22" y="34" font-size="20">436 路全开 · 第一个 10 ms 窗口</text><text x="168" y="76">1 ms 最大激活误差（对数）</text><text x="496" y="76">三种步长的支撑力极差 (N)</text>'
)
for i, (mode, label) in enumerate(
    zip(
        ("euler", "rk4", "left_half", "split"),
        ("欧拉", "RK4", "双半步 · 起点", "双半步 · 中点"),
        strict=True,
    )
):
    rows = [r for r in data if r["method"] == mode and r["window"] == "1"]
    assert [float(r["ms"]) for r in rows] == [1, 0.5, 0.25]
    err = max(float(rows[0][k]) for k in ("base_max", "shoulder_max"))
    spread = max(float(r["support_N"]) for r in rows) - min(
        float(r["support_N"]) for r in rows
    )
    y = 110 + 44 * i
    print(
        f'<text x="22" y="{y + 5}">{label}</text><rect x="168" y="{y - 7}" width="{(7 + math.log10(err)) * 34:.2f}" height="14" fill="#6ed4df"/><text x="382" y="{y + 5}">{err:.2e}</text><rect x="496" y="{y - 7}" width="{spread * 22:.2f}" height="14" fill="#ffb965"/><text x="716" y="{y + 5}">{spread:.2f}</text>'
    )
print(
    '<text x="22" y="292">左图起点 10⁻⁷ · 右图比较 1 / 0.5 / 0.25 ms，相互接近不能证明生物力学准确。</text></g></svg>'
)
