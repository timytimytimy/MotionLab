"""Plot model force changes, no published subject data."""

import csv
import sys

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
print(
    '<svg xmlns="http://www.w3.org/2000/svg" width="760" height="340" viewBox="0 0 760 340"><rect width="100%" height="100%" fill="#102337"/><g fill="#edf6ff" font-family="sans-serif" font-size="16">'
)
print(
    '<text x="24" y="34" font-size="21">手指中节压入 · 同一位移区间的反力增量 (N)</text>'
)
for i, (k, name) in enumerate(
    zip(
        ("host", "no_rotor", "shape", "both"),
        ("原模型", "去附加惯量", "胶囊惯量", "两项同时替换"),
        strict=True,
    )
):
    vals = [float(r["span_N"]) for r in rows if r["mode"] == k]
    y = 88 + 54 * i
    print(
        f'<text x="24" y="{y + 5}">{name}</text><path d="M170 {y}h440" stroke="#385169"/>'
    )
    for v in vals:
        print(
            f'<circle cx="{170 + 20 * v:.3f}" cy="{y}" r="6" fill="#61d6d3" stroke="#102337"/>'
        )
    print(f'<text x="625" y="{y + 5}">{min(vals):.2f}–{max(vals):.2f}</text>')
print(
    '<path d="M270 60v216" stroke="#ffbf69" stroke-dasharray="5 4"/><text x="24" y="311" fill="#ffbf69">虚线为实测 1 → 6 N 的增量 5 N</text><text x="373" y="311">每组四指 · 3.8 mm 平头压头</text></g></svg>'
)
