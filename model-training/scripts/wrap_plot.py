"""Visualize the same source poses and the three unmodified OpenSim algorithms."""

import sys, csv
from pathlib import Path


def data(folder, name):
    with open(Path(folder) / (name + ".csv")) as f:
        return list(csv.DictReader(f))


a, b = sys.argv[1:]
print(
    '<svg xmlns="http://www.w3.org/2000/svg" width="840" height="360"><rect width="840" height="360" fill="#132336"/>'
)


def text(x, y, t, col="#eff4fc", s=15):
    print(
        f'<text x="{x}" y="{y}" font-family="sans-serif" fill="{col}" font-size="{s}">{t}</text>'
    )


text(28, 38, "OpenSim    /    long head of biceps", s=23)
text(28, 77, "Path length (mm)     •     line 1")
for y in [400, 440, 480]:
    text(28, 265 - (y - 400) * 1.8, y)
    print(f'<path d="M70 {260 - (y - 400) * 1.8}h300" stroke="#43586a"/>')
points = " ".join(
    f"{70 + 150 * (float(r['frame']) - 6):.3f},{260 - 1.8 * (float(r['long_mm']) - 400):.3f}"
    for r in data(a, "history")
    if r["mode"] == "local"
)
print(f'<polyline points="{points}" fill="none" stroke="#ffac76" stroke-width="3"/>')
for i in range(3):
    text(65 + 150 * i, 296, 6 + i)
text(28, 332, "Interpolated frame    /    0.02 spacing", "#bfd2e5", 14)
text(425, 77, "Largest jump after 22 bisections (mm)")
rows = data(b, "methods")
for i, m in enumerate(["hybrid", "axial", "midpoint"]):
    y = 134 + i * 60
    v = max(float(r["after22_mm"]) for r in rows if r["method"] == m)
    text(426, y, m)
    print(f'<rect x="510" y="{y - 15}" width="{2 * v}" height="17" fill="#4cdbc5"/>')
    text(745, y, format(v, ".2f"))
text(425, 332, "16 stress paths    /    independent shoulder", "#bfd2e5", 14)
print("</svg>")
