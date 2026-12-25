"""Visualize calibration and held-out-marker errors without raw motion data."""

import csv, sys

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
print(
    '<svg xmlns="http://www.w3.org/2000/svg" width="830" height="420"><rect width="830" height="420" fill="#132336"/>'
)


def text(x, y, t, col="#edf5ff", s=14):
    print(
        f'<text font-family="sans-serif" fill="{col}" font-size="{s}" x="{x}" y="{y}">{t}</text>'
    )


text(28, 38, "GroundLink    /    held-out forefoot markers", s=22)
text(28, 73, "Subject   Side    Rep")
text(205, 73, "Position error P95 (mm)")
text(560, 73, "Initial 50 frames", "#5cdbc7")
text(700, 73, "Squat", "#ffb17a")
for i, r in enumerate(rows):
    y = 101 + i * 23
    for x, k in [(28, "subject"), (110, "side"), (162, "rep")]:
        text(x, y, r[k])
    a, b = [float(r[k]) for k in ("rest_fore_p95_mm", "fore_p95_mm")]
    for v, c in [(b, "#ffb17a"), (a, "#5cdbc7")]:
        print(
            f'<rect x="205" y="{y - 11}" width="{v * 46:.2f}" height="11" fill="{c}"/>'
        )
    text(675, y, f"{a:.2f}  /  {b:.2f}")
text(
    28,
    397,
    "Two calibration participants. Marker motion includes soft tissue. These are not measurements of arch stiffness.",
    "#a4c4db",
    13,
)
print("</svg>")
