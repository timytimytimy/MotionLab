"""Static torque defect and open-loop orientation drift, directly from receipts."""

import csv, sys
from pathlib import Path

src, dyn = map(Path, sys.argv[1:])


def read(f):
    with open(f) as h:
        return list(csv.DictReader(h))


print(
    '<svg xmlns="http://www.w3.org/2000/svg" width="840" height="340" viewBox="0 0 840 340"><rect width="840" height="340" fill="#122234"/>'
)


def label(x, y, t, c="#f7fafc", size=15):
    print(
        f'<text x="{x}" y="{y}" fill="{c}" font-family="sans-serif" font-size="{size}">{t}</text>'
    )


label(30, 40, "Right upper limb   /   fixed humerus pose", size=22)
label(30, 76, "Target")
label(130, 76, "Static residual (Nm)    baseline", "#a3b8cd")
label(386, 76, "candidate", "#4cdbc5")
label(570, 76, "Drift after 99 ms (deg)")
for i, d in enumerate([30, 60, 90, 120]):
    y = 110 + 48 * i
    rows = [
        r
        for r in read(src / f"blade_{d}.csv")
        if r["accepted_ik"] == "1" and float(r["rib_mm"]) > 0
    ]
    label(32, y + 10, f"{d}°", size=19)
    for r, c, h in [
        (rows[0], "#a3b8cd", y - 10),
        (min(rows, key=lambda a: float(a["upper"])), "#4cdbc5", y + 8),
    ]:
        v = float(r["upper"])
        print(f'<rect x="130" y="{h}" width="{v * 24}" height="10" fill="{c}"/>')
        label(138 + v * 24, h + 10, f"{v:.2f}", c, 14)
    r = read(dyn / f"candidate_{d}_0.25.csv")[-1]
    label(580, y + 9, format(float(r["drift_deg"]), ".3f"), size=18)
    if float(r["margin_deg"]) < 0:
        label(664, y + 9, "limit crossed", "#ffac76")
label(
    30,
    313,
    "438 channels    /    0.25 ms integration    /    No feedback    /    Whole body fails all four starts",
    "#b4cde4",
    14,
)
print("</svg>")
