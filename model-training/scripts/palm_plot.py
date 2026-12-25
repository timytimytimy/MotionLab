"""Show failure counts separately from the worst surviving joint step."""

import sys, csv
from pathlib import Path

print(
    '<svg xmlns="http://www.w3.org/2000/svg" width="880" height="414"><rect width="880" height="414" fill="#132336"/>'
)


def label(x, y, t, col="#eff4fc", s=15):
    print(
        f'<text x="{x}" y="{y}" font-family="sans-serif" fill="{col}" font-size="{s}">{t}</text>'
    )


label(28, 38, "Hand pose transfer   /   2,746 frames per side", s=22)
for x, t in [
    (28, "Method"),
    (222, "Missing  R / L"),
    (416, "Rib hits  R / L"),
    (600, "Peak joint step  R / L (deg)"),
]:
    label(x, 82, t, "#a4c4db")
for i, (name, root) in enumerate(
    zip(
        [
            "Framewise",
            "With retry",
            "Previous pose",
            "Motion increment",
            "Two candidates",
            "Collision check",
        ],
        sys.argv[1:],
        strict=True,
    )
):
    rows = []
    for side in "rl":
        with (Path(root) / f"palm_{side}.csv").open() as f:
            rows.append(next(csv.DictReader(f)))
    y = 124 + 40 * i
    label(28, y, name)
    label(
        222, y, "   /   ".join(str(int(r["frames"]) - int(r["solved"])) for r in rows)
    )
    label(
        416,
        y,
        "   /   ".join(r["rib_intersections"] for r in rows)
        if i >= 3
        else "unmeasured",
    )
    label(
        600,
        y,
        "   /   ".join(format(float(r["peak_joint_step_deg"]), ".2f") for r in rows),
        "#ffb683",
    )
label(
    28,
    380,
    "Missing includes wrist exclusions. Hits count solved frames only. Input peak steps were 8.05 and 6.39 deg.",
    "#a4c4db",
    14,
)
print("</svg>")
