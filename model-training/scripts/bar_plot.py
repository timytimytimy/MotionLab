"""Static mass bounds for the tested contact geometry only."""

import sys
from pathlib import Path
from upper_common import read


def plot(out):
    rows = [r for r in read(out / "capacity.csv") if r["n"] == "256"]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="880" height="510" viewBox="0 0 880 510"><rect width="100%" height="100%" fill="#101c30"/><g font-family="DejaVu Sans,sans-serif" fill="#ecf2fc">'
    ]

    def label(x, y, t, size=15, color="#ecf2fc"):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{t}</text>'
        )

    label(30, 40, "Static load ceiling   /   fixed upper-body poses", 24)
    label(
        30,
        70,
        "Free hand wrenches  ·  unilateral blade contact  ·  256-sided outer bounds",
        16,
    )
    colors = ["#48d1c5", "#f8c46a"]
    for i, c in enumerate(colors):
        label(30 + i * 110, 102, ["μ = 0.5", "μ = 1.0"][i], 16, c)
    for kg in [0, 5, 10, 15, 20]:
        x = 185 + 30 * kg
        parts.append(
            f'<path d="M{x} 132V460" stroke="#516078" stroke-dasharray="4 4"/>'
        )
        label(x - 7, 124, str(kg) + " kg")
    for i, r in enumerate(rows):
        y = 150 + (i // 2) * 46 + (i % 2) * 17
        if not i % 2:
            label(30, y + 11, r["deg"] + "°   /   T" + r["level"], 17)
        if int(r["outer_empty"]):
            if not i % 2:
                label(196, y + 11, "No feasible mass", 15, "#ed9191")
            continue
        v = float(r["max_outer"])
        parts.append(
            f'<rect x="185" y="{y - 9}" width="{30 * v}" height="10" rx="3" fill="{colors[i % 2]}"/>'
        )
        label(193 + 30 * v, y + 1, f"{v:.3f}", 14, colors[i % 2])
    label(
        30,
        490,
        "Scenario probes only. No tissue support or finger limits. T2 at 90° failed geometry.",
        15,
        "#bccee0",
    )
    (out / "bar.svg").write_text("".join(parts) + "</g></svg>")


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
