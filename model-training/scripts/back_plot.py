"""Plot first contact sensitivity, in millimetres, from back_atlas.py."""

import csv
import sys
from pathlib import Path


def plot(path):
    groups = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["layer"] == "skin":
                k = int(r["deg"]), int(r["level"])
                groups.setdefault(k, {})[r["fit"]] = float(r["advance_mm"])
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="486" font-family="DejaVu Sans" fill="#192d45">',
        '<rect width="800" height="486" fill="#f7fafc"/>',
        '<text x="28" y="37" font-size="23" font-weight="bold">Bar position relative to first skin contact</text>',
        '<text x="28" y="65" font-size="15">Static atlas  /  29 mm shaft  /  signed offset in mm</text>',
        '<text x="30" y="106" fill="#08716a">Rigid</text>',
        '<text x="97" y="106" fill="#ab4514">Scaled</text>',
        '<text x="280" y="106">Gap</text><text x="475" y="106">Past first contact</text>',
        '<path d="M418 116 V438" stroke="#51677e" stroke-dasharray="4 3"/>',
    ]
    flips = 0
    for i, ((deg, level), pair) in enumerate(sorted(groups.items())):
        y = 142 + i * 44
        svg.append(f'<text x="28" y="{y + 4}">{deg}°  /  T{level}</text>')
        flips += (pair["rigid"] >= 0) != (pair["similarity"] >= 0)
        for key, off, color in [("rigid", -9, "#08716a"), ("similarity", 9, "#ab4514")]:
            v = pair[key]
            x = 418 + v * 17
            anchor = "start" if v >= 0 else "end"
            dx = 6 if v >= 0 else -6
            svg.extend(
                [
                    f'<rect x="{min(418, x):.1f}" y="{y + off - 5}" width="{abs(v) * 17:.1f}" height="10" fill="{color}"/>',
                    f'<text x="{x + dx:.1f}" y="{y + off + 5}" font-size="14" fill="{color}" text-anchor="{anchor}">{v:+.1f}</text>',
                ]
            )
    svg.append(
        f'<text x="28" y="465" font-size="15">{flips} of {len(groups)} contact classifications change. Offsets do not measure pressure.</text></svg>'
    )
    return "\n".join(svg)


if __name__ == "__main__":
    print(plot(Path(sys.argv[1])))
