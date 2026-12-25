"""Small-multiple paired measurements on the same development frames."""

import csv
import sys
from pathlib import Path

import numpy as np


def plot(path):
    def group(file, key=None, value=None):
        with (path / (file + ".csv")).open() as f:
            data = [r for r in csv.DictReader(f) if not key or r[key] == value]
        if [int(r["rep"]) for r in data] != list(range(1, 6)):
            raise ValueError(file)
        return data

    cases = [
        group("replay", "mapping", "surface"),
        group("replay", "mapping", "centers"),
        group("pelvis", "mode", "pelvis"),
        group("feet"),
    ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="920" height="435" font-family="DejaVu Sans" fill="#192d45">',
        '<rect width="920" height="435" fill="#f7fafc"/>',
        '<text x="26" y="39" font-size="24" font-weight="bold">Squat replay   /   5 repetitions, 982 frames</text>',
        '<text x="26" y="69" font-size="15">One subject. Each dot is a peak for one repetition. Labels show the median in mm.</text>',
    ]
    for i, name in enumerate(
        ["Skin proxies", "Joint centers", "+ Pelvis markers", "+ Foot tracking"]
    ):
        svg.append(f'<text x="26" y="{157 + i * 58}" font-size="16">{name}</text>')
    for col, (metric, title) in enumerate(
        [
            ("peak_horizontal_error_mm", "Horizontal marker error"),
            ("penetration_mm", "Floor penetration"),
        ]
    ):
        x = 210 + col * 350
        scale = 270 / (45 if col == 0 else 25)
        svg.append(f'<text x="{x}" y="111" font-weight="bold">{title}</text>')
        for i, rows in enumerate(cases):
            ys = 150 + i * 58
            v = [float(r[metric]) for r in rows]
            m = np.median(v)
            color = ["#a04e34", "#3464a2", "#7257a5", "#007e79"][i]
            svg.append(f'<path d="M{x} {ys}h270" stroke="#d7dfe7"/>')
            for j, y in enumerate(v):
                svg.append(
                    f'<circle cx="{x + y * scale:.1f}" cy="{ys + (j - 2) * 7}" r="3.5" fill="{color}"/>'
                )
            svg.append(
                f'<text x="{x + 286}" y="{ys + 6}" font-size="16" fill="{color}">{m:.1f}</text>'
            )
    svg.append(
        '<text x="26" y="406" font-size="14">Offline kinematics only. Foot tracking uses marker observations and cannot validate contact forces.</text></svg>'
    )
    return "\n".join(svg)


if __name__ == "__main__":
    print(plot(Path(sys.argv[1])))
