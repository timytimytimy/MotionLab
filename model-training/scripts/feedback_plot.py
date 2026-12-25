"""Replot measured saturation and net vertical impulse without upstream assets."""

import csv
import sys
from pathlib import Path


def read(f):
    with f.open() as stream:
        return list(csv.DictReader(stream))


def plot(momentum, compare, compat):
    a = read(compare / "compare_F_1.csv")
    b = read(compat / "compat_1.csv")
    c = read(momentum / "impulse_fixed_0.25.csv")
    if (len(a), len(b), len(c)) != (15, 10, 12):
        raise ValueError("coverage")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="580"><rect width="100%" height="100%" fill="#111e30"/><g fill="#eaf3ff" font-family="DejaVu Sans,sans-serif">'
    ]

    def txt(x, y, t, size=15, color="#eaf3ff"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{t}</text>'
        )

    txt(30, 40, "Frozen decoder   /   saturated outputs among 354 shared channels", 23)
    txt(
        30,
        72,
        "1 ms integration   ·   action below 0.001 or above 0.999   ·   no weight updates",
    )
    for n in [0, 100, 200, 300, 354]:
        y = 310 - n * 0.46
        svg.append(f'<path d="M92 {y}H884" stroke="#394a61"/>')
        txt(45, y + 5, n)
    for k, color, title in [
        (0, "#ff927a", "Fiber feedback into old decoder"),
        (1, "#4fe0c8", "Compatible input, separate replay"),
    ]:
        data = [
            int(r["saturated"])
            for r in (b if k else a)
            if (r.get("channel") == "LAT1" if k else r["input"] == "F")
        ]
        if len(data) != 5:
            raise ValueError("grid")
        txt(90 + 415 * k, 104, title, 17, color)
        for i, v in enumerate(data):
            x = 120 + 160 * i + 57 * k
            y = 310 - 0.46 * v
            svg.append(
                f'<rect x="{x}" y="{y}" width="48" height="{310 - y}" fill="{color}" rx="3"/>'
            )
            txt(x + 9, y - 6, v, 15, color)
            if not k:
                txt(x + 24, 336, str(i * 10) + " ms")
    txt(30, 391, "Knee fixture   /   vertical impulse over 100 ms", 22)
    txt(
        30,
        421,
        "Fixed allocation   ·   0.25 ms integration   ·   separate unloaded experiment",
    )
    r = next(
        r for r in c if r["start"] == "0" and r["end"] == "100" and r["axis"] == "z"
    )
    for i, (name, col) in enumerate(
        [
            ("Ground", "ground_Ns"),
            ("Gravity", "gravity_Ns"),
            ("Momentum change", "delta_Ns"),
            ("Residual", "residual_Ns"),
        ]
    ):
        x = 30 + i * 232
        txt(x, 467, name)
        txt(x, 501, f"{float(r[col]):+.5f} N·s", 19, "#4fe0c8")
    txt(
        30,
        554,
        "Impulse balance checks the simulation. Neither experiment demonstrates a successful squat.",
        15,
        "#bdcde3",
    )
    return "".join(svg) + "</g></svg>"


if __name__ == "__main__":
    print(plot(*map(Path, sys.argv[1:])))
