"""Conservative veto for measured transverse apparatus sweeps only."""

import csv
import sys
from pathlib import Path

import numpy as np
from native_report import save


def classify(a, b):
    if (
        len(b) != 2
        or {x["side"] for x in b} != {"l", "r"}
        or a["face"] not in ("back", "bench")
    ):
        raise ValueError("coverage")
    if any(
        (x["elevation_deg"], x["level"], x["face"])
        != (a["elevation_deg"], a["level"], "shaft" if a["face"] == "back" else "bench")
        for x in b
    ):
        raise ValueError("posture")
    u = -float(a["x_mm"])
    onset = max(float(x["onset_mm"]) for x in b)
    vertex = min(float(a[k]) for k in ("right_mm", "left_mm"))
    if (
        not np.isfinite(
            [
                u,
                vertex,
                *[float(x["onset_mm"]) for x in b],
                float(a["right_mm"]),
                float(a["left_mm"]),
            ]
        ).all()
        or u <= 0
    ):
        raise ValueError("nonfinite or direction")
    if any(
        float(a["right_mm" if x["side"] == "r" else "left_mm"]) < 0
        and float(x["onset_mm"]) < u - 1e-5
        for x in b
    ):
        raise ValueError("contradiction")
    return {
        "elevation_deg": a["elevation_deg"],
        "face": a["face"],
        "level": a["level"],
        "thorax_mm": u,
        "blade_mm": onset,
        "blade_lead_mm": onset - u,
        "vertex_mm": vertex,
        "status": "inside"
        if vertex < 0
        else ("uncertain" if onset >= u else "separated"),
    }


def join(folder):
    with (folder / "upper.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["face"] != "chest"]
    with (folder / "blade.csv").open() as f:
        b = list(csv.DictReader(f))
    expected = {(str(deg), str(k)) for deg in (0, 30, 60, 90) for k in range(1, 7)}
    if (
        len(rows) != 24
        or len(b) != 48
        or any((r["face"] == "bench") != (r["level"] == "6") for r in rows)
        or {(r["elevation_deg"], r["level"]) for r in rows} != expected
    ):
        raise ValueError("grid")
    return [
        classify(
            a,
            [
                r
                for r in b
                if (r["elevation_deg"], r["level"]) == (a["elevation_deg"], a["level"])
            ],
        )
        for a in sorted(rows, key=lambda a: (int(a["elevation_deg"]), int(a["level"])))
    ]


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    rows = join(folder)
    save(folder, "upper_gate", rows)
    print(
        '<svg xmlns="http://www.w3.org/2000/svg" width="824" height="398" viewBox="0 0 824 398"><rect width="100%" height="100%" fill="#132336"/><g fill="#eaf4fb" font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif" font-size="16"><text x="24" y="39" font-size="21">杠与凳面接近上背时，肩胛骨比胸廓碰撞体提前多少毫米接触？</text>'
    )
    for i, label in enumerate(
        ["抬臂角", "杠 T1", "杠 T2", "杠 T3", "杠 T4", "杠 T5", "凳面"]
    ):
        print(f'<text x="{64 + 114 * i}" y="89" text-anchor="middle">{label}</text>')
    for i, deg in enumerate((0, 30, 60, 90)):
        y = 128 + 50 * i
        print(f'<text x="64" y="{y + 6}" text-anchor="middle">{deg}°</text>')
        for j, r in enumerate(rows[6 * i : 6 * i + 6]):
            x = 178 + 114 * j
            fill = {
                "inside": "#a53637",
                "separated": "#176662",
                "uncertain": "#8c6126",
            }[r["status"]]
            print(
                f'<rect x="{x - 52}" y="{y - 21}" width="104" height="42" rx="4" fill="{fill}"/><text x="{x}" y="{y + 6}" text-anchor="middle">{r["blade_lead_mm"]:+.2f}</text>'
            )
    print(
        '<text x="24" y="342">红色表示胸廓刚触杆时已有肩胛骨顶点越界。负值表示胸廓先接触。</text><text x="24" y="372">T1–T5 为扫描高度。几何测试不代表实际杠位、软组织厚度或负重能力。</text></g></svg>'
    )
