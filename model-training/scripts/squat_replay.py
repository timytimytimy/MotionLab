"""Cross-check public summaries and optionally render a private GroundLink replay.

Positions in metres, plate forces in N, moments in Nm. No inverse dynamics.
All force windows are half open. Last optical endpoint has no subsequent force.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from ground_trial import SOURCES, split
from plate_pair import paired

ROOT = Path(__file__).resolve().parents[1] / "handbook"


def index(root, path, keys):
    with (root / path).open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    table = {tuple(r[k] for k in keys): r for r in rows}
    if len(rows) != len(table):
        raise ValueError("duplicate trial")
    return table


def summary(root=ROOT):
    optics = index(root, "cpu-v18/proxy.csv", ["dev_case"])
    plates = index(root, "cpu-v43/plates.csv", ["trial", "rep", "side"])
    bones = index(root, "cpu-v57/rigid.csv", ["subject", "rep", "side"])
    out = []
    for trial, sha in SOURCES.items():
        person = trial.split("_")[0]
        last = -1
        for rep in "123":
            o = optics.pop((trial + "_" + rep,))
            lo, k, hi = [int(o[s]) for s in ("start", "bottom", "end")]
            if o["source_sha256"] != sha or not last < lo < k < hi:
                raise ValueError("source identity or frame order")
            last = hi
            n = hi - lo
            pair = [plates.pop((trial, rep, s)) for s in "lr"]
            rigid = [bones.pop((person, rep, s)) for s in "lr"]
            if [p["plate"] for p in pair] != ["1", "2"]:
                raise ValueError("plate identity")
            impulses = np.array([float(p["impulse_Ns"]) for p in pair])
            if not np.isfinite(impulses).all() or min(impulses) <= 0:
                raise ValueError("impulses")
            share = impulses / impulses.sum()
            for i, (p, b) in enumerate(zip(pair, rigid, strict=True)):
                if int(p["substeps"]) != 8 * n or int(b["n"]) != n + 1:
                    raise ValueError("optical and analog clocks")
                if not (
                    float(p["marker_margin_mm"]) > 0
                    and float(p["cop_margin_mm"]) >= 0
                    and 0 <= float(p["moment_err_Nmm"]) <= 1e-5
                    and 0
                    < float(p["min_N"])
                    <= float(p["mean_N"])
                    <= float(p["peak_N"])
                    and abs(float(p["share"]) - share[i]) < 1e-8
                    and abs(float(p["mean_N"]) * n / 250 - impulses[i]) < 2e-6
                ):
                    raise ValueError("force receipt")
            drop = float(rigid[0]["drop_mm"])
            if not 0 < drop == float(rigid[1]["drop_mm"]) < np.inf:
                raise ValueError("pelvis")
            out.append(
                {
                    "subject": person,
                    "rep": int(rep),
                    "first": lo,
                    "bottom": k,
                    "end": hi,
                    "descent_ms": 4 * (k - lo),
                    "ascent_ms": 4 * (hi - k),
                    "pelvis_drop_mm": drop,
                    "mean_force_N": (250 * impulses / n).tolist(),
                    "impulse_Ns": impulses.tolist(),
                    "share": share.tolist(),
                }
            )
    if any((optics, plates, bones)):
        raise ValueError("unexpected archive rows")
    return out


def external(p, frame, origin, markers):
    """Average the 8 complete wrenches about each optical marker, fixed over 4 ms."""
    n = len(markers)
    f = p["force"].T @ frame.T
    c = (p["center_of_pressure"].T / 1000 - origin) @ frame.T
    free = p["Tz"].T @ frame.T / 1000
    o = (p["corners"].mean(1) / 1000 - origin) @ frame.T
    at_origin = p["moment"].T @ frame.T / 1000 + np.cross(o, f)
    np.testing.assert_allclose(at_origin, np.cross(c, f) + free, atol=1e-8, rtol=0)
    forces = f.reshape(n, 8, 3).mean(1)
    m = at_origin.reshape(n, 8, 3).mean(1)
    result = m[:, None] - np.cross(markers, forces[:, None])
    if not np.isfinite(result).all():
        raise ValueError("marker moment")
    return forces, result


def trace(points, offset, frame, origin, indices, plates, receipts):
    sides = [
        external(plates[i], frame, origin, points[:, j, :3])
        for j, i in enumerate(indices)
    ]
    force = np.stack([x[0] for x in sides], axis=1)
    moment = np.stack([x[1] for x in sides], axis=1)
    clips = []
    for r, (lo, k, hi) in zip(receipts, split(points), strict=True):
        if [offset + t for t in (lo, k, hi)] != [r["first"], r["bottom"], r["end"]]:
            raise ValueError("different segment")
        np.testing.assert_allclose(
            force[lo:hi, :, 2].sum(0) / 250, r["impulse_Ns"], atol=1e-6, rtol=0
        )
        clips.append(
            {
                "markers_m": points[lo : hi + 1].tolist(),
                "force_N": force[lo:hi].tolist(),
                "external_Nm": moment[lo:hi].tolist(),
            }
        )
    return clips


def render(rows, clips=None):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    payload = json.dumps({"rows": rows, "clips": clips}, allow_nan=False)
    return template.replace("/*DATA*/null", payload.replace("<", r"\u003c"))


def overview(rows):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="940" height="460" viewBox="0 0 940 460">',
        '<rect width="940" height="460" fill="#f3f7f9"/>',
        '<g fill="#183348" font-family="system-ui,sans-serif" font-size="16">',
        '<text x="30" y="44" font-weight="bold" font-size="23">深蹲节奏与竖直冲量</text>',
        '<text x="908" y="42" text-anchor="end">GroundLink　/　两人六次开发记录</text>',
    ]
    for x, label in [
        (30, "试次"),
        (150, "下蹲 + 起身（秒）"),
        (610, "骨盆下降"),
        (770, "左脚冲量份额"),
    ]:
        svg.append(f'<text x="{x}" y="94" fill="#48697a">{label}</text>')
    svg.append('<path d="M840 112V389" stroke="#9db1bd" stroke-dasharray="4 3"/>')
    for i, r in enumerate(rows):
        y = 130 + 47 * i
        label = f"{r['subject'].upper()} · {r['rep']}"
        svg.append(f'<text x="30" y="{y + 6}">{label}</text>')
        x = 150
        for field, color in [("descent_ms", "#007b75"), ("ascent_ms", "#465eaa")]:
            ms = r[field]
            w = ms / 5
            svg.extend(
                [
                    f'<rect x="{x}" y="{y - 16}" width="{w}" height="32" fill="{color}"/>',
                    f'<text x="{x + w / 2}" y="{y + 6}" text-anchor="middle" fill="white">{ms / 1000:.3f}</text>',
                ]
            )
            x += w
        share = 100 * r["share"][0]
        x = 840 + 27 * (share - 50)
        svg.extend(
            [
                f'<text x="610" y="{y + 6}">{r["pelvis_drop_mm"] / 10:.1f} cm</text>',
                f'<circle cx="{x}" cy="{y}" r="5" fill="#007b75"/>',
                f'<text x="852" y="{y + 6}">{share:.2f}%</text>',
            ]
        )
    svg.append(
        '<text x="30" y="431" fill="#48697a">绿色为下蹲，蓝色为起身。虚线标记双脚均分的位置，仅供比较。</text></g></svg>'
    )
    return "\n".join(svg) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest", type=Path, help="new directory")
    ap.add_argument("--ground", type=Path, help="private D0_GROUND directory")
    args = ap.parse_args()
    rows = summary()
    clips = None
    dest = args.dest.resolve()
    if args.ground:
        if dest.is_relative_to(ROOT.parent.parent):
            raise ValueError("keep derived motion outside the repository")
        clips = []
        for i, key in enumerate(SOURCES):
            file = args.ground / key.rsplit("_squat_", 1)[0] / (key + ".c3d")
            points, offset, frame, origin, ids, plates, _, _ = paired(file, whole=True)
            clips.extend(
                trace(
                    points, offset, frame, origin, ids, plates, rows[3 * i : 3 * i + 3]
                )
            )
    html = render(rows, clips)
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "overview.svg").write_text(overview(rows), encoding="utf8")
    (dest / "squat.html").write_text(html, encoding="utf8")
    (dest / "summary.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    if clips:
        with (dest / "wrenches.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                ["person", "rep", "frame", "side", "fx_N", "fy_N", "fz_N"]
                + [
                    site + "_" + axis + "_Nm"
                    for site in ("trochanter", "knee", "ankle")
                    for axis in "xyz"
                ]
            )
            for r, c in zip(rows, clips, strict=True):
                for t, (force, moment) in enumerate(
                    zip(c["force_N"], c["external_Nm"], strict=True)
                ):
                    for j, side in enumerate("lr"):
                        w.writerow(
                            [
                                r["subject"],
                                r["rep"],
                                r["first"] + t,
                                side,
                                *force[j],
                                *np.ravel(moment[j]),
                            ]
                        )
    print(
        f"{len(rows)} intervals, {len(clips or [])} optical clips, no training labels"
    )


if __name__ == "__main__":
    main()
