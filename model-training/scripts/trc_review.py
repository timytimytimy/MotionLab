"""Cross-check matched physical starts. Never authorize a training episode."""

import csv
import math
import sys
from pathlib import Path


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify(root):
    frames = [240, 654, 1080, 1496, 1911]
    result = []
    for mode in ["", "arm_"]:
        proof = read(root / (mode + "witness.csv"))
        fits = read(root / (mode + "capacity.csv"))
        for ms in ["1", "0.5", "0.25"]:
            rows = read(root / (mode + "bottom_" + ms + ".csv"))
            if [int(r["frame"]) for r in rows] != frames:
                raise ValueError("unpaired")
            for r in rows:
                frame = int(r["frame"])
                if float(r["ms"]) != float(ms):
                    raise ValueError("clock")
                if r["status"] == "unbalanced":
                    if mode or frame not in (654, 1911):
                        raise ValueError("unexpected rejection")
                    continue
                if r["status"] != "diagnostic_only":
                    raise ValueError("lost support")
                for k, v in r.items():
                    if k not in (
                        "status",
                        "worst_axis",
                        "best_abs_residual",
                    ) and not math.isfinite(float(v)):
                        raise ValueError("nonfinite")
                if (
                    max(float(r[x]) for x in ("post_force_N", "post_moment_Nm")) > 1e-6
                    or min(
                        float(r[x]) for x in ("min_rear_N", "min_left_N", "min_right_N")
                    )
                    <= 0
                ):
                    raise ValueError("base support")
                if not mode:
                    continue
                (w,) = [v for v in proof if int(v["frame"]) == frame]
                (low,) = [
                    v
                    for v in fits
                    if int(v["frame"]) == frame
                    and v["group"] == "legs"
                    and v["cone"] == "inner"
                ]
                (high,) = [
                    v
                    for v in fits
                    if int(v["frame"]) == frame
                    and v["group"] == "all"
                    and v["cone"] == "outer"
                ]
                bound = float(w["bound"])
                if (
                    w["axis"] != "T12_L1_FE"
                    or float(w["coefficient"]) != 1
                    or not 0 <= float(low["max_error_Nm"]) <= 1e-6
                    or not math.isclose(
                        bound, float(high["max_error_Nm"]), abs_tol=1e-6
                    )
                    or not bound > 0
                ):
                    raise ValueError("unverified torque deficit")
                result.append(
                    (
                        frame,
                        float(ms),
                        float(r["mean_vertical_N"]) / float(r["weight_N"]),
                        bound,
                    )
                )
    if len(result) != 15:
        raise ValueError("missing trial")
    return result


def plot(rows):
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="820" height="385" font-family="DejaVu Sans" fill="#192d45">',
        '<rect width="820" height="385" fill="#f7fafc"/>',
        '<text x="24" y="36" font-size="23" font-weight="bold">Squat bottom   /   free response</text>',
        '<text x="24" y="66" font-size="15">Five measured arm poses, 438 muscle channels, 100 ms without tracking</text>',
        '<text x="120" y="105" font-weight="bold">Mean support / weight</text>',
        '<text x="470" y="105" font-weight="bold">Static T12-L1 deficit (N m)</text>',
    ]
    for i, (_, ms, v, b) in enumerate(r for r in rows if r[1] == 0.25):
        y = 137 + 41 * i
        out.append(f'<text x="24" y="{y + 6}">Rep {i + 1}</text>')
        for x, width, value, color in [
            (120, v * 236, f"{100 * v:.1f}%", "#067a78"),
            (470, b * 236 / 12, f"{b:.2f}", "#b05225"),
        ]:
            out.append(
                f'<rect x="{x}" y="{y - 8}" width="236" height="16" fill="#e1e9ee"/><rect x="{x}" y="{y - 8}" width="{width:.2f}" height="16" fill="{color}"/><text x="{x + 245}" y="{y + 6}">{value}</text>'
            )
    out.append(
        '<text x="24" y="356" font-size="14">Left: native simulation, 0.25 ms. Right: fixed-pose muscle capacity bound. No external load.</text></svg>'
    )
    return "\n".join(out)


if __name__ == "__main__":
    print(plot(verify(Path(sys.argv[1]))))
