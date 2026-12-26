"""Reconcile mass, endpoint, dual, and realized nonlinear residuals, keeping the gate closed."""

import csv
import sys
from pathlib import Path

import numpy as np


def load(folder, key):
    with (folder / (key + ".csv")).open() as f:
        return list(csv.DictReader(f))


def verify(folder, prior):
    parts = load(folder, "mass")
    trials = load(folder, "ablation")
    replay = load(folder, "realized")
    torque = load(prior, "torque")
    dual = load(folder, "dual")
    frames = [240, 654, 1080, 1496, 1911]
    if (
        [int(r["frame"]) for r in replay] != frames
        or len(parts) != 25
        or len(trials) != 30
        or len(torque) != 5
    ):
        raise ValueError("incomplete")
    for f, row in zip(frames, replay, strict=True):
        group = [r for r in parts if int(r["frame"]) == f]
        values = {r["part"]: float(r["gravity_Nm"]) for r in group}
        if (
            set(values) != {"arm_r", "arm_l", "head", "thorax", "proximal"}
            or values["proximal"] != 0
        ):
            raise ValueError("mass partition")
        (ref,) = [r for r in torque if int(r["frame"]) == f]
        np.testing.assert_allclose(
            sum(values.values()), float(ref["gravity_Nm"]), atol=1e-6, rtol=0
        )
        res = {}
        for tag, n in [("host", 438), ("without", 380), ("donor", 420)]:
            for cone in ["inner", "outer"]:
                (r,) = [
                    r
                    for r in trials
                    if int(r["frame"]) == f and r["mode"] == tag and r["cone"] == cone
                ]
                if int(r["columns"]) != n or not 0 <= float(r["fd_error_m"]) <= 1e-6:
                    raise ValueError("bank")
                v = float(r["max_residual_Nm"])
                w = [
                    float(t["bound_Nm"])
                    for t in dual
                    if int(t["frame"]) == f and t["mode"] == tag and t["cone"] == cone
                ]
                if not w or not np.isfinite(v) or v <= 0:
                    raise ValueError("proof")
                np.testing.assert_allclose(w, v, atol=1e-6, rtol=0)
                if cone == "inner":
                    res[tag] = v
        np.testing.assert_allclose(
            res["host"], float(ref["shortfall_Nm"]), atol=1e-5, rtol=0
        )
        if (
            int(row["count"]) != 420
            or not 0
            <= float(row["min_activation"])
            <= float(row["max_activation"])
            <= 1
        ):
            raise ValueError("activation")
        for k in ["max_force_error_N", "root_error", "trunk_legs_Nm"]:
            if not 0 <= float(row[k]) <= 1e-6:
                raise ValueError(k)
        actual = float(row["all_realized_Nm"])
        np.testing.assert_allclose(
            [actual, float(row["all_linear_Nm"]), float(row["all_constrained_Nm"])],
            res["donor"],
            atol=1e-6,
            rtol=0,
        )
        yield values, res["host"], actual


def plot(rows):
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="930" height="418" font-family="DejaVu Sans" fill="#192d45"><rect width="100%" height="100%" fill="#f3f6fa"/>'
    ]

    def text(x, y, s, size=14):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}">{s}</text>')

    text(24, 36, "Squat bottom   /   gravity and muscle capacity", 23)
    text(
        24,
        67,
        "Five static resets. Same body masses and contacts. Offline muscle-group substitution only.",
        15,
    )
    text(24, 111, "Gravity at T12-L1 (N m)", 16)
    text(480, 111, "Max residual (N m)", 16)
    text(684, 111, "Original", 15)
    text(810, 111, "Replayed", 15)
    for i, (parts, x, y) in enumerate(rows):
        z = 150 + 42 * i
        text(24, z, "Rep " + str(i + 1))
        start = 88
        for v, c in [
            (parts["thorax"], "#19456b"),
            (parts["head"], "#5571a5"),
            (parts["arm_r"] + parts["arm_l"], "#00766e"),
        ]:
            w = 5.5 * v
            out.append(
                f'<rect x="{start}" y="{z - 17}" width="{w}" height="24" fill="{c}"/><text x="{start + w / 2}" text-anchor="middle" y="{z}" fill="white" font-size="13">{v:.1f}</text>'
            )
            start += w
        text(480, z, "All 84 joint axes")
        text(688, z, f"{x:.3f}")
        text(814, z, f"{y:.3f}")
    text(24, 362, "Left to right: thorax, head and neck, arms with shoulder girdles.")
    text(
        24,
        392,
        "The reduced error is still nonzero. No barbell, no dynamic rollout, no training release.",
    )
    return "".join(out) + "</svg>"


if __name__ == "__main__":
    print(plot(list(verify(*map(Path, sys.argv[1:])))))
