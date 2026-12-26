"""Surface-marker excursion on the five development repetitions only."""

import argparse
from itertools import islice
from pathlib import Path

import numpy as np
from d0_trc import intervals, read


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm < 1e-9):
        raise ValueError("degenerate marker frame")
    return x / norm


def angles(p, o):
    hip, knee, ankle, heel, toe, _ = p.transpose(2, 0, 1, 3)
    foot = toe - heel
    shin = knee - ankle
    f = unit(foot[:, :, :2])
    incline = np.arctan2((shin[:, :, :2] * f).sum(2), shin[:, :, 2])
    pitch = np.arctan2(foot[:, :, 2], np.linalg.norm(foot[:, :, :2], axis=2))
    side = unit(hip[:, 0] - hip[:, 1])
    anterior = (o[:, :, 0] - o[:, :, 1]).mean(1)
    up = unit(np.cross(anterior, side))
    forward = np.cross(side, up)
    thigh = knee - hip
    flex = np.arctan2((thigh * forward[:, None]).sum(2), -(thigh * up[:, None]).sum(2))
    return np.degrees(np.stack([incline, pitch, incline + pitch, flex], axis=2))


def audit(path):
    _, p, o, _ = read(path)
    x = angles(p, o)
    for a, k, b in islice(intervals(p), 5):
        print(
            "frame",
            k + 1,
            "L/R shank, foot, relative, thigh proxies [deg]",
            np.round(x[k], 1),
            "peak excursions",
            np.round((x[a:b] - x[a]).max(axis=0), 1),
        )


def capacity(reference, out):
    """Isolated angle probes only. No alternate limits, simulation or training poses."""
    import csv

    import mujoco as mj
    from fiber_fixedpoint import stationary
    from high_knee import check_model
    from mechanics import arms
    from rib_backward import DiscreteTrial

    with np.load(reference) as a:
        check_model(a)
        if (
            str(a["provenance"]) != "synthetic-web-ik"
            or a["reset_allowed"]
            or a["bar_kg"]
        ):
            raise ValueError("expected an unloaded offline reference")
        bottom = a["qpos"][a["com"][:, 2].argmin()].copy()
    e = DiscreteTrial(task="dip", posture="girdle", ms=0.5, horizon=300)
    e.reset(seed=7)
    try:
        b = e.session.cache["reset"][0]
        m = e.m
        d = mj.MjData(m)

        def geometry(q):
            d.qpos[:] = q
            mj.mj_forward(m, d)
            b.routes.apply(m, d)
            return d.actuator_length[b.ids].copy()

        with out.open("x") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(
                [
                    "side",
                    "axis",
                    "deg",
                    "within_source",
                    "passive_Nm",
                    "min_Nm",
                    "max_Nm",
                    "max_arm_error_mm",
                    "peak_passive_N",
                    "muscle",
                ]
            )
            for side in "rl":
                for key, grid in [
                    ("ankle_angle", range(20, 41)),
                    ("hip_flexion", range(105, 136)),
                ]:
                    j = m.joint(key + "_" + side)
                    for angle in grid:
                        q = bottom.copy()
                        q[j.qposadr[0]] = np.radians(angle)
                        h = np.zeros_like(q)
                        h[j.qposadr[0]] = 1e-6
                        derivative = (geometry(q + h) - geometry(q - h)) / 2e-6
                        L = geometry(q)
                        arm = arms(m, d, np.eye(m.nv))[b.ids, j.dofadr[0]]
                        lo, hi = [
                            stationary(b.case, L, np.full(416, x))[1]
                            for x in (0.0, 1.0)
                        ]
                        if not np.isfinite([arm, derivative, lo, hi]).all():
                            raise ValueError("nonfinite muscle response")
                        np.testing.assert_allclose(arm, -derivative, atol=1e-6, rtol=0)
                        passive = lo @ arm
                        diff = arm * (hi - lo)
                        i = np.argmax(lo * (abs(arm) > 1e-6))
                        w.writerow(
                            [
                                side,
                                key,
                                angle,
                                int(np.radians(angle) <= j.range[1]),
                                *np.round(
                                    [
                                        passive,
                                        passive + np.minimum(diff, 0).sum(),
                                        passive + np.maximum(diff, 0).sum(),
                                        1000 * np.max(abs(arm + derivative)),
                                        lo[i],
                                    ],
                                    6,
                                ),
                                b.case.names[i],
                            ]
                        )
    finally:
        e.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    audit(args.archive)
    capacity(args.reference, args.out)
