"""Independent out-of-distribution evaluation. Never changes the source checkpoint."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from motionlab.body.anatomy import stand_state, key, measurements
from motionlab.body.subjects import Shape, build, standing
from motionlab.data.artifacts import sha, store, write_csv
from motionlab.data.cohort import latin, labels
from motionlab.data.examples import provenance
from motionlab.evaluation.metrics import result, simulate
from motionlab.experiments.guided import load_controller, BLOCK, PERIOD


def cases(split):
    if split == "diagnosis":
        axes = np.diag([0.04, 0.02, 0.10])
        return (
            [(Shape(), [350, 349, 351, 345, 355, 330, 370, 310, 390, 270, 430])]
            + [
                (Shape(*map(float, row)), [350])
                for row in np.round(1 + np.vstack((axes, -axes)), 5)
            ]
            + [(s, [310, 350, 390]) for s in latin(4, 64123)]
        )
    if split == "validation":
        return [(Shape(), [285, 315, 335, 365, 385, 415])] + [
            (s, [301, 350, 399]) for s in latin(6, 64125)
        ]
    if split == "held":
        # Reserve bodies and widths across the entire trajectory, including diagnostics.
        return [(Shape(), [281, 303, 323, 341, 363, 383, 403, 421])] + [
            (s, [310, 350, 390, 293, 347, 407]) for s in latin(12, 64127)
        ]
    if split == "outer":
        return [
            (s, [310, 350, 390, 293, 347, 407])
            for band in (1, 2)
            for s in latin(6, 64127 + band, band)
        ]
    raise ValueError(split)


def check_target(src, m):
    for i in range(m.nu):
        if m.actuator(i).name != src.actuator(i).name:
            raise ValueError("Actuator order mismatch")
    for k in (
        "jnt_type",
        "jnt_range",
        "jnt_qposadr",
        "eq_data",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_dynprm",
        "geom_friction",
    ):
        if not np.array_equal(getattr(src, k), getattr(m, k)):
            raise ValueError("Changed task physics: " + k)
    if m.opt.timestep != 0.002 or not np.array_equal(m.opt.gravity, src.opt.gravity):
        raise ValueError("Physics mismatch")


def run(web, weights, out):
    torch.set_num_threads(1)
    begin = time.perf_counter()
    src, anchor, net, meta = load_controller(web, weights)
    net.eval()
    rows = []
    out.mkdir(parents=True, exist_ok=False)
    store(
        out / "config.json",
        dict(
            weights=sha(weights),
            source_physics=provenance(src),
            source="350-1-1-1",
            target=labels(cases("diagnosis")),
            reserved={s: labels(cases(s)) for s in ("validation", "held", "outer")},
        ),
    )
    for shape, widths in cases("diagnosis"):
        m = src if shape == Shape() else build(shape)
        check_target(src, m)
        phy = provenance(m)
        for width in widths:
            x = stand_state(m, standing(m, web, width))
            if shape == Shape() and width == 350:
                np.testing.assert_array_equal(x, anchor)
            now = time.perf_counter()
            trial = simulate(m, x, net, BLOCK, PERIOD)
            dt = time.perf_counter() - now
            grade = result(m, trial, 400)
            rows.append(
                dict(
                    case=key(width, shape),
                    mm=width,
                    actual_mm=measurements(m, x)[0] * 1000,
                    physics=phy,
                    reset=hashlib.sha256(x.tobytes()).hexdigest(),
                    **grade,
                    seconds=dt,
                )
            )
            write_csv(out / "evaluation.csv", rows)
            print(
                rows[-1]["case"],
                grade["success"],
                round(grade["physical_prefix_peak_mm"], 2),
                grade["uninterrupted_ticks"],
                grade["first_failure"],
                round(time.perf_counter() - begin, 2),
                flush=True,
            )
    store(
        out / "summary.json",
        dict(
            cases=len(rows),
            hits=sum(r["success"] for r in rows),
            steps=5 * sum(r["attempt_ticks"] for r in rows),
            seconds=time.perf_counter() - begin,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("web", "weights", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
