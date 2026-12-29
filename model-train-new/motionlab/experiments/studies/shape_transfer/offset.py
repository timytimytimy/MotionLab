"""Ablate subtracting a constant sensor offset measured once in standing."""

import time
from pathlib import Path

import torch
from motionlab.body.anatomy import key, stand_state
from motionlab.body.subjects import build, standing, Shape
from motionlab.data.artifacts import write_csv
from motionlab.evaluation.metrics import result, simulate
from motionlab.experiments.guided import load_controller, BLOCK, PERIOD
from .transfer import cases, check_target


def offset(net, delta, motor):
    drive = net.controller()
    return lambda state: (drive(state - delta) + delta[-354:] * motor).clamp(0, 1)


def test(web, source, out):
    torch.set_num_threads(1)
    src, anchor, net, _ = load_controller(web, source)
    rows = []
    for shape, widths in cases("diagnosis"):
        m = src if shape == Shape() else build(shape)
        check_target(src, m)
        for width in widths:
            x = stand_state(m, standing(m, web, width))
            for mode in (0, 1):
                a = time.perf_counter()
                ctrl = offset(net, torch.from_numpy(x - anchor), mode)
                trial = simulate(m, x, ctrl, BLOCK, PERIOD)
                grade = result(m, trial, 400)
                rows.append(
                    dict(
                        case=key(width, shape),
                        motor=mode,
                        **grade,
                        seconds=time.perf_counter() - a,
                    )
                )
                print(
                    key(width, shape),
                    mode,
                    grade["success"],
                    round(grade["physical_prefix_peak_mm"], 2),
                    grade["uninterrupted_ticks"],
                    grade["first_failure"],
                    flush=True,
                )
                write_csv(out, rows)


if __name__ == "__main__":
    import sys

    test(*map(Path, sys.argv[1:]))
