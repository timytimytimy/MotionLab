"""Out-of-design perturbations at the foot-supported equilibrium (no pose reset)."""

import argparse
import copy
import csv
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from body_cpu import compile_body
from standing_cpu import controller, fit, trial


def worker(pair):
    ms, axis, lateral, magnitude = pair
    m = compile_body()
    d, _ = fit(m)
    m.opt.timestep = 0.001 * ms
    policy = controller(m, d, lateral=lateral)
    results = []
    for speed in (-magnitude, magnitude):
        start = copy.copy(d)
        # Uniform initial translational velocity models an impulse at the COM.
        # It is not a force exerted at the bar or a torso contact.
        start.qvel[axis] = speed
        state, trace = trial(m, start, policy, seconds=2.0)
        results.append(
            [
                ms,
                "xy"[axis],
                speed,
                speed * m.body_mass.sum(),
                state["result"],
                state["duration_s"],
                state["max_root_drift_m"],
                state["end_speed_m_s"],
                state["min_sampled_foot_N"],
                np.linalg.norm(trace[-1][1:4] - d.qpos[:3]),
            ]
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sagittal-only", action="store_true")
    parser.add_argument("--speed", type=float, choices=[0.02, 0.03], default=0.02)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with get_context("spawn").Pool(args.workers) as pool:
        batches = pool.map(
            worker,
            [
                (ms, axis, not args.sagittal_only, args.speed)
                for ms in (2, 1)
                for axis in (0, 1)
            ],
        )
    with args.output.open("x", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "ms",
                "axis",
                "speed_m_s",
                "impulse_Ns",
                "result",
                "duration_s",
                "peak_drift_m",
                "terminal_speed_m_s",
                "min_sampled_foot_N",
                "terminal_offset_m",
            ]
        )
        for rows in batches:
            writer.writerows(rows)
