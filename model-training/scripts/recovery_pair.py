"""Frozen 40/80 mm comparisons with an evaluation-only 200-250 ms torso push."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
from bridge_pair import RightLeg, write
from dip_balance import COLUMNS, Monitor
from dip_evaluate import Push
from dip_policy import Dip
from recovery_control import Recovery


def fixture(source, task):
    path = source / "cross" if task == "dip" else source
    actor = np.load(path / ("actor.npy" if task == "dip" else "middle11.npy"))
    with np.load(path / "decoder.npz") as z:
        prior = dict(z)
    if actor.shape != (len(prior["basis"]) + 2, 2):
        raise ValueError("decoder")
    return prior, actor


def run(source, folder, task, ms, force, mode):
    key = f"{task}-{mode}-{ms}-{force}"
    prior, actor = fixture(source, task)
    e = (Dip if mode == "original" else Recovery)(prior, ms, task=task)
    b = e.body
    try:
        obs, _ = e.reset(seed=7)
        leg = RightLeg(b)
        monitor = Monitor(b)
        monitor.original = leg.measure
        push = Push(force)
        knee = leg.knee
        knee.test_push = push
        if mode != "original":
            e.connect(monitor, mode)
        states = [e.raw]
        commands = []
        rows = []
        step = b.step

        def observe(a):
            commands.append(a.copy())
            return step(a)

        with (
            patch.object(leg.muscle.case, "step", leg.force),
            patch.object(knee, "step", monitor.after),
            patch.object(b, "step", observe),
        ):
            for i in range(b.horizon):
                prev = b.vcom[0]
                impulse = push.impulse
                req = actor @ obs[:2]
                obs, _, stop, cut, r = e.step(req)
                extra = [0.0] * 4 if mode == "original" else e.extra
                if r["valid_transition"]:
                    states.append(e.raw)
                    leg.finish(e.raw)
                    x = monitor.summarize(r, prev)
                    dx = push.impulse - impulse
                    rows.append(
                        [*x, b.lock, dx, x[18] - dx, *b.session.clock.gaps, *extra]
                    )
                if i % 25 == 24:
                    print(
                        key,
                        i + 1,
                        np.round(
                            [*rows[-1][1:6], rows[-1][24], rows[-1][25], *extra], 5
                        ),
                        flush=True,
                    )
                if stop or cut:
                    break
        if not np.isclose(push.impulse, force * 0.05):
            raise ValueError("push")
        out = {
            "task": task,
            "mode": mode,
            "ms": ms,
            "force_N": force,
            "impulse_Ns": push.impulse,
            "work_J": push.work,
            "attempts": len(commands),
            "valid": len(rows),
            "stop_ms": b.session.clock.steps * ms,
            "success": r["success"],
            "reason": r["reason"],
            "valid_end": r["valid_transition"],
            "peak_drop_mm": max(x[1] for x in rows),
            "peak_side_J": b.surface.peak,
            "lock_max": max(x[25] for x in rows),
            "first": monitor.first,
            "peak_step_error_Ns": push.report(knee)["max_step_error_Ns"],
        }
        print(key, out, flush=True)
        out.update(
            columns=COLUMNS
            + [
                "lock",
                "push_Ns",
                "net_x_error_Ns",
                "gap_l_mm",
                "gap_r_mm",
                "pivot_error_mm",
                "pitch_rad",
                "pitch_rate_rad_s",
                "max_extra_request",
            ],
            trace=np.round(rows, 12).tolist(),
        )
        write(folder / (key + ".json"), out)
        write(
            folder / ("loads-" + key + ".json"),
            {"columns": leg.columns, "trace": np.round(leg.samples, 12).tolist()},
        )
        np.savez_compressed(
            folder / (key + ".npz"),
            obs=states,
            commands=commands,
            names=b.session.names,
        )
    finally:
        e.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--task", choices=["bridge", "dip"], required=True)
    p.add_argument("--ms", type=float, choices=[0.5, 0.25], default=0.5)
    p.add_argument("--force", type=int, nargs="+", choices=[-20, 0, 20], default=[0])
    p.add_argument(
        "--mode", choices=["original", "balance", "hip", "ankle"], default="original"
    )
    a = p.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    for f in a.force:
        run(a.source, a.folder, a.task, a.ms, f, a.mode)
