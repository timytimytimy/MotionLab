"""Ablate shoulder transmission, abdominal chain and common leg fiber state."""

import json
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from abdomen import mapped, reference
from active_stance import active_legs
from leg_transfer import fit_tables, sample, with_legs
from moving_routes import Routes, install
from passive_audit import RAJ, digest
from step_audit import probe


def passive(a, L):
    pen = a.getPennationModel()
    fiber = pen.calcFiberLength(L, a.getTendonSlackLength())
    cosine = np.cos(pen.calcPennationAngle(fiber))
    return cosine * a.getFiberForceLengthCurve().calcValue(
        fiber / a.getOptimalFiberLength()
    )


@contextmanager
def shared_fiber(m, path):
    if digest(path) != RAJ:
        raise ValueError(path)
    o = os.Model(str(path))
    for a in o.getMuscles():
        a.set_ignore_tendon_compliance(True)
    _state = o.initSystem()
    table = {
        m.actuator(a.getName()).id: os.Millard2012EquilibriumMuscle.safeDownCast(a)
        for a in o.getMuscles()
    }
    ids = list(table)
    old = m.actuator_biastype[ids].copy()
    previous = mj.get_mjcb_act_bias()

    def bias(model, d, i):
        if i not in table:
            return previous(model, d, i)
        return -model.actuator_gainprm[i, 2] * passive(table[i], d.actuator_length[i])

    try:
        m.actuator_biastype[ids] = mj.mjtBias.mjBIAS_USER
        mj.set_mjcb_act_bias(bias)
        yield
    finally:
        mj.set_mjcb_act_bias(previous)
        m.actuator_biastype[ids] = old


def runs(folder, mode):
    path = folder / "raj.osim"
    if mode not in (
        "shoulder",
        "abdomen",
        "both",
        "unified",
        "sides",
        "chart",
        "chart_abs",
        "chart_work",
    ):
        raise ValueError(mode)
    scales = None
    with ExitStack() as stack:
        if mode in ("unified", "sides", "chart", "chart_abs", "chart_work"):
            m = stack.enter_context(
                mapped(reference(folder / "lumbar.osim"), knee=path, trunk="pivot")
            )
            if mode != "unified":
                from side_check import correct

                correct(m)
                if mode.startswith("chart"):
                    from lumbar_chart import restore_chart

                    factors = restore_chart(m, folder, abdomen=mode != "chart")
                    if mode == "chart_work":
                        from mechanics import TRUNK

                        scales = np.array([factors[n] for n in TRUNK[:3]])
            stack.enter_context(shared_fiber(m, path))
        else:
            m = stack.enter_context(
                with_legs(
                    folder / "lumbar.osim",
                    fit_tables(list(sample(path))),
                    knee=path,
                    trunk=None if mode == "shoulder" else "pivot",
                )
            )
        stack.enter_context(active_legs(m, path))
        if mode != "abdomen":
            stack.enter_context(install(m, Routes(m, folder / "mob7.osim")))
        for ms in (
            (2, 1)
            if mode in ("unified", "sides", "chart", "chart_abs", "chart_work")
            else (2,)
        ):
            for kg in (
                (40, 0, 5)
                if mode in ("unified", "sides", "chart", "chart_abs", "chart_work")
                else (40,)
            ):
                try:
                    r = probe(m, ms, kg, lumbar_scale=scales)
                except ValueError as exc:
                    if "support" not in str(exc):
                        raise
                    r = dict(ms=ms, kg=kg, result=str(exc))
                yield dict(mode=mode, **r)


if __name__ == "__main__":
    for r in runs(Path(sys.argv[1]), sys.argv[2]):
        print(json.dumps(r, allow_nan=False), flush=True)
