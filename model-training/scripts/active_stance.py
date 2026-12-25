"""Isolated test of all 80 leg active laws with unchanged host scales."""

import json
import sys
from contextlib import contextmanager
from pathlib import Path

import mujoco as mj
import opensim as os
from active_transfer import millard
from leg_transfer import fit_tables, sample, with_legs
from passive_audit import RAJ, digest
from step_audit import probe


@contextmanager
def active_legs(m, path):
    if digest(path) != RAJ or mj.get_mjcb_act_gain() is not None:
        raise ValueError("isolated process and pinned model required")
    os.Logger.setLevelString("error")
    o = os.Model(str(path))
    for a in o.getMuscles():
        a.set_ignore_tendon_compliance(True)
    state = o.initSystem()
    table = {}
    for muscle in o.getMuscles():
        a = os.Millard2012EquilibriumMuscle.safeDownCast(muscle)
        i = m.actuator(a.getName()).id
        table[i] = (a, m.actuator_gainprm[i, 2] / a.getMaxIsometricForce())
    if len(table) != 80:
        raise ValueError("leg set changed")

    def gain(model, d, i):
        muscle, scale = table[i]
        return -scale * millard(muscle, d.actuator_length[i], d.actuator_velocity[i])

    ids = list(table)
    old = m.actuator_gaintype[ids].copy()
    try:
        m.actuator_gaintype[ids] = mj.mjtGain.mjGAIN_USER
        mj.set_mjcb_act_gain(gain)
        yield state
    finally:
        mj.set_mjcb_act_gain(None)
        m.actuator_gaintype[ids] = old


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    path = folder / "raj.osim"
    with with_legs(
        folder / "lumbar.osim", fit_tables(list(sample(path))), knee=path
    ) as m:
        with active_legs(m, path):
            for ms in (2, 1):
                for kg in (40, 0, 5):
                    row = probe(m, ms, kg)
                    print(json.dumps(row, allow_nan=False), flush=True)
