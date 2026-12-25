"""Passive only. Hold knee angles out; never optimize on balance or task scores."""

import json
import sys
from contextlib import contextmanager
from pathlib import Path

import mujoco as mj
import numpy as np
from abdomen import mapped, reference
from passive_audit import RAJ, build, digest, project
from step_audit import probe

NAMES = [
    base + "_" + s
    for base in ("glmax3", "bfsh", "bflh", "semimem", "semiten")
    for s in "rl"
]


def sample(path):
    import opensim as os

    if digest(path) != RAJ:
        raise ValueError(path)
    os.Logger.setLevelString("error")
    o = os.Model(str(path))
    state = o.initSystem()
    muscles = {n: o.getMuscles().get(n) for n in NAMES}
    for knee in [0, 30, 60, 90, 120, 15, 45, 75, 105]:
        for hip in range(-10, 111, 5):
            for side in "rl":
                for key, value in [("hip_flexion_", hip), ("knee_angle_", knee)]:
                    c = o.getCoordinateSet().get(key + side)
                    if not c.getRangeMin() <= np.deg2rad(value) <= c.getRangeMax():
                        raise ValueError(key)
                    c.setValue(state, np.deg2rad(value))
            for a in muscles.values():
                a.setActivation(state, 0)
            o.equilibrateMuscles(state)
            o.realizeDynamics(state)
            for n, a in muscles.items():
                yield (
                    n,
                    hip,
                    knee,
                    a.getLength(state),
                    a.getPassiveFiberForce(state) / a.getMaxIsometricForce(),
                )


def fit_tables(data):
    tables = {}
    for n in NAMES:
        points = sorted((x, y) for key, _, k, x, y in data if key == n and k % 30 == 0)
        x, y = np.array(points).T
        tables[n] = x, y
    return tables


def lookup(table, length):
    x, y = table
    if length < x[0] and y[0] < 1e-6:
        return 0.0
    if not x[0] <= length <= x[-1]:
        raise ValueError("outside leg donor support")
    return float(np.interp(length, x, y))


def cross_validate(data, tables, *, knee=None):
    if knee is None:
        m = build(False)
    else:
        from knee_frames import candidate

        m = candidate(knee)
    d = mj.MjData(m)
    for n, h, k, x, y in data:
        if k % 30 == 0:
            continue
        for side in "rl":
            d.joint("hip_flexion_" + side).qpos[0] = np.deg2rad(h)
            d.joint("knee_angle_" + side).qpos[0] = np.deg2rad(k)
        project(m, d)
        i = m.actuator(n).id
        length = d.actuator_length[i]
        try:
            prediction = lookup(tables[n], length)
        except ValueError:
            prediction = None
        yield [
            n,
            h,
            k,
            x,
            y,
            length,
            -d.actuator_force[i] / m.actuator_gainprm[i, 2],
            prediction,
        ]


@contextmanager
def with_legs(path, tables, *, knee=None, trunk=None):
    with mapped(reference(path), knee=knee, trunk=trunk) as m:
        original = mj.get_mjcb_act_bias()
        ids = {m.actuator(n).id: table for n, table in tables.items()}

        def bias(model, data, i):
            if i in ids:
                return (
                    -lookup(ids[i], data.actuator_length[i])
                    * model.actuator_biasprm[i, 2]
                )
            return original(model, data, i)

        m.actuator_biastype[list(ids)] = mj.mjtBias.mjBIAS_USER
        mj.set_mjcb_act_bias(bias)
        try:
            yield m
        finally:
            mj.set_mjcb_act_bias(original)


def stance(path, tables, *, knee=None, steps=(2, 1, 0.5, 0.25)):
    with with_legs(path, tables, knee=knee) as m:
        for ms in steps:
            for kg in (0, 5, 40):
                try:
                    yield probe(m, ms, kg)
                except ValueError as exc:
                    if "support" not in str(exc):
                        raise
                    yield dict(ms=ms, kg=kg, result=str(exc))


if __name__ == "__main__":
    data = list(sample(Path(sys.argv[1])))
    tables = fit_tables(data)
    for row in cross_validate(data, tables):
        print(json.dumps(row))
    if len(sys.argv) > 2:
        for row in stance(Path(sys.argv[2]), tables):
            print(json.dumps(row), flush=True)
