"""Offline force-law ablation. No gain, assistive force or parameter edited in the host."""

import json
import sys
from pathlib import Path

import numpy as np
import opensim as os
from mechanics import build, gain
from passive_audit import RAJ, decode, digest


def millard(a, length, speed):
    # Fixed fiber height, inextensible tendon. Respect OpenSim minimum fiber length.
    pen = a.getPennationModel()
    fiber = pen.calcFiberLength(length, a.getTendonSlackLength())
    cosine = np.cos(pen.calcPennationAngle(fiber))
    l0 = a.getOptimalFiberLength()
    velocity = speed * cosine / (l0 * a.getMaxContractionVelocity())
    fl = a.getActiveForceLengthCurve().calcValue(fiber / l0)
    fv = a.getForceVelocityCurve().calcValue(velocity)
    return a.getMaxIsometricForce() * cosine * fl * fv


def ablate(path, rows, *, arm=False):
    from paired_mechanics import MOB

    if digest(path) != (MOB if arm else RAJ):
        raise ValueError(path)
    os.Logger.setLevelString("error")
    o = os.Model(str(path))
    for a in o.getMuscles():
        a.set_ignore_tendon_compliance(True)
    _state = o.initSystem()
    for r in rows:
        a = os.Millard2012EquilibriumMuscle.safeDownCast(o.getMuscles().get(r["donor"]))
        if a is None:
            raise ValueError(r["name"])
        for i, v in enumerate([-0.1, 0.0, 0.1]):
            truth = r["F"][1][i]

            base = r["F"][0][i]
            donor = millard(a, r["L"][1], v)
            port = millard(a, r["L"][0], v)
            # Distinguish active law from Fmax scale using the same physical speed.
            u, b = r["scale"]
            yield [
                r["name"],
                r["p"],
                v,
                truth,
                donor,
                base,
                port * u / b,
                port,
                u,
                b,
                *r["R"],
            ]


def generic():
    a = os.Millard2012EquilibriumMuscle()
    m = build(False)
    for i in range(m.nu):
        act = m.actuator(i)
        f, t = decode(act.lengthrange, act.gainprm[:2])
        for length in [0.75, 1, 1.25]:
            for speed in [-0.25, 0.0, 0.25]:
                y = (
                    gain(m, i, t + f * length, speed * f * act.gainprm[6])
                    / act.gainprm[2]
                )
                z = a.getActiveForceLengthCurve().calcValue(
                    length
                ) * a.getForceVelocityCurve().calcValue(speed)
                yield [act.name, length, speed, y, z, t + f * length]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        with open(sys.argv[2]) as source:
            for row in ablate(
                Path(sys.argv[1]), map(json.loads, source), arm="arm" in sys.argv
            ):
                print(json.dumps(row, allow_nan=False))
    else:
        for row in generic():
            print(json.dumps(row, allow_nan=False))
