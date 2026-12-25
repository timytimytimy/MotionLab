"""One-factor donor replay. No parameters saved back to either asset."""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import opensim as osim
from dn_case import Case
from joint_source import digest


def prepare(folder, library):
    path = folder / "rl9.osim"
    if (
        digest(path)
        != "8f30d0b64750b87eb7f705907862590535212b4afd7e919faa3fd7d1683d22ec"
    ):
        raise ValueError(path)
    c = Case(folder, library)
    aligned = copy.copy(c)
    aligned.ft = type(c.ft)(*c.ft)
    slack = c.t["lslack"].copy()
    aligned.ft[2] = slack.ctypes.data
    osim.Logger.setLevelString("error")
    o = osim.Model(str(path))
    s = o.initSystem()
    muscles = list(o.getMuscles())
    ids = [c.names.index(a.getName()) for a in muscles]
    if len(set(ids)) != 80:
        raise ValueError("coverage")
    for a, i in zip(muscles, ids):
        optimal = a.getOptimalFiberLength()
        np.testing.assert_allclose(
            [
                optimal,
                a.getMaxIsometricForce(),
                optimal * np.sin(a.getPennationAngleAtOptimalFiberLength()),
            ],
            [c.t[k][i] for k in ("lopt", "fmax", "pen_h")],
            atol=1e-8,
        )
        slack[i] = a.getTendonSlackLength()
    # Each preset has active, passive, tendon, velocity. Keep muscle-specific passive curves.
    default = copy.copy(aligned)
    default.ft = type(c.ft)(*aligned.ft)
    mi, mf = [c.t[n].copy() for n in ("mc_i", "mc_f")]
    for a, i in zip(muscles, ids):
        curve = osim.Millard2012EquilibriumMuscle.safeDownCast(
            a
        ).getTendonForceLengthCurve()
        np.testing.assert_allclose(curve.getStrainAtOneNormForce(), 0.049)
        preset = int(c.t["mset"][i])
        if preset in (3, 4, 5):
            if not c.model["muscles"][i]["millard_set"].endswith("tendon_calf2"):
                raise ValueError(a.getName())
            k = 4 * preset + 2
            mi[k], mf[k] = mi[2], mf[2]
    default.ft[12], default.ft[13] = mi.ctypes.data, mf.ctypes.data
    # Keep ctypes backing arrays alive across callers.
    aligned.slack = slack
    default.buffers_reference = (slack, mi, mf)
    return o, s, muscles, ids, c, aligned, default


def compare(folder, library):
    o, s, muscles, ids, c, aligned, default = prepare(folder, library)
    for deg in (10, 50, 90):
        for side in "rl":
            for n, x in [("knee_angle", deg), ("hip_flexion", 20)]:
                o.getCoordinateSet().get(n + "_" + side).setValue(
                    s, np.deg2rad(x), False
                )
        o.assemble(s)
        for a in muscles:
            a.setActivation(s, 0.3)
        o.equilibrateMuscles(s)
        o.realizeDynamics(s)
        L = c.t["lopt"] + c.t["lslack"]
        initial = c.t["lopt"].copy()
        L[ids] = [a.getLength(s) for a in muscles]
        initial[ids] = [a.getFiberLength(s) for a in muscles]
        for mode, case in [
            ("native", c),
            ("donor_slack", aligned),
            ("donor_slack_and_standard_tendon", default),
        ]:
            fibers = initial.copy()
            for step in range(1000):
                fibers, F, _ = case.step(L, fibers, 0.3, 0.001)
                if step not in (0, 999):
                    continue
                for a, i in zip(muscles, ids):
                    yield dict(
                        knee_deg=deg,
                        mode=mode,
                        ms=step + 1,
                        name=a.getName(),
                        slack_delta_mm=1000 * (aligned.slack[i] - c.t["lslack"][i]),
                        ref_N=a.getTendonForce(s),
                        model_N=F[i],
                        fiber_change_mm=1000 * (fibers[i] - initial[i]),
                        activation=a.getActivation(s),
                    )


if __name__ == "__main__":
    for r in compare(Path(sys.argv[1]), sys.argv[2]):
        print(json.dumps(r, allow_nan=False))
