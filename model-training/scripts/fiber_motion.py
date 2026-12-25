"""Prescribed hip/knee/ankle motion, independently integrated OpenSim Millard states."""

import json
import sys
from pathlib import Path

import numpy as np
import opensim as os
from fiber_reference import prepare


def motion(folder, library, alpha):
    o, s, ms, ids, c, _, case = prepare(folder, library)
    for x in o.getCoordinateSet():
        name = x.getName()
        if name.endswith("beta"):
            continue
        x.setDefaultLocked(False)
        params = {
            "knee_angle": (0.22, 0.85),
            "hip_flexion": (0.13, 0.5),
            "ankle_angle": (0.06, 0.05),
        }
        key = name[:-2]
        if key in params:
            amp, bias = params[key]
            f = os.Sine(amp, 4 * np.pi, np.pi / 2, bias)
        else:
            f = os.Constant(x.getDefaultValue())
        x.setPrescribedFunction(f)
        x.setDefaultIsPrescribed(True)
    ctrl = os.PrescribedController()
    varying = alpha == "vary"
    for j, a in enumerate(ms):
        ctrl.addActuator(a)
        ctrl.prescribeControlForActuator(
            a.getName(),
            os.Sine(0.3, 4 * np.pi, j * np.pi / 4, 0.4)
            if varying
            else os.Constant(alpha),
        )
    o.addController(ctrl)
    s = o.initSystem()
    for a in ms:
        a.setActivation(s, 0.4 if varying else alpha)
    o.equilibrateMuscles(s)
    mgr = os.Manager(o)
    mgr.setIntegratorAccuracy(1e-8)
    mgr.initialize(s)
    L = c.t["lopt"] + c.t["lslack"]
    initial = c.t["lopt"].copy()
    initial[ids] = [a.getFiberLength(s) for a in ms]
    states = {k: initial.copy() for k in (1, 2, 4, 8)}
    errors = {k: [] for k in states}
    for i in range(1, 2001):
        t = i * 0.00025
        st = mgr.integrate(t)
        o.realizeDynamics(st)
        if i % 100 == 0:
            if not varying:
                np.testing.assert_allclose(
                    [a.getActivation(st) for a in ms], alpha, atol=1e-7
                )
            np.testing.assert_allclose(
                o.getCoordinateSet().get("knee_angle_r").getValue(st),
                0.85 + 0.22 * np.cos(4 * np.pi * t),
                atol=1e-7,
            )
        L[ids] = [a.getLength(st) for a in ms]
        ref = np.array([a.getTendonForce(st) for a in ms])
        activation = alpha
        if varying:
            activation = np.full(416, 0.4)
            activation[ids] = [a.getActivation(st) for a in ms]
        for k in states:
            if i % k:
                continue
            states[k], F, _ = case.step(L, states[k], activation, k * 0.00025)
            if i % 8 == 0:
                errors[k].append(F[ids] - ref)
    for k, data in errors.items():
        err = np.array(data)
        for j, a in enumerate(ms):
            e = err[:, j]
            yield dict(
                name=a.getName(),
                alpha=alpha,
                step_ms=0.25 * k,
                rms_N=np.sqrt(np.mean(e**2)),
                peak_N=max(abs(e)),
                peak_ms=2 * (int(np.argmax(abs(e))) + 1),
                peak_over_fmax=max(abs(e)) / a.getMaxIsometricForce(),
            )


if __name__ == "__main__":
    for r in motion(
        Path(sys.argv[1]),
        sys.argv[2],
        "vary" if sys.argv[3] == "vary" else float(sys.argv[3]),
    ):
        print(json.dumps(r, allow_nan=False))
