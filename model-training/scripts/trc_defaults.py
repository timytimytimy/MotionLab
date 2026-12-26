"""Isolate optional Thelen properties from the process-global OpenSim type registry."""

import sys
import threading
from pathlib import Path

import opensim as os
from joint_source import checked
from native_report import save

LOCK = threading.RLock()
FIELDS = (
    "FmaxMuscleStrain",
    "FmaxTendonStrain",
    "KshapeActive",
    "KshapePassive",
    "Af",
    "Flen",
)


def profile(a):
    t = os.Thelen2003Muscle.safeDownCast(a)
    return {n: getattr(t, "get_" + n)() for n in FIELDS}


def lumbar(folder):
    # Only use in a dedicated single-threaded OpenSim worker.
    path = checked(folder, "torso")
    with LOCK:
        old = os.Model.getDefaultInstanceOfType("Thelen2003Muscle").clone()
        try:
            os.Model.registerType(os.Thelen2003Muscle())
            return os.Model(str(path))
        finally:
            os.Model.registerType(old)


def audit(folder):
    os.Logger.setLevelString("error")

    def record(label, o):
        s = o.initSystem()
        a = o.getMuscles().get("LTpT_T12_l")
        a.setActivation(s, 0)
        o.equilibrateMuscles(s)
        o.realizeDynamics(s)
        return dict(order=label, **profile(a), force_N=a.getTendonForce(s))

    yield record("clean", lumbar(folder))
    arm = os.Model(str(checked(folder, "arm")))
    yield record("arm_then_raw", os.Model(str(checked(folder, "torso"))))
    yield record("arm_then_isolated", lumbar(folder))
    yield record("restore_registry", os.Model(str(checked(folder, "torso"))))
    del arm


if __name__ == "__main__":
    folder, dest = map(Path, sys.argv[1:])
    save(dest, "registry", list(audit(folder)))
