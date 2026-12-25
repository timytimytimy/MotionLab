"""Compare both engines at exactly the same fiber state, before solving for motion."""

import ctypes as ct
import sys
from pathlib import Path

import numpy as np
import opensim as os
from native_report import save
from trunk_pulse import FILES, configure, rows


def audit(folder, lib):
    matched = [r for r in rows(folder) if r["group"] == "torso"]
    o = os.Model(str(folder / FILES["torso"][0]))
    c = configure(o, matched, folder, lib)
    fn = ct.CDLL(lib).law_at_rest
    fn.argtypes = [ct.c_void_p, ct.c_int, ct.c_double, ct.c_double, ct.c_void_p]
    fn.restype = None
    s = o.initSystem()
    for a in o.getMuscles():
        a.setActivation(s, 0.01)
    o.equilibrateMuscles(s)
    o.realizeDynamics(s)
    for r in matched:
        i = c.names.index(r["name"])
        a = o.getMuscles().get(r["source"])
        val = np.empty(3)
        fn(c.ft, i, a.getFiberLength(s), a.getLength(s), val.ctypes.data)
        yield dict(
            name=r["name"],
            family=r["family"],
            fiber=a.getNormalizedFiberLength(s),
            tendon=a.getTendonLength(s) / a.getTendonSlackLength(),
            os_passive=a.getPassiveFiberForce(s) / a.getMaxIsometricForce(),
            dn_passive=val[0],
            os_tendon=a.getTendonForce(s) / a.getMaxIsometricForce(),
            dn_tendon=val[1],
            os_active=a.getActiveForceLengthMultiplier(s),
            dn_active=val[2],
        )


if __name__ == "__main__":
    save(Path(sys.argv[3]), "law", list(audit(Path(sys.argv[1]), sys.argv[2])))
