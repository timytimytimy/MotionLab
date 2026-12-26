"""Decompose isometric extension scale, without changing any force or muscle law."""

import sys
from pathlib import Path

import numpy as np
import opensim as os
from dn_case import load
from joint_source import checked
from native_report import save
from trc_capacity import Captured, Static, probe


def donor(folder):
    os.Logger.setLevelString("error")
    model = os.Model(str(checked(folder, "torso")))
    state = model.initSystem()
    c = model.getCoordinateSet().get("L1_T12_Flex_Ext")
    result = {}
    for muscle in model.getMuscles():
        n = muscle.getName()
        if n.startswith(("IL_R", "LTpT_")) and muscle.computeMomentArm(state, c) > 1e-6:
            result[n] = muscle.getMaxIsometricForce()
    if len(result) != 40:
        raise ValueError("donor layout")
    return result


class Strength(Static):
    def __call__(self, A, lo, hi, target, names, axes, lengths):
        lever = A[list(axes).index("T12_L1_FE")]
        keys = [names.index(n) for n in self.ref]
        if not np.all(lever[keys] > 0):
            raise ValueError("sign")
        for k in keys:
            if self.bank[k]["name"] != names[k]:
                raise ValueError("order")
        own = np.array([self.bank[k]["max_isometric_force"] for k in keys])
        other = np.array(list(self.ref.values()))
        r = lever[keys]
        pos = lever > 1e-9
        if pos[416:].any():
            raise ValueError("extra extensor")
        gross = (
            lever[:416][pos[:416]]
            @ np.array([x["max_isometric_force"] for x in self.bank])[pos[:416]]
        )
        self.row = {
            "channels": len(keys),
            "host_sum_N": sum(own),
            "donor_sum_N": sum(other),
            "host_nominal_Nm": r @ own,
            "donor_scale_only_Nm": r @ other,
            "host_endpoint_Nm": r @ hi[keys],
            "all_host_extensor_nominal_Nm": gross,
            "all_host_extensor_endpoint_Nm": lever[pos] @ hi[pos],
            "required_Nm": self.gravity[6 + list(axes).index("T12_L1_FE")],
        }
        self.families = [
            {
                "name": names[k],
                "host_fmax": a,
                "donor_fmax": b,
                "lever_m": lever[k],
                "host_high_N": hi[k],
            }
            for k, a, b in zip(keys, own, other, strict=True)
        ]
        raise Captured()


if __name__ == "__main__":
    folder, lib, source, dest = map(Path, sys.argv[1:])
    bank = load(folder)[0]["muscles"]
    ref = donor(folder)
    rows = []
    for i, f in enumerate([240, 654, 1080, 1496, 1911], 1):
        audit = Strength()
        audit.bank = bank
        audit.ref = ref
        try:
            probe(folder, str(lib), source / f"dev01_{i}.npz", f, 0.5, audit=audit)
        except Captured:
            rows.append(dict(frame=f, **audit.row))
            print(rows[-1], flush=True)
            if i == 1:
                save(dest, "matched", audit.families)
        else:
            raise RuntimeError("missing probe")
    save(dest, "strength", rows)
