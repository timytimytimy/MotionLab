"""Native equality equation at the pre-integration state, using cached mj_step2 fields."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from native_contact import native
from native_report import save
from native_shoulder import Extra


def budget(folder, lib, ms):
    peaks = {}

    def watch(m, d, t):
        jacc = np.zeros(d.nefc)
        mj.mj_mulJacVec(m, d, jacc, d.qacc)
        for i in np.flatnonzero(d.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY):
            n = m.joint(m.eq_obj1id[d.efc_id[i]]).name
            if not n.startswith(("wrist_hand", "knee_angle_")):
                continue
            scale = (
                1000 if m.joint(n).type[0] == mj.mjtJoint.mjJNT_SLIDE else 180 / np.pi
            )
            k, b, imp, _ = d.efc_KBIP[i]
            x = d.efc_pos[i] * scale
            if abs(x) <= abs(peaks.get(n, {}).get("value", 0)):
                continue
            f = d.efc_force[i]
            factor = -scale / (k * imp)
            a = factor * jacc[i]
            v = factor * b * d.efc_vel[i]
            soft = factor * d.efc_R[i] * f
            peaks[n] = dict(
                step_ms=ms,
                axis=n,
                t_ms=t,
                value=x,
                unit="mm" if scale == 1000 else "deg",
                force_SI=f,
                accel=a,
                velocity=v,
                compliance=soft,
                balance_error=x - a - v - soft,
                law_error=d.efc_aref[i] + b * d.efc_vel[i] + k * imp * d.efc_pos[i],
            )

    native(folder, lib, ms, "elliptic", 500, Extra(folder), observer=watch)
    if len(peaks) != 18:
        raise ValueError(peaks.keys())
    return list(peaks.values())


if __name__ == "__main__":
    save(
        Path(sys.argv[3]),
        "soft" + sys.argv[4],
        budget(Path(sys.argv[1]), sys.argv[2], float(sys.argv[4])),
    )
