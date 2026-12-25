"""Recompute the original stance fit and all force limits with changed elbow pose."""

import sys
from pathlib import Path

import numpy as np

from joint_start import solve
from knee_native import probe
from knee_witness import Captured
from native_report import save


class Arm:
    def __init__(self, deg):
        self.deg = deg

    def arm_pose(self, pose, m):
        for side in "rl":
            name = "elbow_flex_" + side
            low, high = m.joint(name).range
            if not low <= np.radians(self.deg) <= high:
                raise ValueError("elbow")
            pose[name] = np.radians(self.deg)

    def __call__(self, A, lo, hi, target, names, axes, lengths):
        records = []
        for key, prefix in [
            ("left_ac", ("acromioclavicular_r1_l", "acromioclavicular_r2_l")),
            ("girdle", ("acromioclavicular", "sternoclavicular")),
            (
                "arm",
                (
                    "acromioclavicular",
                    "sternoclavicular",
                    "elv_angle",
                    "shoulder_elv",
                    "shoulder_rot",
                    "elbow_flex",
                    "pro_sup",
                ),
            ),
            ("trunk", ("flex_extension", "T12_L1_FE")),
            ("all", ("",)),
        ]:
            ids = [i for i, n in enumerate(axes) if n.startswith(prefix)]
            r, d = solve(A[ids], lo, hi, target[ids])[2:4]
            if abs(np.linalg.norm(r) - d) > 1e-6:
                raise ValueError("dual")
            records.append(
                {
                    "elbow_deg": self.deg,
                    "group": key,
                    "axes": len(ids),
                    "norm": np.linalg.norm(r),
                    "lower_bound": d,
                    "largest_axis": axes[ids[np.argmax(abs(r))]],
                    "peak": max(abs(r)),
                }
            )
        raise Captured(records)


if __name__ == "__main__":
    folder, lib, out, deg = sys.argv[1:]
    try:
        probe(
            Path(folder),
            lib,
            1,
            90,
            True,
            True,
            equilibrium="static",
            audit=Arm(int(deg)),
        )
    except Captured as record:
        save(Path(out), "arm_" + deg, record.args[0])
