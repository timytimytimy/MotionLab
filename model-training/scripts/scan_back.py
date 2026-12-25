"""Differentiate zero active force from zero effective lever arm on a pose grid."""

import csv
import itertools
import sys

import mujoco as mj
import numpy as np
from body_cpu import compile_body, project


def scan(m):
    ids = [
        m.actuator(n).id
        for n in (
            "LAT1",
            "LAT1_left",
            "LAT2",
            "LAT2_left",
            "LAT3",
            "LAT3_left",
            "LTpT_T1_r",
            "LTpT_T1_l",
        )
    ]
    rows = []
    d = mj.MjData(m)
    moment = np.zeros((m.nu, m.nv))
    for plane, elev, rot, back in itertools.product(
        (-60, 0, 60, 110), (15, 45, 80, 110, 140), (-50, 0, 50), (-20, 0, 10)
    ):
        mj.mj_resetData(m, d)
        for side in "rl":
            for key, angle in zip(
                ("elv_angle", "shoulder_elv", "shoulder_rot"), (plane, elev, rot)
            ):
                d.joint(key + "_" + side).qpos[0] = np.radians(angle)
        d.joint("flex_extension").qpos[0] = np.radians(back)
        basis = project(m, d)
        q = d.qpos[m.jnt_qposadr[1:]]
        lim = m.jnt_range[1:]
        if np.any(q < lim[:, 0] - 1e-6) or np.any(q > lim[:, 1] + 1e-6):
            continue
        mj.mju_sparse2dense(
            moment, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind
        )
        arm = np.max(abs(moment[ids] @ basis), axis=1)
        force = d.actuator_force.copy()
        d.act[:] = 1
        mj.mj_forward(m, d)
        rows.append(
            (
                d.actuator_length[ids].copy(),
                arm,
                abs(d.actuator_force[ids] - force[ids]),
            )
        )
    if not rows or not np.isfinite(rows).all():
        raise ValueError("no finite grid")
    for i, idx in enumerate(ids):
        length, arm, force = np.asarray(rows)[:, :, i].T
        yield [
            m.actuator(idx).name,
            len(rows),
            *m.actuator_lengthrange[idx],
            min(length),
            max(length),
            max(arm),
            max(force),
            sum(arm * force > 1e-6),
        ]


if __name__ == "__main__":
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        [
            "actuator",
            "poses",
            "ref_min_m",
            "ref_max_m",
            "observed_min_m",
            "observed_max_m",
            "peak_arm_m",
            "peak_gain_N",
            "nonzero_moment_count",
        ]
    )
    out.writerows(scan(compile_body()))
