"""Independent-coordinate finite differences and virtual work on the 416-channel host."""

import json

import mujoco as mj
import numpy as np
from body_cpu import independent, project
from spine_load import build

TRUNK = [
    "flex_extension",
    "lat_bending",
    "axial_rotation",
    "T12_L1_FE",
    "T12_L1_LB",
    "T12_L1_AR",
]
ARM = [
    "elv_angle",
    "shoulder_elv",
    "shoulder_rot",
    "elbow_flex",
    "pro_sup",
    "deviation",
    "flexion",
]
LEG = ["hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle"]
# Interior pose probes, not a trajectory or a prescription for lifting.
POSES = [
    ([0] * 6, [0, 10, 0, 10, 0, 0, 0], [0, 0, 0, 5, 0], 10),
    ([-5, 0, 0, -4, 0, 0], [35, 45, -10, 55, 30, 5, -15], [35, 0, 0, 40, 5], 35),
    ([-9, 1, 2, -6, 2, 2], [60, 75, -25, 95, 60, 10, -30], [80, -10, 10, 85, 15], 65),
    (
        [-7, -1, -2, -2, -2, -2],
        [85, 90, -40, 115, -30, 0, 20],
        [100, -15, 15, 105, 20],
        75,
    ),
    ([2, 0, 1, 3, 1, 0], [15, 30, 10, 25, -60, -5, 30], [65, 5, -5, 15, -10], 20),
]


def setup(m, p):
    d = mj.MjData(m)
    trunk, arm, leg, finger = POSES[p]
    for j in independent(m):
        n = m.joint(j).name
        k = n[:-2]
        if n in TRUNK:
            v = trunk[TRUNK.index(n)]
        elif k in ARM:
            v = arm[ARM.index(k)]
        elif k in LEG:
            v = leg[LEG.index(k)]
        elif k.startswith(("mcp", "pm", "md")) and k.endswith("flexion"):
            v = finger
        elif k in ["cmc_flexion", "mp_flexion", "ip_flexion"]:
            v = finger / 3 if k != "ip_flexion" else -finger / 3
        else:
            v = 0.0
        d.joint(n).qpos[0] = np.deg2rad(v)
    B = project(m, d)
    return d, B


def arms(m, d, B):
    J = np.zeros((m.nu, m.nv))
    mj.mju_sparse2dense(
        J, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind
    )
    return -J @ B


def gain(m, i, L, V):
    return -mj.mju_muscleGain(
        L, V, m.actuator_lengthrange[i], m.actuator_acc0[i], m.actuator_gainprm[i, :9]
    )


def fd(m, d, h):
    q = d.qpos.copy()
    cols = []
    for j in independent(m):
        a = m.jnt_qposadr[j]
        lengths = []
        for step in [-h, h]:
            d.qpos[a] = q[a] + step
            project(m, d)
            lengths.append(d.actuator_length.copy())
        d.qpos[a] = q[a]
        cols.append((lengths[0] - lengths[1]) / (2 * h))
    project(m, d)
    return np.array(cols).T


def check(m, p):
    d, B = setup(m, p)
    ids = independent(m)
    R = arms(m, d, B)
    coarse = fd(m, d, 1e-4)
    fine = fd(m, d, 1e-5)
    L = d.actuator_length.copy()
    passive = -d.actuator_force.copy()
    d.act[:] = 1.0
    mj.mj_forward(m, d)
    active = -d.actuator_force - passive
    # Mixed signs excite the velocity branch without changing pose.
    v = np.cos(np.arange(len(ids)))
    d.qvel[:] = B @ v
    mj.mj_forward(m, d)
    speed = d.actuator_velocity.copy()
    force = -d.actuator_force.copy()
    total_error = max(abs(B.T @ d.qfrc_actuator - R.T @ force))
    for i in range(m.nu):
        j = np.argmax(abs(R[i]))
        g = [gain(m, i, L[i], w) for w in (-0.1, 0, 0.1)]
        yield dict(
            name=m.actuator(i).name,
            p=p,
            axis=m.joint(ids[j]).name,
            L=L[i],
            R=R[i, j],
            active=active[i],
            passive=passive[i],
            Nm=R[i, j] * active[i],
            gain=g,
            fd_err=max(abs(fine[i] - R[i])),
            fd_change=max(abs(fine[i] - coarse[i])),
            velocity_err=abs(speed[i] + R[i] @ v),
            force_err=abs(force[i] - passive[i] - gain(m, i, L[i], speed[i])),
            torque_err=total_error,
        )


if __name__ == "__main__":
    m = build(False)
    for p in range(len(POSES)):
        for row in check(m, p):
            print(json.dumps(row, allow_nan=False), flush=True)
