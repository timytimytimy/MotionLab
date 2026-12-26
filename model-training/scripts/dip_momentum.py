"""Independent endpoint audit from 100 Hz states and the mean ground wrench."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from rib_backward import BackwardTrial


def check(folder, model, d, key):
    report = json.loads((folder / (key + ".json")).read_text())
    with np.load(folder / (key + ".npz")) as z:
        obs = z["obs"]
    data = np.array(report["trace"])
    n = len(data)
    if obs.shape[0] not in (n + 1, n + 2):
        raise ValueError("length")
    raw = []
    poses = []
    endpoints = []
    for o in obs[: n + 1]:
        d.qpos[:] = o[: model.nq]
        d.qvel[:] = o[model.nq : model.nq + model.nv]
        mj.mj_kinematics(model, d)
        mj.mj_comPos(model, d)
        mj.mj_comVel(model, d)
        mj.mj_subtreeVel(model, d)
        center = d.subtree_com[1]
        v = d.subtree_linvel[1]
        if not raw:
            origin = np.mean(
                [d.body(k + "_" + s).xpos[0] for k in ("calcn", "toes") for s in "rl"]
            )
        r = center - [origin, 0, 0]
        H = d.subtree_angmom[1] + model.body_subtreemass[1] * np.cross(r, v)
        if not raw:
            R0 = d.body("torso").xmat.reshape(3, 3).copy()
        R = d.body("torso").xmat.reshape(3, 3) @ R0.T
        pitch = np.arctan2(R[0, 2], R[2, 2])
        poses.append(
            np.degrees(
                [
                    pitch,
                    *[
                        d.joint(k).qpos[0]
                        for k in (
                            "hip_flexion_r",
                            "ankle_angle_r",
                            "flex_extension",
                            "T12_L1_FE",
                            "elbow_flex_l",
                        )
                    ],
                ]
            )
        )
        if report.get("discrete") and report["success"]:
            feet = np.mean(
                [d.body(k + "_" + s).xpos[:2] for k in ("calcn", "toes") for s in "rl"],
                axis=0,
            )
            vv = np.zeros(6)
            mj.mj_objectVelocity(
                model, d, mj.mjtObj.mjOBJ_BODY, model.body("torso").id, vv, 0
            )
            endpoints.append(
                [
                    max(abs(d.joint(k + "_" + s).qpos[0]) for s in "rl")
                    for k in ("knee_angle", "hip_flexion")
                ]
                + [np.linalg.norm(vv[:3]), np.linalg.norm(center[:2] - feet)]
            )
        raw.append([r[0], v[0], v[2], H[1], d.subtree_angmom[1, 1]])
    rows = np.array(raw)
    mass = model.body_subtreemass[1]
    gravity = -model.opt.gravity[2]
    np.testing.assert_allclose(rows[1:, 0] * 1000, data[:, 2], atol=0.00025)
    np.testing.assert_allclose(rows[1:, 1], data[:, 3], atol=1e-6)
    residual = (
        mass * (np.diff(rows[:, 1:3], axis=0) + [0, 0.01 * gravity])
        - 0.01 * data[:, 8:10]
    )
    np.testing.assert_allclose(residual, data[:, 18:20], atol=4e-5)
    # Gravity integrated by the trapezoid approximation over 10 ms.
    impulse = 0.01 * (
        mass * gravity * (rows[:-1, 0] + rows[1:, 0]) / 2
        - data[:, 5] * 0.001 * data[:, 9]
    )
    ang = np.diff(rows[:, 3]) - impulse
    return {
        "final_50_peak_knee_hip_speed_drift": np.max(endpoints[-50:], axis=0).tolist()
        if endpoints
        else None,
        "pose_columns": [
            "pitch_deg",
            "hip_deg",
            "ankle_deg",
            "lumbar_master_deg",
            "T12_L1_deg",
            "elbow_l_deg",
        ],
        "poses_deg": np.round(poses, 6).tolist(),
        "max_linear_Ns": np.max(abs(residual), axis=0).tolist(),
        "max_angular_Nms": float(max(abs(ang))),
        "end_angular_residual_Nms": float(sum(ang)),
        "columns": [
            "ms",
            "H_y_ground",
            "H_y_com",
            "net_angular_impulse_Nms",
            "residual_Nms",
        ],
        "trace": np.round(
            np.column_stack((data[:, 0], rows[1:, 3:], impulse, ang)), 8
        ).tolist(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("keys", nargs="+")
    a = p.parse_args()
    e = BackwardTrial(posture="girdle")
    try:
        e.reset(seed=7)
        for key in a.keys:
            result = check(a.folder, e.m, e.fk, key)
            print(
                key,
                result["max_linear_Ns"],
                result["max_angular_Nms"],
                result["end_angular_residual_Nms"],
                flush=True,
            )
            (a.folder / ("momentum-" + key + ".json")).write_text(
                json.dumps(result, allow_nan=False) + "\n"
            )
    finally:
        e.close()
