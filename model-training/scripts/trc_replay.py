"""Reproject foot surface points after fitting. Never feed their errors into IK."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from d0_chart import Source
from native_report import save
from physics_probe import clearance


def project(rig, q, measured):
    m, d = rig.m, rig.d
    idx = [m.body(f"{part}_{s}").id for s in "lr" for part in ["calcn", "toes"]]
    result = []
    gaps = []
    for i, state in enumerate(q):
        d.qpos[:] = state
        mj.mj_forward(m, d)
        pos = d.xpos[idx]
        R = d.xmat[idx].reshape(-1, 3, 3)
        if i == 0:
            local = np.einsum("ni,nij->nj", measured[0] - pos, R)
        result.append(pos + np.einsum("nij,nj->ni", R, local))
        gaps.append(min(clearance(m, d, rig.foot)))
    return np.array(result), min(gaps)


def replay(folder, left, right):
    rig = Source(folder)
    for i in range(1, 6):
        name = f"dev01_{i}.npz"
        with (
            np.load(left / name, allow_pickle=False) as a,
            np.load(right / name, allow_pickle=False) as b,
        ):
            for tag in ["sha", "time", "frames", "markers", "source"]:
                np.testing.assert_array_equal(a[tag], b[tag])
            for label, data in [("surface", a), ("centers", b)]:
                q = data["qpos"]
                obs = data["markers"][:, :, 4:6].reshape(len(q), 4, 3)
                pred, gap = project(rig, q, obs)
                err = np.linalg.norm((pred - obs)[:, :, :2], axis=2) * 1000
                rel = np.linalg.norm(pred[:, :, :2] - pred[0, :, :2], axis=2) * 1000
                row = {
                    "rep": i,
                    "mapping": label,
                    "frames": len(q),
                    "peak_horizontal_error_mm": err.max(),
                    "mean_horizontal_error_mm": err.mean(),
                    "worst_frame": data["frames"][err.max(1).argmax()],
                    "peak_horizontal_travel_mm": rel.max(),
                    "penetration_mm": max(0, -1000 * gap),
                }
                for n in [
                    "hip_flexion_l",
                    "hip_flexion_r",
                    "subtalar_angle_l",
                    "subtalar_angle_r",
                ]:
                    joint = rig.m.joint(n)
                    v = q[:, joint.qposadr[0]]
                    row[n] = int(
                        np.sum(
                            np.minimum(v - joint.range[0], joint.range[1] - v) < 1e-5
                        )
                    )
                yield row


if __name__ == "__main__":
    folder, left, right, out = map(Path, sys.argv[1:])
    save(out, "replay", list(replay(folder, left, right)))
