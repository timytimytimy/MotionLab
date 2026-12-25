"""Evaluate thorax pitch on excluded markers, at observed source sample times."""

import sys
from pathlib import Path

import numpy as np
from d0_ground import SOURCES, Retarget, mj, read
from d0_pelvis import cluster
from native_report import save


def pitch(a):
    return np.rad2deg(np.arctan2(a[..., 0], a[..., 2]))


def assess(src, ik, pel):
    rig = Retarget()
    m, d = rig.m, rig.d
    b = m.body("torso").id
    mj.mj_resetData(m, d)
    mj.mj_kinematics(m, d)
    vertical = d.xmat[b].reshape(3, 3)[2].copy()
    for path in SOURCES:
        file = src / path.rsplit("_squat_", 1)[0] / (path + ".c3d")
        _, _, first, _ = read(file)
        markers = cluster(file, thorax=True)
        axis = markers[:, :2].mean(1) - markers[:, 2:].mean(1)
        if min(np.linalg.norm(axis, axis=1)) < 0.05:
            raise ValueError("short axis")
        ref = pitch(axis) - pitch(axis[:50].mean(0))
        for rep in (1, 2, 3):
            case = f"{path}_{rep}"
            for tag, folder in [("ik", ik), ("pelvis", pel)]:
                with np.load(folder / (case + ".npz"), allow_pickle=False) as z:
                    frames = z["source_frame"][::2] - first
                    states = z["qpos"][::2]
                    target = z["target"][::2]
                    if bool(z["allow_training"]):
                        raise ValueError("unexpected training flag")
                np.testing.assert_array_equal(frames, np.round(frames))
                obs = ref[frames.astype(int)]
                sim = []
                for q in states:
                    d.qpos[:] = q
                    mj.mj_kinematics(m, d)
                    sim.append(pitch(d.xmat[b].reshape(3, 3) @ vertical))
                err = sim - obs
                bottom = target[:, :, 0, 2].mean(1).argmin()
                yield dict(
                    case=case,
                    mode=tag,
                    n=len(err),
                    mae_deg=np.mean(abs(err)),
                    max_error_deg=max(abs(err)),
                    bottom_error_deg=err[bottom],
                    obs_range_deg=np.ptp(obs),
                    sim_range_deg=np.ptp(sim),
                )


if __name__ == "__main__":
    save(Path(sys.argv[4]), "cross", list(assess(*map(Path, sys.argv[1:4]))))
