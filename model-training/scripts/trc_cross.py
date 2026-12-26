"""Cross-predict unobserved segments, and check shoulder displacement separately."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from d0_chart import Source
from d0_ground import unit
from d0_trc import intervals, read
from native_report import save
from trc_thorax import PAIRS, markers


def error(u, v):
    return np.degrees(np.arccos(np.clip(np.sum(unit(u) * unit(v), axis=-1), -1, 1)))


def compare(folder, archive, dirs):
    t, p, raw, sha = read(archive)
    data = markers(archive)
    rig = Source(folder)
    m, d = rig.m, rig.d
    for i, (a, k, b) in enumerate(intervals(p), 1):
        ids = np.arange(a, b + 1)
        for label, root in dirs.items():
            with np.load(root / f"dev01_{i}.npz", allow_pickle=False) as pack:
                np.testing.assert_array_equal(pack["frames"], ids + 1)
                np.testing.assert_array_equal(pack["time"], t[ids])
                if pack["sha"] != sha:
                    raise ValueError("identity")
                q = pack["qpos"]
                goals = pack["target"]
            rot = []
            pos = []
            pred = []
            for state in q:
                d.qpos[:] = state
                mj.mj_kinematics(m, d)
                rot.append(d.body("torso").xmat.reshape(3, 3).copy())
                pos.append(d.body("torso").xpos.copy())
                pred.append(d.xanchor[rig.joints])
            rot = np.array(rot)
            pred = np.array(pred)
            pos = np.array(pos)
            delta = rot[0] @ rot[1:].transpose(0, 2, 1)
            for pair, (u, v) in PAIRS.items():
                if pair == label:
                    continue
                axis = data[u] - data[v]
                y = axis[a] @ delta
                err = error(y, axis[ids[1:]])
                observed = raw[ids, :, 6]
                expected = (observed[0] - pos[0]) @ delta + pos[1:, None]
                shoulder = np.linalg.norm(expected - observed[1:], axis=-1)
                e = np.linalg.norm(pred - goals, axis=-1)
                yield {
                    "rep": i,
                    "mode": label,
                    "held": pair,
                    "mean_deg": err.mean(),
                    "peak_deg": err.max(),
                    "bottom_deg": err[k - a - 1],
                    "peak_shoulder_target_mm": e[:, :, 5].max() * 1000,
                    "peak_leg_target_mm": e[:, :, :5].max() * 1000,
                    "rigid_shoulder_mean_mm": shoulder.mean() * 1000,
                }
        if i == 5:
            return


if __name__ == "__main__":
    folder, archive, dest, *roots = map(Path, sys.argv[1:])
    save(
        dest,
        "cross",
        list(
            compare(
                folder,
                archive,
                dict(zip(("feet", "front", "back"), roots, strict=True)),
            )
        ),
    )
