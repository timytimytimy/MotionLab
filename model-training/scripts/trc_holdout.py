"""Development only. Check rotation of marker pairs not fitted in the optical IK."""

import sys
import zipfile
from pathlib import Path

import mujoco as mj
import numpy as np
from d0_chart import Source
from d0_ground import qc, unit
from d0_trc import DEV, TAGS, intervals, parse, read
from lumbar_image import install_image
from native_report import save


def check(folder, archive, dirs):
    t, p, raw, sha = read(archive)
    with zipfile.ZipFile(archive) as z:
        names, _, xyz = parse(z.read(DEV))
    xyz = xyz[:, :, [0, 2, 1]] * [1, -1, 1]
    obs = xyz[:, [[names.index(s + n) for n in TAGS] for s in "LR"]]
    basis = qc(
        np.concatenate([obs[:, :, :2].mean(2, keepdims=True), obs[:, :, 2:]], axis=2)
    )
    axes = np.stack(
        [
            unit((xyz[:, names.index(a)] - xyz[:, names.index(b)]) @ basis.T)
            for a, b in [("C7", "T10"), ("CLAV", "STRN")]
        ],
        axis=1,
    )
    rig = Source(folder)
    install_image(rig.m, folder)
    m, d = rig.m, rig.d
    for i, (a, k, b) in enumerate(intervals(p), 1):
        ids = np.arange(a, b + 1)
        for label, root in zip(
            ("surface", "centers", "pelvis", "feet"), dirs, strict=True
        ):
            with np.load(root / f"dev01_{i}.npz", allow_pickle=False) as data:
                if data["sha"] != sha:
                    raise ValueError("identity")
                np.testing.assert_array_equal(data["frames"], ids + 1)
                np.testing.assert_array_equal(data["time"], t[ids])
                np.testing.assert_array_equal(data["markers"], raw[ids])
                q = data["qpos"]
            rotations = []
            limits = []
            for state in q:
                d.qpos[:] = state
                mj.mj_kinematics(m, d)
                rotations.append(d.body("torso").xmat.reshape(3, 3).copy())
                limits.append(
                    [
                        n
                        for n in rig.names
                        if np.min(abs(state[m.joint(n).qposadr[0]] - m.joint(n).range))
                        < 1e-5
                    ]
                )
            # Calibrate local directions from the first frame; score remaining frames.
            pred = axes[a] @ rotations[0] @ np.array(rotations[1:]).transpose(0, 2, 1)
            err = np.rad2deg(
                np.arccos(np.clip(np.sum(pred * axes[ids[1:]], axis=2), -1, 1))
            )
            yield {
                "rep": i,
                "mode": label,
                "n": len(err),
                "back_mean_deg": err[:, 0].mean(),
                "front_mean_deg": err[:, 1].mean(),
                "peak_deg": err.max(),
                "peak_frame": ids[1:][err.max(1).argmax()] + 1,
                "limits": sum(bool(l) for l in limits),
                "axes": "|".join(sorted({n for group in limits for n in group})),
            }
        if i == 5:
            return


if __name__ == "__main__":
    folder, archive, dest, *dirs = map(Path, sys.argv[1:])
    save(dest, "holdout", list(check(folder, archive, dirs)))
