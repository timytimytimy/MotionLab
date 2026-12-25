"""Interoperability test only. Materialize two diagnostic time grids in private storage."""

import sys
from pathlib import Path

import numpy as np
import torch
from body_cpu import fixture, mj, project
from muscle_supermimic.assets.robots.model_info import root_offset
from muscle_supermimic.tasks.tracking.mdp.kinematics import SkeletonKinematics
from muscle_supermimic.tasks.tracking.mdp.motion import MotionLib
from native_report import save
from physics_probe import clearance
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp


def roundtrip(src, dst):
    torch.set_num_threads(1)
    m = fixture(False).compile()
    d = mj.MjData(m)
    tracking = [
        "pelvis",
        "torso",
        "calcn_r",
        "calcn_l",
        "toes_r",
        "toes_l",
        "ulna_r",
        "ulna_l",
    ]
    kin = SkeletonKinematics(tracking, "cpu", m)
    idx = [m.body(n).id for n in tracking]
    foot = np.array(
        [
            i
            for i in range(m.ngeom)
            if m.geom_contype[i]
            and m.body(m.geom_bodyid[i]).name.startswith(("calcn_", "toes_"))
        ]
    )
    cols = m.jnt_qposadr[kin.info.indep_ids]
    off = root_offset(m)
    files = sorted(src.glob("*.npz"))
    if len(files) != 6:
        raise ValueError("incomplete development set")
    for f in files:
        with np.load(f, allow_pickle=False) as raw:
            t = raw["time"]
            t = t - t[0]
            x = raw["qpos"]
        if x.shape != (len(t), m.nq) or np.any(np.diff(t) <= 0):
            raise ValueError("shape or time")
        R = Rotation.from_quat(x[:, [4, 5, 6, 3]])
        for rate in (50, 100):
            stamps = np.arange(int(np.floor(t[-1] * rate + 1e-7)) + 1) / rate
            sample = interp1d(t, x, axis=0)(np.minimum(stamps, t[-1]))
            rot = Slerp(t, R)(np.minimum(stamps, t[-1]))
            canonical = Rotation.from_matrix(rot.as_matrix() @ off).as_quat()[
                :, [3, 0, 1, 2]
            ]
            for j in range(1, len(canonical)):
                if canonical[j] @ canonical[j - 1] < 0:
                    canonical[j] *= -1
            path = dst / (f.stem + "_" + str(rate) + ".npz")
            np.savez_compressed(
                path,
                fps=rate,
                root_pos=sample[:, :3],
                root_quat=canonical,
                joint_pos=sample[:, cols],
                joint_names=kin.info.indep_names,
                allow_training=False,
            )
            lib = MotionLib([str(path)], kin, 1 / rate, "cpu")
            if lib.num_frames != len(stamps) or not torch.isfinite(lib.qd).all():
                raise ValueError("invalid loading")
            errors = []
            gaps = []
            for j, q in enumerate(sample):
                d.qpos[:] = q
                d.qpos[3:7] = rot[j].as_quat()[[3, 0, 1, 2]]
                project(m, d)
                errors.append(
                    np.max(np.linalg.norm(d.xpos[idx] - lib.body_p[j].numpy(), axis=1))
                )
                gaps.append(min(clearance(m, d, foot)))
            if max(errors) > 1e-5:
                raise ValueError((f.name, max(errors)))
            yield dict(
                case=f.stem,
                hz=rate,
                frames=len(stamps),
                max_FK_mm=max(errors) * 1000,
                max_speed_rad_s=float(lib.qd.abs().max()),
                max_overlap_mm=max(0, -min(gaps)) * 1000,
            )


if __name__ == "__main__":
    src, dst = map(Path, sys.argv[1:3])
    dst.mkdir(exist_ok=True, parents=True)
    save(dst, "roundtrip", list(roundtrip(src, dst)))
