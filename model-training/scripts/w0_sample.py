"""Private KIT file -> pinned upstream loader vs archived FK, no optimizer or pickle."""

import json
import sys

import numpy as np
import torch
from body_cpu import fixture, mj, project
from muscle_supermimic.tasks.tracking.mdp.kinematics import SkeletonKinematics
from muscle_supermimic.tasks.tracking.mdp.motion import MotionLib


def audit(file):
    torch.set_num_threads(1)
    model = fixture(False).compile()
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
    kin = SkeletonKinematics(tracking, "cpu", model)
    with np.load(file, allow_pickle=False) as src:
        rate = float(src["frequency"])
        names = src["body_names"].tolist()
        frames = len(src["qpos"])
        if (
            rate != 100
            or len(names) != len(set(names))
            or not np.isfinite(src["qpos"]).all()
        ):
            raise ValueError("unexpected source")
        reference = src["xpos"][:, [names.index(n) for n in tracking]]
        if (
            reference.shape != (frames, len(tracking), 3)
            or not np.isfinite(reference).all()
        ):
            raise ValueError("invalid reference")
        if src["joint_names"].tolist() != [
            model.joint(i).name for i in range(model.njnt)
        ]:
            raise ValueError("joint order")
        raw = src["qpos"].astype(float)
    if raw.shape != (frames, model.nq):
        raise ValueError("layout")
    data = mj.MjData(model)
    ids = [model.body(k).id for k in tracking]
    col = model.joint("knee_angle_rotation3_l").qposadr[0]
    knee = model.joint("knee_angle_l")
    second = model.joint("knee_angle_translation2_l").qposadr[0]
    third = model.joint("knee_angle_translation1_l").qposadr[0]
    variants = []
    for q in raw:
        data.qpos[:] = q
        mj.mj_forward(model, data)
        before = data.xpos[ids].copy()
        project(model, data)
        after = data.xpos[ids].copy()
        delta = data.qpos[col] - q[col]
        data.qpos[col] = q[col]
        mj.mj_forward(model, data)
        one = data.xpos[ids].copy()
        data.qpos[second] = q[second]
        mj.mj_forward(model, data)
        two = data.xpos[ids].copy()
        data.qpos[third] = q[third]
        mj.mj_forward(model, data)
        variants.append((before, after, one, delta, two, data.xpos[ids].copy()))
    original, mapped, restored, delta, two, three = map(np.asarray, zip(*variants))

    def peak(x):
        return float(1000 * np.max(np.linalg.norm(x[:, 3] - reference[:, 3], axis=1)))

    knee_angles = raw[:, knee.qposadr[0]]
    yield dict(
        raw_mm=peak(original),
        projected_mm=peak(mapped),
        restore_one_mm=peak(restored),
        restore_two_mm=peak(two),
        restore_three_mm=peak(three),
        sign_reversed_rmse_deg=float(
            np.rad2deg(np.mean((delta + 2 * raw[:, col]) ** 2) ** 0.5)
        ),
        direct_rmse_deg=float(np.rad2deg(np.mean(delta**2) ** 0.5)),
        rotation_change_deg=float(np.rad2deg(abs(delta).max())),
        outside_knee_range=int(
            np.sum((knee_angles < knee.range[0]) | (knee_angles > knee.range[1]))
        ),
    )
    for hz in (100, 50):
        lib = MotionLib([str(file)], kin, 1 / hz, "cpu")
        positions = lib.body_p.numpy()
        ref = reference[:: int(rate / hz)]
        if (
            positions.shape != ref.shape
            or not torch.isfinite(lib.qd).all()
            or not np.isfinite(positions).all()
        ):
            raise ValueError("invalid replay")
        disagreement = (
            1000 * np.linalg.norm(positions - mapped[:: int(rate / hz)], axis=2).max()
        )
        if disagreement > 0.01:
            raise ValueError("loader and independent projection disagree")
        error = 1000 * np.linalg.norm(positions - ref, axis=2)
        yield dict(
            projection_difference_mm=float(disagreement),
            hz=hz,
            frames=lib.num_frames,
            peak_mm=dict(zip(tracking, error.max(axis=0).tolist())),
            mean_mm=float(error.mean()),
        )


if __name__ == "__main__":
    print(json.dumps(list(audit(sys.argv[1])), allow_nan=False))
