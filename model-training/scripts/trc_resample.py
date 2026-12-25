"""Private 100 Hz replay. Restore source curves after interpolation, then differentiate."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from d0_chart import Source
from d0_trc import intervals, read
from lumbar_image import install_image
from native_report import save
from physics_probe import clearance
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp


def check(folder, archive, src, out):
    rig = Source(folder)
    m, d = rig.m, rig.d
    install_image(m, folder)
    t, p, raw, sha = read(archive)
    out.mkdir(exist_ok=True, parents=True)
    ref = Rotation.from_quat(m.qpos0[[4, 5, 6, 3]])
    for i, (a, k, b) in enumerate(intervals(p), 1):
        ids = np.arange(a, b + 1)
        with np.load(src / f"dev01_{i}.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["frames"], ids + 1)
            np.testing.assert_array_equal(data["time"], t[ids])
            np.testing.assert_array_equal(data["markers"], raw[ids])
            if data["sha"] != sha or data["allow_training"]:
                raise ValueError("identity")
            Q = data["qpos"]
        T = t[ids] - t[a]
        times = np.arange((b - a) * 100 // 120 + 1) / 100
        if times[-1] > T[-1] + 1e-6:
            raise ValueError("time")
        sample = np.minimum(times, T[-1])
        linear = interp1d(T, Q, axis=0)(sample)
        rotations = Slerp(T, Rotation.from_quat(Q[:, [4, 5, 6, 3]]))(sample)
        states = []
        gaps = []
        active = np.flatnonzero(m.jnt_limited)
        for q, rv in zip(linear, (rotations * ref.inv()).as_rotvec(), strict=True):
            angles = [
                q[j] / rig.factors.get(n, 1)
                for n, j in zip(rig.names, rig.index, strict=True)
            ]
            rig.fk(np.r_[q[:3], rv, angles])
            states.append(d.qpos.copy())
            mj.mj_forward(m, d)
            gaps.append(min(clearance(m, d, rig.foot)))
        states = np.array(states)
        v = np.empty((len(states) - 1, m.nv))
        err = []
        for j, speed in enumerate(v):
            mj.mj_differentiatePos(m, speed, 0.01, states[j], states[j + 1])
            z = states[j].copy()
            mj.mj_integratePos(m, z, speed, 0.01)
            err.append(np.max(abs(z - states[j + 1])))
        if max(err) > 1e-9 or not np.isfinite(v).all():
            raise ValueError("velocity")
        np.savez_compressed(
            out / f"dev01_{i}.npz",
            time_s=times,
            qpos=states,
            interval_qvel=v,
            origin_s=t[a],
            sha=sha,
            allow_training=False,
        )
        x = states[:, m.jnt_qposadr[active]]
        lo, hi = m.jnt_range[active].T
        drift = {}
        for tag, kind in [
            ("hinge_rad", mj.mjtJoint.mjJNT_HINGE),
            ("slide_m", mj.mjtJoint.mjJNT_SLIDE),
        ]:
            j = m.jnt_qposadr[m.jnt_type == kind]
            drift[tag] = abs(states[:, j] - linear[:, j]).max()
        yield {
            "rep": i,
            "samples": len(states),
            "integration_error": max(err),
            "outside": int(((x < lo - 1e-8) | (x > hi + 1e-8)).any(1).sum()),
            "floor_mm": max(0, -1000 * min(gaps)),
            "tail_ms": (T[-1] - times[-1]) * 1000,
            **drift,
            "status": "diagnostic_only",
        }
        if i == 5:
            return


if __name__ == "__main__":
    folder, archive, src, out, dest = map(Path, sys.argv[1:])
    save(dest, "resample", list(check(folder, archive, src, out)))
