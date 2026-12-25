"""Measure the effect of restoring a measured pelvis orientation cue in optical IK."""

import sys
from pathlib import Path

import numpy as np
from d0_chart import Source
from d0_pelvis import evaluate
from d0_trc import intervals, read
from lumbar_image import install_image
from native_report import save
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from trc_replay import project


def refit(rig, x, target, neutral, obs, verify=False):
    prev = None
    cache = None

    def objective(y):
        nonlocal prev, cache
        if prev is None or not np.array_equal(prev, y):
            cache = evaluate(rig, y, target, neutral, obs)[:2]
            prev = y.copy()
        return cache

    if verify:
        h = 1e-6
        numeric = np.stack(
            [
                (objective(x + v)[0] - objective(x - v)[0]) / (2 * h)
                for v in h * np.eye(len(x))
            ],
            axis=1,
        )
        np.testing.assert_allclose(numeric, objective(x)[1], rtol=0, atol=1e-6)
    res = least_squares(
        lambda y: objective(y)[0],
        x,
        jac=lambda y: objective(y)[1],
        bounds=rig.bounds,
        max_nfev=75,
    )
    if not res.success:
        raise RuntimeError(res.message)
    return res.x


def compare(folder, archive, src, out):
    t, p, raw, sha = read(archive)
    pelvis = raw[:, :, :2].reshape(-1, 4, 3)
    pelvis -= pelvis.mean(axis=1, keepdims=True)
    neutral = pelvis[:50].mean(0)
    rig = Source(folder)
    install_image(rig.m, folder)
    # This initializes fields required by evaluate. Only its unconstrained residual
    # and Jacobian are used; foot constraints are never returned to the solver.
    rig.stance(p)
    base = Rotation.from_quat(rig.m.qpos0[[4, 5, 6, 3]])
    for i, (a, k, b) in enumerate(intervals(p), 1):
        ids = np.arange(a, b + 1)
        with np.load(src / f"dev01_{i}.npz", allow_pickle=False) as d:
            old = d["qpos"]
            goal = d["target"]
            np.testing.assert_array_equal(d["frames"], ids + 1)
            np.testing.assert_array_equal(d["time"], t[ids])
            if d["sha"] != sha:
                raise ValueError("identity")
        q = []
        for frame, state, target in zip(ids, old, goal, strict=True):
            rv = (Rotation.from_quat(state[[4, 5, 6, 3]]) * base.inv()).as_rotvec()
            angles = np.array(
                [
                    state[idx] / rig.factors.get(n, 1)
                    for idx, n in zip(rig.index, rig.names, strict=True)
                ]
            )
            x = np.clip(np.r_[state[:3], rv, angles], *rig.bounds)
            np.testing.assert_allclose(rig.fk(x), rig.d.xanchor[rig.joints], atol=1e-9)
            np.testing.assert_allclose(rig.d.qpos, state, rtol=0, atol=1e-9)
            y = refit(rig, x, target, neutral, pelvis[frame], frame in (a, k, b))
            rig.fk(y)
            q.append(rig.d.qpos.copy())
        q = np.array(q)
        out.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(
            out / f"dev01_{i}.npz",
            time=t[ids],
            frames=ids + 1,
            qpos=q,
            markers=raw[ids],
            target=goal,
            source=p[ids],
            sha=sha,
            allow_training=False,
        )
        obs = raw[ids, :, 4:6].reshape(len(ids), 4, 3)
        for tag, Q in [("centers", old), ("pelvis", q)]:
            pred, gap = project(rig, Q, obs)
            rot = (Rotation.from_quat(Q[:, [4, 5, 6, 3]]) * base.inv()).as_matrix()
            pe = np.linalg.norm(neutral @ rot.transpose(0, 2, 1) - pelvis[ids], axis=2)
            v = np.stack(
                [Q[:, rig.m.joint("hip_flexion_" + s).qposadr[0]] for s in "lr"]
            )
            hi = rig.m.joint("hip_flexion_l").range[1]
            yield {
                "rep": i,
                "mode": tag,
                "pelvis_mean_mm": 1000 * pe.mean(),
                "peak_horizontal_error_mm": 1000
                * np.linalg.norm((obs - pred)[:, :, :2], axis=2).max(),
                "penetration_mm": 1000 * max(0, -gap),
                "hip_l_deg": np.rad2deg(v[0].max()),
                "hip_r_deg": np.rad2deg(v[1].max()),
                "left_at_limit": int(sum(v[0] >= hi - 1e-5)),
                "right_at_limit": int(sum(v[1] >= hi - 1e-5)),
            }
        if i == 5:
            return


if __name__ == "__main__":
    folder, archive, src, out, dest = map(Path, sys.argv[1:])
    save(dest, "pelvis", list(compare(folder, archive, src, out)))
