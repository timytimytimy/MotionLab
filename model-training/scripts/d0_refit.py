"""Refit each playback sample against the source rather than interpolating IK states."""

import sys
from pathlib import Path

import numpy as np
from d0_ground import SOURCES, Retarget, mj, read, split
from native_report import save
from physics_probe import clearance
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp


def refit(src, seeds, dst, subject, pelvis=False):
    rig = Retarget()
    m, d = rig.m, rig.d
    path = next(n for n in SOURCES if n.startswith(subject + "_"))
    points, _, first, _ = read(src / path.rsplit("_squat_", 1)[0] / (path + ".c3d"))
    if pelvis:
        from d0_pelvis import cluster, solve

        markers = cluster(src / path.rsplit("_squat_", 1)[0] / (path + ".c3d"))
        neutral = markers[:50].mean(0)
    targets = rig.targets(points)
    rig.stance(points)
    reference = Rotation.from_quat(m.qpos0[[4, 5, 6, 3]])
    for rep, (lo, k, hi) in enumerate(split(points), 1):
        case = f"{path}_{rep}"
        with np.load(seeds / (case + ".npz"), allow_pickle=False) as old:
            ids = old["frames"] - first
            q = old["qpos"]
            assert (ids[0], ids[-1]) == (lo, hi) and k in ids
            np.testing.assert_allclose(targets[ids], old["target"], atol=1e-10)
        frames = lo + np.arange((hi - lo) * 2 // 5 + 1) * 2.5
        goal = interp1d(np.arange(lo, hi + 1), targets[lo : hi + 1], axis=0)(frames)
        xyz = interp1d(ids, q[:, [*range(3), *rig.index]], axis=0)(frames)
        rot = (
            Slerp(ids, Rotation.from_quat(q[:, [4, 5, 6, 3]]))(frames) * reference.inv()
        ).as_rotvec()
        xs = np.column_stack([xyz[:, :3], rot, xyz[:, 3:]])
        states = []
        pred = []
        clear = []
        if pelvis:
            obs = interp1d(np.arange(len(markers)), markers, axis=0)(frames)
        for j, (x, t) in enumerate(zip(xs, goal, strict=True)):
            z = solve(rig, x, t, neutral, obs[j]) if pelvis else rig.planted(t, x)
            pred.append(rig.fk(z))
            states.append(d.qpos.copy())
            mj.mj_forward(m, d)
            clear.append(min(clearance(m, d, rig.foot)))
        qpos = np.array(states)
        np.savez_compressed(
            dst / (case + ".npz"),
            qpos=qpos,
            time=(frames + first) / 250,
            source_frame=frames + first,
            target=goal,
            prediction=pred,
            allow_training=False,
        )
        active = np.flatnonzero(m.jnt_limited)
        angles = qpos[:, m.jnt_qposadr[active]]
        margin = np.minimum(
            angles - m.jnt_range[active, 0], m.jnt_range[active, 1] - angles
        )
        pred = np.asarray(pred)
        err = np.linalg.norm(pred - goal, axis=-1)
        speed = np.diff(qpos[:, rig.index], axis=0) * 100
        yield dict(
            case=case,
            n=len(frames),
            bottom_offset_ms=4 * min(abs(frames - k)),
            tail_omitted_ms=4 * (hi - frames[-1]),
            mean_mm=1000 * err.mean(),
            worst_mm=1000 * err.max(),
            max_slide_mm=1000
            * np.linalg.norm(pred[:, :, 3:5, :2] - pred[0, :, 3:5, :2], axis=-1).max(),
            min_gap_mm=1000 * min(clear),
            violations=int(sum(margin.min(1) < -1e-8)),
            near_limit=int(sum(margin.min(1) < 1e-5)),
            worst_joint=m.joint(active[margin.min(0).argmin()]).name,
            min_margin_SI=margin.min(),
            max_speed_rad_s=abs(speed).max(),
            fastest=rig.names[abs(speed).max(0).argmax()],
            max_acc_rad_s2=100 * abs(np.diff(speed, axis=0)).max(),
        )


if __name__ == "__main__":
    src, seeds, dst = map(Path, sys.argv[1:4])
    dst.mkdir(exist_ok=True, parents=True)
    rows = []
    for row in refit(src, seeds, dst, sys.argv[4], "--pelvis" in sys.argv):
        rows.append(row)
        save(dst, sys.argv[4], rows)
