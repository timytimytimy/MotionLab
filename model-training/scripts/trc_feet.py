"""Offline diagnostic only. Follow observed moving heels and toe directions, leave roll free."""

import sys
from pathlib import Path

import numpy as np
from d0_chart import Source
from d0_ground import unit
from d0_pelvis import evaluate, left
from d0_trc import intervals, read
from lumbar_image import install_image
from native_report import save
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from trc_centers import centers, landmarks
from trc_replay import project


def fit(rig, x, target, neutral, obs, offset, local, goal, axis, verify):
    cache = prev = None

    def call(y):
        nonlocal cache, prev
        if prev is None or not np.array_equal(prev, y):
            e, J, g, A = evaluate(rig, y, target, neutral, obs)
            rot = g[6:].reshape(2, 3)
            R = Rotation.from_rotvec(rot).as_matrix() @ rig.goal_R
            p = rig.d.xpos[rig.feet] + np.einsum("ijk,ik->ij", R, offset)
            v = np.einsum("ijk,ik->ij", R, local)
            h = []
            G = []
            for j in range(2):
                W = left(rot[j]) @ A[6 + 3 * j : 9 + 3 * j]
                h.extend(p[j] - goal[j])
                G.extend(
                    A[3 * j : 3 * j + 3]
                    + np.cross(W.T, p[j] - rig.d.xpos[rig.feet[j]]).T
                )
                # Cross product vanishes for aligned directions. Local x is always forward.
                if axis[j, 0] <= 0:
                    raise ValueError("heading")
                h.extend(np.cross(axis[j], v[j])[1:])
                G.extend(np.cross(axis[j], np.cross(W.T, v[j])).T[1:])
            cache = e, J, np.array(h), np.array(G), v
            prev = y.copy()
        return cache

    if verify:
        h = 1e-6
        numeric = np.stack(
            [(call(x + v)[2] - call(x - v)[2]) / (2 * h) for v in h * np.eye(len(x))],
            axis=1,
        )
        if getattr(rig, "segment_only", False):
            jac = np.stack(
                [
                    (call(x + v)[0] - call(x - v)[0]) / (2 * h)
                    for v in h * np.eye(len(x))
                ],
                axis=1,
            )
            np.testing.assert_allclose(jac, call(x)[1], atol=1e-6, rtol=0)
        np.testing.assert_allclose(numeric, call(x)[3], atol=1e-6, rtol=0)

    def objective(y):
        e, J = call(y)[:2]
        return e @ e, 2 * e @ J

    res = minimize(
        objective,
        x,
        jac=True,
        bounds=rig.bounds.T,
        method="SLSQP",
        constraints=[
            {"type": "eq", "fun": lambda y: call(y)[2], "jac": lambda y: call(y)[3]}
        ],
        options={"ftol": 1e-10, "maxiter": 150},
    )
    if (
        not res.success
        or abs(call(res.x)[2]).max() > 1e-6
        or np.min(np.sum(call(res.x)[4] * axis, axis=1)) < 0
    ):
        raise RuntimeError(res.message)
    return res.x


def compare(
    folder,
    archive,
    src,
    out,
    *,
    thorax=None,
    midpoint=False,
    spine_probe=False,
    abdomen_domain=False,
):
    t, p, raw, sha = read(archive)
    pelvis = raw[:, :, :2].reshape(-1, 4, 3).copy()
    pelvis -= pelvis.mean(axis=1, keepdims=True)
    neutral = pelvis[:50].mean(0)
    rig = Source(folder)
    install_image(rig.m, folder)
    if abdomen_domain:
        from trc_domain import constrain

        constrain(rig)
    c = centers(raw, landmarks(folder))
    if thorax is not None:
        rig.segment_only = True
        rig.shoulder_midpoint = midpoint
        template = thorax[:50].mean(0) @ rig.basis
    if spine_probe:
        if thorax is None:
            raise ValueError("thorax markers required")
        for suffix in ("FE", "LB", "AR"):
            n = "T12_L1_" + suffix
            j = rig.m.joint(n)
            rig.names.append(n)
            rig.index.append(j.qposadr[0])
            rig.bounds = np.column_stack([rig.bounds, j.range])
            rig.x0 = np.r_[rig.x0, 0.0]
    rig.stance(c)
    base = Rotation.from_quat(rig.m.qpos0[[4, 5, 6, 3]])
    heel = p[:, :, 3]
    axes = unit(p[:, :, 4] - heel)
    offset = np.einsum("ik,ikj->ij", heel[:50].mean(0) - rig.goal_pos, rig.goal_R)
    local = np.einsum("ik,ikj->ij", unit(axes[:50].mean(0)), rig.goal_R)
    out.mkdir(exist_ok=True, parents=True)
    for i, (a, k, b) in enumerate(intervals(p), 1):
        ids = np.arange(a, b + 1)
        with np.load(src / f"dev01_{i}.npz", allow_pickle=False) as d:
            old = d["qpos"]
            goal = d["target"]
            np.testing.assert_array_equal(d["frames"], ids + 1)
            if d["sha"] != sha:
                raise ValueError("identity")
        if spine_probe:
            old = old[[k - a]]
            goal = goal[[k - a]]
            ids = np.array([k])
        q = []
        errors = []
        for frame, state, target in zip(ids, old, goal, strict=True):
            rv = (Rotation.from_quat(state[[4, 5, 6, 3]]) * base.inv()).as_rotvec()
            angles = np.array(
                [
                    state[idx] / rig.factors.get(n, 1)
                    for idx, n in zip(rig.index, rig.names, strict=True)
                ]
            )
            x = np.clip(np.r_[state[:3], rv, angles], *rig.bounds)
            if thorax is not None:
                rig.torso_cluster = template, thorax[frame]
            y = fit(
                rig,
                x,
                target,
                neutral,
                pelvis[frame],
                offset,
                local,
                heel[frame],
                axes[frame],
                frame in (a, k, b),
            )
            errors.append(np.linalg.norm(rig.fk(y) - target, axis=-1))
            q.append(rig.d.qpos.copy())
        q = np.array(q)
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
        pred, gap = project(rig, q, obs)
        active = np.flatnonzero(rig.m.jnt_limited)
        u = q[:, rig.m.jnt_qposadr[active]]
        lo, hi = rig.m.jnt_range[active].T
        yield {
            "rep": i,
            "frames": len(q),
            "peak_horizontal_error_mm": 1000
            * np.linalg.norm((obs - pred)[:, :, :2], axis=2).max(),
            "penetration_mm": 1000 * max(0, -gap),
            "mean_mm": 1000 * np.mean(errors),
            "worst_mm": 1000 * np.max(errors),
            "outside": int(np.sum(((u < lo - 1e-8) | (u > hi + 1e-8)).any(1))),
            "at_limit": int(np.sum((np.minimum(u - lo, hi - u) < 1e-5).any(1))),
        }
        if i == 5:
            return


if __name__ == "__main__":
    folder, archive, src, out, dest = map(Path, sys.argv[1:])
    save(dest, "feet", list(compare(folder, archive, src, out)))
