"""Fit relative tibia-foot rotations to two host hinge axes; calibration trials only."""

import sys
from pathlib import Path
import numpy as np
from d0_ground import SOURCES, fixture, mj, unit, read, split, Rotation, save
from d0_rigid import align


def angle(pair):
    return (2 * np.arctan2(pair[..., 1], pair[..., 0]) + np.pi) % (2 * np.pi) - np.pi


def project(R, a, b, limits):
    q = Rotation.from_matrix(R).as_quat()
    v, w = q[:, :3], q[:, 3]
    H = np.stack([w, v @ b, v @ a, v @ np.cross(a, b) - w * (a @ b)], 1).reshape(
        -1, 2, 2
    )
    U, _, V = np.linalg.svd(H)
    x = angle(U[:, :, 0])
    y = angle(V[:, 0, :])

    # Maximize quaternion inner product on the interior and each boundary.
    def half(u):
        return np.stack([np.cos(u / 2), np.sin(u / 2)], -1)

    A, B = limits
    candidates = [(np.clip(x, *A), np.clip(y, *B))]
    for ax in A:
        candidates.append((np.full_like(x, ax), np.clip(angle(half(ax) @ H), *B)))
    for by in B:
        candidates.append((np.clip(angle(H @ half(by)), *A), np.full_like(y, by)))
    for ax in A:
        for by in B:
            candidates.append((np.full_like(x, ax), np.full_like(y, by)))

    def error(x, y):
        fit = Rotation.from_rotvec(x[:, None] * a) * Rotation.from_rotvec(
            y[:, None] * b
        )
        return (fit.inv() * Rotation.from_matrix(R)).magnitude()

    costs = np.vstack([error(i, j) for i, j in candidates])
    ix = costs.argmin(0)
    z = np.array(candidates)[ix, :, np.arange(len(x))]
    return np.column_stack([x, y, error(x, y), z, costs.min(0)])


def run(root):
    from ground_c3d import c3d

    m = fixture().compile()
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    for key in SOURCES:
        file = root / key.rsplit("_squat_", 1)[0] / (key + ".c3d")
        p, *_ = read(file)
        c = c3d(file)
        names = [
            s.strip().removeprefix("QTMMod_")
            for s in c["parameters"]["POINT"]["LABELS"]["value"]
        ]
        for side in "lr":

            def markers(tags):
                idx = [names.index(side + "_" + s) for s in tags]
                X = c["data"]["points"][:3, idx].T / 1000
                if (
                    not np.isfinite(X).all()
                    or np.any(np.all(X == 0, 2))
                    or np.any(c["data"]["meta_points"]["residuals"][0, idx] < 0)
                ):
                    raise ValueError("dropout")
                return X

            S = markers(
                ["shank_" + s for s in ("antprox", "postprox", "postdist", "antdist")]
            )
            T, _ = align(S - S.mean(1, keepdims=True))
            front = markers(["foot_m2", "foot_heel"])[:50].mean(0)
            x = front[0] - front[1]
            x[2] = 0
            x = unit(x)
            Z = np.array([0.0, 0.0, 1.0])
            M = np.stack([x, np.cross(Z, x), Z], axis=1)
            ids = [m.joint(j + side).id for j in ("ankle_angle_", "subtalar_angle_")]
            a, b = d.xaxis[ids]
            for label, group in [
                ("rear", ["heel", "lat", "med"]),
                ("whole", ["heel", "m1", "m2", "m5"]),
                ("fore", ["m1", "m2", "m5"]),
            ]:
                X = markers(["foot_" + s for s in group])
                F, err = align(X - X.mean(1, keepdims=True))
                R = M.T @ T.transpose(0, 2, 1) @ F @ M
                angles = np.degrees(project(R, a, b, m.jnt_range[ids]))
                for rep, (lo, k, hi) in enumerate(split(p), 1):
                    sl = slice(lo, hi + 1)
                    x, y, free, bx, by, bound = angles[sl].T
                    yield dict(
                        subject=key[:4],
                        rep=rep,
                        side=side,
                        cluster=label,
                        frames=len(x),
                        fit_p95_mm=1000 * np.percentile(err[sl], 95),
                        peak_deg=x.max(),
                        bottom_deg=angles[k, 0],
                        bottom_sub_deg=angles[k, 1],
                        above=int(sum(x > np.degrees(m.jnt_range[ids[0], 1]))),
                        free_p95_deg=np.percentile(free, 95),
                        bounded_p95_deg=np.percentile(bound, 95),
                        heel_range_mm=1000 * np.ptp(markers(["foot_heel"])[sl, 0, 2]),
                    )


if __name__ == "__main__":
    save(Path(sys.argv[2]), "ankle", list(run(Path(sys.argv[1]))))
