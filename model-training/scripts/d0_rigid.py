"""Independent kinematic consistency checks on authorized development sources only."""

import sys
from pathlib import Path

import numpy as np
from d0_chart import SOURCES, cluster, pitch, read, save, split, trunk


def align(v):
    ref = v[:50].mean(0)
    u, s, vt = np.linalg.svd(v.transpose(0, 2, 1) @ ref)
    if np.min(s[:, 1]) <= 1e-10:
        raise ValueError("collinear")
    u[:, :, -1] *= np.linalg.det(u @ vt)[:, None]
    rot = u @ vt
    err = np.linalg.norm(v - ref @ rot.transpose(0, 2, 1), axis=2)
    return rot, err


def inspect(root):
    from ground_c3d import c3d

    for key in SOURCES:
        file = root / key.rsplit("_squat_", 1)[0] / (key + ".c3d")
        p, *_ = read(file)
        c = c3d(file)
        labels = [
            s.strip().removeprefix("QTMMod_")
            for s in c["parameters"]["POINT"]["LABELS"]["value"]
        ]
        raw = c["data"]["points"][:3].T / 1000
        forward = (p[:, :, 4] - p[:, :, 3]).mean((0, 1))
        forward[2] = 0
        forward /= np.linalg.norm(forward)
        v = np.mean(
            [
                raw[:, labels.index(s + "_foot_m2")]
                - raw[:, labels.index(s + "_foot_heel")]
                for s in "lr"
            ],
            axis=(0, 1),
        )
        v[2] = 0
        v /= np.linalg.norm(v)
        basis = np.array([v, np.cross([0, 0, 1], v), [0, 0, 1]])
        np.testing.assert_allclose(forward, [1, 0, 0], atol=1e-10)

        def markers(names, labels=labels, raw=raw, basis=basis, c=c):
            ids = [labels.index(n) for n in names]
            a = raw[:, ids]
            if (
                not np.isfinite(a).all()
                or np.any(np.all(a == 0, axis=2))
                or np.any(c["data"]["meta_points"]["residuals"][0, ids] < 0)
            ):
                raise ValueError("dropout")
            return a @ basis.T

        pel = markers([n for n in labels if n.startswith("pelvis_")])
        hip = markers([s + "_hip_grtr" for s in "lr"])
        R, err = align(cluster(file))
        drift = hip.mean(1) - pel.mean(1)
        residual = drift - R @ drift[:50].mean(0)
        T, t_err = align(trunk(file))
        h = cluster(file, thorax=True)
        z = h[:, :2].mean(1) - h[:, 2:].mean(1)
        angle = pitch(T @ z[:50].mean(0)) - pitch(z)
        for s, side in enumerate("lr"):
            shin = markers(
                [
                    side + "_shank_" + k
                    for k in ("antprox", "postprox", "postdist", "antdist")
                ]
            )
            S, se = align(shin - shin.mean(1, keepdims=True))
            tib = p[:, s, 1] - p[:, s, 2]
            check = pitch(S @ tib[:50].mean(0)) - pitch(tib)
            for rep, (lo, k, hi) in enumerate(split(p), 1):
                sl = slice(lo, hi + 1)
                yield {
                    "drop_mm": 1000 * (pel[:50].mean((0, 1))[2] - pel[k].mean(0)[2]),
                    "subject": key.split("_")[0],
                    "rep": rep,
                    "side": side,
                    "n": hi + 1 - lo,
                    "hip_drift_peak_mm": 1000
                    * np.linalg.norm(residual[sl], axis=1).max(),
                    "hip_dx_bottom_mm": 1000 * residual[k, 0],
                    "pelvis_fit_mm": 1000 * err[sl].mean(),
                    "thorax_fit_mm": 1000 * t_err[sl].mean(),
                    "held_torso_mae_deg": np.abs(angle[sl]).mean(),
                    "shin_fit_mm": 1000 * se[sl].mean(),
                    "held_shin_mae_deg": np.abs(check[sl]).mean(),
                    "shin_pitch_deg": pitch(tib[k]),
                }


if __name__ == "__main__":
    save(Path(sys.argv[2]), "rigid", list(inspect(Path(sys.argv[1]))))
