"""Right frontal elevation only. Rotation-distance audit, no subject files in results."""

import hashlib
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from exact_joints import Exact
from native_report import save
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

ANGLES = np.arange(30, 121, 15)
PAIRS = [(0, j) for j in range(1, len(ANGLES))] + [
    (j, j + 1) for j in range(1, len(ANGLES) - 1)
]
KEYS = ("protraction", "medRotation", "tilt")


def read(folder, i):
    a = [
        np.loadtxt(folder / f"ST_{key}_elevationFrontal_{i}.csv", delimiter=",")
        for key in KEYS
    ]
    x = a[0][:, 0]
    if any(
        v.shape != (len(x), 2)
        or not np.isfinite(v).all()
        or not np.array_equal(v[:, 0], x)
        for v in a
    ):
        raise ValueError("unsynchronized")
    if x.min() > ANGLES[0] or x.max() < ANGLES[-1]:
        raise ValueError("no extrapolation")
    return x, Rotation.from_euler(
        "YXZ", np.column_stack([v[:, 1] for v in a]), degrees=True
    )


def sample(x, r, mode, grid=ANGLES):
    if mode == "first":
        out = []
        for t in grid:
            j = np.flatnonzero((x[:-1] <= t) & (x[1:] > t))[0]
            out.append(Slerp(x[j : j + 2], r[j : j + 2])(float(t)).as_quat())
        return Rotation.from_quat(out)
    if mode != "sorted":
        raise ValueError("interpolation")
    values, k = np.unique(x, return_index=True)
    return Slerp(values, r[k])(grid)


def arc(r):
    return np.degrees([(r[i].inv() * r[j]).magnitude() for i, j in PAIRS])


def host(folder):
    ex = Exact(folder)
    m = ex.m
    d = mj.MjData(m)
    keys = ["shoulder_elv_r", "elv_angle_r"]
    bounds = np.array([m.joint(n).range for n in keys]).T

    def pose(u):
        ex.forward(d, dict(zip(keys, u, strict=True)))
        R = d.body("thorax").xmat.reshape(3, 3)
        v = R.T @ (
            d.xanchor[m.joint("elbow_flex_r").id]
            - d.xanchor[m.joint("shoulder_elv_r").id]
        )
        return np.array(
            [np.arctan2(np.hypot(v[0], v[2]), -v[1]), np.arctan2(v[0], v[2])]
        )

    rows = []
    for mode in ("command", "landmark"):
        matrices = []
        for deg in ANGLES:
            u = np.radians([deg, 0.0])
            if mode == "landmark":
                sol = least_squares(lambda z, goal=u: pose(z) - goal, u, bounds=bounds)
                if not sol.success or max(abs(sol.fun)) > 1e-6:
                    raise ValueError("humerus")
                u = sol.x
            angle, plane = np.degrees(pose(u))
            matrices.append(
                d.body("thorax").xmat.reshape(3, 3).T
                @ d.body("scapula_r").xmat.reshape(3, 3)
            )
            rows.append(
                {
                    "mode": mode,
                    "target": deg,
                    "elevation_deg": angle,
                    "plane_deg": plane,
                    "command_deg": np.degrees(u[0]),
                    "command_plane_deg": np.degrees(u[1]),
                }
            )
        yield mode, Rotation.from_matrix(matrices), rows
        rows = []


def turns(r):
    # All increments expressed in the same thorax frame.
    v = (r[1:] * r[:-1].inv()).as_rotvec()
    norms = np.linalg.norm(v, axis=1)
    if np.min(norms) < 1e-10:
        raise ValueError("stationary increment")
    v = v / norms[:, None]
    return np.degrees(np.arccos(np.clip(np.sum(v[1:] * v[:-1], axis=1), -1, 1)))


def report(folder, src, out):
    digest = hashlib.sha256()
    for path in sorted(src.glob("ST_*_elevationFrontal_*.csv")):
        digest.update(
            path.name.encode() + b"\0" + path.read_bytes().replace(b"\r\n", b"\n")
        )
    if (
        digest.hexdigest()
        != "ac624e0ad48dc66190bb6fa176dcd03c47791aed34afab9de6592e00bf5c0de7"
    ):
        raise ValueError("unexpected input files")
    data = [read(src, i) for i in range(1, 21)]
    values = np.stack([arc(sample(x, r, "first")) for x, r in data])
    check = np.stack([arc(sample(x, r, "sorted")) for x, r in data])
    models = {}
    samples = [sample(x, r, "first") for x, r in data]
    poses = []
    for key, angles, rows in host(folder):
        models[key] = arc(angles)
        if key == "landmark":
            model_rotations = angles
        poses.extend(rows)
    save(out, "pose", poses)
    result = []
    for step in (1, 2, 3):
        for center in range(step, len(ANGLES) - step):
            ix = [center - step, center, center + step]
            shape = [turns(rot[ix])[0] for rot in samples]
            estimate = turns(model_rotations[ix])[0]
            p10, mid, p90 = np.percentile(shape, [10, 50, 90])
            result.append(
                {
                    "step": 15 * step,
                    "center": ANGLES[center],
                    "n": len(shape),
                    "p10": p10,
                    "median": mid,
                    "p90": p90,
                    "model": estimate,
                    "within": int(p10 <= estimate <= p90),
                }
            )
    save(out, "turns", result)
    rows = []
    for k, (i, j) in enumerate(PAIRS):
        y = values[:, k]
        q10, median, q90 = np.percentile(y, [10, 50, 90])
        rows.append(
            {
                "from_deg": ANGLES[i],
                "to_deg": ANGLES[j],
                "n": len(y),
                "p10": q10,
                "median": median,
                "p90": q90,
                "median_sorted": np.median(check[:, k]),
                "command": models["command"][k],
                "landmark": models["landmark"][k],
                "within": int(q10 <= models["landmark"][k] <= q90),
            }
        )
    save(out, "comparison", rows)


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))
