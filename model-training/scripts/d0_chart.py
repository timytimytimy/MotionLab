"""Private development C3D only. Compare a source-coordinate IK to held-out thorax landmarks."""

import sys
from pathlib import Path

import numpy as np
import opensim as os
from d0_cross import pitch
from d0_ground import SOURCES, Retarget, mj, read, split
from d0_pelvis import cluster, solve
from lumbar_limits import domain
from physics_probe import clearance
from upper_contact import build, save


class Source(Retarget):
    def __init__(self, folder):
        self.ex = build(folder)
        self.factors, self.dep, self.domains = domain(folder)
        self.torso_cluster = None
        super().__init__(model=self.ex.m)
        for n, b in self.domains.items():
            self.bounds[:, 6 + self.names.index(n)] = b
        self.basis = self.d.body("torso").xmat.reshape(3, 3).copy()
        self.axes = list(self.factors) + list(self.dep)

    def scale_masters(self, x):
        for n, scale in self.factors.items():
            self.d.joint(n).qpos[0] = scale * x[6 + self.names.index(n)]

    def refine(self, x):
        for n, (parent, fn) in self.ex.curves.items():
            arg = os.Vector(
                1,
                float(x[6 + self.names.index(parent)]) if parent in self.names else 0.0,
            )
            self.d.joint(n).qpos[0] = fn.calcValue(arg)

    def refine_basis(self, x, B):
        for n, (parent, fn) in self.ex.curves.items():
            if parent in self.names:
                j = 6 + self.names.index(parent)
                B[self.m.joint(n).dofadr[0], j] = fn.calcDerivative(
                    [0], os.Vector(1, float(x[j]))
                )


def trunk(path):
    from ground_c3d import c3d

    c = c3d(path)
    labels = [
        s.strip().removeprefix("QTMMod_")
        for s in c["parameters"]["POINT"]["LABELS"]["value"]
    ]
    ids = [labels.index("trunk_" + k) for k in ("l_acro", "r_acro", "abdl", "t12")]
    raw = c["data"]["points"][:3].T / 1000
    a = raw[:, ids]
    if (
        not np.isfinite(a).all()
        or np.any(np.all(a == 0, axis=2))
        or np.any(c["data"]["meta_points"]["residuals"][0, ids] < 0)
    ):
        raise ValueError("unusable markers")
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
    return (a - a.mean(1, keepdims=True)) @ np.array(
        [v, np.cross([0, 0, 1], v), [0, 0, 1]]
    ).T


def sample(arr, k):
    i = int(k)
    return arr[i] if i == k else (arr[i] + arr[i + 1]) / 2


def run(folder, root, subject, mode, step=2.5):
    r = Source(folder)
    r.segment_only = mode == "segment"
    m, d = r.m, r.d
    key = next(p for p in SOURCES if p.startswith(subject + "_"))
    file = root / key.rsplit("_squat_", 1)[0] / (key + ".c3d")
    points, *_ = read(file)
    r.stance(points)
    target = r.targets(points)
    pelvis = cluster(file)
    train = trunk(file)
    hold = cluster(file, thorax=True)
    axis = hold[:, :2].mean(1) - hold[:, 2:].mean(1)
    template = train[:50].mean(0) @ r.basis
    neutral = pelvis[:50].mean(0)

    def fit(x, p, t, h):
        r.torso_cluster = (template, h) if mode in ("cluster", "segment") else None
        z = solve(r, x, t, neutral, p)
        pred = r.fk(z)
        Q = d.body("torso").xmat.reshape(3, 3) @ r.basis.T
        return z, pred, Q

    init, _, Q0 = fit(r.x0, neutral, target[:50].mean(0), train[:50].mean(0))
    init_axis = axis[:50].mean(0)
    for rep, (lo, k, hi) in enumerate(split(points), 1):
        x = init.copy()
        errors = []
        angles = []
        poses = []
        active = []
        low = []
        for j in np.arange(lo, hi + 0.001, step):
            t = sample(target, j)
            x, pred, Q = fit(x, sample(pelvis, j), t, sample(train, j))
            poses.append(x.copy())
            angles.append(pitch(Q @ Q0.T @ init_axis) - pitch(sample(axis, j)))
            errors.append(np.linalg.norm(pred - t, axis=-1))
            mj.mj_forward(m, d)
            low.append(min(clearance(m, d, r.foot)))
            active.append(
                [
                    n
                    for n in r.axes
                    if not m.joint(n).range[0]
                    <= d.joint(n).qpos[0]
                    <= m.joint(n).range[1]
                ]
            )
        speed = np.diff(np.asarray(poses)[:, 6:], axis=0) * 250 / step
        yield {
            "subject": subject,
            "rep": rep,
            "mode": mode,
            "n": len(angles),
            "held_mae_deg": np.mean(np.abs(angles)),
            "held_max_deg": np.max(np.abs(angles)),
            "mean_mm": 1000 * np.mean(errors),
            "leg_mm": 1000 * np.mean(np.array(errors)[:, :, :5]),
            "shoulder_mm": 1000 * np.mean(np.array(errors)[:, :, 5]),
            "max_speed_rad_s": np.max(abs(speed)),
            "gap_mm": 1000 * min(low),
            "lumbar_conflict": sum(bool(v) for v in active),
            "axis": "|".join(sorted({n for row in active for n in row})),
            "max_axial_deg": np.rad2deg(max(abs(np.array(poses)[:, 8]))),
            "saturated_axes": "|".join(
                n
                for i, n in enumerate(r.names, 6)
                if any(
                    min(x[i] - r.bounds[0, i], r.bounds[1, i] - x[i]) < 1e-6
                    for x in poses
                )
            ),
            "source_saturation": sum(
                np.any(
                    np.minimum(x[6:] - r.bounds[0, 6:], r.bounds[1, 6:] - x[6:]) < 1e-6
                )
                for x in poses
            ),
        }


if __name__ == "__main__":
    folder, src, out = map(Path, sys.argv[1:4])
    subject, mode = sys.argv[4:6]
    if mode not in ("base", "cluster", "segment"):
        raise ValueError(mode)
    save(out, mode + "_" + subject, list(run(folder, src, subject, mode)))
