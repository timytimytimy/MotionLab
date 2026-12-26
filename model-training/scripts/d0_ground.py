"""GroundLink development only: first calibration files from MotionLab V59.
No held-out trials, no inferred bar load, no force labels from kinematics.
"""

import itertools
import sys
from pathlib import Path

import numpy as np
from body_cpu import digest, fixture, mj
from native_report import save
from physics_probe import clearance
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation

SOURCES = {
    "s001_20220513_squat_2": "cd45cd9f21d613d7ef148775296fc14bd29aa331d06724a3f4df7c8273bb7b30",
    "s002_20220520_squat_1": "b16d6017cd9fc694895fbde8805f6a072197b79fb8e2f7a9a027fc76556fd708",
}


def unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.min(length) < 1e-8:
        raise ValueError("zero segment")
    return x / length


def qc(points):
    if not np.isfinite(points).all():
        raise ValueError("missing point")
    forward = np.mean(points[:, :, 4] - points[:, :, 3], axis=(0, 1))
    forward[2] = 0
    left = np.cross([0, 0, 1], unit(forward))
    if np.median((points[:, 0, 0] - points[:, 1, 0]) @ left) < 0:
        raise ValueError("laterality")
    for a, b in [(0, 1), (1, 2)]:
        length = np.linalg.norm(points[:, :, a] - points[:, :, b], axis=-1)
        if length.min() < 0.15 or length.max() > 0.8:
            raise ValueError("scale")
    return np.stack([unit(forward), left, [0, 0, 1]])


def read(path):
    from ground_c3d import c3d

    if digest(path) != SOURCES[path.stem]:
        raise ValueError("unapproved trial")
    c = c3d(path, extract_forceplat_data=True)
    par = c["parameters"]["POINT"]
    labels = [s.strip().removeprefix("QTMMod_") for s in par["LABELS"]["value"]]
    if (
        len(set(labels)) != len(labels)
        or par["UNITS"]["value"][0].strip() != "mm"
        or par["RATE"]["value"][0] != 250
    ):
        raise ValueError("point metadata")
    pts = c["data"]["points"][:3].T / 1000
    residual = c["data"]["meta_points"]["residuals"][0].T
    used = []

    def select(*keys):
        ids = [labels.index(k) for k in keys]
        used.extend(ids)
        if np.any(residual[:, ids] < 0) or np.any(np.all(pts[:, ids] == 0, axis=2)):
            raise ValueError("marker dropout")
        return pts[:, ids].mean(axis=1)

    sides = []
    for s in "lr":

        def avg(*tags, s=s):
            return select(*[s + "_" + t for t in tags])

        sides.append(
            np.stack(
                [
                    avg("hip_grtr"),
                    avg("knee_lat", "knee_med"),
                    avg("ank_lat", "ank_med"),
                    avg("foot_heel"),
                    avg("foot_m2"),
                    select("trunk_" + s + "_acro"),
                ],
                axis=1,
            )
        )
    points = np.stack(sides, axis=1)
    frame = qc(points)
    origin = points[0, :, 2].mean(0)
    origin[2] = 0
    points = (points - origin) @ frame.T
    force = c["data"]["platform"][:2]
    if (
        len(force) != 2
        or any(p["unit_force"] != "N" for p in force)
        or c["parameters"]["ANALOG"]["RATE"]["value"][0] != 2000
    ):
        raise ValueError("force metadata")
    F = sum(p["force"].T for p in force)
    if F.shape != (8 * len(pts), 3) or not np.isfinite(F).all():
        raise ValueError("sync")
    return (
        points,
        F.reshape(len(pts), 8, 3).mean(axis=1) @ frame.T,
        int(c["header"]["points"]["first_frame"]),
        [labels[i] for i in used],
    )


def split(points):
    z = points[:, :, 0, 2].mean(1)
    peaks = find_peaks(-z, prominence=0.12, distance=300)[0]
    if len(peaks) != 3:
        raise ValueError(peaks)
    cuts = (
        [0]
        + [int(a + np.argmax(z[a:b])) for a, b in itertools.pairwise(peaks)]
        + [len(z)]
    )
    for i, k in enumerate(peaks):
        a, b = cuts[i : i + 2]
        level = z[k] + 0.95 * (min(z[a:k].max(), z[k:b].max()) - z[k])
        start = np.flatnonzero(z[a:k] >= level)[-1] + a
        stop = np.flatnonzero(z[k:b] >= level)[0] + k
        yield int(start), int(k), int(stop)


class Retarget:
    def __init__(self, *, model=None):
        self.m = m = fixture(False).compile() if model is None else model
        self.d = d = mj.MjData(m)
        self.names = ["flex_extension", "lat_bending", "axial_rotation"] + [
            k + "_" + s
            for s in "lr"
            for k in (
                "hip_flexion",
                "hip_adduction",
                "hip_rotation",
                "knee_angle",
                "ankle_angle",
                "subtalar_angle",
            )
        ]
        self.index = [m.joint(n).qposadr[0] for n in self.names]
        self.bounds = np.vstack(
            [np.tile([-np.inf, np.inf], (6, 1)), [m.joint(n).range for n in self.names]]
        ).T
        self.joints = [
            [
                m.joint(n + "_" + s).id
                for n in (
                    "hip_flexion",
                    "knee_angle",
                    "ankle_angle",
                    "subtalar_angle",
                    "mtp_angle",
                    "shoulder_elv",
                )
            ]
            for s in "lr"
        ]
        self.foot = np.array(
            [
                i
                for i in range(m.ngeom)
                if m.geom_contype[i]
                and m.body(m.geom_bodyid[i]).name.startswith(("calcn_", "toes_"))
            ]
        )
        self.child = m.jnt_qposadr[m.eq_obj1id]
        self.parent = m.jnt_qposadr[m.eq_obj2id]
        self.coef = m.eq_data[:, :5]
        if set(self.child) & set(self.parent[m.eq_obj2id >= 0]):
            raise ValueError("coupler")
        self.x0 = np.zeros(6 + len(self.index))
        self.x0[2] = 1.0
        self.neutral = self.fk(self.x0)
        mj.mj_forward(m, d)
        self.neutral[:, :, 2] -= min(clearance(m, d, self.foot))

    def fk(self, x):
        m, d = self.m, self.d
        d.qpos[:3] = x[:3]
        d.qpos[3:7] = (
            Rotation.from_rotvec(x[3:6]) * Rotation.from_quat(m.qpos0[[4, 5, 6, 3]])
        ).as_quat()[[3, 0, 1, 2]]
        d.qpos[self.index] = x[6:]
        if hasattr(self, "scale_masters"):
            self.scale_masters(x)
        u = np.where(m.eq_obj2id < 0, 0, d.qpos[self.parent] - m.qpos0[self.parent])
        d.qpos[self.child] = m.qpos0[self.child] + (
            self.coef * u[:, None] ** np.arange(5)
        ).sum(1)
        if hasattr(self, "refine"):
            self.refine(x)
        mj.mj_kinematics(m, d)
        return d.xanchor[self.joints].copy()

    def targets(self, points, correct=True):
        n = self.neutral
        target = np.zeros_like(points)

        def length(x):
            return np.linalg.norm(x, axis=-1, keepdims=True)

        target[:, :, 2] = points[:, :, 2] - points[0, :, 2] + n[:, 2]
        width = points[0, 0, 2] - points[0, 1, 2]
        target[:, :, 2, 1] = points[:, :, 2, 1] - points[0, :, 2, 1].mean()
        if width[1] <= 0:
            raise ValueError("stance")
        if correct:
            # Lateral skin markers are not the centers of ball joints.
            points = points.copy()
            hip = points[:, :, 0]
            axis = unit(hip[:, 0] - hip[:, 1])
            half = 0.5 * np.linalg.norm(n[0, 0] - n[1, 0])
            hip[:] = (
                hip.mean(1)[:, None, :]
                + half * axis[:, None, :] * np.array([1, -1])[None, :, None]
            )
        for k in (1, 0):
            target[:, :, k] = target[:, :, k + 1] + unit(
                points[:, :, k] - points[:, :, k + 1]
            ) * length(n[:, k] - n[:, k + 1])
        vec = unit(points[:, :, 4] - points[:, :, 3])
        for k in (3, 4):
            off = n[:, k] - n[:, 2]
            target[:, :, k] = target[:, :, 2] + off[:, 0, None] * vec
            target[:, :, k, 2] += off[:, 2]
        tr = unit((points[:, :, 5] - points[:, :, 0]).mean(1))
        target[:, :, 5] = (
            target[:, :, 0].mean(1)[:, None, :]
            + tr[:, None, :] * length((n[:, 5] - n[:, 0]).mean(0))
            + (n[:, 5] - n[:, 5].mean(0))
        )
        return target

    def planted(self, target, guess):
        # Offline retargeting only. No joints or constraints added to the simulation.
        from scipy.optimize import minimize

        def anchors(x):
            self.fk(x)
            cur = self.d.xpos[self.feet]
            frames = self.d.xmat[self.feet].reshape(2, 3, 3)
            return np.r_[
                (cur - self.goal_pos).ravel(),
                Rotation.from_matrix(frames @ self.goal_R.transpose(0, 2, 1))
                .as_rotvec()
                .ravel(),
            ]

        fit = minimize(
            lambda x: np.sum((self.fk(x) - target) ** 2),
            guess,
            method="SLSQP",
            bounds=self.bounds.T,
            constraints=[{"type": "eq", "fun": anchors}],
            options={"ftol": 1e-10, "maxiter": 150},
        )
        if not fit.success or np.max(abs(anchors(fit.x))) > 1e-6:
            raise RuntimeError(fit.message)
        return fit.x

    def stance(self, points):
        self.feet = [self.m.body("calcn_" + s).id for s in "lr"]
        self.fk(self.x0)
        mj.mj_forward(self.m, self.d)
        pos = self.d.xpos[self.feet].copy()
        pos[:, 2] -= min(clearance(self.m, self.d, self.foot))
        ref = self.d.xmat[self.feet].reshape(2, 3, 3)
        vec = (points[:50, :, 4] - points[:50, :, 3]).mean(0)
        mat = Rotation.from_euler(
            "z", np.arctan2(vec[:, 1], vec[:, 0])[:, None]
        ).as_matrix()
        self.goal_R = mat @ ref
        ankle = self.neutral[:, 2].copy()
        new = ankle.copy()
        new[:, :2] = self.targets(points[:50])[:, :, 2, :2].mean(0)
        self.goal_pos = new + np.einsum("ijk,ik->ij", mat, pos - ankle)

    def fit(self, targets, planted=False):
        x = self.x0.copy()
        q = []
        errors = []
        depth = []
        pose = []
        limits = []
        for target in targets:
            fit = least_squares(
                lambda v, target=target: (self.fk(v) - target).ravel(),
                x,
                bounds=self.bounds,
                max_nfev=75,
            )
            if not fit.success:
                raise RuntimeError(fit.message)
            x = self.planted(target, fit.x) if planted else fit.x
            pred = self.fk(x)
            errors.append(np.linalg.norm(pred - target, axis=-1))
            depth.append(0.0)
            pose.append(pred)
            limits.append(np.min(np.minimum(x - self.bounds[0], self.bounds[1] - x)))
            q.append(self.d.qpos.copy())
        for j, state in enumerate(q):
            self.d.qpos[:] = state
            mj.mj_forward(self.m, self.d)
            np.testing.assert_allclose(self.d.xanchor[self.joints], pose[j], atol=1e-9)
            depth[j] = min(clearance(self.m, self.d, self.foot))
        return (
            np.array(q),
            np.array(errors),
            np.array(depth),
            np.array(pose),
            np.array(limits),
        )


def process(path, out, correct=True, planted=False):
    points, F, start_frame, labels = read(path)
    rig = Retarget()
    targets = rig.targets(points, correct)
    if planted:
        rig.stance(points)
    for rep, (lo, k, hi) in enumerate(split(points), 1):
        ids = np.unique(np.r_[np.arange(lo, hi + 1, 10), k, hi])
        q, err, depth, pred, margin = rig.fit(targets[ids], planted)
        case = path.stem + "_" + str(rep)
        np.savez_compressed(
            out / (case + ".npz"),
            qpos=q,
            time=(ids + start_frame) / 250,
            force_N=F[ids],
            frames=ids + start_frame,
            source=points[ids],
            target=targets[ids],
            prediction=pred,
            labels=labels,
        )
        slide = np.linalg.norm(pred[:, :, 3:5, :2] - pred[0, :, 3:5, :2], axis=-1)
        yield {
            "dev_case": case,
            "source_sha256": digest(path),
            "start": lo + start_frame,
            "bottom": k + start_frame,
            "end": hi + start_frame,
            "samples": len(ids),
            "mean_error_mm": 1000 * err.mean(),
            "worst_mm": 1000 * err.max(),
            "worst_frame": ids[err.reshape(len(ids), -1).max(1).argmax()] + start_frame,
            "slide_mm": 1000 * slide.max(),
            "penetration_mm": 1000 * max(0, -depth.min()),
            "limit_frames": int(sum(margin < 1e-5)),
            "status": "review",
        }


if __name__ == "__main__":
    src, out = map(Path, sys.argv[1:3])
    out.mkdir(exist_ok=True, parents=True)
    records = [
        row
        for n in SOURCES
        for row in process(
            src / n.rsplit("_squat_", 1)[0] / (n + ".c3d"),
            out,
            "--surface" not in sys.argv,
            "--planted" in sys.argv,
        )
    ]
    save(out, "dev", records)
