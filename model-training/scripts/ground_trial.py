"""Verified optical and force data for two development files, without simulation."""

import hashlib
import itertools

import numpy as np
from scipy.signal import find_peaks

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


def trial(path, *, whole=False):
    from ground_c3d import c3d

    if (
        path.stem not in SOURCES
        or hashlib.sha256(path.read_bytes()).hexdigest() != SOURCES[path.stem]
    ):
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

        limb = [
            avg("hip_grtr"),
            avg("knee_lat", "knee_med"),
            avg("ank_lat", "ank_med"),
            avg("foot_heel"),
            avg("foot_m2"),
            select("trunk_" + s + "_acro"),
        ]
        if whole:
            limb.extend(
                [
                    avg("elb_lat", "elb_med"),
                    avg("wri_lat", "wri_med"),
                    avg("hand"),
                    select("trunk_c7"),
                    select("head_top"),
                    select("trunk_t12"),
                ]
            )
        sides.append(np.stack(limb, axis=1))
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
        c,
        frame,
        origin,
    )


def read(path):
    return trial(path)[:4]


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
