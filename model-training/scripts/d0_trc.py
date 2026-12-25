"""Zenodo 18399031 only. Private development motion, never emit raw tracks to Git."""

import hashlib
import io
import itertools
import sys
import zipfile
from pathlib import Path

import numpy as np
from d0_ground import qc
from native_report import save
from scipy.signal import find_peaks

OPTICAL = "cd352ee37e1547419909a69bdb9064c58a800d7efe70a241abe37637b39982d2"
DEV = "02_marker-based_data/1/Squat.trc"
TAGS = ("ASI", "PSI", "KNE", "ANK", "HEE", "TOE", "SHO")


def parse(raw):
    stream = io.BytesIO(raw)
    header = [stream.readline().decode().rstrip().split("\t") for _ in range(5)]
    if header[0][:3] != ["PathFileType", "4", "(X/Y/Z)"] or header[1] != [
        "DataRate",
        "CameraRate",
        "NumFrames",
        "NumMarkers",
        "Units",
        "OrigDataRate",
        "OrigDataStartFrame",
        "OrigNumFrames",
    ]:
        raise ValueError("header")
    rate, camera, n, m, unit, orig, start, total = header[2]
    n, m = int(n), int(m)
    if (rate, camera, unit, orig, start, total) != (
        "120",
        "120",
        "m",
        "200",
        "1",
        str(n),
    ):
        raise ValueError("source metadata")
    labels = header[3][2::3]
    if (
        len(labels) != m
        or len(set(labels)) != m
        or header[4][2:] != [c + str(i + 1) for i in range(m) for c in "XYZ"]
    ):
        raise ValueError("markers")
    a = np.genfromtxt(stream, delimiter="\t")
    if (
        a.shape != (n, 2 + 3 * m)
        or not np.array_equal(a[:, 0], np.arange(1, n + 1))
        or not np.allclose(a[:, 1], np.arange(n) / 120, rtol=0, atol=5.1e-7)
    ):
        raise ValueError("timeline")
    xyz = a[:, 2:].reshape(n, m, 3)
    if not np.isfinite(xyz).all() or np.any(np.all(xyz == 0, axis=2)):
        raise ValueError("dropout")
    return labels, a[:, 1], xyz


def read(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != OPTICAL:
            raise ValueError("source hash")
        with zipfile.ZipFile(f) as z:
            raw = z.read(DEV)
    labels, time, xyz = parse(raw)
    # Right-handed Y-up to right-handed Z-up.
    points = xyz[:, :, [0, 2, 1]] * [1, -1, 1]
    sel = np.array([[labels.index(side + t) for t in TAGS] for side in "LR"])
    obs = points[:, sel]
    # Surface proxies only. No directly observed hip or knee centre.
    p = np.concatenate([obs[:, :, :2].mean(2, keepdims=True), obs[:, :, 2:]], axis=2)
    R = qc(p)
    origin = p[0, :, 2].mean(0)
    origin[2] = 0
    if np.linalg.det(R) < 0.99999 or np.min(p[:, :, 5, 2] - p[:, :, 2, 2]) <= 0:
        raise ValueError("basis")
    return (
        time,
        (p - origin) @ R.T,
        (obs - origin) @ R.T,
        hashlib.sha256(raw).hexdigest(),
    )


def intervals(p):
    z = p[:, :, 0, 2].mean(1)
    peaks = find_peaks(-z, prominence=0.12, distance=144)[0]
    if len(peaks) < 6:
        raise ValueError("insufficient repetitions")
    cuts = [0] + [a + int(np.argmax(z[a:b])) for a, b in itertools.pairwise(peaks)]
    for a, k, b in zip(cuts, peaks, cuts[1:]):
        h = z[k] + 0.95 * (min(z[a:k].max(), z[k : b + 1].max()) - z[k])
        yield (
            a + np.flatnonzero(z[a:k] >= h)[-1],
            k,
            k + np.flatnonzero(z[k : b + 1] >= h)[0],
        )


def run(folder, archive, private, count):
    from d0_chart import Source

    if count not in (1, 5):
        raise ValueError("development scope")
    t, p, raw, sha = read(archive)
    private.mkdir(parents=True, exist_ok=True)
    rig = Source(folder)
    target = rig.targets(p)
    for i, (a, k, b) in enumerate(intervals(p), 1):
        ids = np.arange(a, b + 1)
        q, e, d, pred, margin = rig.fit(target[ids])
        name = private / f"dev01_{i}.npz"
        np.savez_compressed(
            name,
            time=t[ids],
            frames=ids + 1,
            qpos=q,
            markers=raw[ids],
            target=target[ids],
            source=p[ids],
            sha=sha,
            allow_training=False,
        )
        with np.load(name, allow_pickle=False) as f:
            if not np.array_equal(f["qpos"], q) or not np.array_equal(
                f["frames"], ids + 1
            ):
                raise ValueError("reload")

        def drift(x):
            return 1000 * np.max(
                np.linalg.norm(x[:, :, 3:5, :2] - x[0, :, 3:5, :2], axis=-1)
            )

        yield {
            "rep": i,
            "start": a + 1,
            "bottom": k + 1,
            "end": b + 1,
            "frames": len(ids),
            "mean_mm": 1000 * e.mean(),
            "worst_mm": 1000 * e.max(),
            "worst_frame": a + 1 + e.reshape(len(ids), -1).max(1).argmax(),
            "source_drift_mm": drift(p[ids]),
            "model_drift_mm": drift(pred),
            "penetration_mm": 1000 * max(0, -d.min()),
            "at_limit": int(sum(margin < 1e-5)),
            "decision": "review",
        }
        if i == count:
            return


if __name__ == "__main__":
    folder, archive, private, out = map(Path, sys.argv[1:5])
    save(out, "trc", list(run(folder, archive, private, int(sys.argv[5]))))
