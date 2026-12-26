"""Cross-fit disjoint thoracic directions. Do not equate acromia with the torso."""

import sys
import zipfile
from pathlib import Path

import numpy as np
from d0_ground import qc
from d0_trc import DEV, TAGS, parse
from native_report import save
from trc_feet import compare

PAIRS = {"front": ("CLAV", "STRN"), "back": ("C7", "T10")}


def cluster(points):
    v = points - points.mean(axis=1, keepdims=True)
    if not np.isfinite(v).all() or np.any(
        np.linalg.svd(v, compute_uv=False)[:, 1] < 1e-8
    ):
        raise ValueError("degenerate cluster")
    return v


def markers(archive):
    import hashlib

    from d0_trc import OPTICAL

    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != OPTICAL:
            raise ValueError("source hash")
        with zipfile.ZipFile(f) as z:
            names, _, xyz = parse(z.read(DEV))
    xyz = xyz[:, :, [0, 2, 1]] * [1, -1, 1]
    obs = xyz[:, [[names.index(s + n) for n in TAGS] for s in "LR"]]
    basis = qc(
        np.concatenate([obs[:, :, :2].mean(2, keepdims=True), obs[:, :, 2:]], axis=2)
    )
    return {n: xyz[:, i] @ basis.T for i, n in enumerate(names)}


def select(data, side):
    return cluster(np.stack([data[n] for n in (*PAIRS[side], "RBAK")], axis=1))


if __name__ == "__main__":
    folder, archive, src, out, dest = map(Path, sys.argv[1:6])
    side = sys.argv[6]
    points = select(markers(archive), side)
    midpoint = len(sys.argv) == 8 and sys.argv[7] == "--midpoint"
    save(
        dest,
        side + ("_mid" if midpoint else ""),
        list(compare(folder, archive, src, out, thorax=points, midpoint=midpoint)),
    )
