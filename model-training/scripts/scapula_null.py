"""What mobility survives AC closure and a fixed humerus in the source model?"""

import csv
import sys
from pathlib import Path

import numpy as np
from joint_source import local
from native_report import save
from scapula_reference import Girdle, transform
from scipy.linalg import null_space
from scipy.spatial.transform import Rotation


def ranks(g, q, h):
    def bone(name):
        return local(
            *[transform(g.o.getBodySet().get(n), g.s) for n in ("thorax", name)]
        )

    g.put(q)
    frames = [bone(k) for k in ("humerus", "scapula")]

    def measure(x):
        g.put(x)
        chunks = [g.ac()]
        for n, (p, R) in zip(("humerus", "scapula"), frames, strict=True):
            y, S = bone(n)
            chunks.extend([y - p, Rotation.from_matrix(R.T @ S).as_rotvec()])
        return np.concatenate(chunks)

    J = np.column_stack(
        [(measure(q + d) - measure(q - d)) / (2 * h) for d in h * np.eye(9)]
    )
    g.put(q)
    Z = null_space(J[:3], rcond=1e-7)
    if Z.shape != (9, 6):
        raise ValueError("AC rank")
    info = {}
    for mode, selection in (
        ("fixed_pose", J[3:9]),
        ("fixed_orientation", J[6:9]),
        ("fixed_center", J[3:6]),
    ):
        B = selection @ Z
        N = null_space(B, rcond=1e-7)
        blade = J[9:] @ Z @ N
        info[mode] = dict(
            nullity=N.shape[1],
            scapula_rank=int(np.sum(np.linalg.svd(blade, compute_uv=False) > 1e-7)),
            sigma_min=float(np.linalg.svd(B, compute_uv=False)[-1]),
        )
    return info


def probe(folder, previous):
    g = Girdle(folder)
    with previous.open() as f:
        rows = [row for row in csv.DictReader(f) if row["mode"] == "closed"]
    if len(rows) != 12:
        raise ValueError("source poses")
    for row in rows:
        q = np.array([float(row[a.getName()]) for a in g.axes])
        g.put(q)
        if np.linalg.norm(g.ac()) > 1e-6:
            raise ValueError("not assembled")
        first = ranks(g, q, 1e-5)
        second = ranks(g, q, 5e-6)
        for k, r in first.items():
            if any(r[n] != second[k][n] for n in ("nullity", "scapula_rank")):
                raise ValueError("unstable rank")
            yield dict(
                case=row["case"],
                mode=k,
                **r,
                fd_delta=abs(r["sigma_min"] - second[k]["sigma_min"]),
            )


if __name__ == "__main__":
    save(
        Path(sys.argv[3]),
        "nullspace",
        list(probe(Path(sys.argv[1]), Path(sys.argv[2]))),
    )
