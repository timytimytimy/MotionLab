"""Verify every limited coordinate before admitting an optical reset."""

import sys
from pathlib import Path

import numpy as np
from d0_chart import Source
from lumbar_image import install_image
from native_report import save


def violations(m, q):
    if q.shape != (m.nq,) or not np.isfinite(q).all():
        raise ValueError("state")
    for j in np.flatnonzero(m.jnt_limited):
        x = q[m.jnt_qposadr[j]]
        a, b = m.jnt_range[j]
        if x < a - 1e-8 or x > b + 1e-8:
            yield m.joint(j).name, float(x), float(a), float(b)


if __name__ == "__main__":
    folder, dest, *sources = map(Path, sys.argv[1:])
    m = Source(folder).m
    install_image(m, folder)
    rows = []
    for mode, root in zip(("neutral", "arms", "spine", "both"), sources, strict=True):
        for i, k in enumerate([240, 654, 1080, 1496, 1911], 1):
            with np.load(root / f"dev01_{i}.npz", allow_pickle=False) as data:
                (idx,) = np.flatnonzero(data["frames"] == k)
                q = data["qpos"][idx]
            bad = list(violations(m, q))
            for n, x, a, b in bad or [("", None, None, None)]:
                rows.append(
                    {
                        "mode": mode,
                        "rep": i,
                        "frame": k,
                        "violations": len(bad),
                        "axis": n,
                        "value": x,
                        "lo": a,
                        "hi": b,
                    }
                )
    save(dest, "ranges", rows)
