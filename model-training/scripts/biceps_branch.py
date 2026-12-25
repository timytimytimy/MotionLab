"""Cross the upstream elbow change with the shoulder-wrap ablation."""

import sys
from pathlib import Path

import numpy as np
from arm_domain import NAMES, Pair, series
from native_report import save


def sample(p, q):
    p.ex.forward(
        p.d, {k + "_" + s: v for s in "rl" for k, v in zip(p.keys, q, strict=True)}
    )
    return p.d.actuator_length[np.array(p.ids)[:, NAMES.index("BIClong")]].copy()


def sweep(p, tag, N=16):
    paths = list(series(p, N))
    v = np.array([[sample(p, q) for q in path] for path in paths])
    for j in range(2):
        i, k = np.unravel_index(abs(np.diff(v[:, :, j], axis=1)).argmax(), (N, 64))
        a, b = paths[i][k : k + 2]
        x, y = v[i, k : k + 2, j]
        gap = abs(x - y) * 1000
        for _ in range(21):
            mid = (a + b) / 2
            z = sample(p, mid)[j]
            if abs(x - z) > abs(z - y):
                b, y = mid, z
            else:
                a, x = mid, z
        yield dict(
            mode=tag,
            side="rl"[j],
            line=i,
            cell=k,
            max_step_mm=gap,
            mm21=abs(x - y) * 1000,
            elbow_deg=np.rad2deg(a[3]),
            max_width_rad=max(abs(a - b)),
        )
    for pronation in np.linspace(*p.bounds[4], 5):
        q = np.mean(p.bounds, axis=1)
        q[4] = pronation
        grid = np.linspace(p.bounds[3][0] - 0.13, p.bounds[3][1] + 0.13, 1025)
        lengths = []
        for x in grid:
            q[3] = x
            lengths.append(sample(p, q))
        for j in range(2):
            k = np.argmax(abs(np.diff(lengths, axis=0)[:, j]))
            a, b = grid[k : k + 2]
            x, y = lengths[k][j], lengths[k + 1][j]
            gap = abs(x - y) * 1000
            for _ in range(21):
                q[3] = (a + b) / 2
                z = sample(p, q)[j]
                if abs(x - z) > abs(z - y):
                    b, y = q[3], z
                else:
                    a, x = q[3], z
            yield dict(
                mode=tag,
                side="rl"[j],
                line=-1,
                cell=k,
                max_step_mm=gap,
                mm21=abs(x - y) * 1000,
                elbow_deg=np.rad2deg(a),
                max_width_rad=b - a,
                pro_sup_deg=np.rad2deg(pronation),
            )


if __name__ == "__main__":
    tag = sys.argv[3]
    skip = () if tag == "host" else tuple(tag.split("_"))
    pair = Pair(Path(sys.argv[1]), False, biceps_skip=skip)
    rows = list(sweep(pair, tag))
    for r in rows:
        r.setdefault("pro_sup_deg", None)
    save(Path(sys.argv[2]), tag, rows)
