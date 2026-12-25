"""One-factor geometry replay against OpenSim MoBL. Preserve the same fiber law."""

import sys
from pathlib import Path
import numpy as np
from arm_domain import Pair
from blade_work import audit, save, solve


def compare(folder, lib, source, data, deg):
    p = Pair(folder, True)
    leaves = []

    def replay(label, body, pose, axes, names, L, A, limits, target):
        p.muscles = [a for a in p.o.getMuscles() if a.getName() in names[:416]]
        ids = np.array([names.index(a.getName()) for a in p.muscles])
        q = np.array([pose[k + "_r"] for k in p.keys])
        I = np.eye(len(q))[[p.keys.index(k[:-2]) for k in axes]]
        lengths = p.source(q)

        def fd(h):
            return np.array(
                [(p.source(q - u * h) - p.source(q + u * h)) / (2 * h) for u in I]
            )

        D = fd(1e-5)
        delta = np.max(abs(D - fd(5e-6)), axis=0)
        new = L.copy()
        new[ids] = lengths
        alt = [
            np.r_[body.equilibrate(new, np.full(416, float(i)))[1], limits[i][416:]]
            for i in range(2)
        ]
        for j, i in enumerate(ids):
            leaves.append(
                dict(
                    pose=label,
                    name=names[i],
                    host_mm=L[i] * 1000,
                    source_mm=lengths[j] * 1000,
                    diff_mm=(L[i] - lengths[j]) * 1000,
                    arm_error_mm=max(abs(D[:, j] - A[:, i])) * 1000,
                    fd_error_mm=delta[j] * 1000,
                    low_N=limits[0][i],
                    source_low_N=alt[0][i],
                    high_N=limits[1][i],
                    source_high_N=alt[1][i],
                )
            )
        for mode, idx in [
            ("host", []),
            ("short", [names.index("BICshort")]),
            ("long", [names.index("BIClong")]),
            ("middle", [names.index("DELT2")]),
            ("all", ids),
        ]:
            B = A.copy()
            lo, hi = np.copy(limits)
            if len(idx):
                B[:, idx] = D[:, [list(ids).index(i) for i in idx]]
                lo[idx] = alt[0][idx]
                hi[idx] = alt[1][idx]
            yield dict(
                pose=label,
                mode=mode,
                n=len(idx),
                length_only=solve(A, lo, hi, target)[3],
                arm_only=solve(B, *limits, target)[3],
                both=solve(B, lo, hi, target)[3],
            )

    rows = list(audit(folder, lib, source, data, deg, replay=replay))
    return rows, leaves


if __name__ == "__main__":
    folder, lib, source, data, out, deg = sys.argv[1:]
    rows, leaves = compare(Path(folder), lib, Path(source), Path(data), int(deg))
    save(Path(out), "swap_" + deg, rows)
    save(Path(out), "donor_" + deg, leaves)
