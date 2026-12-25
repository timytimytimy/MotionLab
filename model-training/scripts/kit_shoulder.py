"""Can the most extreme out-of-domain shoulders preserve the humerus in 6D?"""

import os, sys
from pathlib import Path
import numpy as np
from kit_routes import inputs, Pair, save
from free_blade import KEYS, host, mj, Rotation, least_squares, qmc


def search(p, base, side, q, n, *, palm=False):
    m, d = p.m, p.d
    keys = [k[:-1] + side for k in KEYS]
    fixed = {}
    if palm:
        keys.extend([k + "_" + side for k in base.keys[3:5]])
        fixed = {k + "_" + side: v for k, v in zip(base.keys[5:], q[5:], strict=True)}
        if any(
            not a <= v <= b for v, (a, b) in zip(q[5:], base.bounds[5:], strict=True)
        ):
            raise ValueError("wrist")
    base.ex.forward(
        base.d, {k + "_" + side: v for k, v in zip(base.keys, q, strict=True)}
    )
    arm = ("capitate_" if palm else "humerus_") + side
    x, R = host(base.d, arm)
    start = {k: base.d.joint(k).qpos[0] for k in keys}
    p.ex.forward(d, start | fixed)
    idx = [m.joint(k).qposadr[0] for k in keys]
    lo, hi = np.array([p.bounds[p.keys.index(k[:-2])] for k in keys]).T
    seed = d.qpos[idx].copy()
    mask = np.isin(m.eq_obj2id, [m.joint(k).id for k in keys])
    masters = m.jnt_qposadr[m.eq_obj2id[mask]]
    dep = m.jnt_qposadr[m.eq_obj1id[mask]]
    coef = m.eq_data[mask, :5]

    def err(z):
        d.qpos[idx] = z
        d.qpos[dep] = m.qpos0[dep] + (
            coef * (d.qpos[masters] - m.qpos0[masters])[:, None] ** np.arange(5)
        ).sum(1)
        mj.mj_kinematics(m, d)
        y, S = host(d, arm)
        return np.r_[y - x, Rotation.from_matrix(R.T @ S).as_rotvec()]

    if max(abs(err(seed))) > 1e-8:
        raise ValueError("transfer")
    best = np.inf
    for i, r in enumerate(qmc.Halton(len(keys), seed=85).random(n)):
        z = np.clip(seed, lo, hi) if i == 0 else lo + (hi - lo) * r
        res = least_squares(
            err, z, bounds=(lo, hi), ftol=1e-12, gtol=1e-12, xtol=1e-12, max_nfev=160
        )
        if max(abs(res.fun)) < best:
            best = max(abs(res.fun))
            p.ex.forward(d, dict(zip(keys, res.x)) | fixed)
            y, S = host(d, arm)
            actual = np.r_[y - x, Rotation.from_matrix(R.T @ S).as_rotvec()]
            if max(abs(actual - res.fun)) > 1e-8:
                raise ValueError("FK mismatch")
            answer = [
                best < 1e-8,
                np.linalg.norm(actual[:3]) * 1000,
                np.degrees(np.linalg.norm(actual[3:])),
            ]
            if palm:
                answer.extend(np.degrees(abs(res.x[-2:] - seed[-2:])))
                if answer[0]:
                    break
    return answer


def run(folder, files, *, palm=False):
    p = Pair(folder, True)
    base = Pair(folder, False)
    for side in "rl":
        results = []
        for m, Q in inputs(files):
            path = Q[:, [m.joint(k + "_" + side).qposadr[0] for k in base.keys]]
            q = path[path[:, 2].argmax()]
            if q[2] > base.bounds[2][1]:
                results.append(search(p, base, side, q, 16, palm=palm))
        if not results:
            raise ValueError("no outliers")
        a, b, c, *changes = np.array(results).T
        yield dict(
            side=side,
            clips=len(results),
            starts=16,
            **(
                dict(
                    max_elbow_change_deg=max(changes[0]),
                    max_pronation_change_deg=max(changes[1]),
                )
                if palm
                else {}
            ),
            exact=int(a.sum()),
            worst_mm=b.max(),
            worst_deg=c.max(),
            host_hi_deg=np.degrees(p.m.joint("shoulder_rot_" + side).range[1]),
            source_hi_deg=np.degrees(base.coords[2].getRangeMax()),
        )


if __name__ == "__main__":
    files = list(map(Path, os.environ["KIT_DEV_FILES"].split(os.pathsep)))
    palm = sys.argv[3:] == ["--palm"]
    save(
        Path(sys.argv[2]),
        "palm" if palm else "shoulder",
        list(run(Path(sys.argv[1]), files, palm=palm)),
    )
