"""Audit local and world frames of the active OpenSim path, including transient wraps."""

import sys
from pathlib import Path

import numpy as np
import opensim as os
from arm_domain import NAMES, Pair, series
from joint_source import couple, digest, transform
from native_report import save

OLD = "d328e78fb11e66d232876527864e60a60e6437bf8ff7f081352b2d25864552fe"


def details(a, s):
    pts = a.getGeometryPath().getCurrentPath(s)
    gaps = []
    arcs = []
    refreshed = []
    world = []
    total = 0.0
    for j in range(pts.getSize()):
        pt = pts.get(j)
        pos, R = transform(pt.getParentFrame(), s)
        loc = pos + R @ pt.getLocation(s).to_numpy()
        w = pt.getLocationInGround(s).to_numpy()
        if j:
            total += np.linalg.norm(w - world[-1])

        world.append(w)
        wrap = os.PathWrapPoint.safeDownCast(pt)
        if wrap:
            name = wrap.getWrapObject().getName()
            gaps.append((np.linalg.norm(loc - w), name))
            if np.linalg.norm(loc - w) > 1e-8:
                if not wrap.isCacheVariableValid(s, "location"):
                    raise ValueError("unexpected invalid cache")
                refreshed.append((wrap, loc))
            if wrap.getName() == "pwpt2":
                length = wrap.getWrapLength(s)
                arcs.append((length, name))
                total += length - np.linalg.norm(w - world[-2])
        elif np.linalg.norm(loc - w) > 1e-8:
            raise ValueError("fixed or moving point")
    length = a.getLength(s)
    if np.isfinite(length) and (not np.isfinite(total) or abs(total - length) > 1e-8):
        raise ValueError("sum")
    gap, body = max(gaps, default=(0, ""))
    arc, obj = max(
        arcs, key=lambda x: abs(x[0]) if np.isfinite(x[0]) else np.inf, default=(0, "")
    )
    # After recording the original length, expire only the world position cache.
    residual = 0.0
    for wrap, loc in refreshed:
        wrap.markCacheVariableInvalid(s, "location")
        residual = max(
            residual, np.linalg.norm(wrap.getLocationInGround(s).to_numpy() - loc)
        )
    return gap, body, arc, obj, residual


def audit(folder):
    p = Pair(folder, False)
    alt = folder / "arm7.osim"
    if digest(alt) != OLD:
        raise ValueError("version")
    o = os.Model(str(alt))
    s = o.initSystem()
    coords = [o.getCoordinateSet().get(c.getName()) for c in p.coords[:5]]
    full = list(series(p, 16))
    for n, c in enumerate(coords):
        lo, hi = p.bounds[n]
        p.bounds[n] = [max(lo, c.getRangeMin()), min(hi, c.getRangeMax())]
    for label in ("mob7_full", "mob7", "arm7"):
        acts = p.muscles if label != "arm7" else [o.getMuscles().get(n) for n in NAMES]
        state = p.s if label != "arm7" else s
        records = [[] for _ in NAMES]
        for i, path in enumerate(full if label == "mob7_full" else series(p, 16)):
            for j, q in enumerate(path):
                if label != "arm7":
                    p.source(q)
                else:
                    for c, x in zip(coords, q[:5]):
                        c.setValue(s, x, False)
                    couple(o, s)
                for k, act in enumerate(acts):
                    L = act.getLength(state)
                    records[k].append((L, *details(act, state), i, j))
        for name, rows in zip(NAMES, records):
            L, gaps, _, arc, _, residual, _, _ = zip(*rows)
            worst = max(rows, key=lambda x: x[1])
            huge = max(rows, key=lambda x: abs(x[3]) if np.isfinite(x[3]) else 0)
            invalid = [r for r in rows if not np.isfinite(r[0])]
            yield dict(
                model=label,
                name=name,
                count=len(rows),
                invalid=len(invalid),
                bad_wrap="|".join(sorted(set(r[4] for r in invalid))),
                gap_count=sum(g > 1e-8 for g in gaps),
                after_refresh_mm=1000 * max(residual),
                max_gap_mm=1000 * worst[1],
                gap_object=worst[2],
                gap_line=worst[-2],
                gap_step=worst[-1],
                arc_mm=1000 * huge[3],
                arc_object=huge[4],
                arc_line=huge[-2],
                arc_step=huge[-1],
                negative_arc=sum(a < 0 for a in arc),
                max_step_mm=1000
                * np.nanmax(abs(np.diff(np.array(L).reshape(16, 65), axis=1))),
            )


if __name__ == "__main__":
    save(Path(sys.argv[2]), "objects", list(audit(Path(sys.argv[1]))))
