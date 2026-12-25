"""Factorial free cylinder trials. The rack is absent throughout the measured hold."""

import mujoco as mj
import numpy as np
from grip_jig import initial, jig


def duplicates(m):
    seen = {}
    removed = []
    for i in np.flatnonzero(m.geom_contype == 1):
        key = tuple(
            a[i].tobytes()
            for a in (m.geom_bodyid, m.geom_type, m.geom_size, m.geom_pos, m.geom_quat)
        )
        if key in seen:
            removed.append(int(i if not m.geom(i).name else seen[key]))
        seen[key] = i
    return removed


def run(
    m,
    side,
    ms,
    rack,
    solver="stock",
    dedup=True,
    level=0.15,
    duration=3000,
    record=None,
):
    if solver not in ("stock", "ellipse", "noslip", "both"):
        raise ValueError(solver)
    m.opt.cone = int(solver in ("ellipse", "both"))
    m.opt.noslip_iterations = 10 if solver in ("noslip", "both") else 0
    m.opt.timestep = ms * 0.001
    mask = m.geom_contype.copy()
    dup = duplicates(m)
    if dedup:
        m.geom_contype[dup] = 0
    try:
        d, R, p = initial(m, side)
        mj.mju_mat2Quat(d.mocap_quat[0], R.flatten())
        rod = m.geom("rod").id
        mass = m.body("load").mass[0]
        for n in [f"{k}{i}" for k in ("FDP", "FDS") for i in range(2, 6)] + [
            "FPL",
            "OP",
        ]:
            d.ctrl[m.actuator(n + ("_left" if side == "l" else "")).id] = level
        peak = limit = 0.0
        worst = None
        opposition_peak = 0.0
        tail = []
        drop = first = thumb = None
        trace = []
        start = -300 if rack else 0
        for t in range(start, duration, ms):
            d.mocap_pos[0] = p if t < 0 else p + R @ [0, -1, 0]
            mj.mj_step(m, d)
            if not np.isfinite(d.qpos).all() or d.warning.number.any():
                raise ValueError("unstable")
            force = np.zeros(3)
            contacts = []
            for i, c in enumerate(d.contact):
                if rod not in c.geom:
                    if set(m.geom_contype[c.geom]) != {1, 4}:
                        raise ValueError("unexpected pair")
                    opposition_peak = max(opposition_peak, -c.dist)
                    continue
                sign = 1 if c.geom[1] == rod else -1
                g = int(c.geom[0] if sign == 1 else c.geom[1])
                if m.geom_contype[g] == 2:
                    if t >= 0:
                        raise ValueError("rack support")
                    continue
                w = np.empty(6)
                mj.mj_contactForce(m, d, i, w)
                if w[0] <= 0:
                    continue
                force += sign * (w[:3] @ c.frame.reshape(3, 3))
                contacts.append(c.pos.copy())
                if first is None:
                    first = t
                if "thumb" in m.geom(g).name and thumb is None:
                    thumb = t
                if -c.dist > peak:
                    peak = -c.dist
                    worst = m.geom(g).name
            support = float(force @ R[:, 1])
            shift = (d.qpos[-7:-4] - p) @ R
            dist = np.linalg.norm(shift)
            q = d.qpos[:20]
            limit = max(
                limit, max(q - m.jnt_range[:20, 1]), max(m.jnt_range[:20, 0] - q)
            )
            if t >= duration - 500:
                tail.append((support, np.linalg.norm(d.qvel[-6:-3]), shift[1]))
            if t in (0, 50, 100, 200, 300, 400, 500, 1000, 1500, 2000, duration - ms):
                trace.append(
                    [t, round(shift[1] * 1000, 3), round(support, 3), len(contacts)]
                )
            if record and t % 20 == 0:
                record(m, d, R, p, t, contacts, support, shift)
            if dist > 0.1:
                drop = t + ms
                break
        return dict(
            side=side,
            mass_kg=mass,
            ms=ms,
            rack=rack,
            solver=solver,
            dedup=dedup,
            duplicates=len(dup),
            level=level,
            duration_ms=duration,
            first_ms=first,
            thumb_ms=thumb,
            drop_ms=drop,
            peak_mm=peak * 1000,
            worst=worst,
            **(
                {"opposition_peak_mm": opposition_peak * 1000}
                if np.any(m.geom_contype == 4)
                else {}
            ),
            limit_deg=np.rad2deg(limit),
            tail_N=np.mean([r[0] for r in tail]) if drop is None else None,
            tail_speed_mm_s=1000 * np.mean([r[1] for r in tail])
            if drop is None
            else None,
            trace=trace,
        )
    finally:
        m.geom_contype[:] = mask


def matrix():
    for side in "rl":
        m = jig(side, 5, rack=True)
        for ms in [2, 1]:
            for rack in [False, True]:
                if side == "r":
                    yield run(m, side, ms, rack, dedup=False)
                for solver in ("stock", "ellipse", "noslip", "both"):
                    yield run(m, side, ms, rack, solver)
            yield run(m, side, ms, True, "both", level=0)
            yield run(m, side, ms, False, level=0.3)


if __name__ == "__main__":
    import json

    for row in matrix():
        print(json.dumps(row, allow_nan=False), flush=True)
