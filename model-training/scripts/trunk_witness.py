"""Prescribed-motion power balance. Never step a solver through resets."""

import csv
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from dn_case import Case
from il_boundary import allow_both_sides
from joint_source import model
from mechanics import project
from native_report import save
from rect_guides import NAMES, candidate
from wrap_reference import lines


def tests(folder, library, rows, step):
    c = Case(folder, library)
    base = model(folder)
    allow_both_sides(base, folder)
    alt = candidate(folder, base, [f"lumbar{k}" for k in range(5, 0, -1)])
    col, pairs = lines(base, folder)
    for row in rows:
        n = row["name"]
        if n not in NAMES or not row["fraction"]:
            continue
        t = float(row["fraction"])
        a, b = pairs[int(row["line"])]
        for mode, m in (("current", base), ("guided", alt)):
            d = mj.MjData(m)
            ids = [m.actuator(s).id for s in c.names]
            i = c.names.index(n)
            v = (b - a) * 0.05
            track = []
            for j in range(round(0.2 / step) + 1):
                time = step * j
                d.qpos[col] = a + (b - a) * t + v * (time - 0.1)
                B = project(m, d)
                d.qvel[:] = B @ v
                mj.mj_forward(m, d)
                L = d.actuator_length[ids].copy()
                if not j:
                    state = c.t["lopt"].copy()
                    for _ in range(500):
                        state, _, _ = c.step(L, state, 0.3, 0.001)
                state, F, _ = c.step(L, state, 0.3, step)
                track.append((time, L[i], d.actuator_velocity[ids[i]], F[i]))
            tt, length, speed, force = np.array(track).T
            work_l = (force[:-1] + force[1:]) @ np.diff(length) / 2
            work_v = np.trapezoid(force * speed, tt)
            yield (
                dict(
                    name=n,
                    mode=mode,
                    ms=1000 * step,
                    max_step_mm=max(abs(np.diff(length))) * 1000,
                    max_delta_N=max(abs(np.diff(force))),
                    peak_N=max(force),
                    work_L_J=work_l,
                    work_V_J=work_v,
                    closure_mm=1000
                    * (length[-1] - length[0] - np.trapezoid(speed, tt)),
                    error_J=work_l - work_v,
                ),
                track,
            )


if __name__ == "__main__":
    with Path(sys.argv[3]).open() as f:
        rows = list(csv.DictReader(f))
    step = float(sys.argv[5])
    out = []
    track = []
    for r, data in tests(Path(sys.argv[1]), sys.argv[2], rows, step):
        out.append(r)
        if step == 0.001 and r["name"] == "rect_abd_r":
            for t, L, v, F in data:
                track.append(
                    dict(
                        mode=r["mode"],
                        ms=1000 * t,
                        length_mm=1000 * L,
                        velocity_mm_s=1000 * v,
                        force_N=F,
                    )
                )
    dst = Path(sys.argv[4])
    save(dst, "work" + sys.argv[5], out)
    if track:
        save(dst, "trace", track)
