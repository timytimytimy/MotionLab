"""Paired CPU26 witnesses against separate OpenSim donors, not training labels."""

import csv
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from il_boundary import allow_both_sides
from joint_audit import limits, random_pose
from joint_source import armature, couple, error, host, local, model, transform
from mechanics import independent, project
from moving_routes import BICEPS, SHOULDER, Routes
from native_report import save
from paired_mechanics import alias, axes


def lines(m, folder):
    rng = np.random.default_rng(2601)
    dom, _ = limits(m, folder)
    col = m.jnt_qposadr[independent(m)]
    d = mj.MjData(m)

    def pose():
        random_pose(m, d, dom, rng)
        return d.qpos[col].copy()

    return col, [(pose(), pose()) for _ in range(24)]


def donor(o, s, d, group, side, name):
    bad = []
    for h, k in axes(group)[1].items():
        if group == "arm":
            h = h[:-1] + side
        v = d.joint(h).qpos[0]
        c = o.getCoordinateSet().get(k)
        if not c.getRangeMin() <= v <= c.getRangeMax():
            bad.append(k)
        c.setValue(s, v, False)
    if group == "arm":
        couple(o, s)
    else:
        o.realizePosition(s)
    a = o.getMuscles().get(alias(name))
    L = a.getLength(s)
    path = a.getGeometryPath()
    gaps = []
    for pt in path.getPathPointSet():
        b = pt.getParentFrame().getName()
        if group != "arm" or b == "ground":
            continue
        n = {"hand": "capitate", "proximal_row": "lunate"}.get(b, b) + "_" + side
        S = np.diag([1, 1, -1 if side == "l" else 1])
        x, R = transform(o.getBodySet().get(b), s)
        gaps.append(error(local(host(d, "thorax"), host(d, n)), (S @ x, S @ R @ S)))
    return (
        L,
        path.getCurrentPath(s).getSize(),
        "|".join(bad),
        np.max(gaps, axis=0) if gaps else [None, None],
    )


def replay(folder, rows):
    m = model(folder)
    allow_both_sides(m, folder)
    d = mj.MjData(m)
    col, pairs = lines(m, folder)
    donors = {k: armature(folder, k) for k in ("arm", "torso")}
    moves = Routes(m, folder / "mob7.osim", SHOULDER + BICEPS)
    for row in rows:
        if abs(float(row["mm21"] or 0)) <= 0.001:
            continue
        n = row["name"]
        i = m.actuator(n).id
        group = "torso" if n.startswith(("IL_", "rect_")) else "arm"
        side = "l" if n.endswith("_left") else "r"
        x, y = pairs[int(row["line"])]
        t = float(row["fraction"])
        for h in (2**-18, 2**-22, 2**-26):
            values = []
            for j in (-1, 1):
                d.qpos[col] = x + (t + h * j) * (y - x)
                project(m, d)
                L, count, bad, gap = donor(*donors[group], d, group, side, n)
                values.append(
                    (
                        d.actuator_length[i],
                        L,
                        count,
                        bad,
                        gap,
                        moves.geometry(m, d, i)[0] if i in moves.routes else None,
                    )
                )
            a, b = values
            if (
                h == 2**-26
                and abs(1000 * (b[0] - a[0]) - float(row["delta_mm"])) > 0.0001
            ):
                raise ValueError(n)
            yield dict(
                name=n,
                h=h,
                host_mm=1000 * (b[0] - a[0]),
                donor_mm=1000 * (b[1] - a[1]),
                points_a=a[2],
                points_b=b[2],
                moving_chords_mm=None if a[5] is None else 1000 * (b[5] - a[5]),
                outside=a[3] or b[3],
                pos_mm=a[4][0],
                rot_deg=a[4][1],
            )


if __name__ == "__main__":
    dst = Path(sys.argv[3])
    dst.mkdir(exist_ok=True, parents=True)
    with Path(sys.argv[2]).open() as f:
        save(dst, "reference", list(replay(Path(sys.argv[1]), csv.DictReader(f))))
