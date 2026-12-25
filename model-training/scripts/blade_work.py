"""Finite difference all ten upper-limb coordinates using independent total potential."""

import csv
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from free_blade import (
    KEYS,
    Bank,
    Body,
    Exact,
    Joint,
    Transfer,
    arms,
    install,
    save,
    solve,
    wrist,
)


def audit(folder, lib, source, data, deg, *, inspect=None, transform=None, replay=None):
    with (data / f"blade_{deg}.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["accepted_ik"] == "1" and float(r["rib_mm"]) > 0
        ]
    with (source / "pose.csv").open() as f:
        (row,) = [
            r
            for r in csv.DictReader(f)
            if r["mode"] == "landmark" and int(r["target"]) == deg
        ]
    body = Body(folder, lib, "chart")
    body.fiber_start = "static"
    drive = Joint(folder)
    drive.include_levator = True

    def add(s):
        wrist(s)
        drive.add(s)

    ex = Exact(folder, free_shoulders="chart", probe_hook=add)
    install(ex)
    m = ex.m
    d = mj.MjData(m)
    body.initial["shoulder_elv_r"] = np.radians(float(row["command_deg"]))
    body.initial["elv_angle_r"] = np.radians(float(row["command_plane_deg"]))
    ref = Transfer(folder, chart="source")(body, ex)
    d.qpos[:7] = body.root
    drive.ids = [m.tendon(n).id for n in drive.forces]
    names = body.case.names + list(drive.forces)
    axes = KEYS + ["elbow_flex_r", "pro_sup_r"]
    ix = [ex.names.index(n) for n in axes]
    banks = []
    for side in "rl":
        ids = np.array(
            [i for i, k in enumerate(drive.forces) if k.endswith("_" + side)]
        )
        bank = Bank(folder, [list(drive.forces)[i][6:-2] for i in ids])
        banks.append((ids, bank))
    for label, point in [
        ("base", rows[0]),
        ("best", min(rows, key=lambda a: float(a["upper"]))),
    ]:
        pose = ref | {n: float(point[n]) for n in KEYS}
        B = ex.forward(d, pose)
        body.routes.apply(m, d)
        A = np.vstack([arms(m, d, B)[body.ids], drive.matrix(m, d) @ B]).T[ix]
        g = (B.T @ d.qfrc_bias)[ix]
        passive = (B.T @ d.qfrc_passive)[ix]
        limits = []
        for level in (0.0, 1.0):
            F = np.empty(438)
            F[:416] = body.equilibrate(
                d.actuator_length[body.ids], np.full(416, level)
            )[1]
            for ids, bank in banks:
                F[416 + ids] = bank.forces(
                    d.ten_length[drive.ids][ids], max(0.01, level)
                )[:, 0]
            limits.append(F)
        if replay is not None:
            yield from replay(
                label,
                body,
                pose,
                axes,
                names,
                d.actuator_length[body.ids].copy(),
                A,
                limits,
                g - passive,
            )
            continue
        if transform is not None:
            A, g, passive = transform(m, d, B[:, ix], A, g, passive, names)
        direct = solve(A, *limits, g - passive)[3]
        if inspect is not None:
            yield from inspect(label, axes, names, A, limits, g - passive)
            continue
        for h in (1e-5, 5e-6):
            numeric = []
            for key in axes:
                values = []
                for sign in (-1, 1):
                    ex.forward(d, pose | {key: pose[key] + sign * h})
                    body.routes.apply(m, d)
                    values.append(
                        np.r_[
                            -d.actuator_length[body.ids],
                            -d.ten_length[drive.ids],
                            -m.body_mass @ d.xipos @ m.opt.gravity,
                        ]
                    )
                numeric.append((values[1] - values[0]) / (2 * h))
            numeric = np.array(numeric)
            D = numeric[:, :-1]
            G = numeric[:, -1]
            err = abs(D - A)
            i, j = np.unravel_index(err.argmax(), err.shape)
            yield {
                "sample": point["sample"],
                "label": label,
                "h": h,
                "analytic": direct,
                "numeric": solve(D, *limits, G - passive)[3],
                "max_arm_mm": 1000 * err.max(),
                "max_gravity_Nm": max(abs(G - g)),
                "worst_axis": axes[i],
                "worst_muscle": names[j],
            }


if __name__ == "__main__":
    folder, lib, source, data, deg = sys.argv[1:]
    save(
        Path(data),
        "work_" + deg,
        list(audit(Path(folder), lib, Path(source), Path(data), int(deg))),
    )
