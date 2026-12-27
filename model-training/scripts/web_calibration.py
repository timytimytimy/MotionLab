"""Audit marker excursion, static torque capacity and muscle routing."""

import argparse
from itertools import islice
from pathlib import Path

import numpy as np
from d0_trc import intervals, read


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm < 1e-9):
        raise ValueError("degenerate marker frame")
    return x / norm


def angles(p, o):
    hip, knee, ankle, heel, toe, _ = p.transpose(2, 0, 1, 3)
    foot = toe - heel
    shin = knee - ankle
    f = unit(foot[:, :, :2])
    incline = np.arctan2((shin[:, :, :2] * f).sum(2), shin[:, :, 2])
    pitch = np.arctan2(foot[:, :, 2], np.linalg.norm(foot[:, :, :2], axis=2))
    side = unit(hip[:, 0] - hip[:, 1])
    anterior = (o[:, :, 0] - o[:, :, 1]).mean(1)
    up = unit(np.cross(anterior, side))
    forward = np.cross(side, up)
    thigh = knee - hip
    flex = np.arctan2((thigh * forward[:, None]).sum(2), -(thigh * up[:, None]).sum(2))
    return np.degrees(np.stack([incline, pitch, incline + pitch, flex], axis=2))


def audit(path):
    _, p, o, _ = read(path)
    x = angles(p, o)
    for a, k, b in islice(intervals(p), 5):
        print(
            "frame",
            k + 1,
            "L/R shank, foot, relative, thigh proxies [deg]",
            np.round(x[k], 1),
            "peak excursions",
            np.round((x[a:b] - x[a]).max(axis=0), 1),
        )


def capacity(reference, out):
    """Isolated angle probes only. No alternate limits, simulation or training poses."""
    import csv

    import mujoco as mj
    from fiber_fixedpoint import stationary
    from high_knee import athlete_axes, athlete_rom, check_model
    from mechanics import arms
    from rib_backward import DiscreteTrial

    with np.load(reference) as a:
        check_model(a)
        if (
            str(a["provenance"]) != "synthetic-web-ik"
            or a["reset_allowed"]
            or a["bar_kg"]
        ):
            raise ValueError("expected an unloaded offline reference")
        bottom = a["qpos"][a["com"][:, 2].argmin()].copy()
    e = DiscreteTrial(task="dip", posture="girdle", ms=0.5, horizon=300)
    e.reset(seed=7)
    try:
        b = e.session.cache["reset"][0]
        m = e.m
        d = mj.MjData(m)

        def geometry(q):
            d.qpos[:] = q
            mj.mj_forward(m, d)
            b.routes.apply(m, d)
            return d.actuator_length[b.ids].copy()

        with out.open("x") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(
                [
                    "side",
                    "axis",
                    "deg",
                    "within_profile" if athlete_rom() else "within_source",
                    "passive_Nm",
                    "min_Nm",
                    "max_Nm",
                    "max_arm_error_mm",
                    "peak_passive_N",
                    "muscle",
                ]
            )
            grids = {"ankle_angle": range(20, 41), "hip_flexion": range(105, 136)}
            if athlete_rom() and "hip_rotation" in athlete_axes():
                grids["hip_rotation"] = range(-53, 47)
            for side in "rl":
                for key, grid in grids.items():
                    j = m.joint(key + "_" + side)
                    lo_deg, hi_deg = np.round(np.degrees(j.range), 8)
                    probes = sorted({*grid, hi_deg})
                    if key == "hip_rotation":
                        probes.insert(0, lo_deg)
                        sweep = np.tile(bottom, (len(probes), 1))
                        sweep[:, j.qposadr[0]] = np.radians(probes)
                        validate_glute(m, d, sweep)
                    for angle in probes:
                        q = bottom.copy()
                        q[j.qposadr[0]] = np.radians(angle)
                        h = np.zeros_like(q)
                        h[j.qposadr[0]] = 1e-6
                        derivative = (geometry(q + h) - geometry(q - h)) / 2e-6
                        L = geometry(q)
                        arm = arms(m, d, np.eye(m.nv))[b.ids, j.dofadr[0]]
                        lo, hi = [
                            stationary(b.case, L, np.full(416, x))[1]
                            for x in (0.0, 1.0)
                        ]
                        if not np.isfinite([arm, derivative, lo, hi]).all():
                            raise ValueError("nonfinite muscle response")
                        np.testing.assert_allclose(arm, -derivative, atol=1e-6, rtol=0)
                        passive = lo @ arm
                        diff = arm * (hi - lo)
                        i = np.argmax(lo * (abs(arm) > 1e-6))
                        w.writerow(
                            [
                                side,
                                key,
                                angle,
                                int(lo_deg <= angle <= hi_deg),
                                *np.round(
                                    [
                                        passive,
                                        passive + np.minimum(diff, 0).sum(),
                                        passive + np.maximum(diff, 0).sum(),
                                        1000 * np.max(abs(arm + derivative)),
                                        lo[i],
                                    ],
                                    6,
                                ),
                                b.case.names[i],
                            ]
                        )
    finally:
        e.close()


def validate_glute(m, d, qs):
    import mujoco as mj
    from high_knee import athlete_rom
    from mechanics import arms

    ids = [m.actuator(f"glmax{j}_{side}").id for side in "rl" for j in (1, 2)]
    if athlete_rom():
        ids.extend(m.actuator("iliacus_" + side).id for side in "rl")
        from web_body import subject

        if subject():
            ids.extend(m.actuator("glmax3_" + side).id for side in "rl")
    joints = [
        m.joint(j + "_" + s)
        for s in "rl"
        for j in ("hip_flexion", "hip_adduction", "hip_rotation")
    ]
    pos = [j.qposadr[0] for j in joints]
    vel = [j.dofadr[0] for j in joints]
    lengths = []
    jac = []
    for q in qs:
        d.qpos[:] = q
        mj.mj_step1(m, d)
        lengths.append(d.actuator_length[ids])
        jac.append(-arms(m, d, np.eye(m.nv))[ids][:, vel])
    jac = np.array(jac)
    dx = np.diff(qs[:, pos], axis=0)
    mismatch = np.diff(lengths, axis=0) - np.einsum(
        "ijk,ik->ij", 0.5 * (jac[1:] + jac[:-1]), dx
    )
    residual = np.max(abs(mismatch), axis=0) * 1000
    print("peak path integral residual mm", residual, flush=True)
    if not np.isfinite(residual).all() or residual.max() > 0.01:
        raise ValueError("hip path discontinuity, inspect before training")


def compare_paths(references, out):
    """Compare same-coordinate OpenSim donor and host paths without transferring strengths."""
    import csv
    import os

    import mujoco as mj
    import opensim as osim
    from fiber_fixedpoint import stationary
    from high_knee import check_model
    from joint_source import couple
    from knee_flexion import KneeSource
    from mechanics import arms
    from rib_backward import DiscreteTrial

    osim.Logger.setLevelString("error")
    source = KneeSource(Path(os.environ["MOTIONLAB_KNEE_2023"]))
    e = DiscreteTrial(task="dip", posture="girdle", ms=0.5, horizon=300)
    e.reset(seed=7)
    try:
        m = e.m
        d = mj.MjData(m)
        b = e.session.cache["reset"][0]
        with out.open("x") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(
                [
                    "clip",
                    "muscle",
                    "joint",
                    "length_mm",
                    "donor_mm",
                    "arm_mm",
                    "donor_arm_mm",
                    "passive_N",
                    "fully_active_total_N",
                ]
            )
            for path in references:
                with np.load(path) as a:
                    check_model(a)
                    qs = a["qpos"]
                    q = qs[a["com"][:, 2].argmin()]
                validate_glute(m, d, qs)
                d.qpos[:] = q
                mj.mj_forward(m, d)
                b.routes.apply(m, d)
                A = arms(m, d, np.eye(m.nv))[b.ids]
                L = d.actuator_length[b.ids]
                lo, hi = [stationary(b.case, L, np.full(416, x))[1] for x in (0.0, 1.0)]
                for side in "rl":
                    for joint in (
                        "hip_flexion",
                        "hip_adduction",
                        "hip_rotation",
                        "knee_angle",
                        "ankle_angle",
                        "subtalar_angle",
                    ):
                        key = joint + "_" + side
                        c = source.coords.get(key)
                        val = q[m.joint(key).qposadr[0]]
                        if not c.getRangeMin() <= val <= c.getRangeMax():
                            raise ValueError((path.name, key, val))
                        c.setValue(source.state, float(val), False)
                    couple(source.model, source.state)
                    for joint in ("hip_flexion", "ankle_angle"):
                        key = joint + "_" + side
                        arm = A[:, m.joint(key).dofadr[0]]
                        for idx in np.flatnonzero(abs(arm) > 1e-6):
                            name = b.case.names[idx]
                            ms = source.model.getMuscles()
                            if not ms.contains(name):
                                continue
                            muscle = ms.get(name)
                            donor = muscle.computeMomentArm(
                                source.state, source.coords.get(key)
                            )
                            w.writerow(
                                [
                                    path.stem,
                                    name,
                                    key,
                                    *np.round(
                                        [
                                            L[idx] * 1000,
                                            muscle.getLength(source.state) * 1000,
                                            arm[idx] * 1000,
                                            donor * 1000,
                                            lo[idx],
                                            hi[idx],
                                        ],
                                        4,
                                    ),
                                ]
                            )
    finally:
        e.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    audit(args.archive)
    capacity(args.reference, args.out)
