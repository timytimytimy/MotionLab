"""Quasi-static right shoulder experiment. Run separately from MotionLab's web app."""

import argparse
import csv
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import opensim as osIM

from ik import fit, unit

HERE = Path(__file__).resolve().parent
MODEL = "Input/shoulder_model/TSM_Ajay2019_noWeight.osim"
BLOBS = {
    MODEL: "3f6111acafc57a4b63d44687d36b40c709a36996",
    "Code/RMRsolver.py": "dc34c350fd546019ad3de5d641557b827a3e5429",
    "Code/utilsObjectives.py": "ad4159b431656893826c0d71de3173a78ed67183",
    "Code/utilsRMRsolver.py": "a2a0063ed6635ccb18d4db74e0b9125584f336be",
}
# Independent scenarios: external kg, lateral push / vertical, bench support / vertical.
CASES = {
    "vertical": (16, 0, 0),
    "outward": (16, 0.2, 0),
    "support": (16, 0, 0.5),
    "unloaded": (0, 0, 0),
    "vertical_no_cone": (16, 0, 0),
    "unloaded_no_cone": (0, 0, 0),
}
GROUPS = {
    "pec": ("PectoralisMajor",),
    "minor": ("PectoralisMinor",),
    "delt": ("DeltoideusClavicle_A",),
    "serr": ("SerratusAnterior",),
    "cuff": ("Supraspinatus", "Infraspinatus", "TeresMinor", "Subscapularis"),
}


def upstream(root):
    for path, expected in BLOBS.items():
        b = (root / path).read_bytes()
        if hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest() != expected:
            raise ValueError(f"Unexpected upstream revision or line endings: {path}")
    sys.path.insert(0, str(root / "Code"))
    import RMRsolver as rmr
    import utilsObjectives

    # Python 3.11+ rejects ndarray defaults. Upstream uses paramsGH only as
    # a namespace (never instantiated). Keep paramsAcc's dataclass unchanged.
    def compatible(cls):
        return cls if cls.__name__ == "paramsGH" else dataclasses.dataclass(cls)

    rmr.dataclass = compatible
    return rmr, utilsObjectives


def series(values):
    curve = osIM.PiecewiseLinearFunction()
    for i, value in enumerate(values):
        curve.addPoint(float(i), float(value))
    return curve


def add_load(model, body, points, force):
    load = osIM.PrescribedForce()
    load.setName(body + "_load")
    load.setBodyName("/bodyset/" + body)
    load.setForceIsInGlobalFrame(True)
    load.setPointIsInGlobalFrame(True)
    load.setPointFunctions(*(series(col) for col in np.asarray(points).T))
    load.setForceFunctions(*(osIM.Constant(float(x)) for x in force))
    model.addForce(load)


def solve_case(case, poses, model, rmr, objectives, *, capacity=None):
    constrained = not case.endswith("_no_cone")
    kg, lateral, support = CASES[case]
    vertical = kg * 9.81 / 2
    # Action of bar on right palm is opposite to the athlete's push.
    add_load(model, "hand", [p.bar for p in poses], (-vertical, 0, -lateral * vertical))
    if support:
        add_load(
            model, "scapula", [p.contact for p in poses], (support * vertical, 0, 0)
        )
    solver = rmr.RMRsolver(
        model,
        constrainActDyn=False,
        constrainGHjoint=constrained,
        outputJoint=["GlenoHumeral"],
        pruneRedundantRows=True,
        actuatorDelta=[1e-7],
    )
    # RMR's original active-force fraction x = capacity * relative effort.
    # Scale both bounds and effort cost, leaving passive tissue forces alone.
    capacity = capacity or {}
    if not capacity.keys() <= set(solver.muscleNames):
        raise ValueError("Unknown muscle")
    scale = np.array([capacity.get(n, 1.0) for n in solver.muscleNames])
    if not ((0 < scale) & (scale <= 1)).all():
        raise ValueError("Invalid strength fraction")
    for i in solver.actuatorMuscleIndex:
        solver.xBounds[i] = (0.0, scale[i])
    solver.setObjective(
        objectives.ActSquared(np.r_[scale**-2, np.zeros(8), 10 * np.ones(9)])
    )
    solver.solverSettings.update(ftol=1e-8, maxiter=500)
    masks = {
        key: np.array([n.startswith(prefixes) for n in solver.muscleNames])
        for key, prefixes in GROUPS.items()
    }
    if [mask.sum() for mask in masks.values()] != [3, 1, 1, 3, 8]:
        raise ValueError("Unexpected bundle mapping")
    model.realizePosition(solver.state)
    limit = rmr.utilsRMR.get_glenoid_status(model, solver.state)[0]
    initial = solver.x0.copy()
    zeros = np.zeros(17)
    for i, p in enumerate(poses):
        # Do not warm-start across retraction settings.
        solver.x0 = initial.copy()
        x, _, ground, passive, info = solver.solve(float(i), p.q, zeros, zeros)
        s = solver.state
        # Reaction on scapula, resolved with the same glenoid normal as RMR.
        reaction = -ground[0, 3:]
        axis = unit(rmr.utilsRMR.get_glenoid_status(model, s)[1])
        normal = reaction @ axis
        shear = np.linalg.norm(reaction - normal * axis)
        gh = np.linalg.norm(reaction)
        angle = np.degrees(np.arctan2(shear, normal))
        acc = max(abs(c.getAccelerationValue(s)) for c in solver.coordinates)
        drift = max(abs(c.getValue(s) - q) for c, q in zip(solver.coordinates, p.q))
        total = np.array([m.getActuation(s) for m in solver.muscles])
        passive = np.asarray(passive)
        active = total - passive
        act = x[:33] / scale
        row = {
            "case": case,
            "retract": p.retract,
            "phase": p.phase,
            "mass_kg": kg,
            "hand_down_N": vertical,
            "hand_in_N": lateral * vertical,
            "bench_N": support * vertical,
            "gh_N": gh,
            "normal_N": normal,
            "shear_norm_N": shear,
            "angle_deg": angle,
            "limit_deg": limit,
            "acc_abs_max": acc,
            "q_drift": drift,
            "shoulder_reserve_Nm": max(abs(x[-9:])),
            "elbow_reserve_Nm": x[39],
            "pronation_reserve_Nm": x[40],
            "trunk_vertical_N": x[36],
        }
        for k, mask in masks.items():
            row[k + "_mean"] = act[mask].mean()
            row[k + "_active_N"] = active[mask].sum()
            row[k + "_passive_N"] = passive[mask].sum()
        # Reject numerical failures, never substitute predicted trends.
        residual = abs(
            x[36] + support * vertical - vertical - model.getTotalMass(s) * 9.81
        )
        if (
            not info["success"]
            or not np.isfinite([*row.values()][1:]).all()
            or not np.isfinite(x).all()
            or drift > 1e-5
            or acc > 0.01
            or (constrained and abs(gh - info["GHjointForce"]) > 0.01)
            or (constrained and angle > limit + 0.001)
            or act.min() < -1e-6
            or act.max() > 1.000001
            or residual > 0.01
        ):
            raise RuntimeError((row, info, residual))
        bundles = {"case": case, "retract": p.retract, "phase": p.phase}
        for name, a, f, b in zip(solver.muscleNames, act, active, passive):
            bundles[name + "_a"] = a
            bundles[name + "_active_N"] = f
            bundles[name + "_passive_N"] = b
        yield row, bundles


def save(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: format(v, ".8g") if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rmr-root", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    root = args.rmr_root.resolve()
    rmr, objectives = upstream(root)
    osIM.Logger.setLevelString("error")

    def new_model():
        model = osIM.Model(str(root / MODEL))
        model.setGravity(osIM.Vec3(-9.81, 0, 0))
        return model

    frames = json.loads(subprocess.check_output(["node", str(HERE / "export.mjs")]))
    poses = list(fit(new_model(), frames))
    rows, bundles = [], []
    for case in CASES:
        sample = (
            [p for p in poses if p.phase == 0.51]
            if case.endswith("_no_cone")
            else poses
        )
        for row, parts in solve_case(case, sample, new_model(), rmr, objectives):
            rows.append(row)
            bundles.append(parts)
        print(f"{case}  {len(sample)} poses OK", flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    save(args.out / "poses.csv", [p.audit for p in poses])
    save(args.out / "loads.csv", rows)
    save(args.out / "bundles.csv", bundles)


if __name__ == "__main__":
    main()
