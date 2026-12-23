"""Bench experiment 02: matched paths, limited excursion and selective weakness."""

import argparse
import json
import subprocess
from pathlib import Path

from run import HERE, MODEL, fit, osIM, save, solve_case, upstream

RETRACTORS = ("TrapeziusScapula_M", "Rhomboideus_S", "Rhomboideus_I")
SERRATUS = ("SerratusAnterior_S", "SerratusAnterior_M", "SerratusAnterior_I")

# cap (degrees), retractor and serratus active capacity, passive slack shift
GROUPS = {
    "A": (10, 1, 1, 0),
    "B": (3, 1, 1, 0),
    "C": (10, 0.5, 1, 0),
    "D": (10, 1, 0.5, 0),
    "E": (10, 1, 1, 0.05),
    "B0": (0, 1, 1, 0),
    "C75": (10, 0.75, 1, 0),
    "D75": (10, 1, 0.75, 0),
    "E10": (10, 1, 1, 0.10),
    "BC": (3, 0.5, 1, 0),
    "BD": (3, 1, 0.5, 0),
    "BE": (3, 1, 1, 0.05),
}
MAIN = ("A", "B", "C", "D", "E")


def new_model(root, shift=0):
    model = osIM.Model(str(root / MODEL))
    model.setGravity(osIM.Vec3(-9.81, 0, 0))
    if shift:
        # Translate only the passive fiber force-length curve; retain optimal
        # contractile length, maximum force and tendon slack length.
        pm = osIM.Millard2012EquilibriumMuscle.safeDownCast(
            model.updMuscles().get("PectoralisMinor")
        )
        curve = pm.upd_FiberForceLengthCurve()
        if (curve.getStrainAtZeroForce(), curve.getStrainAtOneNormForce()) != (0, 0.7):
            raise ValueError("Unexpected baseline passive curve")
        curve.setCurveStrains(-shift, 0.7 - shift)
        model.finalizeFromProperties()
        if pm.getFiberForceLengthCurve().getStrainAtZeroForce() != -shift:
            raise ValueError("Curve offset failed")
    return model


def run(root, out):
    rmr, obj = upstream(root)
    osIM.Logger.setLevelString("error")
    frames = json.loads(subprocess.check_output(["node", str(HERE / "tracks.mjs")]))
    tracks = {cap: [] for cap in (0, 3, 10)}
    audit = []
    # Equal requested poses use exactly the same inverse kinematics. Avoid tiny
    # history-dependent assembly differences near the end of the push.
    unique = {}
    for f in frames:
        key = f["phase"], f["retract"]
        if unique.setdefault(key, f)["points"] != f["points"]:
            raise ValueError("Inconsistent source positions for a shared pose")
    fitted = dict(zip(unique, fit(new_model(root), list(unique.values())), strict=True))
    for f in frames:
        p = fitted[f["phase"], f["retract"]]
        tracks[f["cap"]].append(p)
        audit.append(dict(cap_deg=f["cap"], requested_deg=f["requested"], **p.audit))
    rows = []
    for case in ("vertical", "vertical_no_cone", "outward"):
        for group, (cap, retractors, serratus, shift) in GROUPS.items():
            if case != "vertical" and group not in (*MAIN, "BD"):
                continue
            capacity = {
                **dict.fromkeys(RETRACTORS, retractors),
                **dict.fromkeys(SERRATUS, serratus),
            }
            model = new_model(root, shift)
            for row, parts in solve_case(
                case, tracks[cap], model, rmr, obj, capacity=capacity
            ):
                rows.append(
                    dict(
                        group=group,
                        cap_deg=cap,
                        retractor_capacity=retractors,
                        serratus_capacity=serratus,
                        pm_shift=shift,
                        **row,
                        retractors_active_N=sum(
                            parts[n + "_active_N"] for n in RETRACTORS
                        ),
                        retractors_mean=sum(parts[n + "_a"] for n in RETRACTORS) / 3,
                        supra_A_passive_N=parts["Supraspinatus_A_passive_N"],
                    )
                )
            print(case, group, len(rows), flush=True)
    out.mkdir(exist_ok=True, parents=True)
    save(out / "tracks.csv", audit)
    save(out / "compensation.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rmr-root", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    run(args.rmr_root.resolve(), args.out)
