"""Experiment 04: selectable scapular paths and a local virtual torque intervention."""

import argparse
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from compensation import HERE, fit, new_model, osIM, upstream
from moment_arms import geometry
from recruitment import conic, prepare, replay
from run import save


def unit_couple(f):
    # Map a pure +Y couple between humerus and thorax to generalized forces
    # by virtual work. The AC constraint is enforced by Simbody at replay.
    eng = f.engine
    s = eng.state
    h = eng.model.getBodySet().get("humerus")
    out = np.zeros(50)
    for i in range(6, 15):
        c = eng.coordinates[i]
        c.setSpeedValue(s, 1.0)
        eng.model.realizeVelocity(s)
        j = eng.actuatorNames.index(c.getName() + "_actuator")
        out[j] = (
            h.getAngularVelocityInGround(s).get(1)
            / eng.actuatorReserveOptimalForce[j - 33]
        )
        c.setSpeedValue(s, 0.0)
    eng.model.realizeVelocity(s)
    return out


def assist_frame(f, delta):
    # Only the three pec-major active columns change. No new free controls.
    col = unit_couple(f)
    adjust = np.outer(col, delta)
    A, b, R, r = f.system
    virtual = SimpleNamespace(**vars(f))
    virtual.system = (A + A @ adjust, b, R + R @ adjust, r)
    return virtual, adjust


def solve(f, pec, pm, arms, delta=None, cone=True, moment_target=None):
    test, adjust = (f, None) if delta is None else assist_frame(f, delta)
    need = conic(test, cone=cone, demand=True, moment_target=moment_target)
    if need > 1:
        return None
    x = conic(test, cone=cone, moment_target=moment_target)
    controls = x if adjust is None else x + adjust @ x
    met = replay(f, controls, cone=cone)
    active = x[:33] * f.active
    torque = 0 if delta is None else x @ delta
    if moment_target is not None:
        assert abs(moment_target[0] @ x - moment_target[1]) < 1e-5
    error = np.linalg.norm(
        (active + f.passive) @ arms + f.external + [0.0, torque, 0.0]
    )
    if error > 1e-4:
        raise ValueError(("torque balance", error))
    return {
        "balance": error,
        "cost": x[:33] @ x[:33],
        "pec_Nm": active[pec] @ arms[pec, 1],
        "pm_N": active[pm],
        "assist_Nm": torque,
        "gh_N": met["gh_N"],
        "acc_error": met["accel_error"],
        "reaction_error": met["reaction_error_N"],
        "shoulder_Nm": met["reserve_Nm"],
    }


def evaluate(root, kg, shift, lateral=0):
    rmr, _ = upstream(root)
    osIM.Logger.setLevelString("error")
    src = json.loads(subprocess.check_output(["node", str(HERE / "choice.mjs")]))
    frames = [dict(fr, elevation_shift=shift) for fr in src]
    poses = list(fit(new_model(root), frames))
    # Process the reference 10-degree posture first at each phase.
    poses.sort(key=lambda p: -p.retract)
    ref = {}
    result = []
    baseline = {}
    for f in prepare(new_model(root), rmr, poses, kg, lateral):
        gh, limb, arms, _ = geometry(f)
        f.external = limb + np.cross(
            f.pose.bar - gh, [-f.force, 0.0, -lateral * f.force]
        )
        pec = np.array([n.startswith("PectoralisMajor") for n in f.engine.muscleNames])
        pm = f.engine.muscleNames.index("PectoralisMinor")
        assert pec.sum() == 3 and np.linalg.norm(arms[pm]) < 1e-9
        p = f.pose
        capacity = arms[pec, 1] * f.active[pec]
        if p.retract == 10:
            ref[p.phase] = capacity
        # At the observed pose offset only the missing active Y moment per
        # activation, using a virtual couple rather than changing the paths.
        delta = np.zeros(50)
        delta[np.where(pec)[0]] = np.maximum(0.0, ref[p.phase] - capacity)
        row = {
            "kg": kg,
            "lateral": lateral,
            "shift": shift,
            "t": p.phase,
            "retract": p.retract,
            "elevation": p.audit["scapula_elevation_deg"],
            "gh_x": gh[0],
            "gh_y": gh[1],
            "capacity": capacity.sum(),
            "ref_capacity": sum(ref[p.phase]),
            "bar_z": p.bar[2],
            "bar_x": p.bar[0],
            "bar_y": p.bar[1],
        }
        for field, cone in [("base", True), ("no_cone", False)]:
            obs = solve(f, pec, pm, arms, cone=cone)
            alt = solve(f, pec, pm, arms, delta, cone) if obs and np.any(delta) else obs
            for k in [
                "balance",
                "cost",
                "pec_Nm",
                "pm_N",
                "gh_N",
                "acc_error",
                "reaction_error",
                "shoulder_Nm",
            ]:
                row[field + "_" + k] = obs[k] if obs else ""
            for k in [
                "balance",
                "cost",
                "pm_N",
                "assist_Nm",
                "acc_error",
                "reaction_error",
            ]:
                row[field + "_restored_" + k] = alt[k] if alt else ""
        if p.retract == 10:
            baseline[p.phase] = row["base_pec_Nm"]
        weights = np.zeros(50)
        weights[np.flatnonzero(pec)] = capacity
        matched = (
            solve(f, pec, pm, arms, moment_target=(weights, baseline[p.phase]))
            if abs(baseline[p.phase]) <= sum(np.maximum(capacity, 0))
            else None
        )
        row["target_Nm"] = baseline[p.phase]
        for k in ["pec_Nm", "pm_N", "cost", "balance", "shoulder_Nm"]:
            row["matched_" + k] = matched[k] if matched else ""
        result.append(row)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rmr-root", type=Path, required=True)
    parser.add_argument("--kg", type=int, required=True)
    parser.add_argument("--shift", type=float, required=True)
    parser.add_argument("--lateral", type=float, default=0.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, evaluate(args.rmr_root.resolve(), args.kg, args.shift, args.lateral))
