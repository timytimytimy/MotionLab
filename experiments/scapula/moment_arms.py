"""Audit OpenSim muscle moment arms against the exported forces and external loads."""

import argparse
from pathlib import Path

import numpy as np

from check_sweep import audit
from compensation import new_model, osIM, upstream
from load_sweep import tracks
from run import save


def geometry(frame):
    model = frame.engine.model
    s = frame.engine.state
    cs = frame.engine.coordinates[12:15]
    mm = frame.engine.muscles
    h = model.getBodySet().get("humerus")

    def vel(d):
        for c, x in zip(cs, d, strict=True):
            c.setSpeedValue(s, float(x))
        model.realizeVelocity(s)
        return h.getAngularVelocityInGround(s).to_numpy().copy()

    J = np.column_stack([vel(x) for x in np.eye(3)])
    vel([0, 0, 0])
    inv = np.linalg.inv(J)
    assert np.allclose(vel(inv[:, 1]), [0, 1, 0])
    vel([0, 0, 0])
    gh = (
        model.getJointSet()
        .get("GlenoHumeral")
        .getChildFrame()
        .getPositionInGround(s)
        .to_numpy()
        .copy()
    )
    gravity = model.getGravity().to_numpy().copy()
    limb = np.zeros(3)
    for n in ["humerus", "ulna", "radius", "hand"]:
        body = model.getBodySet().get(n)
        com = (
            body.findStationLocationInGround(s, body.getMassCenter()).to_numpy().copy()
        )
        limb += np.cross(com - gh, gravity * body.getMass())
    # Generalized moment arms -> Cartesian torque per unit tension by virtual work.
    arms = np.array([[m.computeMomentArm(s, c) for c in cs] for m in mm]) @ inv
    q = np.array([c.getValue(s) for c in cs])

    def lengths(delta):
        for c, x in zip(cs, q + delta, strict=True):
            c.setValue(s, float(x), False)
        model.realizePosition(s)
        return np.array([m.getLength(s) for m in mm])

    step = 1e-5 * inv[:, 1]
    fd = (lengths(-step) - lengths(step)) / (2e-5)
    lengths(np.zeros(3))
    return gh, limb, arms, fd


def compute(root, folder):
    from recruitment import prepare

    rmr, _ = upstream(root)
    osIM.Logger.setLevelString("error")
    _rows, bundles = audit(folder)
    details, torques = [], []
    for frame in prepare(new_model(root), rmr, tracks(root), 16):
        gh, limb, arms, fd = geometry(frame)
        p = frame.pose
        names = frame.engine.muscleNames
        pec = np.array([n.startswith("PectoralisMajor") for n in names])
        pm = names.index("PectoralisMinor")
        key = {"cap": p.cap, "phase": p.phase}
        detail = key.copy()
        for i, n in enumerate(names):
            detail[n + "_mm"] = arms[i, 1] * 1000
            if pec[i]:
                detail[n + "_fd_mm"] = fd[i] * 1000
        detail["pec_capacity_Nm"] = frame.active[pec] @ arms[pec, 1]
        detail["pec_fd_Nm"] = frame.active[pec] @ fd[pec]
        details.append(detail)
        for (kg, cap, t), b in bundles.items():
            if cap != p.cap or t != p.phase:
                continue
            active = np.array([b[n + "_active_N"] for n in names])
            passive = np.array([b[n + "_passive_N"] for n in names])
            bar = np.cross(p.bar - gh, [-kg * 9.81 / 2, 0, 0])
            net = (active + passive) @ arms
            err = bar + limb + net
            torques.append(
                dict(
                    kg=kg,
                    **key,
                    bar_arm_mm=1000 * (p.bar - gh)[2],
                    bar_Nm=bar[1],
                    limb_Nm=limb[1],
                    required_Nm=-bar[1] - limb[1],
                    pec_active_N=active[pec].sum(),
                    pec_active_Nm=active[pec] @ arms[pec, 1],
                    pec_passive_Nm=passive[pec] @ arms[pec, 1],
                    minor_active_N=active[pm],
                    minor_active_Nm=active[pm] * arms[pm, 1],
                    other_Nm=(active[~pec] + passive[~pec]) @ arms[~pec, 1],
                    all_muscles_Nm=net[1],
                    error_x=err[0],
                    error_y=err[1],
                    error_z=err[2],
                )
            )
    print(
        len(torques),
        max(abs(x["error_y"]) for x in torques),
        max(
            np.linalg.norm([x["error_x"], x["error_y"], x["error_z"]]) for x in torques
        ),
    )
    save(folder / "moment_arms.csv", details)
    save(folder / "torque_balance.csv", torques)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rmr-root", required=True, type=Path)
    parser.add_argument(
        "--results", type=Path, default=Path(__file__).resolve().parent / "results"
    )
    args = parser.parse_args()
    compute(args.rmr_root.resolve(), args.results)
