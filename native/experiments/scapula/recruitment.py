"""Quasi-static muscle recruitment with explicit shoulder feasibility checks."""

from types import SimpleNamespace

from pathlib import Path
import sys

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from simulation.recruitment import ReactionCone, solve_equilibrium

from run import add_load, unit


def conic(frame, *, cone=True, assisted=False, demand=False, moment_target=None):
    # [0:33] muscle activations, [33:41] thorax, elbow, forearm controls.
    # The nine shoulder reserves can enter only the diagnostic solve.
    n = 50 if assisted else 41
    effect, target, reaction, bias = frame.system
    A, b, _ = frame.api.reduceAccelerationConstraint(
        effect, target, list(range(len(target))), prune=True
    )
    A = A[:, :n]
    if moment_target is not None:
        coeff, target_value = moment_target
        A = np.vstack([A, coeff[:n]])
        b = np.r_[b, target_value]
    limits = [ReactionCone(reaction[:, :n], bias, frame.axis, frame.limit)] if cone else []
    # Only the diagnostic solve may use the nine shoulder reserve controls.
    weights = np.r_[np.ones(33), np.zeros(8), np.ones(9)][:n]
    if assisted:
        weights[:33] = 1e-6
    result = solve_equilibrium(A,b,33,weights=weights,limits=limits,demand=demand)
    return result if demand else np.pad(result,(0,50-n))


def prepare(model, rmr, poses, kg, lateral=0):
    force = kg * 9.81 / 2
    add_load(model, "hand", [p.bar for p in poses], (-force, 0, -lateral * force))
    engine = make_engine(model, rmr)
    for index, p in enumerate(poses):
        yield prepare_pose(model, rmr, engine, index, p, force)


def make_engine(model, rmr):
    engine = rmr.RMRsolver(model, constrainActDyn=False, constrainGHjoint=True)
    if (
        engine.actuatorMuscleIndex != list(range(33))
        or engine.actuatorNames[39:41] != ["elbow_actuator", "pro_sup_actuator"]
        or engine.actuatorNum != 50
    ):
        raise ValueError("Unexpected actuator layout")
    return engine


def prepare_pose(model, rmr, engine, index, p, force, *, builder=None):
    state = engine.state
    state.setTime(float(index))
    for c, q in zip(engine.coordinates, p.q, strict=True):
        c.setValue(state, float(q), False)
        c.setSpeedValue(state, 0)
    model.assemble(state)
    model.equilibrateMuscles(state)
    model.realizeVelocity(state)
    api = rmr.utilsRMR
    limit, normal = api.get_glenoid_status(model, state)
    scale = np.array(
        [
            m.getMaxIsometricForce() * m.getCosPennationAngle(state)
            for m in engine.muscles
        ]
    )
    active = scale * np.array(
        [
            m.getActiveForceLengthMultiplier(state)
            * m.getForceVelocityMultiplier(state)
            for m in engine.muscles
        ]
    )
    passive = scale * np.array(
        [m.getPassiveForceMultiplier(state) for m in engine.muscles]
    )
    params = SimpleNamespace(
        _model=model,
        _state=state,
        _actuators=engine.actuators,
        _actuatorNames=engine.actuatorNames,
        _coordinates=engine.coordinates,
        _coordinateNames=engine.coordinateNames,
        _coordinateNum=engine.coordinateNum,
        _muscles=engine.muscles,
        _muscleNames=engine.muscleNames,
        _muscleNum=33,
        _useMuscles=True,
        _useControls=True,
        _forceActive=active,
        _forcePassive=passive,
        _modelControls=model.getControls(state),
        _GHjoint=engine.jointGH,
    )
    system = (builder or api.constructAccelerationConstraint_GH)(params, np.zeros(17), 50, 17)
    return SimpleNamespace(
        api=api,
        system=system,
        engine=engine,
        params=params,
        pose=p,
        active=active,
        passive=passive,
        axis=unit(normal),
        limit=limit,
        force=force,
    )


def replay(f, x, cone=True):
    acc, gh = f.api.getInducedAcceleration_GH(x, f.params)
    state = f.engine.state
    A, b, R, r = f.system
    actuator = x[33:] * f.engine.actuatorReserveOptimalForce
    angle = np.degrees(np.arccos(np.clip(unit(gh) @ f.axis, -1, 1)))
    metrics = {
        "gh_N": np.linalg.norm(gh),
        "angle_deg": angle,
        "limit_deg": f.limit,
        "reserve_Nm": np.max(np.abs(actuator[8:])),
        "elbow_Nm": actuator[6],
        "prosup_Nm": actuator[7],
        "accel_error": np.max(np.abs(acc)),
        "linear_error": np.max(np.abs(A @ x - b)),
        "reaction_error_N": np.linalg.norm(R @ x + r - gh),
        "vertical_error_N": abs(
            actuator[3] - f.force - f.engine.model.getTotalMass(state) * 9.81
        ),
        "pose_error": max(
            abs(c.getValue(state) - q) for c, q in zip(f.engine.coordinates, f.pose.q)
        ),
    }
    if (
        not np.isfinite(list(metrics.values())).all()
        or (cone and angle > f.limit + 0.001)
        or metrics["pose_error"] > 1e-5
        or max(
            metrics[k]
            for k in (
                "accel_error",
                "linear_error",
                "reaction_error_N",
                "vertical_error_N",
            )
        )
        > 0.01
    ):
        raise RuntimeError(metrics)
    return metrics
