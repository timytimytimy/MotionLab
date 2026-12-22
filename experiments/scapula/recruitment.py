"""Quasi-static muscle recruitment with explicit shoulder feasibility checks."""

from types import SimpleNamespace

import clarabel as cb
import numpy as np
from scipy import sparse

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
    # Orthonormalize equilibrium rows before solving. Every original equation
    # is checked again by replaying the result in OpenSim.
    u, s, vt = np.linalg.svd(A, full_matrices=False)
    if s[-1] < 1e-10 * s[0]:
        raise ValueError("Rank deficient equilibrium")
    bounds = np.eye(n)[:33]
    mats = [vt, bounds, -bounds]
    rhs = [(u.T @ b) / s, np.ones(33), np.zeros(33)]
    cones = [cb.ZeroConeT(len(b)), cb.NonnegativeConeT(66)]
    if cone:
        # ||reaction|| cos(limit) <= glenoid_normal dot reaction
        transform = (
            np.vstack([frame.axis, np.cos(np.deg2rad(frame.limit)) * np.eye(3)]) / 1000
        )
        mats.append(-transform @ reaction[:, :n])
        rhs.append(transform @ bias)
        cones.append(cb.SecondOrderConeT(4))
    settings = cb.DefaultSettings()
    settings.verbose = False
    # For diagnostic reserve minimization the 1e-6 muscle penalty only
    # regularizes forces. Never report those simulated activations.
    weights = np.r_[np.ones(33), np.zeros(8), np.ones(9)][:n]
    if assisted:
        weights[:33] = 1e-6
    op = np.vstack(mats)
    rhs = np.concatenate(rhs)
    cost = np.zeros(n)
    if demand:
        # Minimize a common activation ceiling instead of clamping at 1.
        op = np.column_stack([op, np.zeros(len(rhs))])
        op[len(b) : len(b) + 33, -1] = -1
        rhs[len(b) : len(b) + 33] = 0
        weights = np.zeros(n + 1)
        cost = np.r_[cost, 1.0]
    sol = cb.DefaultSolver(
        sparse.diags(2 * weights, format="csc"),
        cost,
        sparse.csc_matrix(op),
        rhs,
        cones,
        settings,
    ).solve()
    if (
        str(sol.status) not in ("Solved", "AlmostSolved")
        or max(sol.r_prim, sol.r_dual) > 1e-6
    ):
        raise RuntimeError((str(sol.status), assisted, demand, sol.r_prim, sol.r_dual))
    if demand:
        # A bounded primal-dual gap distinguishes true capacity limits from
        # an optimizer failing to converge to a particular recruitment pattern.
        if abs(sol.obj_val - sol.obj_val_dual) > 1e-5:
            raise RuntimeError(("gap", sol.obj_val, sol.obj_val_dual))
        return sol.obj_val
    x = np.zeros(50)
    x[:n] = sol.x
    if np.min(x[:33]) < -1e-6 or np.max(x[:33]) > 1.000001:
        raise ValueError("Activation bounds failed")
    x[:33] = np.clip(x[:33], 0, 1)
    return x


def prepare(model, rmr, poses, kg, lateral=0):
    force = kg * 9.81 / 2
    add_load(model, "hand", [p.bar for p in poses], (-force, 0, -lateral * force))
    engine = rmr.RMRsolver(model, constrainActDyn=False, constrainGHjoint=True)
    if (
        engine.actuatorMuscleIndex != list(range(33))
        or engine.actuatorNames[39:41] != ["elbow_actuator", "pro_sup_actuator"]
        or engine.actuatorNum != 50
    ):
        raise ValueError("Unexpected actuator layout")
    for index, p in enumerate(poses):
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
        system = api.constructAccelerationConstraint_GH(params, np.zeros(17), 50, 17)
        yield SimpleNamespace(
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
