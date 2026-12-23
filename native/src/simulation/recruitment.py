"""Static minimum-effort recruitment for a supplied linear equilibrium system.

Unknowns are normalized muscle activations followed by optional free controls.
The caller supplies muscle geometry, passive loads and reaction maps in one
coordinate system. No skeleton, named joint or exercise is built into this QP.
"""

from dataclasses import dataclass

import clarabel as cb
import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class ReactionCone:
    matrix: np.ndarray
    bias: np.ndarray
    axis: np.ndarray
    limit_deg: float


def solve_equilibrium(A, b, muscles, *, weights=None, limits=(), demand=False):
    """Solve A @ x = b with 0 <= activations <= 1 and optional stability cones.

    With demand=True return the smallest feasible common ceiling instead of x.
    Columns for additional controls are unbounded and need explicit weights.
    """
    A, b = np.asarray(A, float), np.asarray(b, float)
    rows, n = A.shape
    if not (0 < muscles <= n and 0 < rows <= n and b.shape == (rows,)):
        raise ValueError("Invalid equilibrium dimensions")
    if weights is None and muscles != n:
        raise ValueError("Specify weights for extra controls")
    weights = np.ones(n) if weights is None else np.asarray(weights, float)
    if weights.shape != (n,) or np.any(weights < 0):
        raise ValueError("Invalid objective weights")
    if not all(np.isfinite(v).all() for v in (weights,A,b)):
        raise ValueError("Nonfinite equilibrium")
    u, s, vt = np.linalg.svd(A, full_matrices=False)
    if s[-1] <= 1e-10 * s[0]:
        raise ValueError("Rank deficient equilibrium")
    bounds = np.eye(n)[:muscles]
    mats = [vt, bounds, -bounds]
    rhs = [(u.T @ b) / s, np.ones(muscles), np.zeros(muscles)]
    cones = [cb.ZeroConeT(rows), cb.NonnegativeConeT(2 * muscles)]
    for limit in limits:
        R, bias, axis = [np.asarray(v, float) for v in (limit.matrix, limit.bias, limit.axis)]
        if (R.shape != (3,n) or bias.shape != (3,) or axis.shape != (3,)
                or not all(np.isfinite(v).all() for v in (R,bias,axis))
                or abs(np.linalg.norm(axis)-1)>1e-7 or not 0 <= limit.limit_deg <= 90):
            raise ValueError("Invalid reaction cone")
        # ||R x + bias|| cos(limit) <= axis dot (R x + bias)
        transform = np.vstack([axis, np.cos(np.deg2rad(limit.limit_deg))*np.eye(3)]) / 1000
        mats.append(-transform @ R)
        rhs.append(transform @ bias)
        cones.append(cb.SecondOrderConeT(4))
    op, rhs = np.vstack(mats), np.concatenate(rhs)
    cost = np.zeros(n)
    if demand:
        op = np.column_stack([op, np.zeros(len(rhs))])
        op[rows:rows+muscles,-1] = -1
        rhs[rows:rows+muscles] = 0
        weights, cost = np.zeros(n+1), np.r_[cost,1.0]
    settings = cb.DefaultSettings()
    settings.verbose = False
    sol = cb.DefaultSolver(sparse.diags(2*weights,format="csc"), cost,
                           sparse.csc_matrix(op), rhs, cones, settings).solve()
    if (str(sol.status) not in ("Solved", "AlmostSolved")
            or max(sol.r_prim,sol.r_dual)>1e-6 or not np.isfinite(sol.x).all()):
        raise RuntimeError((str(sol.status), demand, sol.r_prim, sol.r_dual))
    if demand:
        if abs(sol.obj_val-sol.obj_val_dual)>1e-5:
            raise RuntimeError(("gap", sol.obj_val, sol.obj_val_dual))
        return float(sol.obj_val)
    x = np.asarray(sol.x)
    if x[:muscles].min() < -1e-6 or x[:muscles].max() > 1+1e-6:
        raise ValueError("Activation bounds failed")
    x[:muscles] = np.clip(x[:muscles],0,1)
    return x


def recruit_moments(arms_m, capacity_n, passive_n, required_nm):
    """Quasi-static moment balance for a new model with no reserve actuators.

    Rows are independent joint axes, columns are muscle paths. The caller must
    give capacities and passive tensions *along the tendon*. required_nm is the
    total internal demand before subtracting the passive contribution.
    """
    arms, capacity, passive, required = [
        np.asarray(v, float) for v in (arms_m, capacity_n, passive_n, required_nm)
    ]
    joints, muscles = arms.shape
    if (capacity.shape != (muscles,) or passive.shape != (muscles,)
            or required.shape != (joints,) or np.any(capacity < 0) or np.any(passive < 0)):
        raise ValueError("Invalid muscle parameters")
    activation = solve_equilibrium(arms*capacity, required-arms@passive, muscles)
    active = activation*capacity
    residual = arms@(active+passive)-required
    if np.max(np.abs(residual))>1e-4:
        raise RuntimeError("Moment balance failed")
    return dict(activation=activation, active_N=active, residual_Nm=residual)
