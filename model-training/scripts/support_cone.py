"""Static inverse feasibility only. All forward contact still belongs to MuJoCo."""

import clarabel as cl
import numpy as np
from body_rollout import cone_step


def solve(J, mu, M, target, objective):
    # Variables are local forces (normal,t1,t2), muscle fractions, tangential norms, peak.
    n, k = len(mu), M.shape[1]
    if (
        np.any(mu <= 0)
        or J.shape != (len(target), 3 * n)
        or objective not in ("shear", "reserve")
    ):
        raise ValueError("layout")
    size = 4 * n + k + 1
    I = np.eye(size)
    peak = I[-1]
    fractions = I[n * 3 : n * 3 + k]
    norms = I[-n - 1 : -1]
    eq = np.column_stack([J, M, np.zeros((len(target), n + 1))])
    cones = [cl.ZeroConeT(len(target)), cl.NonnegativeConeT(k * 2 + 1)]
    blocks = [eq, fractions, peak - fractions, -peak[None]]
    bias = [-target, np.zeros(2 * k), [1.0]]
    for i in range(n):
        N, u, v = I[i * 3 : i * 3 + 3]
        blocks.extend([[N, u / mu[i, 0], v / mu[i, 1]], [norms[i], u, v]])
        cones.extend([cl.SecondOrderConeT(3)] * 2)
        bias.append(np.zeros(6))
    cost = peak if objective == "reserve" else norms.sum(axis=0)
    x, _ = cone_step(
        np.zeros_like(I), -cost, np.vstack(blocks), np.concatenate(bias), cones
    )
    F = x[: 3 * n].reshape(-1, 3)
    acts = fractions @ x
    t = np.linalg.norm(F[:, 1:], axis=1)
    scaled = np.linalg.norm(F[:, 1:] / mu, axis=1)
    error = max(abs(eq @ x - target))
    if (
        not np.isfinite(x).all()
        or max(
            error,
            -acts.min(),
            acts.max() - 1,
            max(scaled - F[:, 0]),
            max(t - norms @ x),
            acts.max() - x[-1],
        )
        > 1e-6
    ):
        raise ValueError("uncertified primal")
    return F, acts, error, scaled


def report(J, mu, M, target):
    solutions = []
    for objective in ("shear", "reserve", "midpoint"):
        if objective == "midpoint":
            F, a = [(u + v) / 2 for u, v in zip(*solutions, strict=True)]
            error = max(abs(J @ F.ravel() + M @ a - target))
            scaled = np.linalg.norm(F[:, 1:] / mu, axis=1)
            if (
                error > 1e-6
                or max(scaled - F[:, 0]) > 1e-6
                or a.min() < -1e-6
                or a.max() > 1 + 1e-6
            ):
                raise ValueError("combined")
        else:
            F, a, error, scaled = solve(J, mu, M, target, objective)
            solutions.append((F, a))
        yield {
            "objective": objective,
            "total_shear_N": np.linalg.norm(F[:, 1:], axis=1).sum(),
            "sum_normal_N": F[:, 0].sum(),
            "peak_fraction": max(a),
            "error": error,
            "max_cone_ratio_loaded": max(scaled[F[:, 0] > 1e-4] / F[F[:, 0] > 1e-4, 0]),
            "net_tangent_N": np.linalg.norm(F[:, 1:].sum(axis=0)),
        }
