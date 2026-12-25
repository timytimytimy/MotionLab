"""One-contact slider and opt-in, residual-checked Coulomb fixed point."""

import csv
import sys

import clarabel as cl
import numpy as np
from body_rollout import cone_step


def corrected(H, b, D, gap, cones, offset=0):
    # Project normal and tangent separately. Tangential Jacobians already include mu.
    if (len(gap) - offset) % 3 or len(cones) != (len(gap) - offset) // 3 + int(
        offset > 0
    ):
        raise ValueError("contact blocks")
    solved = np.linalg.solve(H, np.column_stack([b, D.T]))
    v = solved[:, 0].copy()
    B = solved[:, 1:]
    W = D @ B
    z = np.zeros(len(gap))
    indices = range(offset, len(gap), 3)
    scale = {
        i: np.linalg.eigvalsh(W[i + 1 : i + 3, i + 1 : i + 3])[-1] for i in indices
    }
    for iteration in range(500):
        old = z.copy()
        active = np.flatnonzero((z[:offset] > 0) | (D[:offset] @ v + gap[:offset] < 0))
        for i in (*active, *indices):
            if W[i, i] <= 0:
                raise ValueError("singular normal")
            j = max(0.0, z[i] - (D[i] @ v + gap[i]) / W[i, i])
            v += B[:, i] * (j - z[i])
            z[i] = j
            if i >= offset:
                p = slice(i + 1, i + 3)
                f = (
                    z[p] - (D[p] @ v + gap[p]) / scale[i]
                    if scale[i] > 0
                    else np.zeros(2)
                )
                if np.linalg.norm(f) > j:
                    f *= j / np.linalg.norm(f)
                v += B[:, p] @ (f - z[p])
                z[p] = f
        if np.max(abs(old - z), initial=0.0) < 1e-12:
            y = D @ v + gap
            normal = list(range(offset)) + list(indices)
            if np.max(abs(np.minimum(y[normal], z[normal])), initial=0.0) > 1e-8:
                continue
            if any(
                np.linalg.norm(y[i + 1 : i + 3]) * z[i]
                + y[i + 1 : i + 3] @ z[i + 1 : i + 3]
                > 1e-8
                for i in indices
            ):
                continue
            return v, z, iteration + 1
    # Resolve tightly coupled rows simultaneously. Verify even inactive bounds.
    from scipy.optimize import root

    active = np.r_[
        np.flatnonzero((z[:offset] > 0) | (D[:offset] @ v + gap[:offset] < 0)),
        np.arange(offset, len(z)),
    ]
    normal = np.r_[active[active < offset], np.arange(offset, len(z), 3)]

    def error(x):
        impulse = np.zeros_like(z)
        impulse[active] = x
        y = D @ solved[:, 0] + gap + W @ impulse
        result = impulse.copy()
        result[normal] -= np.maximum(
            0.0, impulse[normal] - y[normal] / W[normal, normal]
        )
        for i in indices:
            p = slice(i + 1, i + 3)
            f = impulse[p] - y[p] / scale[i] if scale[i] > 0 else np.zeros(2)
            r = max(0.0, impulse[i])
            if np.linalg.norm(f) > r:
                f *= r / np.linalg.norm(f)
            result[p] -= f
        return result[active]

    def jac(x):
        impulse = np.zeros_like(z)
        impulse[active] = x
        y = D @ solved[:, 0] + gap + W @ impulse
        identity = np.eye(len(z))
        A = identity.copy()
        for i in normal:
            if impulse[i] * W[i, i] > y[i]:
                A[i] = W[i] / W[i, i]
        for i in indices:
            if scale[i] <= 0:
                continue
            p = slice(i + 1, i + 3)
            f = impulse[p] - y[p] / scale[i]
            length = np.linalg.norm(f)
            if length <= max(0.0, impulse[i]):
                A[p] = W[p] / scale[i]
            elif impulse[i] > 0:
                unit = f / length
                A[p] -= (impulse[i] / length) * (np.eye(2) - np.outer(unit, unit)) @ (
                    identity[p] - W[p] / scale[i]
                ) + np.outer(unit, identity[i])
        return A[np.ix_(active, active)]

    if len(active):
        sol = root(error, z[active], jac=jac, tol=1e-11)
        z[:] = 0
        z[active] = sol.x
        v = solved[:, 0] + B @ z
        y = D @ v + gap
        normal = np.r_[np.arange(offset), np.arange(offset, len(z), 3)]
        if (
            np.max(abs(error(sol.x))) < 1e-12
            and np.max(abs(np.minimum(y[normal], z[normal])), initial=0.0) <= 1e-8
            and all(
                np.linalg.norm(y[i + 1 : i + 3]) * z[i]
                + y[i + 1 : i + 3] @ z[i + 1 : i + 3]
                <= 1e-8
                for i in indices
            )
        ):
            return v, z, 500 + sol.nfev
    raise RuntimeError("friction fixed point did not converge")


def slide(mode, ms, mu, speed, steps_ms=250):
    h = 0.001 * ms
    v = np.array([0.0, speed, 0.0])
    q = np.zeros(3)
    D = np.diag([1.0, mu, mu])
    cones = [cl.SecondOrderConeT(3)]
    for i in range(round(steps_ms / ms)):
        b = v.copy()
        b[0] -= 9.81 * h
        g = np.array([q[0] / h, 0.0, 0.0])
        it = 1
        if mode == "cone":
            v, z = cone_step(np.eye(3), b, D, g, cones)
        elif mode == "corrected":
            v, z, it = corrected(np.eye(3), b, D, g, cones)
        elif mode == "analytic":
            j = max(0.0, -b[0] - g[0])
            v = b + np.array([j, -np.clip(b[1], -mu * j, mu * j), 0.0])
        else:
            raise ValueError(mode)
        q += v * h
        yield [(i + 1) * ms, 1000 * q[0], 1000 * q[1], v[0], v[1], it]


def benchmark():
    for mu in [0.3, 0.8, 1.0]:
        for ms in [2, 1, 0.5]:
            for speed in [0.0, 1.0]:
                for mode in ["analytic", "cone", "corrected"]:
                    a = np.array(list(slide(mode, ms, mu, speed)))
                    yield dict(
                        mode=mode,
                        mu=mu,
                        ms=ms,
                        speed=speed,
                        peak_mm=max(a[:, 1]),
                        min_mm=min(a[:, 1]),
                        final_x_mm=a[-1, 2],
                        first_vn=a[0, 3],
                        last_speed=a[-1, 4],
                        iterations=int(max(a[:, 5])),
                    )


if __name__ == "__main__":
    data = list(benchmark())
    w = csv.DictWriter(sys.stdout, fieldnames=data[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(data)
