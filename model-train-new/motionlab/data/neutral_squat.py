"""Offline, bounded whole-body marker fitting. No controls are sent to simulation."""

import numpy as np
import clarabel as cl
from scipy import sparse as sp
from scipy.interpolate import CubicSpline
from motionlab.data.atg_reference import close_feet
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from motionlab.body.physics import basis, mj
from motionlab.data.effort import add_headroom, extension_bound
from motionlab.body.spine import SHARES
from motionlab.data.atg_reference import WebSquat


def cross(p):
    x, y, z = p
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def rotation_map(r):
    """Differential of the exponential map, expressed in world coordinates."""
    a = np.linalg.norm(r)
    if a < 1.0e-7:
        return np.eye(3) + 0.5 * cross(r)
    u = r / a
    s = np.sin(a) / a
    return np.eye(3) * s + np.outer(u, u) * (1 - s) + cross(u) * (1 - np.cos(a)) / a


class NeutralSquat(WebSquat):
    """Match the Web sweep and knee timing, allowing the depth to adapt.

    All tolerances below apply only to offline candidate generation. A separate
    readback on the full 2 ms clock accepts or rejects the resulting clip.
    """

    def __init__(self, m, stand, guide, *, arms="reach", seek_contact=False):
        super().__init__(m, stand, guide, None)
        self.arms = arms
        self.seek_contact = seek_contact
        self.reach1 = {
            "reach": np.array([[0.55, -0.015, -0.085], [0.55, 0.015, -0.085]]),
            "chest": np.array([[0.245, 0.13, -0.11], [0.245, -0.13, -0.11]]),
            "down": np.array([[0.26, -0.205, -0.435], [0.26, 0.205, -0.435]]),
        }[arms]
        lo, hi = m.jnt_range[self.b.ids].T
        # Reserve for interpolation in the optimizer only. The original joint
        # ranges and the 30 mm balance / 5 degree review gates never change.
        guard = 0.006 if seek_contact else 0.009
        self.lower[6:] = lo + guard
        self.upper[6:] = hi - guard
        # This box only conditions the IK. The simulator retains the donor ROM.
        limits = np.deg2rad([4.65, 0.8, 0.8]) * SHARES[0]
        self.lower[6:9] = np.maximum(self.b.start[6:9] - limits, self.lower[6:9])
        self.upper[6:9] = np.minimum(self.b.start[6:9] + limits, self.upper[6:9])
        self.eyes = np.eye(len(self.b.start))
        self.kidx = [x + 3 for x in self.leg]
        self.mid = int(np.flatnonzero(guide["f"] == 1)[0])
        self.kstart = self.b.start[self.kidx]
        self.kend = np.full(2, np.deg2rad(min(139.0, guide["knee"][self.mid])))
        self.last = None
        self.back = m.body("lumbar5").id
        self.balance_span = 0.209

    def bottom(self):
        y = self.b.start.copy()
        y[:3] += self.web[self.mid, :2].mean(0)
        f = min(1, self.guide["knee"][self.mid] / 130)
        for arm, leg in zip(self.arm, self.leg, strict=True):
            y[arm : arm + 4] = np.deg2rad(
                {
                    "reach": [85, 90, 15, 20],
                    "chest": [60, 40, 25, 105],
                    "down": [45, 44, 0, 15],
                }[self.arms]
            )
            y[leg : leg + 6] = (1 - f) * self.b.start[leg : leg + 6] + f * np.deg2rad(
                [113, -28, 18, 130, 28, 7]
            )
        out = self.solve(self.mid, y, is_bottom=True)
        self.kend = (
            self.kend if self.guide["knee"][self.mid] > 136 else out[self.kidx].copy()
        )
        return out

    def solve(self, i, hint, *, is_bottom=False, init=None, strength=None):
        b, d, m = self.b, self.b.d, self.b.m
        phase = self.guide["f"][i]
        frac = (self.guide["knee"][i] - self.guide["knee"][0]) / (
            self.guide["knee"][self.mid] - self.guide["knee"][0]
        )
        knee = self.kstart + (self.kend - self.kstart) * frac
        s = np.sin(np.pi * phase / 2)
        reach = self.reach0 * (1 - s) + self.reach1 * s
        reach *= (
            (1 - s) * np.linalg.norm(self.reach0, axis=1)
            + s * np.linalg.norm(self.reach1, axis=1)
        )[:, None] / np.linalg.norm(reach, axis=1)[:, None]
        want = self.initial + self.web[i]
        pitch = self.pitch0 + self.guide["pitch"][i] - self.guide["pitch"][0]
        dim = len(hint)
        scale = np.full(dim, 1.2 if is_bottom else 3.0)
        scale[3:6:2] = 60.0
        scale[6:9] = [4.0, 12.0, 12.0] / SHARES[0]

        # Keep both arms out of the trunk while the hand arcs forward.
        def residual(y):
            b.set(y)
            B = basis(m, d)
            B[3:6, 3:6] = Rotation.from_quat(
                d.qpos[[4, 5, 6, 3]]
            ).as_matrix().T @ rotation_map(y[3:6])
            rows, jac = [], []

            def add(v, J, w):
                rows.append(np.atleast_1d(v) * w)
                jac.append(np.atleast_2d(J) * np.asarray(w).reshape(-1, 1))

            def body_jac(idx):
                A = np.empty((2, 3, m.nv))
                mj.mj_jacBody(m, d, A[0], A[1], idx)
                return A @ B

            for j, idx in enumerate(b.feet):
                P, W = body_jac(idx)
                add(d.xpos[idx] - b.foot0[j], P, strength * 2100)
                R = d.xmat[idx].reshape(3, 3) @ b.orientation[j].reshape(3, 3).T
                rv = Rotation.from_matrix(R).as_rotvec()
                add(rv, np.linalg.solve(rotation_map(rv), W), strength * 265)
            J = np.empty((3, m.nv))
            mj.mj_jacSubtreeCom(m, d, J, 1)
            delta = (d.subtree_com[1] - b.origin) * 1000
            horizontal = delta[:2]
            self.com_gradient = 1000 * (J @ B)[2]
            self.com_height = delta[2]
            F = 1000 * (J @ B)[:2]
            self.horizontal_jac = F
            self.horizontal = horizontal
            add(horizontal, F, [0.06, 0.5])
            add(
                horizontal - horizontal.clip(-26, 26),
                F * (np.abs(horizontal) > 26)[:, None],
                3.0,
            )
            # The horizontal lever of upper-body mass around L5 predicts the
            # gravitational load. Leave the extensors room to decelerate.
            mj.mj_jacSubtreeCom(m, d, J, self.back)
            lever = d.subtree_com[self.back, 0] - d.xpos[self.back, 0]
            jt = (J @ B)[0] - body_jac(self.back)[0][0]
            add(
                max(0.0, lever - self.balance_span),
                jt * (lever > self.balance_span),
                65.0,
            )
            add(
                y[self.kidx] - knee,
                self.eyes[self.kidx],
                (245 if self.seek_contact else 140)
                if self.guide["knee"][self.mid] > 136 and phase > 0.85
                else 65,
            )
            add(y - hint, self.eyes, scale)
            add(
                y[6:9] - b.start[6:9],
                self.eyes[6:9],
                np.array([11.0, 40.0, 40.0]) / SHARES[0],
            )
            marker = np.stack([body_jac(k)[0] for k in self.markers])
            add((d.xpos[self.markers] - want).flatten(), marker.reshape(-1, dim), 13)
            shoulders = np.stack([body_jac(k)[0] for k in self.shoulder])
            hands = np.stack([body_jac(k)[0] for k in self.hand])
            add(
                (d.xpos[self.hand] - d.xpos[self.shoulder] - reach).flatten(),
                (hands - shoulders).reshape(-1, dim),
                60,
            )
            t = (d.xpos[self.shoulder] - d.xpos[b.hips]).mean(0)
            u = np.array([t[2], 0, -t[0]]) / (t[2] ** 2 + t[0] ** 2)
            add(
                np.arctan2(t[0], t[2]) - pitch,
                u @ (shoulders - marker[:2]).mean(0),
                2.5,
            )
            self.tangent = B
            self.last = np.vstack(jac)
            return np.concatenate(rows)

        if strength is not None:
            value = residual(init)
            return value, self.last
        x = hint if init is None else init
        for strength, budget in (
            [(0.45, 40), (3.0, 50)] if is_bottom else [(1.0, 16), (3.0, 12)]
        ):
            result = least_squares(
                residual,
                x.clip(self.lower, self.upper),
                jac=lambda x: self.last,
                bounds=(self.lower, self.upper),
                ftol=1.0e-6,
                max_nfev=budget,
            )
            x = result.x
        return x

    def path(self):
        """Jointly optimize descent and return, sharing a stationary bottom."""
        f = self.guide["f"]
        a, z = np.flatnonzero(f == 1)[[0, -1]]
        count = 15
        indices = (
            np.r_[
                np.linspace(0, a, count + 1), np.linspace(z, len(f) - 1, count + 1)[1:]
            ]
            .round()
            .astype(int)
        )
        n = len(indices)
        start = self.b.start
        end = self.bottom()
        X = start + (end - start) * f[indices, None]
        for k in self.arm:
            s = slice(k, k + 7)
            X[:, s] = start[s] + np.sin(f[indices, None] * np.pi / 2) * (
                end[s] - start[s]
            )
        base = X.copy()
        width = len(start)
        # Independently mirror each half at zero endpoint speed, retaining one
        # common pose through the entire dwell. Penalize acceleration and jerk.
        D = []
        direction = []
        timing = [[] for _ in range(n)]
        for m, dt in [
            (np.eye(n)[: count + 1], a * 0.01 / count),
            (np.eye(n)[count:], (len(f) - 1 - z) * 0.01 / count),
        ]:
            L = np.diff(np.vstack([m[1], m, m[-2]]), axis=0, n=2) / dt**2
            V = np.gradient(m, dt, axis=0)
            V[[0, -1]] = 0
            for index, row, rate in zip(m.argmax(axis=1), L, V, strict=True):
                timing[index].append((row, rate))
            # A clamped cubic can overshoot even monotone knot heights.
            # Constrain its derivative inside each interval and curvature at
            # both ends. Repeat with updated COM Jacobians after every step.
            turn = 1.0 if not direction else -1.0
            spline = CubicSpline(np.arange(count + 1), m, bc_type="clamped")
            direction.append(
                turn
                * np.vstack(
                    [
                        spline(0, 2),
                        spline(np.arange(0.25, count, 0.25), 1),
                        -spline(count, 2),
                    ]
                )
            )
            D.extend([L, np.diff(L, axis=0) * 1.5, L[[0, -1]] * 1.6])
        monotone = np.vstack(direction)[:, 1:-1]
        timing[count].append((np.zeros(n), np.zeros(n)))
        weight = np.r_[np.full(3, 6.0), np.full(3, 2.0), 2.0 / SHARES[0], np.ones(28)]
        smooth = sp.kron(np.vstack(D), sp.diags(weight / 4), format="csr")
        F = smooth[:, width:-width]
        reg = F.T @ F
        identity = sp.eye(width * (n - 2))
        S = cl.DefaultSettings()
        S.verbose = False
        S.max_threads = 1
        S.tol_gap_rel = 1.0e-7
        for iteration in range(15):
            H = []
            g = []
            A = []
            c = []
            load = []
            zpos = []
            gradz = []
            for j in range(1, n - 1):
                r, J = self.solve(
                    indices[j],
                    base[j],
                    init=X[j],
                    strength=min(3.0, 0.19 * (iteration + 1) ** 1.4),
                )
                H.append(J.T @ J)
                g.append(J.T @ r)
                zpos.append(self.com_height)
                gradz.append(self.com_gradient.copy())
                if iteration >= 4:
                    for curvature, v in timing[j]:
                        available, gravity, inertia = extension_bound(
                            self.b.m,
                            self.b.d,
                            self.tangent,
                            self.back,
                            v @ X,
                            curvature @ X,
                        )
                        coeff = curvature[1:-1, None] * inertia
                        coeff[j - 1] += gravity
                        load.append((coeff.ravel(), available))
                # Linearize the actual COM shift for both horizontal axes.
                A.append(self.horizontal_jac)
                c.append(self.horizontal)
            P = sp.triu(sp.block_diag(H) + reg + identity * 0.001, format="csc")
            grad = np.concatenate(g) + F.T @ (smooth @ X.ravel())
            C = sp.block_diag(A)
            U = X[1:-1]
            lim = 28.65 if self.seek_contact else 26.0
            bounds = np.r_[
                (self.upper - U).ravel(),
                (U - self.lower).ravel(),
                lim - np.ravel(c),
                lim + np.ravel(c),
            ]
            constraints = sp.vstack([identity, -identity, C, -C], format="csc")
            if iteration >= 3:
                zmatrix = sp.block_diag([row[None] for row in gradz])
                constraints = sp.vstack(
                    [constraints, sp.csr_matrix(monotone) @ zmatrix], format="csc"
                )
                bounds = np.r_[bounds, -monotone @ zpos - 0.18]
            if load:
                P, grad, constraints, bounds = add_headroom(
                    P, grad, constraints, bounds, load
                )
            result = cl.DefaultSolver(
                P, grad, constraints, bounds, [cl.NonnegativeConeT(len(bounds))], S
            ).solve()
            if str(result.status) not in ("Solved", "AlmostSolved"):
                raise ValueError(f"IK subproblem {result.status}")
            step = np.array(result.x[: U.size]).reshape(U.shape)
            U += step * (0.72 if iteration < 4 else 0.61)
            if iteration >= 7 and np.max(abs(step)) < 1e-4:
                break
        path = np.tile(X[count], (len(f), 1))
        for begin, points in ((0, X[: count + 1]), (z, X[count:])):
            last = a if begin == 0 else len(f) - 1
            path[begin : last + 1] = CubicSpline(
                np.linspace(begin, last, count + 1), points, bc_type="clamped"
            )(np.arange(begin, last + 1))
        return np.array([close_feet(self.b, y) for y in path])
