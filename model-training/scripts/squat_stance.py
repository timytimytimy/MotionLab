"""Offline stance comparisons. No inverse forces or poses enter forward simulation."""

import argparse
import csv
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as osim
from fiber_fixedpoint import stationary
from mechanics import arms
from rib_backward import DiscreteTrial
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, lsq_linear
from scipy.spatial.transform import Rotation
from trc_ranges import violations

LEG = (
    "hip_flexion",
    "hip_adduction",
    "hip_rotation",
    "knee_angle",
    "ankle_angle",
    "subtalar_angle",
)


def targets(heel, toe, rot, width, degrees):
    # Absolute toe-out relative to forward, measured along heel-to-toe body origins.
    axis = toe - heel
    yaw = np.arctan2(axis[:, 1], axis[:, 0])
    turn = Rotation.from_euler(
        "z", (np.radians([-degrees, degrees]) - yaw)[:, None]
    ).as_matrix()
    goal = heel.copy()
    goal[:, 1] = heel[:, 1].mean() + np.array([-0.5, 0.5]) * width
    return goal, turn @ rot


def rates(m, q, dt):
    v = np.empty((len(q) - 1, m.nv))
    for i, row in enumerate(v):
        mj.mj_differentiatePos(m, row, dt, q[i], q[i + 1])
    v = np.vstack([v[0], (v[1:] + v[:-1]) / 2, v[-1]])
    return v, np.gradient(v, dt, axis=0)


def rays(mu):
    # Inscribed friction pyramid. Columns express non-negative normal loads.
    return np.array([[mu, 0, 1], [-mu, 0, 1], [0, mu, 1], [0, -mu, 1]]).T


class Screen:
    def __init__(self, e, data):
        self.e = e
        self.m = m = e.m
        self.d = mj.MjData(m)
        self.body = e.session.cache["reset"][0]
        self.curves = e.session.live.knee.curves
        self.legs = [m.joint(n + "_" + s) for s in "rl" for n in LEG]
        self.pos = [j.qposadr[0] for j in self.legs]
        self.vel = [j.dofadr[0] for j in self.legs]
        self.feet = [m.body("calcn_" + s).id for s in "rl"]
        self.q0 = e.fk.qpos.copy()
        self.com, self.heel, self.rot = self.fk(self.q0)
        self.toe = self.d.xpos[[m.body("toes_" + s).id for s in "rl"]]
        self.ref = data["qpos"]
        self.drop = data["com"][0, 2] - data["com"][:, 2]
        self.dt = float(data["dt"])
        self.depth = self.drop.max()
        # Remove the measured difference between standing heights smoothly;
        # clipping the terminal recovery would create a spurious acceleration.
        self.drop -= np.linspace(0, self.drop[-1], len(self.drop))
        self.drop *= self.depth / self.drop.max()

    def fk(self, q):
        d = self.d
        d.qpos[:] = q
        mj.mj_kinematics(self.m, d)
        mj.mj_comPos(self.m, d)
        return (
            d.subtree_com[1].copy(),
            d.xpos[self.feet],
            d.xmat[self.feet].reshape(2, 3, 3),
        )

    def pose(self, x):
        q = self.q0.copy()
        q[:3] += x[:3]
        q[3:7] = np.roll(
            (
                Rotation.from_rotvec(x[3:6]) * Rotation.from_quat(np.roll(q[3:7], -1))
            ).as_quat(),
            1,
        )
        q[self.pos] = x[6:]
        for i, _, k, _, fn in self.curves:
            q[i] = fn.calcValue(osim.Vector(1, float(q[k])))
        return q

    def path(self, width, angle):
        anchor, rot = targets(self.heel, self.toe, self.rot, width, angle)
        low, high = np.array([j.range for j in self.legs]).T
        bounds = (
            np.r_[np.full(6, -np.inf), low + 0.005],
            np.r_[np.full(6, np.inf), high - 0.005],
        )
        x = np.r_[np.zeros(6), self.q0[self.pos]]
        x[[7, 13]] = -(width - 0.165) / 1.6
        x[[8, 14]] = -np.radians(angle)
        x[[6, 12]] = 0.35
        x[4] = 0.15
        x = np.clip(x, *bounds)
        knots = np.linspace(0, self.depth, 33)
        solutions = []

        # Allow a lower initial pelvis for wider stances. Reference is a soft IK prior.
        def solve(x, depth, start, prior):
            def error(y):
                c, p, r = self.fk(self.pose(y))
                return np.r_[
                    c[:2] - self.com[:2],
                    0 if start is None else c[2] - start + depth,
                    (p - anchor).ravel(),
                    (r - rot).ravel() * 0.15,
                    0.00015 * (y[6:] - prior),
                    0.001 * (y - x),
                ]

            return least_squares(error, x, bounds=bounds, gtol=1e-9, max_nfev=55).x

        x = solve(x, 0, None, self.q0[self.pos])
        start = self.fk(self.pose(x))[0][2]
        x[[6, 12]] += 0.30
        x = np.clip(x, *bounds)
        for depth in knots:
            idx = np.abs(self.drop[: self.drop.argmax() + 1] - depth).argmin()
            x = solve(x, depth, start, self.ref[idx, self.pos])
            solutions.append(x)
        # The same geometry on ascent and descent isolates timing effects.
        drop = self.drop
        from scipy.ndimage import gaussian_filter1d

        # Smooth across active-set changes, then reproject fixed soles and COM.
        smooth = gaussian_filter1d(np.array(solutions), 1.5, axis=0, mode="nearest")
        nodes = [
            solve(np.clip(y, *bounds), depth, start, y[6:])
            for y, depth in zip(smooth, knots)
        ]
        path = CubicSpline(knots, nodes)(drop)
        q = np.array([self.pose(y) for y in path])
        fk = [self.fk(a) for a in q]
        c, p, r = map(np.array, zip(*fk))
        errors = {
            "heel_mm": 1000 * np.linalg.norm(p - anchor, axis=2).max(),
            "rot_deg": np.degrees(
                Rotation.from_matrix(
                    (r @ rot.transpose(0, 2, 1)).reshape(-1, 3, 3)
                ).magnitude()
            ).max(),
            "drop_mm": 1000 * (c[0, 2] - c[:, 2].min()),
            "violations": sum(bool(list(violations(self.m, a))) for a in q),
        }
        return q, errors

    def inverse(self, q, v, a, state, refine):
        m, d, b = self.m, self.d, self.body
        d.qpos[:] = q
        d.qvel[:] = v
        mj.mj_forward(m, d)
        d.qacc[:] = a
        tau = np.empty(m.nv)
        mj.mj_rne(m, d, 1, tau)
        P = np.eye(m.nv)[:, [0, 1, 2, 3, 4, 5] + self.vel]
        for i, j, k, l, fn in self.curves:
            P[j] = P[l] * fn.calcDerivative([0], osim.Vector(1, float(q[k])))
        required = P.T @ (tau - d.qfrc_passive)
        contacts = []
        for contact in d.contact:
            if m.geom("floor").id not in contact.geom:
                continue
            jac = np.zeros((3, m.nv))
            mj.mj_jac(
                m, d, jac, None, contact.pos, int(max(m.geom_bodyid[contact.geom]))
            )
            contacts.append((jac @ P).T @ rays(min(contact.friction[:2])))
        if not contacts:
            raise ValueError("no ground contacts")
        J = np.hstack(contacts)
        b.routes.apply(m, d)
        R = arms(m, d, P)[b.ids].T
        L = d.actuator_length[b.ids].copy()
        active = np.flatnonzero(abs(R[6:]).max(0) > 1e-9)
        scale = np.r_[np.ones(6) * 100, np.ones(12)]
        n = len(active)
        limits = np.r_[np.ones(n), np.full(J.shape[1], np.inf)]

        def fit(lo, hi):
            G = np.column_stack([R[:, active] * (hi - lo)[active], J])
            sol = lsq_linear(
                G * scale[:, None],
                (required - R @ lo) * scale,
                bounds=(0, limits),
                method="bvls",
                tol=1e-9,
            )
            if not sol.success:
                raise ValueError("load fit")
            u = np.zeros(416)
            u[active] = sol.x[:n]
            return u, required - J @ sol.x[n:]

        low, high = [stationary(b.case, L, np.full(416, u))[1] for u in (0.0, 1.0)]
        frac, demand = fit(low, high)
        residual = demand - R @ (low + frac * (high - low))
        if state is None:
            if refine:
                from trc_realize import invert

                act, force = invert(
                    lambda u: stationary(b.case, L, u)[1],
                    np.zeros(416),
                    np.ones(416),
                    low + frac * (high - low),
                    low,
                    high,
                )
                return (
                    (L, act, stationary(b.case, L, act)[0]),
                    np.r_[
                        np.linalg.norm(residual[:3]),
                        np.linalg.norm(residual[3:6]),
                        abs(residual[6:]).max(),
                        np.linalg.norm(residual[:3]),
                        np.linalg.norm(residual[3:6]),
                        abs((demand - R @ force)[6:]).max(),
                    ],
                    act,
                    act,
                    demand - R @ force,
                )
            act = frac
            fiber = stationary(b.case, L, act)[0]
            previous = L
        else:
            previous, act, fiber = state
        up, down, minimum = np.asarray(self.e.session.live.drive.base.params).T

        def advance(u):
            x, f = act.copy(), fiber.copy()
            for k in range(20):
                length = previous + (L - previous) * ((k + 1) / 20)
                f, force, error = b.case.step(length, f, x, 0.0005)
                if np.max(abs(error)) >= 1e-6:
                    raise ValueError("fiber residual")
                scale = 0.5 + 1.5 * x
                x = np.maximum(
                    minimum,
                    x + 0.0005 * (u - x) / np.where(u > x, up * scale, down / scale),
                )
            return x, f, force

        # One-window inverse estimate, replay nonlinear dynamics without resetting.
        lo, hi = advance(np.zeros(416))[2], advance(np.ones(416))[2]
        u, dynamic = fit(lo, hi)
        if refine:
            # The implicit muscle step is nonlinear. Invert its per-channel
            # response, always from the same last accepted fiber state.
            target = lo + u * (hi - lo)
            left, right = np.zeros(416), np.ones(416)
            for _ in range(9):
                force = advance(u)[2]
                below = (force < target) == (hi >= lo)
                left, right = np.where(below, u, left), np.where(below, right, u)
                u = np.where(abs(force - target) < 1e-8, u, (left + right) * 0.5)
        x, f, F = advance(u)
        diff = dynamic - R @ F

        def stats(r):
            return [np.linalg.norm(r[:3]), np.linalg.norm(r[3:6]), abs(r[6:]).max()]

        return (L, x, f), np.r_[stats(residual), stats(diff)], u, x, diff


def run(data, out, refine=True):
    env = DiscreteTrial(task="dip", posture="girdle", ms=0.5, horizon=300)
    env.reset(seed=7)
    s = Screen(env, data)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "stance.csv").open("w") as f:
        writer = None
        for width in (0.165, 0.28, 0.40, 0.52):
            for angle in (0, 15, 30, 45):
                q, err = s.path(width, angle)
                v, a = rates(s.m, q, s.dt)
                idx = np.arange(len(q))
                row = dict(width_mm=round(width * 1000), toe_deg=angle, **err)
                y = np.degrees(q[s.drop.argmax(), s.pos[:6]])
                row.update(abduction=-y[1], external=-y[2], ankle=y[4])
                keys = ("root_N", "root_Nm", "leg_Nm", "dyn_N", "dyn_Nm", "dyn_leg_Nm")
                row.update(dict.fromkeys(keys))
                if (
                    err["heel_mm"] < 2
                    and err["rot_deg"] < 1
                    and abs(err["drop_mm"] - 321) < 3
                    and not err["violations"]
                ):
                    state = None
                    samples = []
                    for i in idx:
                        state, *result = s.inverse(q[i], v[i], a[i], state, refine)
                        samples.append(result)
                    residual, u, act, diff = map(np.array, zip(*samples))
                    row.update(zip(keys, residual.max(0)))
                    np.savez(
                        out / f"{row['width_mm']}-{angle}.npz",
                        qpos=q,
                        dt=s.dt,
                        index=idx,
                        residual=residual,
                        u=u,
                        act=act,
                        diff=diff,
                        names=s.body.case.names,
                    )
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(row, flush=True)
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("out", type=Path)
    p.add_argument("--linear-estimate", action="store_true")
    args = p.parse_args()
    with np.load(args.data) as data:
        run(data, args.out, not args.linear_estimate)
