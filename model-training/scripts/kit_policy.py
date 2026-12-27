"""Model-based policy learning on MuJoCo transitions for 354 muscle excitations."""

import argparse
import time
from pathlib import Path

import numpy as np
from kit_squat import (
    arms,
    basis,
    cycle,
    gains,
    mj,
    model,
    read_ref,
    recruit,
    state,
    tangent,
)
from kit_student import evaluate, score, train
from mujoco import rollout
from scipy.interpolate import PchipInterpolator


class Learn:
    def __init__(self, m, ref, workers=7, static=False):
        self.m = m
        self.ref = ref
        self.d = mj.MjData(m)
        self.data = [mj.MjData(m) for _ in range(workers)]
        self.pool = rollout.Rollout(nthread=workers)
        self.base, _ = recruit(m, ref[0])
        self.base = self.base.clip(0.01, 0.99)
        self.d.qpos[:] = ref[0]
        mj.mj_forward(m, self.d)
        r = arms(m, self.d, basis(m, self.d))[:, 6:] * gains(m, self.d)[:, None]
        self.Q = np.linalg.qr(r * np.sqrt(self.base * (1 - self.base))[:, None])[0]
        self.M = 2 * m.nv + 1
        self.k = self.Q.shape[1]
        self.n = self.M + self.k
        self.start = self.nominal()
        self.u = np.repeat(self.base[None], len(ref), 0)
        # Fit equilibrium along the motion, before sampling the actual dynamics.
        # These are initialization points for finite differences, never applied forces.
        if not static:
            knots = np.unique(np.r_[np.arange(0, len(ref), 10), len(ref) - 1])
            seeds = [recruit(m, ref[i])[0].clip(0.01, 0.99) for i in knots]
            self.u = PchipInterpolator(knots, seeds)(np.arange(len(ref)))
            self.start[:, self.M :] = self.u
        self.W = np.ones(self.n)
        self.W[:3] = 12
        self.W[3:7] = 5
        _v, q = tangent(m)
        self.W[7 : m.nq] = 0.05
        self.W[q[7:10]] = 3
        self.W[q[10:24]] = 0.9
        self.W[q[24:]] = 1.5
        self.W[m.nq : self.M] = self.W[1 : m.nq] * 0.06
        self.W[self.M :] = 0.015
        self.du = np.zeros((self.n + self.k + 1, m.nu))
        self.du[self.n + 1 :] = self.Q.T
        self.dx = np.zeros((len(self.du), self.M + m.nu))
        self.dx[1 : self.M + 1, : self.M] = np.eye(self.M)
        self.dx[1 + self.M : 1 + self.n, self.M :] = self.Q.T
        self.eps = np.r_[
            0,
            np.full(m.nq, 1e-6),
            np.full(m.nv, 0.0002),
            np.full(self.k, 0.0002),
            np.full(self.k, 0.001),
        ]
        self.foot_ids = [
            m.body(n + "_" + s).id for s in "rl" for n in ["calcn", "toes"]
        ]
        self.C = self.metric()

    def nominal(self):
        v = np.empty((len(self.ref), self.m.nv))
        for i in range(len(v)):
            mj.mj_differentiatePos(
                self.m, v[i], 0.02, self.ref[i - 1], self.ref[(i + 1) % len(v)]
            )
        return np.column_stack(
            [self.ref, v, np.broadcast_to(self.base, (len(v), len(self.base)))]
        )

    def metric(self):
        out = []
        for x in self.ref:
            d = self.d
            d.qpos[:] = x
            mj.mj_forward(self.m, d)
            J = np.zeros((15, self.m.nv))
            for i, j in enumerate(self.foot_ids):
                mj.mj_jacBody(self.m, d, J[3 * i : 3 * i + 3], None, j)
            mj.mj_jacSubtreeCom(self.m, d, J[12:], 1)
            T = np.zeros((self.m.nv, self.m.nq))
            T[:3, :3] = np.eye(3)
            T[6:, 7:] = np.eye(self.m.nv - 6)
            for j in range(4):
                y = x.copy()
                y[3 + j] += 1e-6
                mj.mju_normalize4(y[3:7])
                vel = np.empty(self.m.nv)
                mj.mj_differentiatePos(self.m, vel, 1e-6, x, y)
                T[:, 3 + j] = vel
            J[:12] *= 10
            J[12:] *= 15
            C = np.diag(self.W**2)
            C[: self.m.nq, : self.m.nq] += (J @ T).T @ (J @ T)
            C[self.m.nq : self.M, self.m.nq : self.M] += 0.05**2 * (J.T @ J)
            out.append(C)
        return np.array(out)

    def embed(self, x):
        return np.concatenate([x[..., : self.M], x[..., self.M :] @ self.Q], axis=-1)

    def dynamics(self, x, u):
        inputs = x + self.dx * self.eps[:, None]
        inputs[:, 3:7] /= np.linalg.norm(inputs[:, 3:7], axis=1)[:, None]
        a = (u + self.du * self.eps[:, None]).clip(0, 1)
        states, _ = self.pool.rollout(
            self.m,
            self.data,
            np.column_stack([np.zeros(len(a)), inputs]),
            np.repeat(a[:, None], 5, axis=1),
        )
        if not np.isfinite(states).all() or not np.allclose(
            states[:, :, 0], np.arange(1, 6) * 0.002, rtol=0, atol=1e-10
        ):
            raise ValueError("invalid dynamics")
        z = self.embed(states[:, -1, 1:])
        return z[0], ((z[1:] - z[0]) / self.eps[1:, None]).T

    def fit(self, skip=5, reg=0.05):
        start = time.time()
        grid = np.arange(0, len(self.ref), skip)
        jac = []
        bias = []
        for i in grid:
            y, F = self.dynamics(self.start[i], self.u[i])
            jac.append(F)
            bias.append(y - self.embed(self.start[(i + 1) % len(self.ref)]))
        print("linearized", len(grid), time.time() - start, flush=True)
        # Affine finite-horizon LQR. Solve twice around the cycle to include
        # the cost of balancing before the next descent. Keep the first pass in time.
        p = np.zeros(self.n)
        P = self.C[0].copy()
        K = np.empty((len(self.ref), self.k, self.n + 1))
        for i in reversed(range(2 * len(self.ref))):
            j = i % len(self.ref)
            k = j // skip
            F = jac[k]
            A = F[:, : self.n]
            B = F[:, self.n :]
            D = B.T @ P
            M = np.linalg.solve(D @ B + reg**2 * np.eye(self.k), B.T)
            V = p + P @ bias[k]
            L = -M @ P @ A
            l = -M @ V
            P = self.C[j] + A.T @ (P @ (A + B @ L))
            P = (P + P.T) * 0.5
            p = (A + B @ L).T @ V
            K[j, :, :-1] = L
            K[j, :, -1] = l
        return K

    def test(self, K, reps=3):
        m = self.m
        d = mj.MjData(m)
        d.qpos[:] = self.ref[0]
        d.act[:] = self.base
        mj.mj_forward(m, d)
        c0 = d.subtree_com[1].copy()
        f0 = d.xpos[self.foot_ids].copy()
        traj = []
        commands = []
        metrics = []
        ref = self.embed(self.start)
        for i in range(len(K) * reps):
            j = i % len(K)
            x = state(m, d)[1:]
            traj.append(x)
            u = (
                self.u[j]
                + self.Q @ (K[j, :, :-1] @ (self.embed(x) - ref[j]) + K[j, :, -1])
            ).clip(0, 1)
            d.ctrl[:] = u
            mj.mj_step(m, d, nstep=5)
            if any(z.number for z in d.warning):
                raise RuntimeError("solver")
            mj.mj_forward(m, d)
            commands.append(u)
            delta = (c0 - d.subtree_com[1]) * 1000
            slip = (
                np.linalg.norm(d.xpos[self.foot_ids, :2] - f0[:, :2], axis=1).max()
                * 1000
            )
            metrics.append(
                [
                    *delta,
                    slip,
                    d.ncon,
                    np.degrees(d.joint("flex_extension").qpos[0]),
                    np.degrees(d.joint("knee_angle_r").qpos[0]),
                ]
            )
            if abs(delta[:2]).max() > 200 or d.body("head").xpos[2] < 0.7:
                break
        traj.append(state(m, d)[1:])
        return np.array(traj), np.array(commands), np.array(metrics)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reference", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--goal", type=float, required=True)
    cli.add_argument(
        "--static",
        action="store_true",
        help="Use standing recruitment for all linearization points",
    )
    cli.add_argument("--workers", type=int, default=7)
    cli.add_argument("--skip", type=int, default=3)
    cli.add_argument(
        "--reg", type=float, default=0.05, help="Cost scale for muscle corrections"
    )
    args = cli.parse_args()
    args.out.mkdir(exist_ok=False)
    m = model()
    ref = cycle(read_ref(args.reference, m), 55)
    learner = Learn(m, ref, workers=args.workers, static=args.static)
    try:
        K = learner.fit(args.skip, args.reg)
        X, U, metrics = learner.test(K)
    finally:
        learner.pool.close()
    np.savez_compressed(args.out / "teacher_run.npz", states=X, u=U, metrics=metrics)
    if len(U) != 3 * len(ref):
        raise SystemExit(f"incomplete teacher at {len(U)} steps")
    teacher = {"X": learner.start, "base": learner.base, "Q": learner.Q, "K": K}
    policy = train(teacher, {"states": X}, n=5, b=20)
    report = score(evaluate(policy, reps=3, m=m), args.goal)
    print(report, flush=True)
    if len(report) != 3 or not all(row["passed"] for row in report):
        raise SystemExit("closed-loop check failed")
    np.savez(args.out / "policy.npz", **policy)


if __name__ == "__main__":
    main()
