"""Fit a recruitment-space student using the archive, never its 4-D policy weights."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from muscle_qp import allocate
from squat_student import Student, request
from squat_transfer import open_body, read
from stand_regulate import Recruitment


def inverse(A, base, U):
    # The KKT condition for an interior muscle fixes its change of excitation.
    # Recover the dual variable, then the 84 normalized recruitment requests.
    targets = []
    for u in U:
        use = (u > 1e-4) & (u < 1 - 1e-4)
        x = np.linalg.lstsq(A[:, use].T, (u - base)[use], rcond=0.01)[0]
        targets.append(A @ (u - base) + 0.01 * x)
    return np.array(targets)


def fit_head(q, v, F, Y):
    # Pooled regression over anatomical axes, with separate feature weights per
    # axis and two learned shared proprioceptive weights. No prescribed gains.
    H = np.linalg.solve(F.T @ F + 1.0e-5 * np.eye(F.shape[1]), F.T)
    residual = lambda x: x - F @ (H @ x)
    Z = np.stack([residual(q).ravel(), residual(v).ravel()], 1)
    g = np.linalg.lstsq(Z, residual(Y).ravel(), rcond=None)[0]
    W = H @ (Y - g[0] * q - g[1] * v)
    return W, g


def joint_fit(q, v, F, A, base, U):
    """Jointly fit the box QP optimality equations without per-frame inversion."""
    from scipy.sparse.linalg import LinearOperator, lsmr

    # Precondition both feature and output coordinates using the full design.
    def whiten(x):
        return np.linalg.inv(np.linalg.cholesky(x.T @ x + 1e-7 * np.eye(x.shape[1])).T)

    # Preserve relative feature magnitudes: whitening highly correlated neural
    # inputs silently removes the ridge penalty on the weakest directions.
    L = np.eye(F.shape[1]) / np.linalg.norm(F, ord=2)
    R = whiten(A.T).T
    B = F @ L
    D = R @ A
    use = (U > 1e-4) & (U < 1 - 1e-4)
    Z = np.stack([(q @ A)[use], (v @ A)[use]], 1)
    C = whiten(Z)
    Z = Z @ C
    n = len(F.T) * len(A)

    def mv(w):
        return (B @ w[:-2].reshape(len(F.T), -1) @ D)[use] + Z @ w[-2:]

    def tmv(x):
        buf = np.zeros_like(U)
        buf[use] = x
        return np.r_[(B.T @ buf @ D.T).ravel(), Z.T @ x]

    H = LinearOperator((use.sum(), n + 2), matvec=mv, rmatvec=tmv, dtype=float)
    du = U - base
    target = (du @ A.T @ A + 0.01 * du)[use]
    w = lsmr(H, target, damp=0.001, maxiter=250)[0]
    return L @ w[:-2].reshape(len(F.T), -1) @ R, C @ w[-2:]


def features(bottom, response):
    return np.column_stack((~bottom, bottom, response))


def fit(a, env, br, model, r):
    d = torch.load(a.data, weights_only=True)
    obs = np.load(a.archive)["obs"]
    U = obs[1:, 709:1147].astype(float)
    np.testing.assert_allclose(U, d["u"].numpy(), atol=1e-7)
    if tuple(env.session.names) != d["names"]:
        raise ValueError("order")
    x = (obs[:-1, r.position] - r.goal) / r.span
    v = obs[:-1, 136 + np.array(r.speed)] / r.span
    task = request(0.04, d["bottom"])
    neural = model(d["x"], task, d["h"], d["s"]).numpy()
    response = (neural - env.bias) @ r.A.T
    F = features(d["bottom"].numpy().astype(bool), response)
    # Same first-order filter as the existing training interface.
    smooth = np.zeros(F.shape[1])
    for i, row in enumerate(F):
        smooth += (row - smooth) / 20
        F[i] = smooth
    if a.joint:
        W, g = joint_fit(x, v, F, r.A, env.bias, U)
    else:
        W, g = fit_head(x, v, F, inverse(r.A, env.bias, U))
    pred = F @ W + g[0] * x + g[1] * v
    replay = np.stack([allocate(r.A, r.A @ env.bias + row, env.bias) for row in pred])
    print(
        "fit",
        g,
        "excitation_rmse",
        np.mean((replay - U) ** 2) ** 0.5,
        "neural",
        np.linalg.norm(W[2:]),
        flush=True,
    )
    np.savez(
        a.out / ("joint.npz" if a.joint else "head.npz"),
        W=W,
        g=g,
        names=env.session.names,
    )


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    env, br, _ = open_body(a.ms)
    model = Student(br)
    model.load_state_dict(
        torch.load(a.out / "student.pt", map_location="cpu", weights_only=True)
    )
    model.eval()
    r = Recruitment(env)
    if a.data:
        fit(a, env, br, model, r)
        env.close()
        return
    with np.load(a.out / ("joint.npz" if a.joint else "head.npz")) as head:
        np.testing.assert_array_equal(head["names"], env.session.names)
        W, g = head["W"], head["g"]
    env.goal = a.depth
    trace = []
    observations = [
        env.observe({"qpos": env.fk.qpos, "qvel": env.fk.qvel, "activation": env.bias})
    ]
    metrics = []
    filtered = np.zeros(len(W))
    for t in range(env.horizon):
        x, h, s = read(env, br)
        neural = model(x, request(env.goal, torch.Tensor([env.bottom])), h, s).numpy()
        response = (neural - env.bias) @ r.A.T
        if a.ablate:
            response.fill(0)
        filtered += (features(np.array([env.bottom]), response)[0] - filtered) / 20
        q = (env.fk.qpos[r.position] - r.goal) / r.span
        v = env.fk.qvel[r.speed] / r.span
        y = filtered @ W + g[0] * q + g[1] * v
        u = allocate(r.A, r.A @ env.bias + y, env.bias)
        ob, _, end, cut, info = env.step(u - env.bias)
        if info["valid_transition"]:
            observations.append(ob)
            foot = np.mean(
                [
                    env.fk.body(n + "_" + side).xpos[0]
                    for n in ("calcn", "toes")
                    for side in "rl"
                ]
            )
            metrics.append(
                [
                    1000 * (env.z0 - env.com[2]),
                    1000 * (env.com[0] - foot),
                    info["slip_m"],
                    np.degrees(env.fk.joint("knee_angle_r").qpos[0]),
                    env.bottom,
                    env.lock,
                    info["support_N"],
                ]
            )
            trace.append(
                [
                    t + 1,
                    1000 * float(env.z0 - env.com[2]),
                    int(env.lock),
                    bool(env.bottom),
                ]
            )
        if end or cut:
            break
    report = {
        "depth": a.depth,
        "ablate": a.ablate,
        "reason": info["reason"],
        "success": bool(info["success"]),
        "valid_steps": len(trace),
        "peak_mm": max([0] + [t[1] for t in trace]),
    }
    report["ms"] = a.ms
    if a.record:
        np.savez(
            a.record,
            obs=observations,
            metrics=metrics,
            reason=info["reason"],
            names=env.session.names,
            transfer=True,
        )
    print(report, flush=True)
    (
        a.out / f"{'joint' if a.joint else 'head'}-{a.depth}-{a.ablate}-{a.ms}.json"
    ).write_text(json.dumps(dict(**report, trace=trace)))
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument("--depth", type=float, default=0.04)
    p.add_argument("--ms", type=float, choices=[0.25, 0.5], default=0.5)
    p.add_argument("--record", type=Path)
    p.add_argument("--joint", action="store_true")
    p.add_argument("--ablate", action="store_true")
    args = p.parse_args()
    if (
        bool(args.data) != bool(args.archive)
        or not np.isfinite(args.depth)
        or args.depth <= 0
    ):
        p.error("use both training files together and a positive finite depth")
    run(args)
