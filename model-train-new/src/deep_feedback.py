"""Learn feedback from measured impulse responses around a physical squat.

A probe is a perturbed 354-channel excitation. No access to a pose setter, an
artificial torque or the target trajectory in deployment. Only training uses
the branch and its impulse history. Motor decisions are held for four 10-ms
ticks by default, as in the physics search that supplied the operating point.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from deep_audit import check
from deep_search import initial, mechanics
from demonstrations import stand_state
from environment import Sensors
from native_batch import NativeBatch
from physics import mj, model, tangent
from validation import evaluate


def features(m):
    v, q = tangent(m)
    idx = np.r_[q, m.nq + v]
    scale = np.r_[
        np.full(3, 0.02),
        np.full(4, 0.05),
        np.full(len(q) - 7, 0.09),
        np.full(3, 0.14),
        np.full(len(v) - 3, 1.2),
    ]
    return idx, scale


def excitation_basis(directions, control, probe):
    """Fit symmetric probes to the current excitation box, never change its bounds."""
    usable = np.minimum(control, 1.0 - control) >= probe
    matrix = directions * usable[:, None]
    basis, R = np.linalg.qr(matrix)
    if np.min(abs(R.diagonal())) < 1.0e-8:
        raise ValueError("Insufficient independent bilateral control directions")
    basis[~usable] = 0.0
    return basis


def collect(m, x, tape, block, history, probe, threads, out, goal=400, interior=False):
    """Advance cohorts of physical replicas without splicing the main rollout."""
    if history < 2 or probe <= 0 or block < 1 or threads < 1:
        raise ValueError("Invalid branch configuration")
    if not check(m, tape, goal)["pass"]:
        raise ValueError("Require a verified movement for feedback training")
    k = len(tape["u"])
    if k != tape["period"] or not np.array_equal(tape["states"][0], x):
        raise ValueError("Unverified initial condition")
    if not np.array_equal(np.repeat(tape["u"][::block], block, axis=0)[:k], tape["u"]):
        raise ValueError("Decision interval does not match the learned muscle commands")
    out.mkdir(exist_ok=False, parents=True)
    d = initial(m, x)
    nc = mechanics(m, d).shape[1]
    width = nc * 2
    lanes = 1 + history * width
    ds = [d] + [mj.MjData(m) for _ in range(lanes - 1)]
    for fork in ds[1:]:
        mj.mj_copyData(fork, m, d)
    pool = NativeBatch(m, ds, threads)
    start = time.monotonic()
    idx, sc = features(m)

    def measure():
        return np.column_stack(
            ([j.qpos for j in ds], [j.qvel for j in ds], [j.act for j in ds])
        )

    def project(state, Z):
        difference = state - state[:1]
        return np.column_stack(
            (difference[:, idx] / sc, (difference[:, m.nq + m.nv :] @ Z) / 0.18)
        )

    groups = [slice(1 + i * width, 1 + (i + 1) * width) for i in range(history)]
    X = []
    raw = []
    Y = []
    B = []
    obs = []
    directions = []
    ticks = []
    state = measure()

    def working_basis(tick):
        z = mechanics(m, d)
        if interior:
            z = excitation_basis(z, tape["u"][min(tick, k - 1)], probe)
        return z

    Z = working_basis(0)
    load = Sensors(m, x[: m.nq]).initial_contact(d)
    try:
        for i, t in enumerate(range(0, k, block)):
            u = tape["u"][t]
            fresh = groups[i % history]
            for fork in ds[fresh]:
                mj.mj_copyData(fork, m, d)
            state[fresh] = state[0]
            obs.append(np.r_[state[0], load])
            positions = np.r_[1 : fresh.start, fresh.stop : lanes]
            X.append(project(state, Z)[positions])
            raw.append((state[positions] - state[0]).astype(np.float32))
            actions = np.tile(u, (lanes, 1))
            actions[fresh] += probe * np.vstack((Z.T, -Z.T))
            if interior and (
                np.min(actions) < -1.0e-12 or np.max(actions) > 1 + 1.0e-12
            ):
                raise ValueError("A paired excitation would have been clipped")
            actions = np.clip(actions, 0, 1)
            directions.append(Z)
            n = min(block, k - t)
            for _ in range(n):
                forces = pool.integrate(actions)
            ticks.append(n)
            load = forces[0, :, :2].mean(0)
            state = measure()
            if np.max(abs(state[0] - tape["states"][t + n])) > 1.0e-9:
                raise ValueError(f"Nominal trajectory mismatch after {t + n} steps")
            Z = working_basis(t + n)
            delta = project(state, Z)
            Y.append(delta[positions])
            response = delta[fresh]
            B.append((response[:nc] - response[nc:]) / (2 * probe))
            if i % 15 == 0:
                print(
                    i,
                    t + n,
                    round(time.monotonic() - start, 2),
                    np.abs(delta).max().round(3),
                    flush=True,
                )
    finally:
        pool.close()
    cfg = {
        "probe": probe,
        "interior": interior,
        "history": history,
        "block": block,
        "goal": goal,
        "period": k,
        "mujoco": mj.__version__,
        "steps": k * lanes,
        "seconds": time.monotonic() - start,
        "initial": hashlib.sha256(x.tobytes()).hexdigest(),
        "actions": hashlib.sha256(tape["u"].tobytes()).hexdigest(),
    }
    np.savez(
        out / "impulses.npz",
        X=X,
        raw=raw,
        Y=Y,
        B=B,
        Z=directions,
        obs=obs,
        ticks=ticks,
        action=tape["u"][::block],
    )
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(cfg, flush=True)


def estimate_transition(X, Y, ridge, locality):
    """Fit changes around a visited state, optionally downweighting remote branches."""
    if locality:
        length = np.linalg.norm(X, axis=-1, keepdims=True)
        active = length[length > 0.0]
        if not len(active):
            raise ValueError("No perturbation measurements")
        scale = np.median(active)
        weight = 1.0 / (1.0 + (length / scale) ** 2)
        X = X * weight
        Y = Y * weight
    return np.linalg.solve(
        X.transpose(0, 2, 1) @ X + ridge * np.eye(X.shape[-1]), X.transpose(0, 2, 1) @ Y
    )


def local_policy(data, action_cost=30.0, ridge=1.0e-8, locality=False):
    """Fit short-horizon local dynamics and optimize the future state cost.

    X,Y are differences from the undisturbed physical transition. B is the
    measured response to a new perturbation. Row vectors use x'=x A+u B.
    Backwards value iteration supplies training derivatives only.
    """
    X, Y, B = (data[k] for k in ("X", "Y", "B"))
    h, n = X.shape[0], X.shape[-1]
    if action_cost <= 0 or ridge <= 0:
        raise ValueError("Require positive cost and regularization")
    A = estimate_transition(X, Y, ridge, locality)
    # Express the state cost in the normalized coordinates used at collection.
    Q = np.eye(n)
    Q[-B.shape[1] :, -B.shape[1] :] *= 0.02
    value = Q.copy()
    penalties = action_cost * np.eye(B.shape[1])
    response = []
    for t in reversed(range(h)):
        P = B[t] @ value
        K = -np.linalg.solve(penalties + P @ B[t].T, P @ A[t].T)
        closed = A[t].T + B[t].T @ K
        value = Q + K.T @ penalties @ K + closed.T @ value @ closed
        value = 0.5 * (value + value.T)
        response.append(K)
    return np.array(response[::-1])


class MotorNet(nn.Module):
    """A two-layer nonlinear policy with a linear skip. No time or tape inputs."""

    def __init__(self, idx, center, scale, projection, phase, head):
        super().__init__()
        for name, y in [
            ("idx", idx),
            ("center", center),
            ("scale", scale),
            ("projection", projection),
            ("phase", phase),
            ("head", head),
        ]:
            if name in ("idx", "center", "scale"):
                self.register_buffer(name, torch.as_tensor(y))
            else:
                self.register_parameter(name, nn.Parameter(torch.as_tensor(y)))

    def forward(self, s):
        z = (s[..., self.idx].to(self.center) - self.center) / self.scale
        h = (z @ self.projection + self.phase).tanh()
        vec = torch.cat((torch.ones_like(z[..., :1]), z, h), dim=-1)
        return (vec @ self.head).clamp(0.0, 1.0)

    @classmethod
    def load(cls, path):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt["mujoco"] != mj.__version__ or ckpt.get("architecture") != "branch_net":
            raise ValueError("Unexpected policy version")
        net = ResponsiveMotor if "axes" in ckpt["model"] else cls
        return net(**ckpt["model"]), ckpt


class ResponsiveMotor(nn.Module):
    """A state encoder with multiplicative readout for excitation sensitivity.

    The policy has no episode counter, trajectory buffer, stored state sequence
    or phase input. Both the offset and the two linear factors depend on the
    current observation. The learned factors can react before the distribution
    of hidden activations has changed appreciably.
    """

    def __init__(
        self,
        indices,
        center,
        scale,
        encoder,
        bias,
        base,
        axes,
        response,
        projection=None,
        phase=None,
    ):
        super().__init__()
        if (projection is None) != (phase is None):
            raise ValueError("Incomplete feature map")
        for key, val in [
            ("indices", indices),
            ("center", center),
            ("scale", scale),
            ("encoder", encoder),
            ("bias", bias),
            ("base", base),
            ("axes", axes),
            ("response", response),
            ("projection", projection),
            ("phase", phase),
        ]:
            if key in ("indices", "center", "scale"):
                self.register_buffer(key, torch.as_tensor(val))
            else:
                self.register_parameter(
                    key, None if val is None else nn.Parameter(torch.as_tensor(val))
                )

    def forward(self, state):
        z = (state[..., self.indices].to(self.center) - self.center) / self.scale
        features = z
        if self.projection is not None:
            features = torch.cos(z @ self.projection + self.phase)
        h = torch.tanh(features @ self.encoder + self.bias)
        u = h @ self.base
        n = u.shape[-1]
        basis = (h @ self.axes).view(*h.shape[:-1], n, -1)
        drive = (z[..., -n:, None] * basis).sum(-2)
        sensor = torch.cat([z[..., :-n], drive], dim=-1)
        gain = (h @ self.response).view(
            *h.shape[:-1], drive.shape[-1], sensor.shape[-1]
        )
        delta = (gain * sensor[..., None, :]).sum(-1)
        return (u + (basis * delta[..., None, :]).sum(-1)).clamp(0, 1)


def train_response(
    m, data, gains, width, seed, correct=True, encoded=False, joint_code=False
):
    # Center and scale by physical units, not by elapsed time or trajectory ID.
    idx, sc = features(m)
    idx = np.r_[idx, np.arange(m.nq + m.nv, m.nq + m.nv + m.na)]
    O = data["obs"][:, idx]
    center = O.mean(0)
    scale = np.r_[sc, np.full(m.nu, 0.18)]
    z = (O - center) / scale
    random = np.random.default_rng(seed)
    # Distributed binary features of the excitation covariance. Learn the
    # encoder on visited states and make the features less sensitive along
    # measured perturbation directions. No nearest-neighbour search at runtime.
    U = data["action"]
    distribution = U - U.mean(0)
    if joint_code:
        # At a finer decision interval a held excitation can have two distinct
        # states with different optimal responses. Give the two sources equal
        # total variance in the training code. No extra input at inference.
        distribution = np.column_stack(
            (
                distribution,
                z * np.linalg.norm(distribution) / max(np.linalg.norm(z), 1e-12),
            )
        )
    left, s, _ = np.linalg.svd(distribution, full_matrices=False)
    targets = np.sign((left * np.power(s, 0.25)) @ random.normal(size=(len(s), width)))
    projection = phase = None
    inputs = z
    if encoded:
        # A smooth nonlinear first layer separates nearby visits to similar
        # poses, without a clock, recurrence or access to any saved examples.
        projection = random.normal(size=(z.shape[1], 4 * width))
        phase = random.uniform(-np.pi, np.pi, size=projection.shape[1])
        inputs = np.cos(z @ projection + phase)
    sensors = np.column_stack((np.ones(len(z)), inputs))
    # Accumulate the scatter in chunks so longer histories do not materialize
    # all perturbed first-layer features (several GiB) at the same time.
    scatter = np.zeros((sensors.shape[1], sensors.shape[1]))
    count = data["raw"].shape[1]
    chunk = max(1, 30_000_000 // (count * inputs.shape[1]))
    for start in range(0, len(z), chunk):
        sl = slice(start, start + chunk)
        changes = data["raw"][sl][:, :, idx].astype(float) / scale
        if encoded:
            changes = np.cos((z[sl, None, :] + changes) @ projection + phase)
            changes -= inputs[sl, None, :]
        diffs = np.pad(changes.reshape(-1, inputs.shape[1]), ((0, 0), (1, 0)))
        scatter += diffs.T @ diffs
    W = equality_fit(sensors, targets * 11.0, scatter, None, 1.0e-5)
    h = np.tanh(sensors @ W)
    inv = np.linalg.pinv(h, rcond=1.0e-10)
    if np.max(abs(h @ inv - np.eye(len(z)))) > 1.0e-5:
        raise ValueError("Insufficient hidden features for these movement states")
    Z = data["Z"]
    motor = np.column_stack((z[:, : -m.nu], np.einsum("ij,ijk->ik", z[:, -m.nu :], Z)))
    K = gains if correct else np.zeros_like(gains)
    offset = U - np.einsum("ijk,ik->ij", Z, np.einsum("ijk,ik->ij", K, motor))
    net = ResponsiveMotor(
        idx,
        center,
        scale,
        W[1:],
        W[0],
        inv @ offset,
        inv @ Z.reshape(len(Z), -1),
        inv @ K.reshape(len(K), -1),
        projection,
        phase,
    )
    y = net(torch.from_numpy(data["obs"])).detach().numpy()
    print(
        "motor max training error",
        abs(y - U).max(),
        "context condition",
        np.linalg.cond(h),
        flush=True,
    )
    return net


def constrained_fit(H, U, changes, wanted, ridge):
    """Least squares on corrective behavior with exact nominal motor outputs."""
    return equality_fit(H, U, changes.T @ changes, changes.T @ wanted, ridge)


def equality_fit(H, U, scatter, rhs, ridge):
    from scipy.linalg import cho_factor, cho_solve

    G = scatter + ridge * np.eye(scatter.shape[1])
    chol = cho_factor(G, check_finite=False)
    initial = (
        cho_solve(chol, rhs, check_finite=False)
        if rhs is not None
        else np.zeros((len(G), U.shape[1]))
    )
    dual = cho_solve(chol, H.T, check_finite=False)
    return initial + dual @ np.linalg.solve(H @ dual, U - H @ initial)


def fit_net(m, data, local, width, seed, mode="feedback", reg=1.0e-5):
    idx, sc = features(m)
    idx = np.r_[idx, np.arange(m.nq + m.nv, m.nq + m.nv + m.na)]
    O = data["obs"][:, idx]
    center = O.mean(0)
    scale = np.maximum(O.std(0), np.r_[sc, np.full(m.na, 0.08)])
    z = (O - center) / scale
    rng = np.random.default_rng(seed)
    projection = rng.normal(size=(z.shape[1], width)) / np.sqrt(z.shape[1]) * 2.0
    phase = rng.normal(size=width) * 0.5
    phi = np.tanh(z @ projection + phase)
    H = np.column_stack((np.ones(len(z)), z, phi))
    U = data["action"]
    if mode == "nominal":
        head = np.linalg.lstsq(H, U, rcond=1.0e-12)[0]
    else:
        X = data["X"]
        sy = data["Z"]
        deviations = data["raw"][:, :, idx].astype(np.float64) / scale
        raw = (
            np.tanh((z[:, None, :] + deviations) @ projection + phase) - phi[:, None, :]
        )
        dh = np.concatenate((np.zeros((*raw.shape[:2], 1)), deviations, raw), axis=-1)
        targets = X @ local.transpose(0, 2, 1) @ sy.transpose(0, 2, 1)
        if mode == "flat":
            targets = np.zeros_like(targets)
        norm = np.linalg.norm(X, axis=2)
        importance = 0.01 / np.maximum(norm, 0.003)[:, :, None]
        inp = (importance * dh).reshape(-1, H.shape[1])
        out = (importance * targets).reshape(-1, m.nu)
        head = constrained_fit(H, U, inp, out, reg)
    print(
        mode, "fit", abs(H @ head - U).max(), "norm", np.linalg.norm(head), flush=True
    )
    return MotorNet(idx, center, scale, projection, phase, head)


@torch.no_grad()
def simulate(m, x, net, block, period, *, error=None):
    u = None

    def controller(d, state, t):
        nonlocal u
        if t % block == 0:
            u = net(torch.from_numpy(state)).double().numpy()
        if error is not None:
            return (u + error[t]).clip(0.0, 1.0)
        return u

    return evaluate({"initial": x, "period": period}, controller, 1, m)


def train(
    m,
    x,
    folder,
    out,
    modes,
    seed=7,
    width=512,
    reg=1.0e-5,
    action_cost=30.0,
    ridge=1.0e-8,
    locality=False,
    joint_code=False,
):
    cfg = json.loads((folder / "config.json").read_text())
    if (
        cfg["initial"] != hashlib.sha256(x.tobytes()).hexdigest()
        or cfg["mujoco"] != mj.__version__
    ):
        raise ValueError("Initial state or dynamics mismatch")
    with np.load(folder / "impulses.npz", allow_pickle=False) as f:
        data = dict(f)
    local = local_policy(data, action_cost, ridge, locality)
    out.mkdir(exist_ok=False, parents=True)
    for mode in modes:
        start = time.monotonic()
        net = (
            train_response(
                m,
                data,
                local,
                width,
                seed,
                mode in ("responsive", "encoded"),
                mode in ("encoded", "encoded_flat"),
                joint_code,
            )
            if mode in ("gated", "responsive", "encoded", "encoded_flat")
            else fit_net(m, data, local, width, seed, mode, reg)
        )
        p = out / mode
        p.mkdir()
        ck = {
            "architecture": "branch_net",
            "mujoco": mj.__version__,
            "mode": mode,
            "goal": cfg["goal"],
            "block": cfg["block"],
            "period": cfg["period"],
            "initial": cfg["initial"],
            "actions": cfg["actions"],
            "width": width,
            "history": cfg["history"],
            "steps": cfg["steps"],
            "locality": locality,
            "joint_code": joint_code,
            "interior": cfg.get("interior", False),
            "seed": seed,
            "model": net.state_dict(),
        }
        torch.save(ck, p / "policy.pt")
        policy, meta = MotorNet.load(p / "policy.pt")
        result = simulate(m, x, policy, meta["block"], meta["period"])
        np.savez_compressed(p / "serial.npz", **result)
        trial = check(m, result, cfg["goal"])
        print(
            mode,
            trial["pass"],
            trial["uninterrupted_ticks"],
            trial["physical_prefix_peak_mm"],
            trial["first_failure"],
            round(time.monotonic() - start, 3),
            flush=True,
        )
        (p / "result.json").write_text(
            json.dumps(trial, indent=2, ensure_ascii=False, default=lambda a: a.item())
        )
    (out / "config.json").write_text(
        json.dumps(
            dict(
                seed=seed,
                width=width,
                reg=reg,
                action_cost=action_cost,
                ridge=ridge,
                locality=locality,
                joint_code=joint_code,
                **cfg,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("web", type=Path)
    variants = p.add_subparsers(dest="task", required=True)
    capture = variants.add_parser("collect")
    capture.add_argument("episode", type=Path)
    capture.add_argument("out", type=Path)
    capture.add_argument("--history", type=int, default=5)
    capture.add_argument("--block", type=int, default=4)
    capture.add_argument("--threads", type=int, default=7)
    capture.add_argument("--probe", type=float, default=0.001)
    capture.add_argument("--goal", type=float, default=400.0)
    capture.add_argument("--interior", action="store_true")
    learn = variants.add_parser("train")
    learn.add_argument("folder", type=Path)
    learn.add_argument("out", type=Path)
    learn.add_argument(
        "--modes",
        nargs="+",
        choices=[
            "nominal",
            "flat",
            "feedback",
            "gated",
            "responsive",
            "encoded",
            "encoded_flat",
        ],
        default=["nominal", "flat", "feedback"],
    )
    learn.add_argument("--width", type=int, default=512)
    learn.add_argument("--seed", type=int, default=7)
    learn.add_argument("--reg", type=float, default=1.0e-5)
    learn.add_argument("--action-cost", type=float, default=30.0)
    learn.add_argument("--ridge", type=float, default=1.0e-8)
    learn.add_argument("--locality", action="store_true")
    learn.add_argument("--joint-code", action="store_true")
    a = vars(p.parse_args())
    m = model()
    with np.load(a.pop("web")) as file:
        x = stand_state(m, file)
    if a.pop("task") == "collect":
        with np.load(a.pop("episode")) as f:
            tape = dict(f)
        collect(m, x, tape, **a)
    else:
        train(m, x, **a)
