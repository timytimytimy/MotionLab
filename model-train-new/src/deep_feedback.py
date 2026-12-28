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

from deep_audit import cycles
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


def schedule(period, block, reps):
    """Short final decision at each period without resetting the body."""
    if min(period, block, reps) < 1:
        raise ValueError("Invalid decision schedule")
    dt = np.tile(np.diff(np.r_[np.arange(0, period, block), period]), reps)
    return np.r_[0, np.cumsum(dt)[:-1]], dt


def paired_excitations(u, directions, probe, *, inward=False):
    """Preserve the measured chord if some excitations are on a box face."""
    step = directions.T * probe
    if not 0 < probe <= 0.5 or np.max(abs(step)) > 0.5:
        raise ValueError("The paired perturbation must fit inside the control range")
    center = np.clip(u, abs(step), 1.0 - abs(step)) if inward else u
    return np.vstack((center + step, center - step))


def collect(
    m,
    x,
    tape,
    block,
    history,
    probe,
    threads,
    out,
    goal=400,
    interior=False,
    *,
    inward=False,
):
    """Export supervised training measurements only for accepted movements."""
    if not all(r["pass"] for r in cycles(m, tape, goal)):
        raise ValueError("Require a verified movement for feedback training")
    out.mkdir(exist_ok=False, parents=True)
    data, cfg = measure_responses(
        m, x, tape, block, history, probe, threads, goal, interior, inward=inward
    )
    np.savez(out / "impulses.npz", **data)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(cfg, flush=True)


def measure_responses(
    m,
    x,
    tape,
    block,
    history,
    probe,
    threads,
    goal,
    interior,
    *,
    optimization=False,
    inward=False,
):
    """Measure branch derivatives after advancing the original physical prefix.

    In optimization mode only the last period is probed. Neither actions nor
    observation labels are returned. An optimizer must validate any revised
    sequence independently before calling collect().
    """
    if history < 2 or probe <= 0 or block < 1 or threads < 1:
        raise ValueError("Invalid branch configuration")
    k = len(tape["u"])
    period = int(tape["period"])
    if not k or k % period or not np.array_equal(tape["states"][0], x):
        raise ValueError("Unverified initial condition")
    checks = cycles(m, tape, goal)
    if (
        len(checks) != k // period
        or not all(c["pass"] for c in checks[:-1])
        or not checks[-1]["pass"]
        and not (optimization and checks[-1]["uninterrupted_ticks"] == period)
    ):
        raise ValueError("Expected a safe physical movement")
    times, intervals = schedule(period, block, k // period)
    if not np.array_equal(np.repeat(tape["u"][times], intervals, axis=0), tape["u"]):
        raise ValueError("Decision interval does not match the learned muscle commands")
    start = time.monotonic()
    d = initial(m, x)
    load = Sensors(m, x[: m.nq]).initial_contact(d)
    skip = k - period if optimization else 0
    if skip:
        prefix = NativeBatch(m, [d], 1)
        try:
            for action in tape["u"][:skip]:
                load = prefix.integrate(action[None])[0, :, :2].mean(0)
        finally:
            prefix.close()
        if not np.allclose(
            np.r_[d.qpos, d.qvel, d.act], tape["states"][skip], atol=1e-9, rtol=0
        ):
            raise ValueError("Mismatch after physical warm-up")
        intervals = intervals[times >= skip]
        times = times[times >= skip]
    nc = mechanics(m, d).shape[1]
    width = nc * 2
    lanes = 1 + history * width
    ds = [d] + [mj.MjData(m) for _ in range(lanes - 1)]
    for fork in ds[1:]:
        mj.mj_copyData(fork, m, d)
    pool = NativeBatch(m, ds, threads)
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

    shifted = set()
    if inward and not interior:
        raise ValueError("Shifted pairs require constrained physical probing")

    def working_basis(tick):
        z = mechanics(m, d)
        if interior:
            try:
                z = excitation_basis(z, tape["u"][min(tick, k - 1)], probe)
            except ValueError:
                if not inward:
                    raise
                shifted.add(tick)
        return z

    Z = working_basis(skip)
    try:
        for i, t in enumerate(times):
            u = tape["u"][t]
            fresh = groups[i % history]
            for fork in ds[fresh]:
                mj.mj_copyData(fork, m, d)
            state[fresh] = state[0]
            positions = np.r_[1 : fresh.start, fresh.stop : lanes]
            X.append(project(state, Z)[positions])
            if not optimization:
                obs.append(np.r_[state[0], load])
                raw.append((state[positions] - state[0]).astype(np.float32))
            actions = np.tile(u, (lanes, 1))
            actions[fresh] = paired_excitations(u, Z, probe, inward=t in shifted)
            if interior and (
                np.min(actions) < -1.0e-12 or np.max(actions) > 1 + 1.0e-12
            ):
                raise ValueError("A paired excitation would have been clipped")
            actions = np.clip(actions, 0, 1)
            directions.append(Z)
            n = int(intervals[i])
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
        "inward": inward,
        "shifted_ticks": sorted(map(int, shifted)),
        "probe": probe,
        "interior": interior,
        "history": history,
        "block": block,
        "goal": goal,
        "period": period,
        "reps": k // period,
        "mujoco": mj.__version__,
        "steps": skip + (k - skip) * lanes,
        "seconds": time.monotonic() - start,
        "initial": hashlib.sha256(x.tobytes()).hexdigest(),
        "actions": hashlib.sha256(tape["u"].tobytes()).hexdigest(),
    }
    data = {"X": X, "Y": Y, "B": B, "Z": directions, "ticks": ticks}
    if not optimization:
        data.update(raw=raw, obs=obs, action=tape["u"][times])
    return {key: np.array(value) for key, value in data.items()}, cfg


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
        forecast=None,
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
            ("forecast", forecast),
        ]:
            if key in ("indices", "center", "scale"):
                self.register_buffer(key, torch.as_tensor(val))
            else:
                self.register_parameter(
                    key, None if val is None else nn.Parameter(torch.as_tensor(val))
                )

    @property
    def lagged(self):
        return self.projection is not None and self.projection.shape[0] == 2 * len(
            self.center
        )

    def observe(self, state, previous=None, memory=None):
        z = (state[..., self.indices].to(self.center) - self.center) / self.scale
        signal = z
        if self.lagged:
            previous_z = (
                z
                if previous is None
                else (previous[..., self.indices].to(self.center) - self.center)
                / self.scale
            )
            signal = torch.cat((z, previous_z), dim=-1)
        return z, self.hidden(signal, memory)

    def forward(self, state, previous=None):
        z, h = self.observe(state, previous)
        return self.readout(z, h)

    def controller(self):
        """Create a stream for one episode, including all its repetitions."""
        previous = None
        memory = None

        def forward(state):
            nonlocal previous, memory
            z, h = self.observe(state, previous, memory)
            if self.lagged:
                previous = state.clone()
            if self.forecast is not None:
                memory = h
            return self.readout(z, h)

        return forward

    def hidden(self, features, memory=None):
        if self.projection is not None:
            features = torch.cos(features @ self.projection + self.phase)
        signal = features @ self.encoder + self.bias
        if memory is not None:
            # Equal-weight evidence from live measurements and next-state prediction.
            signal = (signal + memory @ self.forecast) * 0.5
        return torch.tanh(signal)

    def readout(self, z, h, *, offset=None):
        u = h @ self.base
        if offset is not None:
            u = u + offset
        n = u.shape[-1]
        basis = (h @ self.axes).view(*h.shape[:-1], n, -1)
        drive = (z[..., -n:, None] * basis).sum(-2)
        sensor = torch.cat([z[..., :-n], drive], dim=-1)
        gain = (h @ self.response).view(
            *h.shape[:-1], drive.shape[-1], sensor.shape[-1]
        )
        delta = (gain * sensor[..., None, :]).sum(-1)
        return (u + (basis * delta[..., None, :]).sum(-1)).clamp(0, 1)


def noise_filter(raw, idx, scale):
    """Noise-whiten only the encoder, with isotropic shrinkage at mean variance."""
    gram = np.zeros((len(idx), len(idx)))
    for part in range(0, len(raw), 16):
        dx = (
            raw[part : part + 16][:, :, idx].reshape(-1, len(idx)).astype(float) / scale
        )
        gram += dx.T @ dx
    s, basis = np.linalg.eigh(gram)
    average = np.trace(gram) / len(gram)
    if average <= 0:
        return np.eye(len(gram))
    weight = 1.0 / np.sqrt(1.0 + np.maximum(s, 0.0) / average)
    return (basis * weight) @ basis.T


def forecast_fit(code, targets, *, measured=None):
    """Predict the next sensory code from the previous one, within one rollout."""
    if len(code) < 2 or code.shape != targets.shape:
        raise ValueError("Forecast training needs consecutive states and targets")
    wanted = targets[1:] * 11.0
    if measured is not None:
        if measured.shape != targets.shape or not np.allclose(
            measured[0], targets[0] * 11
        ):
            raise ValueError("The initial decision has no prior prediction")
        # The deployed model averages sensory and predicted logits. Fit the
        # part that the noise-regularized current observation cannot resolve.
        wanted = 2 * wanted - measured[1:]
    return np.linalg.pinv(code[:-1], rcond=1e-10) @ wanted


def sensory_fit(sensors, desired, scatter, replicas, *, robust=False):
    """Fit the observed component of a recurrent code, with a true cold start.

    Minimize mean squared nominal logit errors plus their measured variance,
    enforcing an exact first decision when the recurrent state is absent.
    For one unit w, the maximum of (a' D w)^2 over ||a||<=1 equals
    w' D' D w. Robust mode sums that bound over visits and hidden units.
    """
    if replicas < 1 or len(sensors) != len(desired):
        raise ValueError("Expected observations with measured deviations")
    return equality_fit(
        sensors[:1],
        desired[:1],
        sensors.T @ sensors + (scatter if robust else scatter / replicas),
        sensors.T @ desired,
        1e-5,
    )


def fit_context(
    z,
    data,
    idx,
    scale,
    targets,
    width,
    random,
    encoded,
    *,
    whiten=False,
    lagged=False,
    paired_smoothing=False,
    residual_forecast=False,
    robust_forecast=False,
):
    """Learn a body-state code invariant to measured deviations within each visit."""
    projection = phase = None
    if (lagged or whiten) and (not encoded or z.shape[1] != len(idx)):
        raise ValueError("Observation transforms need an encoded body state")
    if lagged:
        z = np.column_stack((z, z[np.maximum(np.arange(len(z)) - 1, 0)]))
    inputs = z
    if encoded:
        # A smooth nonlinear first layer separates nearby visits to similar
        # poses, without a clock, recurrence or access to any saved examples.
        projection = random.normal(size=(z.shape[1], 4 * width))
        if whiten:
            filt = noise_filter(data["raw"], idx, scale)
            projection = np.vstack(
                [filt @ p for p in np.split(projection, 1 + int(lagged))]
            )
        if lagged:
            projection /= np.sqrt(2)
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
        if lagged:
            past = np.maximum(np.arange(start, min(len(z), start + chunk)) - 1, 0)
            previous = data["raw"][past][:, :, idx].astype(float) / scale
            changes = np.concatenate((changes, previous), axis=-1)
        elif z.shape[1] > len(idx):
            changes = np.pad(changes, ((0, 0), (0, 0), (0, z.shape[1] - len(idx))))
        if encoded:
            changes = np.cos((z[sl, None, :] + changes) @ projection + phase)
            changes -= inputs[sl, None, :]
        diffs = np.pad(changes.reshape(-1, inputs.shape[1]), ((0, 0), (1, 0)))
        scatter += diffs.T @ diffs
    if paired_smoothing:
        if not encoded or lagged or len(z) % 2:
            raise ValueError("Expected two aligned motion sets")
        size = len(z) // 2
        if not np.array_equal(targets[:size], targets[size:]):
            raise ValueError("Paired features must share their context")
        # Penalize changes along segments in feature space. These extra
        # points are never used as poses, actions, or training rollouts.
        segment = np.linspace(0, 1, 17)[1:-1, None, None]
        near = z[None, :size] + segment * (z[size:] - z[:size])[None]
        nonlinear = np.cos(near @ projection + phase)
        differences = np.diff(nonlinear, axis=0).reshape(-1, inputs.shape[1])
        scatter[1:, 1:] += differences.T @ differences
    if residual_forecast:
        if paired_smoothing or not encoded:
            raise ValueError("Need one complete sequence of encoded movements")
        W = sensory_fit(sensors, targets * 11.0, scatter, count, robust=robust_forecast)
        return np.tanh(targets * 11.0), W, projection, phase
    # A depth-independent encoder sees exactly the same initial observation
    # in both examples. Repeated equality constraints would be singular.
    _, unique, inverse = np.unique(z, axis=0, return_index=True, return_inverse=True)
    if len(unique) != len(z):
        if not np.array_equal(targets[unique][inverse.reshape(-1)], targets):
            raise ValueError("An identical body state needs different hidden states")
        unique.sort()
    else:
        unique = slice(None)
    W = equality_fit(sensors[unique], targets[unique] * 11.0, scatter, None, 1.0e-5)
    h = np.tanh(sensors @ W)
    return h, W, projection, phase


def train_response(
    m,
    data,
    gains,
    width,
    seed,
    correct=True,
    encoded=False,
    joint_code=False,
    whiten=False,
    lagged=False,
    predictive=False,
    residual_forecast=False,
    robust_forecast=False,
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
    h, W, projection, phase = fit_context(
        z,
        data,
        idx,
        scale,
        targets,
        width,
        random,
        encoded,
        whiten=whiten,
        lagged=lagged,
        residual_forecast=residual_forecast,
        robust_forecast=robust_forecast,
    )
    measured = None
    if residual_forecast:
        if not predictive:
            raise ValueError("A residual forecast requires prediction")
        states = (
            np.column_stack((z, z[np.maximum(np.arange(len(z)) - 1, 0)]))
            if lagged
            else z
        )
        measured = np.cos(states @ projection + phase) @ W[1:] + W[0]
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
        forecast_fit(h, targets, measured=measured) if predictive else None,
    )
    observations = torch.from_numpy(data["obs"])
    preceding = torch.cat((observations[:1], observations[:-1])) if lagged else None
    if predictive:
        with torch.no_grad():
            forward = net.controller()
            y = torch.stack([forward(s) for s in observations]).numpy()
        if np.max(np.abs(y - U)) > 1e-6:
            raise ValueError("Recurrent readout differs from the supervised action")
    else:
        y = net(observations, preceding).detach().numpy()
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
def simulate(m, x, net, block, period, *, error=None, reps=1):
    if error is not None and error.shape != (period * reps, m.nu):
        raise ValueError("Expected one error for each physical command")
    disturbances = iter(error) if error is not None else None
    u = None
    forward = net.controller() if isinstance(net, ResponsiveMotor) else net

    def controller(d, state, t):
        nonlocal u
        if t % block == 0:
            obs = torch.from_numpy(state)
            u = forward(obs).double().numpy()
        if disturbances is not None:
            return (u + next(disturbances)).clip(0.0, 1.0)
        return u

    return evaluate({"initial": x, "period": period}, controller, reps, m)


def augment(data, cfg, path, use_encoder, use_transition):
    """Reuse actual student visits without copying its predictions as labels."""
    meta = json.loads((path / "config.json").read_text())
    if meta["source"] != cfg["actions"] or any(
        meta.get(k, False) != cfg.get(k, False)
        for k in ("initial", "mujoco", "block", "interior", "history", "probe")
    ):
        raise ValueError("Visit dataset does not match these physics branches")
    result = data.copy()
    with np.load(path / "branches.npz", allow_pickle=False) as visits:
        if use_encoder:
            result["raw"] = np.concatenate((data["raw"], visits["raw"]), axis=1)
        if use_transition:
            # Limit the leverage of a large excursion on a local slope. The
            # response of the cloned physical state is the regression target.
            sizes = np.linalg.norm(data["X"], axis=-1)
            radius = np.median(sizes[sizes > 0])
            raw = visits["X"]
            gain = radius / np.maximum(
                radius, np.linalg.norm(raw, axis=-1, keepdims=True)
            )
            result["X"] = np.concatenate((data["X"], gain * raw), axis=1)
            result["Y"] = np.concatenate((data["Y"], gain * visits["Y"]), axis=1)
    return result, meta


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
    visits=None,
    adapt_encoder=False,
    adapt_transition=False,
    whiten=False,
    lagged=False,
    predictive=False,
    residual_forecast=False,
    robust_forecast=False,
):
    cfg = json.loads((folder / "config.json").read_text())
    if (
        cfg["initial"] != hashlib.sha256(x.tobytes()).hexdigest()
        or cfg["mujoco"] != mj.__version__
    ):
        raise ValueError("Initial state or dynamics mismatch")
    with np.load(folder / "impulses.npz", allow_pickle=False) as f:
        data = dict(f)
    extra = {
        "adapt_encoder": adapt_encoder,
        "adapt_transition": adapt_transition,
        "whiten": whiten,
        "lagged": lagged,
        "predictive": predictive,
        "residual_forecast": residual_forecast,
        "robust_forecast": robust_forecast,
        "visit_steps": 0,
    }
    if robust_forecast and not residual_forecast:
        raise ValueError("Robust mode requires --residual-forecast")
    if residual_forecast and not predictive:
        raise ValueError("A residual forecast requires --predictive")
    if (whiten or lagged or predictive) and set(modes) - {"encoded", "encoded_flat"}:
        raise ValueError("Sensor options only apply to encoded policies")
    if visits:
        if set(modes) - {"encoded", "encoded_flat", "responsive", "gated"}:
            raise ValueError("Visit augmentation requires the response network")
        records = []
        for entry in visits:
            data, meta = augment(data, cfg, entry, adapt_encoder, adapt_transition)
            records.append(meta)
        extra.update(
            visit_steps=sum(meta["steps"] for meta in records),
            visitor=[meta["student"] for meta in records],
            visit_seed=[meta["seed"] for meta in records],
        )
    elif adapt_encoder or adapt_transition:
        raise ValueError("Collect student states before adaptation")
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
                whiten,
                lagged,
                predictive,
                residual_forecast,
                robust_forecast,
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
            "reps": cfg.get("reps", 1),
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
            **extra,
        }
        torch.save(ck, p / "policy.pt")
        policy, meta = MotorNet.load(p / "policy.pt")
        result = simulate(
            m, x, policy, meta["block"], meta["period"], reps=meta["reps"]
        )
        np.savez_compressed(p / "serial.npz", **result)
        series = cycles(m, result, cfg["goal"])
        trial = series[-1]
        if meta["reps"] > 1:
            (p / "reps.json").write_text(
                json.dumps(
                    series, ensure_ascii=False, indent=2, default=lambda a: a.item()
                )
            )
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
                **extra,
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
    learn.add_argument("--whiten", action="store_true")
    learn.add_argument("--lagged", action="store_true")
    learn.add_argument("--predictive", action="store_true")
    learn.add_argument("--residual-forecast", action="store_true")
    learn.add_argument("--robust-forecast", action="store_true")
    learn.add_argument("--visits", type=Path, nargs="+")
    learn.add_argument("--adapt-encoder", action="store_true")
    learn.add_argument("--adapt-transition", action="store_true")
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
