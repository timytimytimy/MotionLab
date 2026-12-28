"""Train a shared muscle policy for a family of standing configurations.

The recurrent body encoder and the learned physical response are shared.
Conditioning changes the expected sensory input and the excitation logits.
There is no motion counter, per-subject controller, trajectory or nearest-neighbour
lookup at inference. Training examples are complete independently scored motions.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from deep_audit import cycles
from deep_commands import align
from deep_feedback import MotorNet, ResponsiveMotor, augment, local_policy
from physics import mj, project


def measurements(m, initial):
    """Heel separation and neutral segment dimensions, measured in metres."""
    d = mj.MjData(m)
    project(m, d)

    def distance(a, b):
        return np.linalg.norm(d.body(a).xpos - d.body(b).xpos)

    parts = [
        np.mean([distance(a + "_" + s, b + "_" + s) for s in "rl"])
        for a, b in (("femur", "tibia"), ("tibia", "talus"))
    ]
    span = d.body("lumbar1").xpos[2] - d.body("sacrum").xpos[2]
    d.qpos[:] = initial[: m.nq]
    mj.mj_kinematics(m, d)
    width = d.body("calcn_l").xpos[1] - d.body("calcn_r").xpos[1]
    return np.array([width, *parts, span])


def admitted(m, run, goal, block):
    period = int(run["period"])
    if (
        not all(np.isfinite(a).all() for a in run.values())
        or period <= 50
        or run["u"].shape != (period, m.nu)
        or len(run["states"]) != period + 1
        or len(run["metrics"]) != period
        or np.min(run["u"]) < 0
        or np.max(run["u"]) > 1
    ):
        raise ValueError("Expected one complete muscle rollout")
    (row,) = cycles(m, run, goal)
    if not row["pass"] or not row["hips_below_knees"]:
        raise ValueError("Failed demonstrations are never excitation labels")
    steps = np.arange(0, period, block)
    sequence = run["u"][steps]
    if not np.array_equal(np.repeat(sequence, block, axis=0)[:period], run["u"]):
        raise ValueError("Changing excitation inside a decision interval")
    return (measurements(m, run["states"][0]), run["states"][steps], sequence)


def hinge_features(x, knots):
    """ReLU regression features with cross terms for segment/stance interactions."""
    active = ((x[..., :, None] - knots).relu() - (-knots).relu()).flatten(-2)
    cross = (active[..., None] * x[..., None, :]).flatten(-2)
    return torch.cat([x, active, cross], dim=-1)


def population_features(x, projection, phase, knots=None):
    """One common feature map. Exactly zero at the donor."""
    if knots is not None:
        base = hinge_features(x, knots)
        if not phase.numel():
            return base
        # A grid of per-axis hinges can alias several stance/shape combinations.
        # Joint projections supply the missing interactions. Legacy hinge
        # checkpoints have an empty phase and retain the original path.
        return torch.cat(
            (base, 0.05 * (torch.sin(x @ projection + phase) - torch.sin(phase))), -1
        )
    return torch.cat((x, torch.sin(x @ projection + phase) - torch.sin(phase)), -1)


def response_features(x, knots):
    if knots is not None:
        return hinge_features(x, knots)
    return torch.cat([x.relu(), (-x).relu()], dim=-1)


class FamilyMotor(nn.Module):
    def __init__(
        self,
        body,
        origin,
        units,
        projection,
        phase,
        encoder,
        readout,
        expected=None,
        nominal=None,
        response_context=None,
        response_map=None,
        knots=None,
        feedback_knots=None,
    ):
        super().__init__()
        self.body = body
        self.register_buffer("knots", knots)
        self.register_buffer("feedback_knots", feedback_knots)
        for name, val in (("origin", origin), ("units", units)):
            self.register_buffer(name, val)
        for name, val in (
            ("projection", projection),
            ("phase", phase),
            ("encoder", encoder),
            ("readout", readout),
        ):
            self.register_parameter(name, nn.Parameter(val))
        for name, val in (
            ("expected", expected),
            ("nominal", nominal),
            ("response_context", response_context),
            ("response_map", response_map),
        ):
            self.register_parameter(name, None if val is None else nn.Parameter(val))

    def encode(self, condition):
        x = (condition.to(self.origin) - self.origin) / self.units
        latent = (
            population_features(x, self.projection, self.phase, self.knots)
            @ self.encoder
        )
        if self.response_context is not None:
            factors = response_features(x, self.feedback_knots) @ self.response_context
            latent = torch.cat([latent, factors], dim=-1)
        return latent

    def respond(self, h, error, nominal, factors):
        """Decode learned sensory response factors into current muscle excitations."""
        body = self.body
        mixed = (factors[..., None] * h[..., None, :]).flatten(-2)
        extra = mixed @ self.response_map
        a, k = body.axes.shape[1], body.response.shape[1]
        delta_axes, delta_gain = extra.split((a, k), -1)
        n = body.base.shape[1]
        axes = (h @ body.axes + delta_axes).reshape(*h.shape[:-1], n, -1)
        drive = (error[..., -n:, None] * axes).sum(-2)
        sensor = torch.cat([error[..., :-n], drive], -1)
        gain = (h @ body.response + delta_gain).reshape(
            *h.shape[:-1], drive.shape[-1], sensor.shape[-1]
        )
        correction = (gain * sensor[..., None, :]).sum(-1)
        action = (nominal + (axes * correction[..., None, :]).sum(-1)).clamp(0, 1)
        return action, axes

    def forward(self, state, latent, memory=None, *, feedback=True, details=False):
        """One batched neural decision. Memory is cleared only at a new episode."""
        body = self.body
        z = (state[..., body.indices].to(body.center) - body.center) / body.scale
        start = torch.ones_like(z[..., :1])
        last = (
            memory
            if memory is not None
            else start.new_zeros((*z.shape[:-1], body.base.shape[0]))
        )
        prior = torch.cat([start, last], -1)
        rank = self.encoder.shape[1]
        cross = (latent[..., :rank, None] * prior[..., None, :]).flatten(-2)
        output = cross @ self.readout
        shift, offset = output.split((z.shape[-1], body.base.shape[-1]), -1)
        observed = z - shift
        h = body.hidden(observed, memory)
        if not feedback:
            if self.nominal is None:
                raise ValueError("Need a fitted nominal readout for the ablation")
            action = (h @ self.nominal + offset).clamp(0, 1)
        elif self.response_map is None:
            action = body.readout(observed, h, offset=offset)
        else:
            err = observed - h @ self.expected
            nominal = h @ self.nominal + offset
            action, axes = self.respond(h, err, nominal, latent[..., rank:])
            if details == "response":
                return action, h, err, nominal
        if details:
            if not feedback or self.expected is None or self.nominal is None:
                raise ValueError("A fitted neural feedback policy is required")
            if self.response_map is None:
                axes = (h @ body.axes).reshape(*h.shape[:-1], action.shape[-1], -1)
            nominal = h @ self.nominal + offset
            component = ((action - nominal)[..., None] * axes).sum(-2)
            error = observed - h @ self.expected
            return action, h, axes, component, error
        return action, h

    @torch.no_grad()
    def controller(self, condition, *, feedback=True):
        latent = self.encode(torch.as_tensor(condition))
        previous = None

        def advance(x):
            nonlocal previous
            u, previous = self(x, latent, previous, feedback=feedback)
            return u

        return advance

    @classmethod
    def load(cls, path, device="cpu"):
        record = torch.load(path, map_location=device, weights_only=True)
        if (
            record["architecture"] != "conditional-muscle-v1"
            or record["mujoco"] != mj.__version__
        ):
            raise ValueError("Incompatible policy or physics version")
        return cls.from_state(record.pop("state")), record

    @classmethod
    def from_state(cls, weights):
        body = ResponsiveMotor(
            **{k[5:]: v for k, v in weights.items() if k.startswith("body.")}
        )
        net = cls(
            body, **{k: v for k, v in weights.items() if not k.startswith("body.")}
        )
        return net


def context_basis(features, *, cutoff=1e-8):
    """Factor a common least squares projection, retaining identifiable directions."""
    u, s, vh = torch.linalg.svd(features, full_matrices=False)
    keep = s > cutoff * s[0]
    if not keep.any():
        raise ValueError("No identifiable variation")
    return vh[keep].T, (u[:, keep] / s[keep]).T


@torch.no_grad()
def extend_conditions(model, protected, memory, examples):
    """Learn new condition directions without re-fitting the original responses.

    Project new features off the span of the original conditions, then fit
    residual sensory offsets and excitations against recurrent features.
    Neither a demonstration nor a time index is available to the policy.
    The caller validates that every source passed the physical task.
    """
    if not examples or model.nominal is None or model.expected is None:
        raise ValueError("Expected new examples and the full conditional student")
    net = model
    body = net.body
    protected = torch.as_tensor(
        protected, device=net.origin.device, dtype=net.origin.dtype
    )
    memory = memory.to(net.origin)
    conditions, states, actions = [
        torch.as_tensor(np.stack(x), device=net.origin.device, dtype=net.origin.dtype)
        for x in zip(*examples, strict=True)
    ]
    if (
        states.shape[1] != len(memory)
        or memory.shape[1] != net.expected.shape[0]
        or len(actions) != len(conditions)
        or not torch.isfinite(actions).all()
        or not ((actions >= 0) & (actions <= 1)).all()
    ):
        raise ValueError("Invalid trajectory lengths or excitations")

    def features(c):
        return population_features(
            (c - net.origin) / net.units, net.projection, net.phase, net.knots
        )

    if len(torch.unique(torch.cat([protected, conditions]).float(), dim=0)) != (
        len(protected) + len(conditions)
    ):
        raise ValueError("Duplicate inputs at policy precision")

    def factor():
        old, new = features(protected), features(conditions)
        span, _ = context_basis(old, cutoff=1e-7)
        free = new - (new @ span) @ span.T
        directions, inverse = context_basis(free)
        return old, new, directions, inverse

    old, new, directions, inverse = factor()
    if (
        directions.shape[1] != len(new)
        and net.knots is not None
        and not net.phase.numel()
    ):
        # Keep every label and original encoder column. The new basis is
        # independent of the targets and available during inference too.
        width = max(512, 2 * (len(conditions) + len(protected)))
        gen = torch.Generator().manual_seed(7)
        projection = 3.0 * torch.randn(
            (len(net.origin), width), generator=gen, dtype=torch.float64
        )
        phase = 2 * torch.pi * torch.rand(width, generator=gen, dtype=torch.float64)
        net.projection = nn.Parameter(projection.to(net.origin))
        net.phase = nn.Parameter(phase.to(net.origin))
        net.encoder = nn.Parameter(
            torch.nn.functional.pad(net.encoder, (0, 0, 0, width))
        )
        old, new, directions, inverse = factor()
    if directions.shape[1] != len(new) or (old @ directions).abs().max() > 1e-6:
        raise ValueError("New inputs are duplicated or indistinguishable from anchors")
    previous = torch.cat([torch.zeros_like(memory[:1]), memory[:-1]])
    design = torch.cat([torch.ones_like(memory[:, :1]), previous], -1)
    base = net.readout.view(net.encoder.shape[1], len(design[0]), -1)
    offsets = (new @ net.encoder) @ (design @ base).flatten(1)
    normalized = (states[..., body.indices] - body.center) / body.scale
    target = torch.cat(
        [normalized - memory @ net.expected, actions - memory @ net.nominal], -1
    )
    extra = inverse @ (target.flatten(1) - offsets)
    weight = torch.linalg.pinv(design, rtol=1e-10) @ extra.view(-1, *target.shape[1:])
    predicted = (new @ directions) @ (design @ weight).flatten(1)
    error = (predicted + offsets - target.flatten(1)).abs().max()
    if not torch.isfinite(error) or error > 1e-5:
        raise ValueError("Supervised fit could not reproduce the new targets")
    net.encoder = nn.Parameter(torch.cat([net.encoder, directions], dim=1))
    net.readout = nn.Parameter(torch.cat([net.readout, weight.flatten(0, 1)], dim=0))
    return float(error)


@torch.no_grad()
def fit(
    weights,
    examples,
    *,
    device="cpu",
    seed=7,
    dim=96,
    impulses=None,
    adapt_memory=False,
    adapt_response=False,
    hinges=False,
    response_hinges=False,
):
    """First tuple is the verified source body. Fit conditional residuals jointly."""
    if len(examples) < 2:
        raise ValueError("Need at least two distinct conditions")
    body, cfg = MotorNet.load(Path(weights))
    if not isinstance(body, ResponsiveMotor) or body.forecast is None or body.lagged:
        raise ValueError("Need the recurrent, physically trained donor")
    if (
        hashlib.sha256(examples[0][1][0].tobytes()).hexdigest() != cfg["initial"]
        or cfg.get("reps", 1) != 1
    ):
        raise ValueError("Donor initial state mismatch")
    body = body.to(device=device, dtype=torch.float64).eval()
    conditions, states, actions = [
        torch.as_tensor(np.stack(x), device=device, dtype=torch.float64)
        for x in zip(*examples, strict=True)
    ]
    if (
        len(torch.unique(conditions, dim=0)) != len(conditions)
        or len(states[0]) != (cfg["period"] + cfg["block"] - 1) // cfg["block"]
    ):
        raise ValueError("Need distinct conditions and a common action interval")
    origin = conditions[0]
    units = origin.new_tensor([0.1, 0.02, 0.02, 0.02])
    gen = torch.Generator().manual_seed(seed)
    projection = torch.randn((len(units), dim), generator=gen, dtype=torch.float64).to(
        device
    )
    # Multiple length scales allow both smooth global and local effects.
    projection *= torch.logspace(-0.3, 1.25, dim, device=device, dtype=torch.float64)
    phase = (torch.rand(dim, generator=gen, dtype=torch.float64) * torch.pi * 2).to(
        device
    )
    grid = torch.linspace(-2.0, 2.0, 2 * dim + 1, device=device, dtype=conditions.dtype)
    if hinges:
        projection, phase = projection[:, :0].clone(), phase[:0].clone()
    knots = grid if hinges else None
    feat = population_features(
        (conditions[1:] - origin) / units, projection, phase, knots
    )
    encoder, context_inverse = context_basis(feat)
    hidden = None
    prev = []
    codes = []
    predicted = []
    for state in states[0]:
        z, h = body.observe(state, memory=hidden)
        codes.append(h)
        prev.append(torch.zeros_like(h) if hidden is None else hidden)
        hidden = h
        predicted.append(body.readout(z, h))
    if (torch.stack(predicted) - actions[0]).abs().max() > 1e-5:
        raise ValueError("Source is not a rollout of this donor")
    past = torch.stack(prev)
    basis = torch.cat([torch.ones_like(past[:, :1]), past], dim=1)
    state_change = (
        states[1:, :, body.indices] - states[0, :, body.indices]
    ) / body.scale
    target = torch.cat((state_change, actions[1:] - actions[0]), -1)
    reduced = context_inverse @ target.flatten(1)
    reduced = reduced.reshape(-1, *target.shape[1:])
    readout = torch.linalg.pinv(basis, rtol=1e-10) @ reduced
    pred = (feat @ encoder @ (basis @ readout).flatten(1)).reshape_as(target)
    h = torch.stack(codes)
    inverse = torch.linalg.pinv(h, rtol=1e-10)
    expected = inverse @ ((states[0, :, body.indices] - body.center) / body.scale)
    nominal = inverse @ actions[0]
    net = FamilyMotor(
        body,
        origin,
        units,
        projection,
        phase,
        encoder,
        readout.flatten(0, 1),
        expected,
        nominal,
        knots=knots,
        feedback_knots=grid if response_hinges else None,
    )
    probes = {}
    if not impulses and (adapt_memory or adapt_response):
        raise ValueError("Student visits are required for adaptation")
    if impulses:
        probes = fit_responses(
            net,
            h,
            inverse,
            conditions,
            examples,
            impulses,
            cfg,
            adapt_memory,
            adapt_response,
        )
    meta = {
        "architecture": "conditional-muscle-v1",
        "mujoco": mj.__version__,
        "goal": cfg["goal"],
        "period": cfg["period"],
        "block": cfg["block"],
        "seed": seed,
        "adapt_memory": adapt_memory,
        "adapt_response": adapt_response,
        "hinges": hinges,
        "response_hinges": response_hinges,
        "rank": encoder.shape[1],
        "condition_count": len(conditions),
        "fit_max": (pred - target).abs().max().item(),
        "donor": hashlib.sha256(Path(weights).read_bytes()).hexdigest(),
    }
    meta["probes"] = probes
    return net, meta


def recurrent_update(body, h, z, raw):
    """Fit the sensor and recurrent weights with measured nuisance directions.

    The sensory fit uses the actual nonlinear features after a deviation. Add
    the mean variance to each direction to also cover unmeasured perturbations.
    The prediction then fits the residual for each transition, never wrapping
    the last state back to the first one.
    """
    phi = torch.cos(z @ body.projection + body.phase)
    desired = 11.0 * h.sign()
    design = phi - phi[:1]
    scatter = phi.new_zeros((phi.shape[1], phi.shape[1]))
    for batch in raw:
        for first in range(0, len(z), 16):
            block = slice(first, first + 16)
            delta = torch.as_tensor(batch[block], device=z.device, dtype=z.dtype)
            obs = z[block, None] + delta[..., body.indices] / body.scale
            diff = (
                torch.cos(obs @ body.projection + body.phase) - phi[block, None]
            ).flatten(0, 1)
            scatter.addmm_(diff.T, diff)
    penalty = scatter.diagonal().mean() + 1e-5
    weight = torch.linalg.solve(
        design.T @ design
        + scatter
        + torch.eye(len(scatter), device=z.device, dtype=z.dtype) * penalty,
        design.T @ (desired - desired[:1]),
    )
    bias = desired[0] - phi[0] @ weight
    measured = phi @ weight + bias
    prediction = torch.linalg.pinv(h[:-1], rtol=1e-10) @ (
        2 * desired[1:] - measured[1:]
    )
    body.encoder.copy_(weight)
    body.bias.copy_(bias)
    body.forecast.copy_(prediction)


def fit_responses(
    net,
    h,
    inverse,
    conditions,
    examples,
    impulses,
    cfg,
    adapt_memory=False,
    adapt_response=False,
):
    """Regress shared feedback factors on measured responses to muscle probes."""
    source = net.body
    anchor = (h @ source.axes).reshape(len(h), source.base.shape[1], -1)
    base_gain = h @ source.response
    changes, descriptors, probes, raw = [], [], {}, []
    for i, folder in impulses.items():
        if not 0 < i < len(examples):
            raise ValueError("Expected a non-donor training condition")
        meta = json.loads((folder / "config.json").read_text())
        _, states, actions = examples[i]
        tape = np.repeat(actions, cfg["block"], axis=0)[: cfg["period"]]
        if (
            meta["initial"] != hashlib.sha256(states[0].tobytes()).hexdigest()
            or meta["actions"] != hashlib.sha256(tape.tobytes()).hexdigest()
            or not meta["interior"]
            or meta["block"] != cfg["block"]
            or meta["mujoco"] != mj.__version__
            or meta["reps"] != 1
        ):
            raise ValueError("Responses and physical example differ")
        with np.load(folder / "impulses.npz", allow_pickle=False) as f:
            data = {key: f[key] for key in ("X", "Y", "Z", "B")}
        visits = folder.parent / "visits"
        cost = meta["steps"]
        if adapt_response or adapt_memory:
            data, sample = augment(data, meta, visits, False, adapt_response)
            cost += sample["steps"]
            if adapt_memory:
                with np.load(visits / "branches.npz", allow_pickle=False) as vf:
                    raw.append(vf["raw"])
        axes, gain = align(data["Z"], local_policy(data), anchor.cpu().numpy())
        changes.append(
            torch.cat(
                [
                    (torch.as_tensor(axes).to(h) - anchor).flatten(1),
                    torch.as_tensor(gain).to(h).flatten(1) - base_gain,
                ],
                dim=-1,
            )
        )
        descriptors.append((conditions[i] - net.origin) / net.units)
        probes[str(i)] = cost
    if adapt_memory:
        recurrent_update(source, h, h @ net.expected, raw)
    x = torch.stack(descriptors)
    A, B = context_basis(response_features(x, net.feedback_knots))
    weights = B @ torch.stack(changes).flatten(1)
    net.response_context = nn.Parameter(A)
    net.response_map = nn.Parameter(
        (inverse @ weights.reshape(len(B), len(h), -1)).flatten(0, 1)
    )
    return probes
