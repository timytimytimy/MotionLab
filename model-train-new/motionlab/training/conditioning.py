"""Train a shared muscle policy for a family of standing configurations.

The recurrent body encoder and the learned physical response are shared.
Conditioning changes the expected sensory input and the excitation logits.
There is no motion counter, per-subject controller, trajectory or nearest-neighbour
lookup at inference. Training examples are complete independently scored motions.
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from motionlab.data.feedback import augment, local_policy
from motionlab.body.anatomy import measurements
from motionlab.data.examples import admitted
from motionlab.models import (
    FamilyMotor,
    MotorNet,
    ResponsiveMotor,
    hinge_features,
    population_features,
    response_features,
)
from motionlab.body.physics import mj

__all__ = [
    "FamilyMotor",
    "MotorNet",
    "ResponsiveMotor",
    "admitted",
    "context_basis",
    "extend_conditions",
    "fit",
    "fit_responses",
    "hinge_features",
    "measurements",
    "population_features",
    "recurrent_update",
    "response_features",
]


def align(axes, gain, anchor):
    """Match signs and changes of basis; keep the learned physical derivative."""
    a, _, b = np.linalg.svd(axes.transpose(0, 2, 1) @ anchor, full_matrices=False)
    rotation = a @ b
    fitted = rotation.transpose(0, 2, 1) @ gain
    k = rotation.shape[-1]
    fitted[:, :, -k:] = fitted[:, :, -k:] @ rotation
    return axes @ rotation, fitted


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


@dataclass(frozen=True)
class FreshMotor:
    """In-memory fit from a freshly admitted nominal example, no deserialization."""
    body: ResponsiveMotor
    metadata: dict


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
    lengthscales=None,
    cutoff=1e-8,
):
    """First tuple is the verified source body. Fit conditional residuals jointly."""
    if len(examples) < 2:
        raise ValueError("Need at least two distinct conditions")
    if isinstance(weights, FreshMotor):
        body, cfg = weights.body, weights.metadata
    else:
        body, cfg = MotorNet.load(Path(weights))
    if not isinstance(body, ResponsiveMotor) or body.forecast is None or body.lagged:
        raise ValueError("Need the recurrent, physically trained donor")
    # Guided policies carry the same standing-state digest in the input manifest.
    initial = cfg.get("initial", cfg.get("inputs", {}).get("reset"))
    if (
        hashlib.sha256(examples[0][1][0].tobytes()).hexdigest() != initial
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
    if origin.numel()!=4 and lengthscales is None:
        raise ValueError("Extended body measurements need explicit metric scales")
    projection = torch.randn((len(origin), dim), generator=gen, dtype=torch.float64).to(
        device
    )
    # Multiple length scales allow both smooth global and local effects.
    if lengthscales is None:
        projection *= torch.logspace(-0.3, 1.25, dim, device=device, dtype=torch.float64)
    else:
        units=origin.new_tensor(lengthscales)
        if hinges or units.shape != origin.shape or not torch.isfinite(units).all() or (units <= 0).any():
            raise ValueError("Smooth body encoding needs matching positive metric scales")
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
    if not 0 < cutoff < 1:
        raise ValueError("Expected a relative truncation threshold in (0, 1)")
    encoder, context_inverse = context_basis(feat,cutoff=cutoff)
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
        "donor": None if isinstance(weights, FreshMotor) else hashlib.sha256(Path(weights).read_bytes()).hexdigest(),
    }
    if lengthscales is not None:
        meta["lengthscales"] = units.tolist()
    if cutoff != 1e-8:
        meta["cutoff"] = cutoff
    meta["probes"] = probes
    return net, meta


def recurrent_update(body, h, z, raw, *, logit_scale=11.0):
    """Fit the sensor and recurrent weights with measured nuisance directions.

    The sensory fit uses the actual nonlinear features after a deviation. Add
    the mean variance to each direction to also cover unmeasured perturbations.
    The prediction then fits the residual for each transition, never wrapping
    the last state back to the first one.
    """
    phi = torch.cos(z @ body.projection + body.phase)
    if not np.isfinite(logit_scale) or logit_scale <= 0:
        raise ValueError("Invalid recurrent target logit scale")
    desired = logit_scale * h.sign()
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
