"""Continuation utilities shared by archived studies."""

import copy

import numpy as np
import torch

from motionlab.body.physics import arms, basis, gains, mj, tangent
from motionlab.experiments.studies._shared.conditional import code
from motionlab.experiments.studies._shared.feedback import test
from motionlab.experiments.studies._shared.skill_model import DepthLayer, expand


class Candidate:
    """A batch of possible parameter updates of the latest feedback layer."""

    def __init__(self, prior, layer, start):
        self.prior = prior
        self.layer = layer
        self.start = start

    def decode(self, obs, c, w):
        return self.for_goal(obs, self.layer.high, w)

    def for_goal(self, obs, goal, w):
        cmd = torch.as_tensor(code(goal), dtype=obs.dtype, device=obs.device)
        local = self.layer.local(cmd)
        gate = local * self.layer.command_gain(local)
        return self.layer.combine(
            self.prior.act(obs, cmd), gate * self.layer.direction(obs, w)
        )

    @torch.no_grad()
    def apply(self, w):
        net = copy.deepcopy(self.prior)
        new = copy.deepcopy(self.layer)
        new.w.copy_(torch.as_tensor(w))
        net.extra.append(new)
        return net


def smooth_features(states, ids, scale, nqv, width):
    """Ridge-fit a few slow features to a policy's own observed motion.

    The Fourier functions shape a training projection only. Inference is a
    linear projection of the live state, with no time index or stored clip.
    A return through the same configuration can be distinguished by velocity
    and by lagged muscle activations. No muscle target enters this regression.
    """
    use = np.r_[ids, np.arange(nqv, states.shape[1])]
    dx = states[:, use] - states[0, use]
    units = np.r_[scale, np.maximum(0.12, dx[:, len(ids) :].std(axis=0))]
    a = dx / units
    phase = 2 * np.pi * np.linspace(0.0, 1.0, len(a))
    y = np.stack(
        [
            1 - np.cos((i // 2 + 1) * phase)
            if i % 2 == 0
            else np.sin((i // 2 + 1) * phase)
            for i in range(width)
        ],
        axis=1,
    )
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    gain = s / (s * s + 0.001 * s[0] ** 2 + 1.0e-8)
    w = vt.T @ (gain[:, None] * (u.T @ y))
    projected = a @ w
    w /= np.maximum(np.mean(projected**2, axis=0) ** 0.5, 0.15)
    embed = np.zeros((states.shape[1], width))
    embed[use] = w / units[:, None]
    return embed


def local_features(states, ids, scale, nqv, count):
    """Fit compact activity windows on a single unassisted movement.

    The only fitted objects are affine projections of proprioception. Neither
    states from the trajectory nor its sample index enter a deployed policy.
    """
    use = np.r_[ids, np.arange(nqv, states.shape[1])]
    units = np.r_[scale, np.maximum(0.12, states[:, nqv:].std(0))]
    a = (states[:, use] - states[0, use]) / units
    center = a.mean(0)
    u, s, vt = np.linalg.svd(a - center, full_matrices=False)
    t = np.linspace(0, 1, len(a))[:, None]
    distance = t * count - (np.arange(count) + 0.5)
    y = 2.0 * np.exp(-0.5 * (distance / 0.55) ** 2) - 0.72
    gain = s / (s * s + 0.00005 * s[0] ** 2 + 1.0e-8)
    w = vt.T @ (gain[:, None] * (u.T @ (y - y.mean(0))))
    shift = y.mean(0) - center @ w
    embed = np.zeros((states.shape[1], count))
    embed[use] = w / units[:, None]
    return embed, shift


def build(
    m,
    x,
    prior,
    start,
    goal,
    width=5,
    nsy=16,
    features="pca",
    self_modes=False,
    toes=False,
):
    # A bounded correction may taper past the highest trained command.
    # The taper is not an independently verified depth. Use the actual
    # next command when sampling candidates, as the deployed actor does.
    frontier = max([160.0, *(e.high for e in prior.extra)])
    if start != frontier:
        raise ValueError(
            "Start at the last trained command so training and inference agree"
        )
    ref = test(m, x, lambda o: prior.act(o, code(start)), 1)
    q = ref["states"][:-1]
    vaddr, qaddr = tangent(m)
    ids = np.r_[qaddr, vaddr + m.nq]
    a = q[:, ids] - q[0, ids]
    minscale = np.r_[
        np.full(3, 0.050),
        np.full(4, 0.13),
        np.full(len(qaddr) - 7, 0.12),
        np.full(len(vaddr), 0.35),
    ]
    scale = np.maximum(a.std(0), minscale)
    shift = None
    if features == "local":
        embed, shift = local_features(q, ids, scale, m.nq + m.nv, width + 1)
    elif features == "smooth":
        embed = smooth_features(q, ids, scale, m.nq + m.nv, width)
    else:
        _, s, v = np.linalg.svd(a / scale, full_matrices=False)
        embed = np.zeros((m.nq + m.nv, width))
        embed[ids] = (v[:width] / s[:width, None] * len(q) ** 0.5).T / scale[:, None]
    d = mj.MjData(m)
    mats = []
    for state in q[::10]:
        d.qpos[:] = state[: m.nq]
        mj.mj_forward(m, d)
        mats.append(arms(m, d, basis(m, d))[:, 6:] * gains(m, d)[:, None])
    mt = np.mean(mats, 0)
    sy = np.column_stack(
        [
            mt[:, 17:23] + mt[:, 24:30],
            mt[:, 0],
            mt[:, 3] + mt[:, 10],
            mt[:, 4] + mt[:, 11],
            mt[:, 5] + mt[:, 12],
            mt[:, 6] + mt[:, 13],
            mt[:, 17:22] - mt[:, 24:29],
            mt[:, 1:3],
            mt[:, 4] - mt[:, 11],
            mt[:, 6] - mt[:, 13],
        ]
    )
    if toes:
        if nsy != 16 or self_modes:
            raise ValueError("Compare equal-size mechanical bases")
        # Offer one shared forefoot direction in place of ankle asymmetry.
        # This is a learned direction of excitation, never an imposed moment.
        sy[:, 15] = mt[:, 23] + mt[:, 30]
    sy = np.linalg.qr(sy)[0][:, :nsy]
    if self_modes:
        if not 12 <= nsy <= 17:
            raise ValueError(
                "Use the 11 shared mechanical directions and 1–6 learned ones"
            )
        sy = expand(ref, torch.from_numpy(sy[:, :11])).numpy()[:, :nsy]
    previous = max([goal - 20, *(e.low for e in prior.extra if e.high == goal)])
    layer = DepthLayer(
        *[torch.tensor(p, dtype=torch.float32) for p in (x[: len(embed)], embed, sy)],
        start if goal > start else previous,
        goal,
        localized=shift is not None,
    )
    if shift is not None:
        layer.shift.copy_(torch.as_tensor(shift))
    return Candidate(prior, layer, start)


def training_path(r):
    """Keep derivatives continuous at a task miss, never beyond lost contact.

    Only the loss sees this depth. Summary, curriculum advancement and serial
    verification retain the original first-violation censoring.
    """
    f = r["loads"]
    bad = (f[:, :, :, :2].min((2, 3)) <= 0) | (f[:, :, :, 2].max(2) >= 1)
    z = np.where(np.maximum.accumulate(bad, axis=0), 0, r["metrics"][:, :, 2])
    return z.max(0, keepdims=True), bad.any(0)


def basis_probes(rng, shape, separate):
    """Vary one learned state feature at a time, or the full layer jointly."""
    h, n = shape
    if separate:
        pieces = np.linalg.qr(rng.normal(size=(h, n, n)))[0]
        return (pieces[:, :, None, :] * np.eye(h)[:, None, :, None]).reshape(
            h * n, h * n
        )
    return np.linalg.qr(rng.normal(size=(h * n, h * n)))[0]
