"""Training-only conditional Gaussian exploration, with a state-only action mean."""

import math

import numpy as np
import torch
from lifters_direct import Direct


def directions(files, names, lineage):
    """Orthogonal action coordinates from verified *training* demonstrations."""
    from lifters_corpus import admit
    from web_ppo import fingerprint

    permitted = {entry["sha"] for entry in lineage if not entry.get("recovery")}
    if not files:
        raise ValueError("training trajectories required for synergy exploration")
    actions = []
    for file in files:
        key = fingerprint(file)
        if key not in permitted:
            raise ValueError("duplicate or outside student training set")
        permitted.remove(key)
        with np.load(file) as z:
            _, _, correction = admit(z, names)
            if correction:
                raise ValueError("expected nominal demonstration")
            actions.append(torch.as_tensor(z["u"], dtype=torch.double))
    u = torch.cat(actions)
    return torch.linalg.svd(u - u.mean(0), full_matrices=False).Vh[:12].contiguous()


def axis_scale(width, rank):
    # 25% isotropic variance + 75% in the empirical subspace. Trace stays fixed.
    if not 0 < rank <= width:
        raise ValueError("rank")
    scale = torch.full((width,), 0.5, dtype=torch.double)
    scale[:rank] = math.sqrt(0.25 + 0.75 * width / rank)
    return scale


def conditional(mean, previous_mean, previous_sample, scale, rho):
    """Given observed action history, AR(1) innovations are independent."""
    loc = mean + rho * (previous_sample - previous_mean)
    return torch.distributions.Normal(loc, scale * torch.sqrt(1 - rho.square()))


class Exploring(Direct):
    """Keep the standard Direct checkpoint. No previous action needed at test time."""

    def __init__(self, state, mode, sigma, basis=None):
        super().__init__(state, 0.001)
        if mode not in ("B", "C", "D") or not 0 < sigma < 1:
            raise ValueError("invalid exploration")
        self.rho = 0.9 if mode in ("C", "D") else 0.0
        axes = None
        scale = torch.ones(438, dtype=torch.double)
        if mode == "D":
            if basis is None or basis.shape != (12, 438):
                raise ValueError("expected 12 synergy directions")
            axes = torch.linalg.qr(basis.T, mode="complete").Q
            scale = axis_scale(438, 12)
        self.register_buffer("axes", axes, persistent=False)
        self.register_buffer("innovation", sigma * scale, persistent=False)

    def encode_history(self, x, history):
        if history is None:
            return torch.cat([x, x, x.new_zeros(len(x), 439)], 1)
        prev, action = history
        return torch.cat([x, prev, action, x.new_full((len(x), 1), self.rho)], 1)

    def decode_action(self, latent):
        return latent if self.axes is None else latent @ self.axes.T

    def forward(self, x):
        if x.shape[1] == 2692:
            return super().forward(x)
        now, prev, action, rho = x.split([2692, 2692, 438, 1], 1)
        mean, _, value = self.parameters_for_action(now)
        # Recompute the previous mean under the *candidate* parameters too.
        old = self.parameters_for_action(prev)[0] if self.rho else mean
        if self.axes is not None:
            mean, old = mean @ self.axes, old @ self.axes
        return conditional(
            mean, old, action, self.innovation * self.log_shift.exp(), rho
        ), value
