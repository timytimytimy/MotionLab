"""Learn observation-dependent corrections to a common feedback model.

Only used during training. The saved network uses the normal FamilyMotor
forward function and has no access to a branch, a teacher, or an index.
"""

import torch
from torch import nn


class ResponseFit:
    def __init__(self, body, hidden, rank, ridge):
        self.body, self.hidden = body, hidden
        self.rank = rank
        self.ridge = ridge
        self.factors = []
        self.maps = []
        self.bases = []

    @torch.no_grad()
    def adjust(self, i, features, target, offset, mask):
        b = self.body
        nu = b.base.shape[1]
        h = self.hidden[i]
        anchor = (h @ b.axes).view(nu, -1)
        old = anchor.shape[1]
        gain = (h @ b.response).view(old, -1)
        other = len(features[0]) - nu
        base = h @ b.base

        def sensors(z, axes):
            return torch.cat([z[..., :other], z[..., other:] @ axes], -1)

        live = sensors(features, anchor)
        original = (base + offset + (live @ gain.T) @ anchor.T).clamp(0, 1)
        error = target - original
        # Learn the dominant residual muscle directions on live data, separate
        # from the basis and motor gains inferred on the original individual.
        _, _, v = torch.linalg.svd(error[mask], full_matrices=False)
        extra = nn.functional.pad(v[: self.rank].T, (0, max(0, self.rank - len(v))))
        axes = torch.cat([anchor, extra], 1)
        ix = self.centre
        signal = sensors(features, axes)
        origin = sensors(ix, axes)
        X = (signal - origin)[mask]
        Y = error[mask] @ extra
        gram = X @ X.T + self.ridge * torch.eye(len(X), dtype=X.dtype)
        delta = torch.linalg.solve(gram, Y).T @ X
        gain = torch.cat([nn.functional.pad(gain, (0, self.rank)), delta], 0)
        bias = base - (origin @ delta.T) @ extra.T
        self.factors.append(axes.flatten())
        self.maps.append(gain.flatten())
        self.bases.append(bias)
        return (bias + offset + (signal @ gain.T) @ axes.T).clamp(0, 1)

    @torch.no_grad()
    def finish(self):
        inverse = torch.linalg.pinv(self.hidden, rtol=1e-11)
        for name, values in zip(
            ("axes", "response", "base"),
            (self.factors, self.maps, self.bases),
            strict=True,
        ):
            setattr(self.body, name, nn.Parameter(inverse @ torch.stack(values)))


@torch.no_grad()
def stabilize(net, observed, hidden, variation, activation=9.0):
    """Estimate current sensory reliability from off-centre student rollouts.

    Regress the logits on the full distribution of measured deviations and
    train the forecast to supply the part that current signals cannot resolve.
    This changes no physical initial state, control interval or body limit.
    """
    b = net.body
    target = hidden.sign() * activation
    z = torch.cos(observed @ b.projection + b.phase)
    scatter = z.new_zeros((z.shape[1], z.shape[1]))
    for i, visits in enumerate(variation):
        error = torch.cos((observed[i] + visits) @ b.projection + b.phase) - z[i]
        scatter += error.T @ error
    centered = z - z[:1]
    gram = centered.T @ centered + scatter
    gram.diagonal().add_(scatter.diagonal().mean() + 1e-5)
    w = torch.linalg.solve(gram, centered.T @ (target - target[:1]))
    logits = centered @ w + target[:1]
    b.encoder.copy_(w)
    b.bias.copy_(target[0] - z[0] @ w)
    stable = target.tanh()
    b.forecast.copy_(
        torch.linalg.pinv(stable[:-1], rtol=1e-11) @ (2 * target[1:] - logits[1:])
    )
    change = torch.linalg.pinv(stable, rtol=1e-11) @ hidden
    for layer in (b.base, b.axes, b.response, net.expected, net.nominal):
        layer.copy_(change @ layer)
    rank = net.encoder.shape[1]
    w = net.readout.view(rank, len(hidden[0]) + 1, -1)[:, 1:]
    w.copy_(change @ w)
