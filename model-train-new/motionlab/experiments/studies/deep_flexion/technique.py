"""Learn the distribution of different movement techniques in the training set.

A disjoint neural feature block per technique is selected *once* by a learned
linear classifier on the measured body and stance. Only the first layer depends
on the class. The recurrent network, excitation residual, sensor gain and
physical validation path are shared. No examples, names or phase enter rollout.
"""

import numpy as np
import torch
from torch import nn

from motionlab.body.physics import mj
from motionlab.body.foot_axis import toe_axis
from motionlab.models import FamilyMotor, hinge_features
from motionlab.models.initial_features import InitialFeatures

ARCH = "learned-technique-1"


class Choice(nn.Module):
    def __init__(
        self,
        centres,
        scales,
        logits,
        bias,
        knots,
        normalizer,
        projection=None,
        phase=None,
        intercept=None,
    ):
        super().__init__()
        self.register_buffer("centres", centres)
        self.register_buffer("scales", scales)
        self.register_buffer("logits", logits)
        self.register_buffer("bias", bias)
        self.register_buffer("knots", knots)
        self.register_buffer("normalizer", normalizer)
        self.register_buffer("projection", projection)
        self.register_buffer("phase", phase)
        self.register_buffer("intercept", intercept)

    def predict(self, x):
        z = x if self.intercept is None else x - self.intercept
        return (z @ self.logits + self.bias).argmax(-1)

    def forward(self, condition):
        x = condition.to(self.centres)
        which = self.predict(x)
        g = torch.nn.functional.one_hot(which, len(self.centres)).to(x)
        v = (x - self.centres[which]) / self.scales
        phi = hinge_features(v, self.knots)
        if self.projection is not None:
            # Joint effects can only come from variation in multiple factors.
            # Keep the main effects identifiable on single-factor examples.
            i, j = torch.triu_indices(v.shape[-1], v.shape[-1], 1, device=x.device)
            product = v[..., i] * v[..., j]
            strength = torch.linalg.vector_norm(product, dim=-1, keepdim=True)
            interaction = torch.cos(v @ self.projection + self.phase)
            phi = torch.cat((phi, strength * interaction), dim=-1)
        # Bias for each new technique. One common intercept lives in the donor.
        f = torch.cat((phi, (which[..., None] != 0).to(phi)), dim=-1)
        return (g[..., None] * f[..., None, :] / self.normalizer[:, None]).flatten(-2)

    @classmethod
    @torch.no_grad()
    def learn(cls, x, group, *, factorial=False):
        classes, counts = torch.unique(group, return_counts=True)
        if (
            len(x) != len(group)
            or x.ndim != 2
            or x.shape[1] != 4
            or len(classes) < 2
            or counts.min() < 2
            or not torch.equal(classes, torch.arange(len(classes)))
            or not torch.isfinite(x).all()
        ):
            raise ValueError("Expected several subjects per technique")
        mask = torch.nn.functional.one_hot(group, len(classes)).to(x)
        # Center first. A fixed body dimension has zero variance, so its
        # otherwise huge common bias can erase all useful digits of the scores.
        offset = x.mean(0)
        mean = (mask.T @ (x - offset)) / counts[:, None]
        diff = (x - offset) - mean[group]
        # Balanced within-class covariance and equal class priors (LDA).
        scatter = (diff.T / counts[group]) @ diff / len(classes)
        ridge = torch.diag((x.var(0) + torch.finfo(x.dtype).eps) * 1.0e-5)
        weight = torch.linalg.solve(scatter + ridge, mean.T)
        bias = -0.5 * (mean * weight.T).sum(-1)
        centres = torch.stack([x[torch.nonzero(group == g)[0, 0]] for g in classes])
        net = cls(
            centres,
            x.new_tensor([0.1, 0.02, 0.02, 0.02]),
            weight,
            bias,
            torch.linspace(-2.0, 2.0, 193, dtype=x.dtype),
            x.new_ones(len(classes)),
            intercept=offset,
        )
        if factorial:
            # Fit the bandwidth to the training data. The fixed feature map is
            # saved with the policy and requires no sample table at inference.
            gen = torch.Generator().manual_seed(7)
            bandwidth = ((x - centres[group]) / net.scales).square().mean(0).sqrt()
            bank = torch.randn(4, 512, generator=gen, dtype=x.dtype)
            net.projection = (
                bank / bandwidth.clamp_min(torch.finfo(x.dtype).eps)[:, None]
            )
            net.phase = 2 * torch.pi * torch.rand(512, generator=gen, dtype=x.dtype)
        if not torch.equal(net.predict(x), group):
            raise ValueError(
                "Training techniques cannot be separated from measured inputs"
            )
        d = net(x)
        for i in classes:
            block = d[group == i]
            if i == 0:
                block = block - block[0]
            norm = torch.linalg.matrix_norm(block, ord=2)
            if not torch.isfinite(norm) or norm <= 0:
                raise ValueError("Unobservable group")
            net.normalizer[i] = norm
        return net


def training_features(samples, sources, *, factorial=False):
    labels = list(dict.fromkeys(sources))
    codes = torch.tensor([labels.index(i) for i in sources], dtype=torch.long)
    physical = torch.as_tensor(
        np.stack([c for c, _, _ in samples]), dtype=torch.float64
    )
    gate = Choice.learn(physical, codes, factorial=factorial)
    transformed = gate(physical).numpy()
    group_samples = [
        (c, x, u) for c, (_, x, u) in zip(transformed, samples, strict=True)
    ]
    diffs = [
        s[1] - samples[sources.index(i)][1]
        for s, i in zip(samples, sources, strict=True)
    ]
    return (
        group_samples,
        np.ones(transformed.shape[-1]),
        gate,
        np.stack(diffs[1:], axis=1),
    )


class Technique(nn.Module):
    def __init__(self, net, gate, attributes=None):
        super().__init__()
        self.net = net
        self.gate = gate
        self.attributes = attributes

    @property
    def body(self):
        return self.net.body

    def features(self, condition):
        four = condition[..., : self.gate.centres.shape[1]]
        base = self.gate(four)
        if self.attributes is None:
            return base
        group = self.gate.predict(four.to(self.gate.centres))
        return torch.cat([base, self.attributes(condition, group)], -1)

    def encode(self, condition):
        code = self.net.encode(self.features(condition))
        if self.net.response_map is None:
            return code
        group = self.gate.predict(
            condition[..., : self.gate.centres.shape[1]].to(self.gate.centres)
        )
        indicator = torch.nn.functional.one_hot(group, len(self.gate.centres)).to(code)
        return torch.cat((code, indicator[..., 1:]), -1)

    def forward(self, *args, **kwargs):
        return self.net(*args, **kwargs)

    @torch.no_grad()
    def controller(self, condition):
        code = self.encode(torch.as_tensor(condition))
        last = None

        @torch.no_grad()
        def advance(state):
            nonlocal last
            action, last = self.net(state, code, last)
            return action

        return advance

    @classmethod
    def restore(cls, record):
        if record["architecture"] != ARCH or record["mujoco"] != mj.__version__:
            raise ValueError("Wrong model or physics version")
        gate = Choice(**record.pop("gate"))
        fields = record.pop("attributes", None)
        context = None if fields is None else InitialFeatures(**fields)
        return cls(FamilyMotor.from_state(record.pop("state")), gate, context), record


def measurements(actor, models, starts, c):
    if getattr(actor, "attributes", None) is None:
        return c
    foot = np.asarray(
        [toe_axis(m, x) for m, x in zip(models, starts, strict=True)]
    ).mean(1)
    return np.column_stack([c, foot, starts])
