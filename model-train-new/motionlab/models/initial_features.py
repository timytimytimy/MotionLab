"""Static context from measured attributes and an episode's first observation."""

import torch
from torch import nn


class InitialFeatures(nn.Module):
    """Shared smooth expansion plus observed starting posture. No example table."""

    def __init__(self, anchors, units, projection, sensor_scale):
        super().__init__()
        for name, value in dict(
            anchors=anchors,
            units=units,
            projection=projection,
            sensor_scale=sensor_scale,
        ).items():
            self.register_buffer(name, value)

    def forward(self, values, group):
        if values.shape[-1] != self.anchors.shape[-1]:
            raise ValueError("Missing initial measurements")
        z = (values.to(self.anchors) - self.anchors[group]) / self.units
        n = len(self.projection)
        x = z[..., :n]
        y = x @ self.projection
        basis = [
            torch.ones_like(x[..., :1]),
            x,
            (x[..., None, :] * x[..., None]).flatten(-2),
            torch.sin(y) * 0.04,
            (torch.cos(y) - 1.0) * 0.04,
        ]
        if z.shape[-1] > n:
            basis.append(z[..., n:] * self.sensor_scale)
        phi = torch.cat(basis, -1)
        assigned = torch.nn.functional.one_hot(group, len(self.anchors)).to(phi)
        return (assigned[..., None] * phi[..., None, :]).flatten(-2)
