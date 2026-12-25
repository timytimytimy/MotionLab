"""Analytic batched activation for the CPU 416 + 20 interface, not a learned predictor."""

import numpy as np
import torch
from excitation import integrate_activation
from torch import nn


class Activation(nn.Module):
    def __init__(self, live):
        super().__init__()
        self.names = tuple(live.names)
        self.method = "euler" if live.method == "euler" else "rk4"
        self.h = live.drive.base.h
        self.steps = live.drive.base.repeat
        if (
            len(set(self.names)) != 436
            or len(self.names) != 436
            or abs(self.h * self.steps - 0.01) > 1e-12
        ):
            raise ValueError("interface")
        laws = [a.getActivationModel() for a, _ in live.drive.parts]
        base = live.drive.base.params
        if base.shape != (416, 3) or np.any(base[:, 2] != 0):
            raise ValueError("smoothing requires other kernel")
        params = np.vstack(
            (
                base,
                [
                    [
                        a.get_activation_time_constant(),
                        a.get_deactivation_time_constant(),
                        a.get_minimum_activation(),
                    ]
                    for a in laws
                ],
            )
        )
        if (
            not np.isfinite(params).all()
            or np.any(params[:, :2] <= 0)
            or np.any((params[:, 2] < 0) | (params[:, 2] >= 1))
        ):
            raise ValueError("parameters")
        self.register_buffer("parameters_si", torch.tensor(params))

    @classmethod
    def from_cpu_trace(cls, params, names):
        # The local collector pins Euler to ten 1 ms steps.
        self = cls.__new__(cls)
        nn.Module.__init__(self)
        self.names = tuple(names)
        if (
            len(set(names)) != 436
            or len(names) != 436
            or params.shape != (436, 3)
            or not np.isfinite(params).all()
            or np.any(params[:, :2] <= 0)
            or np.any(params[:416, 2])
            or np.any((params[:, 2] < 0) | (params[:, 2] >= 1))
        ):
            raise ValueError("CPU layout")
        self.h = 0.001
        self.steps = 10
        self.method = "euler"
        self.register_buffer("parameters_si", torch.tensor(params))
        return self

    def forward(self, act, u):
        if (
            act.shape != u.shape
            or act.ndim != 2
            or act.shape[1] != 436
            or act.dtype != u.dtype
            or not act.is_floating_point()
        ):
            raise ValueError("activation shape")
        on, off, floor = self.parameters_si.to(act).unbind(-1)
        if not ((u >= 0) & (u <= 1) & (act >= floor) & (act <= 1)).all():
            raise ValueError("bounds")

        def rate(x):
            valid = x.clamp(min=floor, max=torch.ones_like(x))
            factor = 0.5 + 1.5 * valid
            delta = u - torch.cat([x[:, :416], valid[:, 416:]], dim=-1)
            return delta / torch.where(delta > 0, on * factor, off / factor)

        for _ in range(self.steps):
            act = integrate_activation(act, self.h, rate, self.method)
            act = torch.cat(
                [act[:, :416], torch.maximum(floor[416:], act[:, 416:])], dim=-1
            )
        if not ((act >= floor) & (act <= 1)).all():
            raise ValueError("integration")
        return act
