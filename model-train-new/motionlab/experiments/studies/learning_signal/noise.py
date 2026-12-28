"""Invertible stationary exploration on pre-clamp commands. No pose target."""

import math

import torch


class Innovations:
    def __init__(self, tau_ms=0, basis=None, share=0.5):
        if tau_ms < 0 or not 0 <= share < 1:
            raise ValueError("Invalid covariance")
        self.rho = math.exp(-40 / tau_ms) if tau_ms else 0.0
        self.scale = math.sqrt(1 - self.rho**2)
        self.basis = basis
        self.spec = {
            "tau_ms": tau_ms,
            "rank": int(basis.shape[1]) if basis is not None else 0,
            "share": share if basis is not None else 0.0,
        }
        if basis is not None:
            dim, rank = basis.shape
            if not torch.allclose(
                basis.T @ basis,
                torch.eye(rank, device=basis.device, dtype=basis.dtype),
                atol=2e-5,
            ):
                raise ValueError("Non-orthogonal synergies")
            self.residual = math.sqrt(1 - share)
            self.axis = math.sqrt(1 - share + share * dim / rank)

    def color(self, white, inverse=False):
        if self.basis is None:
            return white
        a, b = self.residual, self.axis
        if inverse:
            a, b = 1 / a, 1 / b
        return a * white + (b - a) * ((white @ self.basis) @ self.basis.T)

    def draw(self, step, white):
        w = self.color(white)
        if step and self.rho:
            w = self.rho * self.previous + self.scale * w
        self.previous = w
        return w

    def whiten(self, x, previous=None):
        """Factor the joint law into conditionals on stored pre-clamp history."""
        if self.rho:
            rest = (x[1:] - self.rho * x[:-1]) / self.scale
            head = (
                x[:1]
                if previous is None
                else (x[:1] - self.rho * previous) / self.scale
            )
            x = torch.cat((head, rest))
        return self.color(x, True)
