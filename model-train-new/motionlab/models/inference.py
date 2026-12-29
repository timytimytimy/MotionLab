"""Freeze static subject inputs for one in-order batch of independent rollouts."""

import torch


class Conditional:
    @torch.no_grad()
    def __init__(self, model, conditions, *, project=None):
        self.model = model
        self.net = getattr(model, "net", model)
        self.code = model.encode(
            torch.as_tensor(conditions, device=self.net.encoder.device)
        )
        if self.code.ndim != 2:
            raise ValueError("One row of physical measurements per body")
        self.projection = (
            None
            if project is None
            else project(self.code[:, : self.net.encoder.shape[1]], self.net.readout)
        )
        self.memory = None

    @torch.no_grad()
    def advance(self, state, details=False):
        values = self.net(
            state, self.code, self.memory, projection=self.projection, details=details
        )
        self.memory = values[0] if details == "factors" else values[1]
        return values

    def __call__(self, obs):
        x = torch.as_tensor(obs, device=self.code.device)
        return self.advance(x)[0].double().cpu().numpy()
