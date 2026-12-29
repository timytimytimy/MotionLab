"""Precontract a static factor of a bilinear layer for repeated inference only."""

import torch


class StaticProduct:
    """Evaluate flatten(condition outer dynamic) @ weight, caching only the static part.

    Use with frozen parameters over a rollout. Recreate after any update.
    Supports arbitrary feature widths and constant-size batches.
    """

    @torch.no_grad()
    def __init__(self, condition, weight, *, ceiling=512 << 20):
        if (
            condition.ndim != 2
            or weight.ndim != 2
            or not condition.shape[1]
            or weight.shape[0] % condition.shape[1]
        ):
            raise ValueError("Incompatible product dimensions")
        n, r = condition.shape
        width = weight.shape[0] // r
        self.condition = condition
        self.weight = weight
        self.matrix = None
        self.width = width
        self.version = weight._version
        self.input_version = condition._version
        if n * width * weight.shape[1] * weight.element_size() <= ceiling:
            self.matrix = (condition @ weight.reshape(r, -1)).reshape(n, width, -1)

    @torch.no_grad()
    def __call__(self, dynamic):
        if (
            self.weight._version != self.version
            or self.condition._version != self.input_version
        ):
            raise ValueError("In-place update invalidated the inference cache")
        if dynamic.shape != (len(self.condition), self.width):
            raise ValueError("Incompatible dynamic features")
        if self.matrix is None:
            return (self.condition[:, :, None] * dynamic[:, None, :]).flatten(
                1
            ) @ self.weight
        return torch.bmm(dynamic.unsqueeze(1), self.matrix).squeeze(1)
