"""Episode conditioning from the actual observed standing body.

The weights predict deviations in the shared muscle policy. No examples
or per-subject lookup table are opened at reset or during inference.
"""

import numpy as np
import torch
from torch import nn
from motionlab.models import FamilyMotor
from motionlab.body.physics import mj

ARCH = "standing-context-1"


def observed_data(examples, body):
    """Unit total mean squared amplitude for each source of variation."""
    ix = body.indices.detach().cpu().numpy()
    scales = body.scale.detach().cpu().numpy()
    n = body.base.shape[1]
    x = np.stack([obs[0, ix] for c, obs, u in examples])
    physical = np.stack([c for c, _, _ in examples])
    if physical.shape[1] != 4 or x.shape[1] != len(scales) or x.shape[1] <= n:
        raise ValueError("Unrecognized physical measurements")

    def group(v):
        return np.linalg.norm(v) / np.sqrt(len(v))

    features = (x - x[0]) / scales
    units = np.r_[
        np.sqrt(((physical - physical[0]) ** 2).mean(0)),
        scales[:-n] * group(features[:, :-n]),
        scales[-n:] * group(features[:, -n:]),
    ]
    if np.any(units <= 0) or not np.isfinite(units).all():
        raise ValueError("Need variation in all body measurements")
    return [(np.r_[c, obs[0, ix]], obs, u) for c, obs, u in examples], units


class StandingContext(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy
        if len(policy.origin) != 4 + len(policy.body.indices):
            raise ValueError("Mismatched sensor inputs")

    def encode(self, condition, x):
        p = self.policy
        q = torch.as_tensor(condition, device=x.device, dtype=x.dtype)
        return p.encode(torch.cat([q, x[..., p.body.indices]], -1))

    def controller(self, condition):
        code = last = None

        @torch.no_grad()
        def act(state):
            nonlocal code, last
            if code is None:
                code = self.encode(condition, state)
            u, last = self.policy(state, code, last)
            return u

        return act

    @classmethod
    def restore(cls, record):
        if record["architecture"] != ARCH or record["mujoco"] != mj.__version__:
            raise ValueError("Different architecture or simulator version")
        return cls(FamilyMotor.from_state(record.pop("state"))), record
