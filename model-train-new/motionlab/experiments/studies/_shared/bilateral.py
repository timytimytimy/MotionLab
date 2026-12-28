"""A shared leg actor on top of the existing global intent and prediction model."""

import numpy as np
import torch
from torch import nn

from motionlab.body.physics import independent
from motionlab.experiments.studies._shared.network import WIDTH, Agent, K, N

UPPER = 274
PER_SIDE = 40
GLOBAL_COORDS = 17
DOFS = 7
LEG_JOINTS = (
    "hip_flexion",
    "hip_adduction",
    "hip_rotation",
    "knee_angle",
    "ankle_angle",
    "subtalar_angle",
    "mtp_angle",
)


def validate(m, q):
    # The stock model uses the same anatomical signs on both sides.
    names = [m.joint(int(i)).name for i in independent(m)]
    if names[GLOBAL_COORDS:] != [
        f"{j}_{side}" for side in "rl" for j in LEG_JOINTS
    ] or names[:3] != ["flex_extension", "lat_bending", "axial_rotation"]:
        raise ValueError("Unexpected observation order")
    muscles = [m.actuator(i).name for i in range(UPPER, N)]
    if (
        not all(n.endswith("_r") for n in muscles[:PER_SIDE])
        or [n[:-2] + "_l" for n in muscles[:PER_SIDE]] != muscles[PER_SIDE:]
        or not np.array_equal(m.actuator_actadr, np.arange(N))
    ):
        raise ValueError("Expected paired leg activations")
    # Check QR block structure before applying each side's own physical basis.
    blocks = q[UPPER:, GLOBAL_COORDS:]
    if (
        q[UPPER:, :GLOBAL_COORDS].abs().max() > 1e-6
        or q[:UPPER, GLOBAL_COORDS:].abs().max() > 1e-6
        or blocks[:PER_SIDE, DOFS:].abs().max() > 1e-6
        or blocks[PER_SIDE:, :DOFS].abs().max() > 1e-6
    ):
        raise ValueError("Coupled upper/lower coordination matrix")


def local_view(x):
    """Return [batch,side,206] with self first, then the opposite leg."""

    def pair(i, n):
        return x[:, i : i + 2 * n].reshape(-1, 2, n)

    pos = pair(7 + GLOBAL_COORDS, DOFS)
    vel = pair(38 + 6 + GLOBAL_COORDS, DOFS)
    act = pair(K + UPPER, PER_SIDE)
    ctrl = pair(K + N + UPPER, PER_SIDE)
    feet = pair(K + 2 * N, 4)
    yaw = pair(K + 2 * N + 8, 1)
    support = pair(K + 2 * N + 10, 1)
    side = x.new_tensor([1.0, -1.0])[None, :, None]
    xy = torch.stack((feet[:, :, ::2], feet[:, :, 1::2] * side), dim=-1).flatten(2)
    local = torch.cat((pos, vel, act, ctrl, xy, yaw * side, support), dim=2)
    # COM lateral displacement/speed and lumbar bend/twist change sign.
    lateral = x[:, [76, 802, 8, 45, 9, 46]][:, None, :] * side
    return torch.cat((local, local.flip(1), lateral), dim=2)


class SharedAgent(Agent):
    def __init__(self, m, base):
        validate(m, base.q)
        super().__init__(base.q.clone())
        self.load_state_dict(base.state_dict())
        self.action = nn.Linear(WIDTH, UPPER)
        self.coordination = nn.Linear(WIDTH, GLOBAL_COORDS)
        # A shared projection of the pretrained whole-body features and a
        # nonlinear side-local path. Only the actor readout changes.
        self.legs = nn.ModuleDict(
            {
                "global_readout": nn.Linear(WIDTH, PER_SIDE + DOFS),
                "local": nn.Sequential(
                    nn.Linear(206, 24), nn.SiLU(), nn.Linear(24, PER_SIDE + DOFS)
                ),
            }
        )
        with torch.no_grad():
            for attr in ("weight", "bias"):
                a, c = (getattr(h, attr) for h in (base.action, base.coordination))
                getattr(self.action, attr).copy_(a[:UPPER])
                getattr(self.coordination, attr).copy_(c[:GLOBAL_COORDS])
                # Paired initial projections have equal variance to the original
                # untrained readout. No new data or demonstrations enter here.
                shared = torch.cat(
                    (
                        a[UPPER:].unflatten(0, (2, PER_SIDE)),
                        c[GLOBAL_COORDS:].unflatten(0, (2, DOFS)),
                    ),
                    dim=1,
                )
                getattr(self.legs["global_readout"], attr).copy_(
                    shared.sum(0) / np.sqrt(2)
                )
            nn.init.normal_(self.legs["local"][-1].weight, std=0.001)
            nn.init.zeros_(self.legs["local"][-1].bias)
        r = self.q[UPPER : UPPER + PER_SIDE, GLOBAL_COORDS : GLOBAL_COORDS + DOFS]
        l = self.q[UPPER + PER_SIDE :, GLOBAL_COORDS + DOFS :]
        # QR column signs may differ across platforms.
        sign = torch.where((r * l).sum(0) < 0, -1.0, 1.0)
        self.register_buffer("leg_basis", torch.stack((r, l * sign)), persistent=False)

    def forward(self, x):
        z = self.features(x)
        upper = (
            0.03 * self.action(z)
            + 0.10 * self.coordination(z) @ self.q[:UPPER, :GLOBAL_COORDS].T
        )
        sides = self.legs["global_readout"](z)[:, None, :] + self.legs["local"](
            local_view(x)
        )
        lower = 0.03 * sides[:, :, :PER_SIDE] + 0.10 * torch.einsum(
            "bsi,smi->bsm", sides[:, :, PER_SIDE:], self.leg_basis
        )
        mean = x[:, K : K + N] + torch.cat((upper, lower.flatten(1)), dim=1)
        return mean, self.critic(z).flatten(), z
