"""A causal muscle actor. No clock, example lookup, reference, optimizer or solver."""

import torch
from torch import nn


def layer(n, width):
    return nn.Sequential(nn.Linear(n, width), nn.LayerNorm(width), nn.SiLU())


class MuscleActor(nn.Module):
    def __init__(self, index, center, scale, body_center, body_scale, muscles):
        super().__init__()
        self.muscles = int(muscles)
        self.pose_dim = len(index) - self.muscles
        if (
            self.muscles <= 0
            or self.pose_dim <= 0
            or index.ndim != 1
            or index.unique().numel() != len(index)
            or index.min() < 0
            or center.shape != scale.shape
            or scale.shape != index.shape
            or body_scale.ndim != 1
            or body_center.shape != body_scale.shape
            or scale.min() <= 0
            or body_scale.min() <= 0
        ):
            raise ValueError("Invalid observation layout or normalization")
        self.register_buffer("index", index.long().detach().clone())
        for key, x in (
            ("center", center),
            ("scale", scale),
            ("body_center", body_center),
            ("body_scale", body_scale),
        ):
            if not torch.isfinite(x).all():
                raise ValueError("Nonfinite normalization")
            self.register_buffer(key, x.float().detach().clone())
        self.anatomy = nn.Sequential(layer(len(body_scale), 64), layer(64, 64))

    def select(self, state):
        return state.index_select(-1, self.index).to(self.center)

    def context(self, condition, initial):
        c = (condition.to(self.body_center) - self.body_center) / self.body_scale
        return self.anatomy(c), (initial.to(self.center) - self.center) / self.scale

    def record(self):
        return dict(
            architecture=self.architecture,
            muscles=self.muscles,
            state=self.state_dict(),
        )

    @classmethod
    def restore(cls, record):
        if record["architecture"] != cls.architecture:
            raise ValueError("Unsupported actor")
        s = record["state"]
        with torch.random.fork_rng(devices=[]):
            actor = cls(
                *(
                    s[k].cpu()
                    for k in ("index", "center", "scale", "body_center", "body_scale")
                ),
                record["muscles"],
            )
        actor.load_state_dict(s, strict=True)
        return actor


class MuscleGRU(MuscleActor):
    architecture = "e2e-gru-v1"
    memory_size = 256

    def __init__(self, index, center, scale, body_center, body_scale, muscles):
        super().__init__(index, center, scale, body_center, body_scale, muscles)
        self.motion = layer(2 * self.pose_dim, 128)
        self.activation = layer(2 * self.muscles, 128)
        self.fusion = layer(320, 256)
        self.cell = nn.GRU(256, self.memory_size)
        self.readout = nn.Sequential(
            nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, self.muscles)
        )

    def features(self, x, ctx):
        body, start = ctx
        z = (x - self.center) / self.scale
        a, b = z.split((self.pose_dim, self.muscles), -1)
        da, db = (z - start).split((self.pose_dim, self.muscles), -1)
        condition = body.expand(*z.shape[:-1], -1)
        return self.fusion(
            torch.cat(
                (
                    condition,
                    self.motion(torch.cat((a, da), -1)),
                    self.activation(torch.cat((b, db), -1)),
                ),
                -1,
            )
        )

    def logits(self, state, context, memory=None):
        # time x batch x sensors. The initial context remains fixed across chunks.
        f = self.features(state, context)
        history, _ = self.cell(f, None if memory is None else memory[None].contiguous())
        return self.readout(torch.cat([f, history], -1)), history

    def sequence(self, state, context, memory=None):
        logits, history = self.logits(state, context, memory)
        return logits.sigmoid(), history

    def forward(self, state, context, memory=None):
        u, h = self.sequence(state.unsqueeze(0), context, memory)
        return u[0], h[0]
