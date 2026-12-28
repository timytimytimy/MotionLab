"""Depth-conditioning an existing muscle feedback network. One actor for all commands."""

import numpy as np
import torch
from torch import nn

from motionlab.body.anatomy import stand_state
from motionlab.body.physics import mj
from motionlab.evaluation import first_violation
from motionlab.evaluation.validation import score
from motionlab.experiments.studies._shared.environment import Batch
from motionlab.experiments.studies._shared.feedback import Feedback, load_net, test
from motionlab.experiments.studies._shared.network import GaussianPolicy


def code(goal):
    return (goal - 120.0) / 40.0


class GoalActor(GaussianPolicy):
    def __init__(self, body):
        super().__init__()
        if body.mode != "abs":
            raise ValueError("Expected the direct excitation BC network")
        self.body = body
        self.command = nn.Linear(len(body.center), 354)
        nn.init.zeros_(self.command.weight)
        nn.init.zeros_(self.command.bias)
        self.critic = nn.Sequential(
            nn.Linear(len(body.center) + 1, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        self.log_std = nn.Parameter(torch.zeros(2))

    @property
    def q(self):
        return self.body.q

    def _mean(self, z, command):
        b = self.body
        primary = b.bias + b.amplitude * (b.head(b.encoder(z)) + b.skip(z))
        return primary + command * b.amplitude * self.command(z.tanh())

    def act(self, x, command):
        z = (self.body.embed(x) - self.body.center) / self.body.scale
        return self._mean(z, command)

    def forward(self, x):
        obs, g = x[..., :-1], x[..., -1:]
        z = (self.body.embed(obs) - self.body.center) / self.body.scale
        v = self.critic(torch.cat([z, g], -1)).flatten()
        return self._mean(z, g), v, z

    def checkpoint(self):
        return {
            "state": self.state_dict(),
            "mujoco": mj.__version__,
            "dim": self.body.dim,
            "architecture": "goal-feedback-v1",
        }


def from_feedback(weight, random_start=False):
    policy = GoalActor(load_net(weight))
    if random_start:
        # Keep the physical PCA-free projection, feature scales and excitation units.
        # No learned linear layer from the successful policy remains.
        b = policy.body
        for layer in b.modules():
            if isinstance(layer, nn.Linear):
                layer.reset_parameters()
        nn.init.zeros_(b.skip.weight)
    return policy


def load_actor(path):
    chk = torch.load(path, map_location="cpu", weights_only=True)
    if chk["architecture"] != "goal-feedback-v1" or chk["mujoco"] != mj.__version__:
        raise ValueError("Wrong architecture or engine")
    net = GoalActor(Feedback(chk["state"]["body.q"], "abs", chk["dim"]))
    net.load_state_dict(chk["state"])
    return net.eval()


def audit(m, initial, net, goal, reps=1, *, out=None, reference=None):
    run = test(m, initial, lambda obs: net.act(obs, code(goal)), reps)
    if reference is not None:
        with np.load(reference, allow_pickle=False) as old:
            for k in old:
                np.testing.assert_array_equal(run[k], old[k])
    if out is not None:
        np.savez_compressed(out, **run)
    cycles = score(run, goal)
    hits = [
        r["passed"] and r["depth_mm"] <= goal + 5 and r["independent_excess_deg"] == 0
        for r in cycles
    ]
    count = next((i for i, ok in enumerate(hits) if not ok), len(hits))
    f = cycles[0]
    step, why = first_violation(run["metrics"], run["loads"])
    valid = (step - 1) // 5
    peak = float(run["metrics"][: min(valid, 261), 2].max(initial=0))
    return {
        "goal": goal,
        "first": f["passed"],
        "hit": hits[0],
        "consecutive": count,
        "depth": f["depth_mm"],
        "valid_peak": peak,
        "valid_ms": valid * 10,
        "failure": why,
        "hold_mm": float(abs(run["metrics"][:261, 2][-50:]).max()),
        "foot": f["foot_mm"],
        "drift": f["horizontal_mm"],
        "speed": f["return_speed_mm_s"],
        "joint_excess": f["independent_excess_deg"],
        "bottom": f["peak_angles"],
        "depths": [r["depth_mm"] for r in cycles],
    }


def command_data(m, web, goals):
    # Only direction rewards see the existing 210-step Web clips. No muscle labels.
    pool = []
    refs = []
    starts = stand_state(m, web)
    clips = web["train_clips"]
    eligible = np.flatnonzero(clips[:, 1] == 210)
    eligible = eligible[np.argsort(clips[eligible, 0])]
    if (
        not len(eligible)
        or np.min(goals) < clips[eligible[0], 0]
        or np.max(goals) > clips[eligible[-1], 0]
    ):
        raise ValueError("No bracketing direction references for this command")
    angles = []
    for i, goal in enumerate(goals):
        # Interpolate kinematic direction references at intermediate commands.
        r = int(np.searchsorted(clips[eligible, 0], goal))
        a, b = eligible[max(r - 1, 0)], eligible[min(r, len(eligible) - 1)]
        f = (goal - clips[a, 0]) / max(1, clips[b, 0] - clips[a, 0]) if b != a else 0
        angles.append(
            web["train_angles"][a]
            + f * (web["train_angles"][b] - web["train_angles"][a])
        )
        pool.append(np.r_[goal, 0, 0, 0, 0, starts])
        refs.append([i, 0])
    return {
        **web,
        "reset": np.array(pool),
        "reset_ref": np.array(refs),
        "train_angles": np.stack(angles),
        "train_clips": np.array([[g, 210, 261] for g in goals]),
    }


REWARD_GROUPS = {
    "direction": ("tracking",),
    "coordination": ("coordination",),
    "descent": ("descent",),
    "brake": ("brake", "deceleration"),
    "rise": ("recovery", "lift", "turn", "hold"),
    "balance": ("imbalance", "foot", "drift", "yaw"),
    "muscle": ("effort", "smooth"),
}


class GoalBatch(Batch):
    def __init__(self, m, web, goals, seed, n, threads, recipe="pulse", drop=None):
        from motionlab.experiments.studies._shared.braking_credit import BrakingCredit
        from motionlab.experiments.studies._shared.mix_plan import RECIPES
        from motionlab.experiments.studies._shared.recipe import MixCoach

        self.remove = REWARD_GROUPS[drop] if drop else ()
        self.assignment = np.arange(n) % len(goals)
        cfg = RECIPES[recipe]
        super().__init__(
            m,
            command_data(m, web, goals),
            seed,
            n,
            tracking="sign",
            initial_rows=self.assignment,
            ground=True,
            threads=threads,
            coach=MixCoach(cfg, n),
            credit=BrakingCredit(m, n) if cfg.expert else None,
        )

    def step(self, commands):
        terms, *other = super().step(commands)
        for key in self.remove:
            del terms[key]
        return (terms, *other)

    def reset(self, i, initial_row=None):
        super().reset(i, self.assignment[i])

    def obs(self):
        s = self.current
        return torch.from_numpy(
            np.column_stack(
                [s["q"], s["dq"], s["act"], self.contact, code(self.goal)]
            ).astype("f")
        )
