"""Command utilities shared by archived studies."""

import numpy as np

from motionlab.body.physics import independent
from motionlab.experiments.studies._shared.environment import PERIOD


def clearance(m, run):
    idx = independent(m)
    q = run["states"][:, :, m.jnt_qposadr[idx]]
    lo, hi = m.jnt_range[idx].T
    return np.rad2deg(np.minimum(q.min(0) - lo, hi - q.max(0)).min(1))


def value(s, goal, margin, *, skip=None, period=PERIOD):
    # Terminal return, in addition to the step-wise PPO experiment.
    r = -np.sqrt(1 + ((s["depth"] - goal - 2.5) / 2) ** 2)
    if skip != "control":
        r -= np.minimum(s["tail"] / 12 + s["speed"] / 100 + s["error"] / 7, 25)
        r += s["stood"] * 3
    if skip != "margin":
        r -= np.clip((0.12 - margin) * 6, 0, 15)
    if skip != "success":
        r += 1.5 * (s["hit"] & (margin > 0))
    return np.where(
        s["valid"] == period, r, np.minimum(r, -30 - 20 * (1 - s["valid"] / period))
    )


class LastLayer:
    """Explore one stochastic gain of the latest layer, keeping every earlier layer."""

    def __init__(self, net):
        self.net = net

    def decode(self, obs, cmd, draws):
        return self.net.act(obs, cmd.flatten(), last_gain=draws.flatten())


def strict(row, goal):
    return (
        row["passed"]
        and row["depth_mm"] <= goal + 5
        and row["independent_excess_deg"] == 0
    )
