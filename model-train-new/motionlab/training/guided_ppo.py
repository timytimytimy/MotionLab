"""On-policy fine-tuning of the newly fitted muscle actor. No search at rollout time."""

import numpy as np
import torch
from torch import nn

from motionlab.tasks.squat_progress import BLOCK, PERIOD
from motionlab.training.online import gae
from motionlab.training.sampling import Rollout
from motionlab.training.squat_rollout import SquatRollout


class MuscleActor(nn.Module):
    """Adapter to recurrent PPO. The last bit is a memory reset, never a phase."""

    def __init__(self, net):
        super().__init__()
        if not hasattr(net, "observe") or net.lagged:
            raise ValueError("Require a single-observation muscle policy")
        self.net = net

    def context(self, condition, initial):
        return None

    def forward(self, state, context, memory):
        x = state[..., :-1]
        if self.net.forecast is None:
            memory = None
        z, h = self.net.observe(x, memory=memory)
        if memory is not None:
            fresh = state[..., -1:] != 0
            if fresh.any():
                h = torch.where(fresh, self.net.hidden(z), h)
        return self.net.readout(z, h), h


@torch.no_grad()
def sample(actor, critic, world, x, score, seed, sigma, *, ticks=None):
    """Collect equal amounts of live simulated time per update.

    A rollout cut bootstraps V, a physical failure does not. Recurrent replay
    sees every reset before the first action in that episode. Retain the
    unclipped Gaussian noise as the random variable in the PPO likelihood.
    """
    n = world.lanes
    if not 0 < sigma < 1 or (
        ticks is not None and (not isinstance(ticks, int) or ticks <= 0)
    ):
        raise ValueError("Need a positive exploration scale and tick budget")
    collector = SquatRollout(world, x, score, seed)
    progress = collector.progress
    memory = None
    history = []
    outcomes = []
    episodes = 0
    target = n * PERIOD if ticks is None else ticks
    while (left := target - collector.spent) > 0:
        selected = np.arange(n) < max(1, left // BLOCK)
        # If all lanes can finish within the budget, keep their 10 ms final action.
        remaining = np.minimum(BLOCK, PERIOD - progress.ticks)
        if remaining.sum() <= left:
            selected[:] = True
        state = torch.from_numpy(np.column_stack((world.x, progress.ticks == 0)))
        obs = torch.cat(collector.observe(), 1)
        value = critic(obs)
        mean, next_h = actor(state, None, memory)
        memory = (
            next_h
            if memory is None
            else torch.where(torch.from_numpy(selected)[:, None], next_h, memory)
        )
        eps = torch.randn(mean.shape, dtype=mean.dtype, generator=collector.rng)
        u = (mean + sigma * eps).clamp(0, 1)
        dt, reward = collector.advance(u, selected, min(BLOCK, left))
        done = progress.finished.copy()
        history.append(
            (
                state,
                obs,
                mean,
                eps,
                value,
                torch.from_numpy(dt).float(),
                torch.from_numpy(reward).float(),
                torch.from_numpy(done),
            )
        )
        ids = np.flatnonzero(done)
        if len(ids):
            episodes += len(ids)
            outcomes.append(
                np.column_stack(
                    (
                        progress.hits[ids],
                        progress.peak[ids],
                        progress.rise[ids] * 400,
                        progress.scores[ids].sum(1),
                        progress.ticks[ids],
                    )
                )
            )
            collector.reset(ids)
    if collector.spent != target:
        raise ArithmeticError("Mismatch in physical collection budget")
    s, o, mu, noise, val, dur, r, done = map(torch.stack, zip(*history, strict=True))
    last = critic(torch.cat(collector.observe(), 1))
    live = dur > 0
    adv = gae(r, val, dur / BLOCK, done, last)
    actual = adv[live]
    weights = torch.zeros_like(adv)
    weights[live] = (actual - actual.mean()) / actual.std(unbiased=False).clamp_min(
        1e-8
    )
    batch = Rollout(s, None, mu, noise, live, dict(decision_advantage=weights), sigma)
    results = np.vstack(outcomes) if outcomes else np.empty((0, 5))
    totals = dict(
        steps=target * 5,
        decisions=int(live.sum()),
        completed=episodes,
        hits=int(results[:, 0].sum()),
        mean_peak_mm=float(results[:, 1].mean()) if episodes else None,
        mean_rise_mm=float(results[:, 2].mean()) if episodes else None,
        mean_return=float(results[:, 3].mean()) if episodes else None,
        mean_ticks=float(results[:, 4].mean()) if episodes else None,
        limit=int(collector.failure_counts[0]),
        cut=int((progress.ticks > 0).sum()),
        noise_rms=float(
            (((mu + sigma * noise).clamp(0, 1) - mu)[live]).square().mean().sqrt()
        ),
        valid_score_sum=float(r[live].sum()),
    )
    return batch, (o[live], (val + adv)[live]), totals


def fit_value(critic, optimizer, data, epochs):
    """Huber error immediately before and after the last critic update."""
    if epochs < 1:
        raise ValueError("Expected at least one critic update")
    obs, target = data
    loss_fn = nn.HuberLoss()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(critic(obs), target)
        loss.backward()
        nn.utils.clip_grad_norm_(critic.parameters(), 0.5, error_if_nonfinite=True)
        optimizer.step()
    with torch.no_grad():
        return float(loss), float(loss_fn(critic(obs), target))
