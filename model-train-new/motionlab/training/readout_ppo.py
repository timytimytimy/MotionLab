"""On-policy recurrent readout PPO, fixed noise in pre-clamp action space.

The observation encoder and transition do not depend on the adapted weights.
Reusing their exact behavior-policy outputs is therefore valid for all passes
over this batch. Recurrent trunk updates require full replay instead.
"""

from copy import deepcopy
import math
import time
import torch
from motionlab.models.short_history import Value
from .guided_ppo import fit_value
from .online import gae
from .ppo import surrogate


def episode_gae(reward, value, duration, terminal, gamma=0.995, lam=0.95):
    """Vector GAE for independent finite episodes, no in-lane resets or bootstraps."""
    keep = duration > 0
    if duration.ndim != 2 or not all(
        t.shape == duration.shape for t in (reward, value, terminal)
    ):
        raise ValueError("Wrong trajectory dimensions")
    next_keep = torch.nn.functional.pad(keep[1:], (0, 0, 0, 1))
    if (
        not torch.equal(terminal, keep & ~next_keep)
        or (next_keep & ~keep).any()
        or not keep[0].all()
    ):
        raise ValueError("Use ordinary GAE for truncations, empty or recycled lanes")
    future = torch.nn.functional.pad(value[1:], (0, 0, 0, 1))
    delta = torch.where(
        keep, reward + gamma**duration * future.masked_fill(terminal, 0) - value, 0.0
    )
    ends = duration.cumsum(0)
    starts = ends - duration
    elapsed = (starts.T[:, None, :] - starts.T[:, :, None]).clamp_min(0.0)
    weights = ((gamma * lam) ** elapsed).triu()
    return (weights.to(delta) @ delta.T.unsqueeze(-1)).squeeze(-1).T


def drift(h, s, basis, command, response):
    """Exact change of pre-clamp means for a fixed encoder and muscle basis."""
    local = (h @ response).view(len(h), basis.shape[2], s.shape[-1])
    mode = torch.bmm(local, s.unsqueeze(-1))
    return h @ command + torch.bmm(basis, mode).squeeze(-1)


def batches(sequence, live):
    if len(sequence) > len(live) or live[len(sequence) :].any():
        raise ValueError("Missing live decisions")
    use = live[: len(sequence)]
    return tuple(torch.stack(block)[use] for block in zip(*sequence, strict=True))


class ReadoutPPO:
    """Update the two physical muscle outputs only. Never consumes a teacher command."""

    def __init__(self, net, *, sigma, seed, lr=0.00025, kl=0.025, epochs=2):
        if not (0 < sigma < 1 and 0 < kl < 1 and epochs > 0 and lr > 0):
            raise ValueError("Invalid policy configuration")
        if net.response_map is None or net.nominal is None:
            raise ValueError("Need directly parameterized outputs")
        self.net = net
        self.command = net.nominal
        self.response = net.body.response
        self.sigma = sigma
        self.kl = kl
        self.epochs = epochs
        self.opt = torch.optim.Adam(
            [
                dict(params=[self.command], lr=sigma * lr),
                dict(params=[self.response], lr=sigma * lr * 4.0),
            ],
            eps=1.0e-9,
        )
        n = self.command.shape[0]
        modes = net.body.axes.shape[1] // self.command.shape[1]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.critic = Value(n + self.response.shape[1] // modes).to(
                self.command.device
            )
        self.value_opt = torch.optim.Adam(self.critic.parameters(), lr=3.0e-4)

    def state(self):
        return dict(
            opt=self.opt.state_dict(),
            critic=self.critic.state_dict(),
            value_opt=self.value_opt.state_dict(),
        )

    def restore(self, state):
        self.opt.load_state_dict(state["opt"])
        self.critic.load_state_dict(state["critic"])
        self.value_opt.load_state_dict(state["value_opt"])

    def update(self, sequence, epsilon, duration, terminal, reward, *, reference=False):
        live = duration > 0
        h, s, raw, basis = batches(sequence, live)
        noise = epsilon[live]
        if raw.shape != noise.shape or not all(
            torch.isfinite(t).all() for t in (h, s, raw, basis, noise)
        ):
            raise ValueError("Invalid on-policy rollout")
        obs = torch.cat((h, s), 1).float()
        with torch.no_grad():
            value = reward.new_zeros(reward.shape)
            value[live] = self.critic(obs)
            if reference:
                adv = gae(
                    reward, value, duration, terminal, torch.zeros_like(reward[0])
                )
            else:
                adv = episode_gae(reward, value, duration, terminal)
            target = (value + adv)[live]
            signal = adv[live]
            advantage = (signal - signal.mean()) / signal.std(unbiased=False).clamp_min(
                1.0e-8
            )
            w0 = self.command.detach().clone()
            k0 = self.response.detach().clone()
        start = time.perf_counter()
        v0, v1 = fit_value(self.critic, self.value_opt, (obs, target), self.epochs)
        value_s = time.perf_counter() - start
        if not math.isfinite(v1):
            raise ValueError("Nonfinite critic")

        def difference():
            if reference:
                return torch.cat(
                    [
                        drift(a, b, d, self.command - w0, self.response - k0)
                        for a, b, d in zip(
                            h.split(len(live[0])),
                            s.split(len(live[0])),
                            basis.split(len(live[0])),
                            strict=True,
                        )
                    ]
                )
            return drift(h, s, basis, self.command - w0, self.response - k0)

        def objective(du):
            obj, kl, clipped = surrogate(du, 0.0, noise, self.sigma, advantage)
            return obj.mean(), kl.mean(), clipped.mean()

        scales = []
        start = time.perf_counter()
        for _ in range(self.epochs):
            self.opt.zero_grad(set_to_none=True)
            base = difference()
            loss, _, _ = objective(base)
            loss.backward()
            with torch.no_grad():
                old_w = self.command.clone()
                old_k = self.response.clone()
                old_opt = deepcopy(self.opt.state_dict())
                self.opt.step()
                trial = difference()
                # The map is affine at fixed observations. Line search never
                # needs to re-unroll the network at each smaller scale.
                for t in range(12):
                    scale = 2.0**-t
                    li, ki, _ = objective(torch.lerp(base, trial, scale))
                    if ki <= self.kl and li <= loss + 1.0e-8:
                        self.command.copy_(torch.lerp(old_w, self.command, scale))
                        self.response.copy_(torch.lerp(old_k, self.response, scale))
                        scales.append(scale)
                        break
                else:
                    self.command.copy_(old_w)
                    self.response.copy_(old_k)
                    self.opt.load_state_dict(old_opt)
                    scales.append(0.0)
                    break
        with torch.no_grad():
            delta = difference()
            loss, k, clipped = objective(delta)
            if not torch.isfinite(k) or k > self.kl + 1e-6:
                raise ValueError("Unverified PPO step")
            return dict(
                decisions=len(h),
                kl=float(k),
                loss=float(loss),
                clip=float(clipped),
                accepted=sum(t > 0 for t in scales),
                mean_scale=float(sum(scales) / len(scales)),
                policy_s=time.perf_counter() - start,
                value_s=value_s,
                value_loss_before=v0,
                value_loss_after=v1,
                advantage_std=float(signal.std(unbiased=False)),
                delta_rms=float(delta.square().mean().sqrt()),
                sampled_rms=float(
                    ((raw + self.sigma * noise).clamp(0, 1) - raw.clamp(0, 1))
                    .square()
                    .mean()
                    .sqrt()
                ),
            )
