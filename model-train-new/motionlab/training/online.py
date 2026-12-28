"""On-policy muscle PPO. Apply an invertible excitation map to Gaussian draws."""

from copy import deepcopy
import math
import time
import torch
from torch.nn import functional as F

from motionlab.models.short_history import OBS


def gae(reward, value, duration, terminal, bootstrap, gamma=0.995, lam=0.95):
    """Duration in fractions of one decision. Skip padding and stop at real ends."""
    next_v = bootstrap
    trace = torch.zeros_like(next_v)
    adv = torch.zeros_like(reward)
    for i in reversed(range(len(reward))):
        mask = duration[i] > 0
        discount = gamma ** duration[i] * (~terminal[i])
        delta = reward[i] + discount * next_v - value[i]
        trace = torch.where(mask, delta + discount * lam ** duration[i] * trace, trace)
        adv[i] = torch.where(mask, trace, 0.0)
        next_v = torch.where(mask, value[i], next_v)
    return adv


def ratio(z, old, ls0, mean, ls):
    # At the same z the fixed map Jacobians cancel. Sum BEFORE exponentiating.
    eps = (z - old) * (-ls0).exp()
    eps_new = (z - mean) * (-ls).exp()
    return (0.5 * (eps.square() - eps_new.square()) + (ls0 - ls)).sum(-1).exp()


def divergence(old, ls0, mean, ls):
    # KL in latent space is unchanged by an invertible transform.
    diff = ls0 - ls
    return (
        0.5 * ((2 * diff).expm1() + ((mean - old) * (-ls).exp()).square()) - diff
    ).sum(-1)


def entropy(z, old, ls0, mean, ls, mapping=None):
    noise = (z - old) * (-ls0).exp()
    sample = mean + ls.exp() * noise
    if mapping is not None and mapping.kind != "logit":
        return (
            ls + 0.5 * math.log(2 * math.pi * math.e) + mapping.log_jacobian(sample)
        ).mean()
    return (
        ls
        + 0.5 * math.log(2 * math.pi * math.e)
        + F.logsigmoid(sample)
        + F.logsigmoid(-sample)
    ).mean()


class Online:
    """Two full-batch passes. Check candidate KL before committing Adam's step."""

    def __init__(
        self, actor, critic, *, actor_lr=3e-5, critic_lr=3e-4, epochs=2, max_kl=0.025
    ):
        self.actor = actor
        self.critic = critic
        self.opt = torch.optim.Adam(actor.parameters(), lr=actor_lr)
        self.vopt = torch.optim.Adam(critic.parameters(), lr=critic_lr)
        self.epochs = epochs
        self.max_kl = max_kl

    @torch.no_grad()
    def _commit(self, obs, old, ls0, limit):
        prev = [p.clone() for p in self.actor.parameters()]
        opt_before = deepcopy(self.opt.state_dict())
        self.opt.step()
        change = [p - v for p, v in zip(self.actor.parameters(), prev, strict=True)]
        scale = 1.0
        for _ in range(16):
            for p, base, delta in zip(
                self.actor.parameters(), prev, change, strict=True
            ):
                p.copy_(base + scale * delta)
            candidate = self.actor(obs)
            kl = divergence(old, ls0, candidate, self.actor.log_std).mean().item()
            if math.isfinite(kl) and kl <= limit:
                return scale
            scale *= 0.5
        for p, base in zip(self.actor.parameters(), prev, strict=True):
            p.copy_(base)
        self.opt.load_state_dict(opt_before)
        return 0.0

    def update(self, batch):
        obs, old, z, ls0, adv, targets = batch
        normalized = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)
        initial = {k: p.detach().clone() for k, p in self.actor.named_parameters()}
        report = {"adv_sd": adv.std(unbiased=False).item(), "accepted": []}
        visible = obs[:, :OBS].contiguous()
        with torch.no_grad():
            current = self.actor(visible)
            error = (
                (ratio(z, old, ls0, current, self.actor.log_std) - 1).abs().max().item()
            )
            if not math.isfinite(error) or error > 1.0e-3:
                raise ValueError(f"Cannot reproduce sampling likelihood: {error}")
            report["ratio_initial_error"] = error
        before = time.perf_counter()
        for i in range(self.epochs):
            self.opt.zero_grad(set_to_none=True)
            self.vopt.zero_grad(set_to_none=True)
            mean = self.actor(visible)
            ls = self.actor.log_std
            rho = ratio(z, old, ls0, mean, ls)
            surrogate = torch.minimum(
                rho * normalized, rho.clamp(0.8, 1.2) * normalized
            )
            loss = -surrogate.mean() - 0.001 * entropy(
                z, old, ls0, mean, ls, self.actor.excite
            )
            regression = F.huber_loss(self.critic(obs), targets)
            loss.backward()
            regression.backward()
            if i == 0:
                report["pre_grad"] = {
                    name: p.grad.norm().item()
                    for name, p in self.actor.named_parameters()
                }
            torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(), 0.5, error_if_nonfinite=True
            )
            torch.nn.utils.clip_grad_norm_(
                self.critic.parameters(), 0.5, error_if_nonfinite=True
            )
            self.vopt.step()
            report["accepted"].append(
                self._commit(visible, old, ls0, self.max_kl * (i + 1) / self.epochs)
            )
        with torch.no_grad():
            end = self.actor(visible)
            kl = divergence(old, ls0, end, self.actor.log_std)
            rho = ratio(z, old, ls0, end, self.actor.log_std)
            report.update(
                kl=kl.mean().item(),
                clipped=((rho - 1).abs() > 0.2).float().mean().item(),
                policy_rms=(self.actor.excite(end) - self.actor.excite(old))
                .square()
                .mean()
                .sqrt()
                .item(),
                sigma=self.actor.log_std.exp().mean().item(),
                actor_loss=loss.item(),
                value_loss=regression.item(),
                post_value_loss=F.huber_loss(self.critic(obs), targets).item(),
                param_change={
                    k: (p - initial[k]).norm().item()
                    for k, p in self.actor.named_parameters()
                },
                optimize_s=time.perf_counter() - before,
            )
        return report
