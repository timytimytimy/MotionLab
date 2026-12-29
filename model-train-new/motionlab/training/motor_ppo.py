"""Recurrent PPO for the conditional feedback motor, including pre-clamp history."""

import torch
from torch import nn
from .ppo import optimize, surrogate, trainable
from .sampling import Rollout
from .readout_ppo import episode_gae, drift
from .guided_ppo import fit_value
from motionlab.models.short_history import Value


class MotorReplay(nn.Module):
    """Recompute the active policy from reset. Only a frozen trunk may reuse factors."""

    def __init__(self, actor, scope, replicas):
        super().__init__()
        if scope not in ("head", "full") or replicas < 1:
            raise ValueError("Invalid training scope")
        self.actor, self.scope, self.replicas = actor, scope, replicas
        net = self.actor.net
        if net.nominal is None or net.response_map is None or net.expected is None:
            raise ValueError("A conditional sensor-response motor is required")
        for p in actor.parameters():
            # body.base supplies only a shape in FamilyMotor.respond. Zero-rank
            # feature banks contain no weights. No unused parameter enters Adam.
            on = (scope == "full" and p is not net.body.base) or (
                p is net.nominal or p is net.body.response
            )
            p.requires_grad_(on and p.numel() > 0)

    def begin(self, condition):
        if len(condition) % self.replicas or not torch.equal(
            condition,
            condition[: len(condition) // self.replicas].repeat(self.replicas, 1),
        ):
            raise ValueError("Unmatched condition tiles")
        if self.scope == "head":
            self.old = (
                self.actor.net.nominal.detach().clone(),
                self.actor.net.body.response.detach().clone(),
            )

    def context(self, condition, initial):
        net = self.actor.net
        if self.scope == "head":
            return net.nominal - self.old[0], net.body.response - self.old[1]
        unique = self.actor.encode(condition[: len(condition) // self.replicas])
        rank = net.encoder.shape[1]
        projection = (unique[:, :rank] @ net.readout.reshape(rank, -1)).reshape(
            len(unique), net.expected.shape[0] + 1, net.readout.shape[1]
        )
        return unique.repeat(self.replicas, 1), projection

    def forward(self, state, ctx, memory=None):
        if self.scope == "head":
            h, s, raw, axes = state
            return raw + drift(h, s, axes, *ctx), h
        latent, projection = ctx
        h, _, raw, _ = self.actor.net(
            state, latent, memory, details="factors", projection=projection
        )
        return raw, h


def conditional_terms(law):
    def terms(batch, sl, current, hidden, weights, last):
        previous = None if last is None else last - batch.mean[sl.start - 1 : sl.start]
        change = law.whiten(current - batch.mean[sl], previous)
        return surrogate(change, 0.0, batch.noise[sl], batch.sigma, weights)

    return terms


class MotorPPO:
    """Same actor loss, critic and GAE for factor-only and end-to-end updates."""

    def __init__(
        self, actor, *, scope, replicas, seed, rate, epochs=2, kl=0.025, horizon=16
    ):
        self.replay = MotorReplay(actor, scope, replicas)
        self.epochs, self.kl, self.horizon = epochs, kl, horizon
        net = actor.net
        modes = net.body.axes.shape[1] // net.nominal.shape[1]
        width = net.nominal.shape[0] + net.body.response.shape[1] // modes
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.critic = Value(width).to(net.nominal.device)
        self.value_opt = torch.optim.Adam(self.critic.parameters(), lr=3.0e-4)
        by_weight = trainable(self.replay)
        groups = []
        for k, w in by_weight.items():
            factor = 4.0 if w is net.body.response else 1.0
            groups.append(dict(params=[w], lr=rate * factor, name=k))
        self.opt = torch.optim.Adam(groups, eps=1.0e-9)

    def state(self):
        return dict(
            actor={k: v.detach() for k, v in trainable(self.replay).items()},
            opt=self.opt.state_dict(),
            critic=self.critic.state_dict(),
            value_opt=self.value_opt.state_dict(),
        )

    @torch.no_grad()
    def restore(self, state):
        params = trainable(self.replay)
        if params.keys() != state["actor"].keys():
            raise ValueError("Wrong actor scope")
        for k, p in params.items():
            p.copy_(state["actor"][k])
        self.opt.load_state_dict(state["opt"])
        self.critic.load_state_dict(state["critic"])
        self.value_opt.load_state_dict(state["value_opt"])

    def update(
        self,
        observations,
        condition,
        series,
        eps,
        law,
        sigma,
        duration,
        terminal,
        reward,
    ):
        self.replay.begin(condition)
        with torch.no_grad():
            n = len(series)
            if duration[n:].any() or not n:
                raise ValueError("Truncated live rollout")
            active = duration[:n] > 0
            raw = torch.stack([row[2] for row in series])
            features = torch.stack([torch.cat(row[:2], -1) for row in series])
            obs = features[active].float()
            value = torch.zeros_like(reward)
            value[:n][active] = self.critic(obs)
            adv = episode_gae(reward, value, duration, terminal)
            target = (value + adv)[:n][active]
            signal = adv[:n][active]
            sd = signal.std(unbiased=False)
            weights = torch.zeros_like(adv[:n])
            weights[active] = (signal - signal.mean()) / sd.clamp_min(1.0e-8)
            state = series if self.replay.scope == "head" else observations
            batch = Rollout(
                state,
                condition,
                raw,
                eps[:n],
                active,
                {"decision_advantage": weights},
                sigma,
                conditional_terms(law),
            )
        v0, v1 = fit_value(self.critic, self.value_opt, (obs, target), self.epochs)
        rec = optimize(
            self.replay,
            self.opt,
            batch,
            epochs=self.epochs,
            max_kl=self.kl,
            horizon=self.horizon,
        )
        rec.update(
            decisions=int(active.sum()),
            value_before=v0,
            value_after=v1,
            adv_std=float(sd),
        )
        return rec
