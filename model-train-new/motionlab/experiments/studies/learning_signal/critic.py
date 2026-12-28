"""Study-only credit. No value, target, or privileged feature enters the policy."""

import itertools

import torch
from torch import nn
from torch.nn import functional as F

from motionlab.tasks.squat import temporal_credit
from motionlab.training.objective import normalize_pairs

from .control import outputs

GAMMA, LAMBDA = 0.995, 0.95
HORIZONS = (1, 3, 6)
OBS, MEMORY, ACTIONS = 429, 192, 354


def ends(active):
    return active & ~torch.cat((active[1:], torch.zeros_like(active[:1])))


def rewards(batch, data):
    """No re-use of the original pair advantage. Score is paid exactly once."""
    o = batch.outcome
    delta = temporal_credit(data, o["valid"], 400.0, 4, discount=0.0)
    return 0.5 * (delta + ends(batch.active) * o["score"]).float()


def gae(r, v, active, *, truncated=None, bootstrap=None, gamma=GAMMA, lam=LAMBDA):
    """One contiguous physical prefix per column. A time-limit needs its own value."""
    if v.shape != r.shape or active.shape != r.shape:
        raise ValueError("Unaligned transitions")
    if (truncated is None) != (bootstrap is None):
        raise ValueError("Truncation needs a post-action bootstrap")
    if (active[1:] & ~active[:-1]).any():
        raise ValueError("Resets must be separate lanes")
    done = ends(active)
    bonus = 0.0
    if truncated is not None:
        if truncated.shape != r.shape[1:] or bootstrap.shape != truncated.shape:
            raise ValueError("Bad bootstrap")
        bonus = torch.where(done & truncated, gamma * bootstrap, 0.0)
    value = torch.where(active, v, 0.0)
    next_v = torch.cat((value[1:], torch.zeros_like(value[:1])))
    paid = torch.where(active, r + bonus, 0.0)
    delta = paid + gamma * next_v - value
    indices = torch.arange(len(active), device=r.device)
    power = (indices[None, :] - indices[:, None]).clamp_min(0).to(r.dtype)
    advantage = (gamma * lam) ** power
    mc = gamma**power
    return advantage.triu() @ delta, mc.triu() @ paid


def current(data, block=4):
    """Pre-action velocity in m/s (z positive down), support, depth, peak, margin, time."""
    t = torch.arange(0, len(data), block, device=data.device)

    def past(values):
        return torch.cat([torch.zeros_like(values[:1]), values[t[1:] - 1]], 0)

    s = past(data)
    velocity = torch.diff(s[..., :3], dim=0, prepend=s[:1, :, :3]) / (10.0 * block)
    peak = past(data[..., 2].cummax(0).values).clamp_min(0)
    time = (1.0 - t.float()[:, None] / len(data)).expand_as(peak)
    extras = torch.stack(
        (
            s[..., 10] / 400,
            s[..., 2] / 400,
            peak / 400,
            (s[..., 8] / 5).clamp(-4, 4),
            time,
        ),
        -1,
    )
    return torch.cat((velocity, extras), -1).float()


def future_targets(z, active):
    """Future labels come from real observations at exact decision times."""
    t = torch.arange(len(z), device=z.device)
    ix = t[:, None] + t.new_tensor(HORIZONS)
    ix_safe = ix.clamp_max(len(z) - 1)
    mask = (ix < len(z))[:, :, None] & active[ix_safe] & active[:, None]
    dz = z[ix_safe] - z[:, None]
    return torch.where(mask[..., None], dz, 0.0).transpose(1, 2), mask.transpose(1, 2)


def network(dims, out):
    layers = []
    for a, b in itertools.pairwise(dims):
        layers.extend([nn.Linear(a, b), nn.LayerNorm(b), nn.SiLU()])
    layers.append(nn.Linear(dims[-1], out))
    return nn.Sequential(*layers)


def prediction_loss(head, hidden, commands, label, mask):
    pred = head(torch.cat((hidden, commands), -1)).reshape_as(label)
    error = F.smooth_l1_loss(pred, label, reduction="none").mean(-1)
    return (error * mask).sum(-1) / mask.sum(-1).clamp_min(1)


class Estimator:
    def __init__(self, arm, device, seed):
        self.aux = arm == "forecast"
        self.arm = arm
        self.rng = torch.Generator(device=device).manual_seed(seed + 302)
        self.critic = self.pred = None
        dims = [OBS + 4 + MEMORY + 8, 512, 512, 256, 128]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 301)
            if arm in ("value", "value_mix", "forecast"):
                self.critic = network(dims, 1).to(device)
                nn.init.zeros_(self.critic[-1].weight)
                nn.init.zeros_(self.critic[-1].bias)
                self.opt = torch.optim.Adam(self.critic.parameters(), lr=3e-4)
            if self.aux:
                self.pred = network([MEMORY + ACTIONS, 256], OBS * len(HORIZONS)).to(
                    device
                )
                self.fit = torch.optim.Adam(self.pred.parameters(), lr=3e-4)
        self.spec = {
            "arm": arm,
            "gamma": GAMMA,
            "trace": LAMBDA,
            "critic_dims": dims if self.critic else None,
            "lr": 3e-4,
            "horizons_ms": [40, 120, 240] if self.aux else [],
            "auxiliary": 0.1 if self.aux else 0,
            "reward": "0.5 * delta + 0.5 * terminal_once",
            "value_target": "lambda_return",
        }

    def state_dict(self):
        result = {"rng": self.rng.get_state()}
        for k in ("critic", "opt", "pred", "fit"):
            v = getattr(self, k, None)
            if v is not None:
                result[k] = v.state_dict()
        return result

    def load_state_dict(self, state):
        if set(state) != set(self.state_dict()):
            raise ValueError("Different training heads")
        self.rng.set_state(state["rng"])
        for k in state.keys() - {"rng"}:
            getattr(self, k).load_state_dict(state[k])

    @torch.no_grad()
    def estimate(self, learner, batch, data, target, i):
        r = rewards(batch, data)
        a = batch.active
        enabled = self.critic is not None
        v = torch.zeros_like(r)
        if enabled:
            motor = learner.actor.motor
            b = motor.body
            z = (batch.state[..., b.indices].float() - b.center) / b.scale
            condition = (batch.condition.float() - motor.origin) / motor.units
            _, h = outputs(learner.actor, batch)
            f = torch.cat(
                (z, condition.expand(*a.shape, -1), h.detach(), current(data)), -1
            )
            x = f[a]
            v[a] = self.critic(x).squeeze(-1)
        # This study ends at the actual end of a squat, never a rollout time limit.
        raw, mc = gae(r, v, a)
        if self.arm == "pair_return":
            weights = normalize_pairs(raw, a)
        else:
            vals = raw[a]
            weights = (raw - vals.mean()) / vals.std(unbiased=False).clamp_min(1e-6)
        batch.outcome["decision_advantage"] = weights.masked_fill(~a, 0.0)
        trace = {"reward": r, "return_mc": mc, "value_pre": v, "gae": raw}
        log = {"mc_mean": float(mc[a].mean()), "advantage_sd": float(raw[a].std())}
        if not enabled:
            return log, trace
        y = (v + raw)[a]
        actual = mc[a]
        diff = actual - v[a]
        log.update(
            value_rmse=float(diff.square().mean().sqrt()),
            value_ev=float(1 - diff.var() / actual.var().clamp_min(1e-8)),
            value_target_rmse=float((mc - v)[a & target].square().mean().sqrt()),
            critic_before=float(F.smooth_l1_loss(v[a], y)),
        )
        if self.aux:
            self.commands = (
                (batch.mean + batch.sigma * batch.noise).clamp(0, 1).detach()
            )
            self.label, self.valid = future_targets(z.detach(), a)
            self.pred.requires_grad_(True)
            hp, cmd, label, mask = h[a], self.commands[a], self.label[a], self.valid[a]
            log.update(
                aux_before=float(
                    prediction_loss(self.pred, hp, cmd, label, mask).mean()
                ),
                label_count=mask.sum(0).tolist(),
            )
        order = torch.randperm(len(x), generator=self.rng, device=x.device)
        with torch.enable_grad():
            for ix in order.split(2048):
                self.opt.zero_grad(set_to_none=True)
                F.smooth_l1_loss(self.critic(x[ix]).squeeze(-1), y[ix]).backward()
                self.opt.step()
                if self.aux:
                    self.fit.zero_grad(set_to_none=True)
                    prediction_loss(
                        self.pred, hp[ix], cmd[ix], label[ix], mask[ix]
                    ).mean().backward()
                    self.fit.step()
        log["critic_after"] = float(F.smooth_l1_loss(self.critic(x).squeeze(-1), y))
        if self.aux:
            self.pred.requires_grad_(False)
            log["aux_after"] = float(
                prediction_loss(self.pred, hp, cmd, label, mask).mean()
            )
        return log, trace

    def forecast_loss(self, memory, sl, target, active, focus):
        # Same actual command in every replay, gradient only through current memory.
        loss = prediction_loss(
            self.pred, memory, self.commands[sl], self.label[sl], self.valid[sl]
        )
        if focus:
            loss = loss * target * (active.sum() / (active & target).sum().clamp_min(1))
        return loss * self.spec["auxiliary"]
