"""Shared-encoder PPO with learned per-muscle deviations and exact causal replay."""

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from motionlab.training.lattice import Lattice
from motionlab.training.online import divergence, gae, ratio


@dataclass
class Sequence:
    state: torch.Tensor
    context: tuple
    issued: torch.Tensor
    raw: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor
    value: torch.Tensor
    reward: torch.Tensor
    duration: torch.Tensor
    terminal: torch.Tensor
    bootstrap: torch.Tensor
    lattice: Lattice | None = None
    rows: torch.Tensor | None = None
    lattice_log: dict[str, torch.Tensor] | None = None

    def replay(self, policy):
        if self.lattice is not None:
            return self.lattice.replay(
                policy,
                self.state,
                self.context,
                self.issued,
                live=(self.duration > 0) if self.lattice_log is not None else None,
            )
        return policy(self.state, self.context, executed=self.issued)

    def returns(self, *, gamma=0.995, lam=0.95):
        if (self.lattice is None) != (self.rows is None):
            raise ValueError("Missing exploration law or sampled features")
        live = self.duration > 0
        if (
            not live.any()
            or (live[1:] & (~live[:-1] | self.terminal[:-1])).any()
            or (self.terminal & ~live).any()
            or (self.duration > 1).any()
            or (self.duration < 0).any()
            or not torch.isfinite(self.duration).all()
        ):
            raise ValueError("Rollouts must contain contiguous prefixes")
        if not torch.equal(self.issued[live], self.raw[live].clamp(0, 1)):
            raise ValueError("Replay must use the bounded executed action")
        a = gae(
            self.reward,
            self.value,
            self.duration,
            self.terminal,
            self.bootstrap,
            gamma,
            lam,
        )
        target = (a + self.value)[live]
        return live, target, a[live]

    def targets(self):
        live, target, signal = self.returns()
        centered = (signal - signal.mean()) / signal.std(unbiased=False).clamp_min(1e-8)
        return live, target, centered


class TrackingPPO:
    """One budgeted PPO update. Never infer a law for clipped actuator values."""

    def __init__(self, policy, lr=2e-6, max_kl=0.025):
        if (
            not all(p.requires_grad for p in policy.parameters())
            or lr <= 0
            or max_kl <= 0
        ):
            raise ValueError("Require an unfrozen actor-critic and positive budgets")
        self.policy = policy
        self.opt = torch.optim.Adam(policy.parameters(), lr=lr)
        self.max_kl = max_kl

    @staticmethod
    def loss(r, adv, prediction, target):
        obj = torch.minimum(r * adv, r.clamp(0.8, 1.2) * adv)
        value = F.smooth_l1_loss(prediction, target)
        return -obj.mean() + 0.5 * value, value, r

    @torch.no_grad()
    def guarded_step(self, measure):
        """One Adam proposal, checked against the full on-policy distribution."""
        import math

        params = list(self.policy.parameters())
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        start = [p.detach().clone() for p in params]
        optimizer = deepcopy(self.opt.state_dict())
        self.opt.step()
        direction = [p - v for p, v in zip(params, start, strict=True)]
        for idx in range(8):
            scale = 0.5**idx
            for p, v, delta in zip(params, start, direction, strict=True):
                p.copy_(v + scale * delta)
            kl = measure()
            if math.isfinite(kl) and kl <= self.max_kl:
                return kl, scale
        for p, v in zip(params, start, strict=True):
            p.copy_(v)
        self.opt.load_state_dict(optimizer)
        return None

    def update(self, batch, epochs=2):
        if epochs < 1:
            raise ValueError("No update requested")
        live, target, adv = batch.targets()
        old = batch.mean[live]
        old_log = batch.std[live].log()
        sample = batch.raw[live]
        logs = self.policy.lattice_log
        prior_logs = batch.lattice_log
        if (logs is None) != (prior_logs is None) or (
            logs is not None and (batch.lattice is None or set(logs) != set(prior_logs))
        ):
            raise ValueError("Missing or mismatched Lattice behavior scales")

        if batch.lattice is not None:

            def law(out, scales):
                return batch.lattice.law(
                    out.mean, out.std, out.rows, batch.raw, live, logs=scales
                )

            previous = law(batch, prior_logs)
            old_prob = previous.log_prob(sample.double())

        def likelihood(out):
            if batch.lattice is not None:
                return (law(out, logs).log_prob(sample.double()) - old_prob).exp()
            return ratio(sample, old, old_log, out.mean[live], out.std[live].log())

        def joint_kl(out):
            if batch.lattice is not None:
                return torch.distributions.kl_divergence(
                    previous, law(out, logs)
                ).mean()
            return divergence(old, old_log, out.mean[live], out.std[live].log()).mean()

        def loss(out):
            r = likelihood(out)
            return self.loss(r, adv, out.value[live], target)

        accepted = 0
        with torch.no_grad():
            before = batch.replay(self.policy)
            replay_error = (likelihood(before) - 1).abs().max()
            if not torch.isfinite(replay_error) or replay_error > 0.005:
                raise ValueError(f"On-policy replay drift {float(replay_error)}")
            value_before = loss(before)[1].item()
            kl = 0.0

        def measure():
            after = batch.replay(self.policy)
            return (
                joint_kl(after).item()
                if torch.isfinite(after.value[live]).all()
                else float("inf")
            )

        for _ in range(epochs):
            self.opt.zero_grad(set_to_none=True)
            obj, _, _ = loss(batch.replay(self.policy))
            obj.backward()
            candidate = self.guarded_step(measure)
            if candidate is None:
                break
            kl, _ = candidate
            accepted += 1
        with torch.no_grad():
            final = batch.replay(self.policy)
            _, value, ratios = loss(final)
            exploration = {}
            if logs is not None:
                for branch, param in logs.items():
                    change = (param - prior_logs[branch]).abs()
                    exploration[f"lattice_{branch}_updated"] = int(
                        change.count_nonzero()
                    )
                    exploration[f"lattice_{branch}_max_delta"] = change.max().item()
                for label, out, scales in (
                    ("before", batch, prior_logs),
                    ("after", final, logs),
                ):
                    exploration[f"lattice_share_{label}"] = (
                        batch.lattice.variance_share(
                            out.std[live], out.rows[live], scales
                        )
                    )
            return dict(
                **exploration,
                accepted=accepted,
                epochs=epochs,
                replay_error=replay_error.item(),
                joint_kl=kl,
                clip_fraction=((ratios - 1).abs() > 0.2).float().mean().item(),
                value_before=value_before,
                value_after=value.item(),
                mean_reward=batch.reward[live].mean().item(),
                decisions=int(live.sum()),
                terminal=int(batch.terminal.sum()),
                bootstrap_count=int((~batch.terminal.any(0) & live.any(0)).sum()),
            )
