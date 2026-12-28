"""Attribution diagnostics on the same valid decisions, without additional physics."""

from pathlib import Path

import torch

from motionlab.data.artifacts import write_csv
from motionlab.data.cohort import labels, training
from motionlab.training.objective import Objective
from motionlab.training.ppo import replay, trainable

from .protocol import TARGET


@torch.no_grad()
def outputs(actor, batch):
    context = actor.context(batch.condition, batch.state[0])
    h = None
    actions = []
    memory = []
    for state in batch.state:
        u, h = actor(state, context, h)
        actions.append(u)
        memory.append(h)
    return torch.stack(actions), torch.stack(memory)


def conflict(learner, batch, focus):
    """Compare unmodified PPO gradients at the shared start, without taking a step."""
    actor, opt = learner.actor, learner.optimizer
    params = trainable(actor)
    adv = batch.outcome["decision_advantage"]
    anchor = batch.outcome.pop("anchor", None)

    def direction(selection):
        opt.zero_grad(set_to_none=True)
        batch.outcome["decision_advantage"] = adv * selection
        replay(actor, batch, grad=True)
        return {k: p.grad.detach() for k, p in params.items()}

    try:
        a = direction(focus)
        b = direction(~focus)
        dot = torch.stack(
            [
                torch.stack(
                    (
                        v.flatten() @ b[k].flatten(),
                        v.square().sum(),
                        b[k].square().sum(),
                    )
                )
                for k, v in a.items()
            ]
        )

        def cosine(q):
            return float(q[0] / (q[1] * q[2]).sqrt().clamp_min(1e-20))

        total = dot.sum(0)
        return {
            "cosine": cosine(total),
            "by_layer": {k: cosine(r) for k, r in zip(a, dot, strict=True)},
            "rest_to_target": float((total[2] / total[1].clamp_min(1e-20)).sqrt()),
        }
    finally:
        batch.outcome["decision_advantage"] = adv
        if anchor is not None:
            batch.outcome["anchor"] = anchor
        opt.zero_grad(set_to_none=True)


def average(x, mask):
    return float(x.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1))


class Control:
    def __init__(
        self,
        meta,
        cases,
        device,
        folder,
        *,
        focus=True,
        estimator=None,
        noise=None,
        guarded=True,
        coverage=False,
    ):
        all_ids = labels(training(meta["conditions"], 256))
        ids = labels(cases)
        self.focus = focus
        self.estimator = estimator
        self.training_state = estimator if estimator and estimator.critic else None
        self.noise_process = noise
        self.base = Objective(
            "full" if guarded else "free",
            Path("student.pt"),
            Path("baseline256.csv"),
            all_ids,
            device,
        )
        self.base.protected = self.base.protected[[all_ids.index(k) for k in ids]]
        self.target = ids.index(TARGET)
        self.folder = folder
        self.spec = dict(
            self.base.spec,
            scope="focus" if focus else "mix",
            target=TARGET,
            sampled_protected=int(self.base.protected.sum()),
            estimator=estimator.spec if estimator else "paired_full",
            process=noise.spec if noise else "independent",
            version=2,
        )

        if coverage:
            self.spec.update(
                protective_cohort="94-old-plus-target", allocation_seed=561
            )

    def before_update(self, learner, batch, idx, i):
        o = batch.outcome
        data = o["measures"]
        log = self.base(batch, idx)
        target = idx == self.target
        self.mask = target
        self.trace = {}
        if self.estimator:
            report, self.trace = self.estimator.estimate(
                learner, batch, data, target, i
            )
            log.update(report)
        if self.noise_process is not None:
            batch.replay_terms = self.terms
        if i == 0:
            log["direction"] = conflict(learner, batch, target)
        if self.focus:
            # All sampled stances, emissions, and updates remain matched. Only
            # target policy credit is selected. The baseline anchor remains intact.
            weight = batch.active.sum() / (batch.active * target).sum().clamp_min(1)
            o["decision_advantage"] = o["decision_advantage"] * target * weight
        log.update(
            target_n=int(target.sum()),
            target_hits=int(o["hit"][target].sum()),
            target_valid=float(o["valid"][target].float().mean()),
            target_return=float(o["score"][target].mean()),
            target_peak=float(o["depth"][target].mean()),
            target_home=int(o["returned"][target].sum()),
        )
        if self.estimator and self.estimator.aux:
            batch.replay_terms = self.terms
        return log

    def terms(self, batch, sl, current, memory, weights, previous):
        from motionlab.training.ppo import surrogate

        drift = current - batch.mean[sl]
        noise = batch.noise[sl]
        if self.noise_process is not None:
            last = sl.start - 1
            drift = self.noise_process.whiten(
                drift,
                None if previous is None else previous - batch.mean[last : last + 1],
            )
            noise = self.noise_process.whiten(
                noise, None if previous is None else batch.noise[last : last + 1]
            )
        loss, kl, clip = surrogate(
            drift, torch.zeros_like(drift), noise, batch.sigma, weights
        )
        if self.estimator and self.estimator.aux:
            loss = loss + self.estimator.forecast_loss(
                memory, sl, self.mask, batch.active, self.focus
            )
        return loss, kl, clip

    @torch.no_grad()
    def after_update(self, learner, batch, idx, i):
        mean, _h = outputs(learner.actor, batch)
        eps = batch.noise
        drift = (mean - batch.mean) / batch.sigma
        if self.noise_process is not None:
            drift = self.noise_process.whiten(drift)
            eps = self.noise_process.whiten(eps)
        change = (drift * eps - 0.5 * drift.square()).sum(-1)
        active = batch.active & self.mask
        wins = batch.outcome["hit"]
        adv = batch.outcome["decision_advantage"]
        stats = {}
        for name, chosen in [("success", wins), ("failure", ~wins)]:
            for phase, lo, hi in [
                ("down", 0, 40),
                ("brake", 40, 60),
                ("up", 60, 100),
                ("home", 100, len(active)),
            ]:
                mask = active[lo:hi] & chosen
                stats[name + "_" + phase] = [
                    int(mask.sum()),
                    average(change[lo:hi], mask),
                    average(adv[lo:hi], mask),
                ]
        if i in (0, 3, 7, 15):
            rows = []
            columns = dict(active=active, log_ratio=change, advantage=adv, **self.trace)
            for ok in [True, False]:
                ids = (self.mask & (wins == ok)).nonzero().flatten()
                if len(ids):
                    lane = int(ids[0])
                    series = torch.stack(
                        [v[:, lane] for v in columns.values()], 1
                    ).tolist()
                    for t, vals in enumerate(series):
                        if vals[0]:
                            rows.append(
                                dict(
                                    lane=lane,
                                    hit=int(ok),
                                    ms=40 * t,
                                    **dict(zip(columns, vals, strict=True)),
                                )
                            )
            write_csv(self.folder / f"decisions-{i + 1}.csv", rows)
        return {"log_probability": stats}
