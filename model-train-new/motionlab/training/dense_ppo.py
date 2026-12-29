"""Full-population PPO with independent actor and critic optimizers.

The body, target, credit, reset and valid-prefix code is shared with the token
policy. Only the dense expert uses this optimizer and output-matrix noise law.
"""

import math
from copy import deepcopy

import torch
from torch.nn import functional as F

from motionlab.models.dense_expert import flatten
from motionlab.training.output_lattice import (
    OutputLattice,
    joint_kl,
    law,
    log_probability,
)
from motionlab.training.sagittal import Sagittal


class Optimizers:
    def __init__(self, policy, actor_lr, value_lr):
        self.actor = torch.optim.Adam(policy.actor.parameters(), lr=actor_lr)
        self.critic = torch.optim.Adam(policy.critic.parameters(), lr=value_lr)

    def state_dict(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}

    def load_state_dict(self, state):
        if set(state) != {"actor", "critic"}:
            raise ValueError("Need separate actor and critic optimizer states")
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])


class DensePPO:
    def __init__(self, policy, args):
        self.policy = policy
        self.opt = Optimizers(policy, args.lr, args.value_lr)
        self.clip = args.clip_epsilon
        self.grad_limit = args.policy_grad_clip
        self.chunk = args.chunk_size
        self.kl_budget = getattr(args, "expert_kl", None)
        self.mirror_weight = getattr(args, "mirror_weight", 0.0)
        self.mirror = Sagittal(policy.actor) if self.mirror_weight else None


@torch.no_grad()
def bounded_actor_step(actor, optimizer, measure, limit):
    """Bound the whole Gaussian (means, noise logs and output basis).

    The caller has already checked the normalizer. Adam moments are independent
    of the learning rate; scaling this displacement scales only the current step.
    """
    parameters = list(actor.parameters())
    origin = [p.clone() for p in parameters]
    state = deepcopy(optimizer.state_dict())
    optimizer.step()
    proposal = None
    for i in range(9):
        scale = 0.5**i
        if i:
            if proposal is None:
                proposal = [p.clone() for p in parameters]
            for p, old, new in zip(parameters, origin, proposal, strict=True):
                p.copy_(torch.lerp(old, new, scale))
        kl = measure()
        if math.isfinite(kl) and kl <= limit:
            return scale, kl
    for p, v in zip(parameters, origin, strict=True):
        p.copy_(v)
    optimizer.load_state_dict(state)
    return 0.0, measure()


def pack(parts):
    x = torch.cat([flatten(b.frames, b.condition) for b in parts])
    sample, mean, returns, adv, rewards = (
        torch.cat([getattr(b, k) for b in parts])
        for k in ("samples", "mean", "returns", "advantage", "reward")
    )
    parts.clear()
    if len(x) < 2 or len(x) != len(adv):
        raise ValueError("Need at least two valid decisions")
    advantage = (adv - adv.mean()) / adv.std().clamp_min(1e-8)
    return x, sample, mean, returns, advantage, rewards


def update(ppo, parts, execution, lattice, epochs):
    if (
        not parts
        or epochs < 1
        or not isinstance(lattice, OutputLattice)
        or ppo.policy is not execution.master
    ):
        raise ValueError("Expected output-matrix Lattice and one frozen population")
    x, sample, mean, returns, adv, rewards = pack(parts)
    n = len(x)
    policy = ppo.policy
    opt = ppo.opt
    prior = lattice.snapshot(policy)
    net = execution.net
    device = execution.device
    batches = list(range(0, n, ppo.chunk))
    mirrored = ppo.mirror.reflect(x) if ppo.mirror is not None else None

    @torch.no_grad()
    def divergence():
        if net is not policy:
            net.actor.load_state_dict(policy.actor.state_dict())
        proposed = torch.cat(
            [
                net.actor.unbounded(x[start : start + ppo.chunk].to(device)).cpu()
                for start in batches
            ]
        )
        return joint_kl(old, mean, law(policy.actor)[0], proposed)

    @torch.no_grad()
    def measure():
        execution.sync()
        proposed, value = [], []
        for start in batches:
            inputs = x[start : start + ppo.chunk].to(device)
            proposed.append(net.actor.unbounded(inputs).cpu())
            value.append(net.critic(inputs).squeeze(-1).cpu())
        proposed = torch.cat(proposed)
        factor, share = law(policy.actor)
        ratio = (log_probability(factor, proposed, sample) - old_lp).exp()
        kl = joint_kl(old, mean, factor, proposed)
        loss = float(F.mse_loss(torch.cat(value), returns))
        return loss, ratio, kl, share

    with torch.no_grad():
        old, share = law(policy.actor)
        old_lp = log_probability(old, mean, sample)
        before, replay, _, _ = measure()
        error = (replay - 1).abs().max().item()
        if not math.isfinite(error) or error > 0.005:
            raise ValueError(f"On-policy replay drift {error}")

    # The old prediction above uses the exact behavior normalization. The
    # reference implementation updates population moments on actor training
    # forwards only, including repeated epochs on the same frozen data.
    epoch_stats = []
    scales = []
    train_actor = True
    guard = ppo.kl_budget
    norm_updated = False
    for epoch in range(epochs):
        opt.actor.zero_grad(set_to_none=True)
        opt.critic.zero_grad(set_to_none=True)
        execution.zero()
        clipped = 0
        surrogate = mse = 0.0
        symmetry = 0.0
        if guard and epoch == 0:
            # Freeze moments during every re-use of this population. Include
            # their effect in KL; a moving normalizer can exceed the budget alone.
            saved_norm = deepcopy(policy.actor.norm.state_dict())
            policy.actor.norm.observe(x)
            if divergence() > guard * 0.5:
                policy.actor.norm.load_state_dict(saved_norm)
                execution.sync()
            else:
                norm_updated = True
        for start in batches:
            sl = slice(start, start + ppo.chunk)
            inputs = x[sl]
            if not guard:
                policy.actor.norm.observe(inputs)
                if net is not policy:
                    net.actor.norm.load_state_dict(policy.actor.norm.state_dict())
            inputs = inputs.to(device)
            value = net.critic(inputs).squeeze(-1).cpu()
            v = F.mse_loss(value, returns[sl], reduction="sum") / n
            mse += float(v.detach())
            if not train_actor:
                v.backward()
                continue
            predicted = net.actor.unbounded(inputs).cpu()
            factor, _ = law(policy.actor)
            ratio = (log_probability(factor, predicted, sample[sl]) - old_lp[sl]).exp()
            clipped += int(((ratio.detach() - 1).abs() > ppo.clip).sum())
            objective = (
                -torch.minimum(
                    ratio * adv[sl], ratio.clamp(1 - ppo.clip, 1 + ppo.clip) * adv[sl]
                ).sum()
                / n
            )
            surrogate += float(objective.detach())
            if mirrored is not None:
                reflected = net.actor.unbounded(mirrored[sl].to(device)).cpu()
                aux = ppo.mirror.loss(predicted, reflected) * len(inputs) / n
                symmetry += float(aux.detach())
                objective = objective + ppo.mirror_weight * aux
            # No shared parameters. One backward pass sums the two independent
            # gradients without coupling the value rate or norm to the actor.
            (v + objective).backward()
        execution.merge()
        grad = torch.nn.utils.clip_grad_norm_(
            policy.actor.parameters(), ppo.grad_limit, error_if_nonfinite=True
        )
        if not math.isfinite(mse + surrogate + symmetry):
            raise FloatingPointError("Invalid PPO objective")
        opt.critic.step()
        diagnostics = {}
        if guard and train_actor:
            scale, kl = bounded_actor_step(policy.actor, opt.actor, divergence, guard)
            diagnostics = {"actor_scale": scale, "post_kl": kl}
            train_actor = bool(scale) and kl < guard * 0.95
            scales.append(scale)
        elif guard:
            diagnostics = {"actor_scale": 0.0, "critic_only": True}
            scales.append(0.0)
        else:
            opt.actor.step()
            scales.append(1.0)
        if mirrored is not None and not diagnostics.get("critic_only"):
            diagnostics["mirror_mse"] = symmetry / policy.actor.muscles
        execution.sync()
        epoch_stats.append(
            {
                "epoch": epoch + 1,
                "surrogate": surrogate,
                "clip_fraction": clipped / n,
                "actor_grad_norm": float(grad),
                "mse": mse,
                **diagnostics,
            }
        )
    after, ratio, kl, share_after = measure()
    if not math.isfinite(kl + after) or not torch.isfinite(ratio).all():
        raise FloatingPointError("Invalid proposal after expert update")
    if guard and kl > guard + 1e-8:
        raise RuntimeError("Final distribution exceeded the actor KL budget")
    result = {
        "decisions": n,
        "epochs": epochs,
        "accepted": sum(s > 0 for s in scales),
        "scales": scales,
        **({"norm_updated": norm_updated, "critic_epochs": epochs} if guard else {}),
        "replay_error": error,
        "joint_kl": kl,
        "value_before": before,
        "value_after": after,
        "clip_fraction": float(((ratio - 1).abs() > ppo.clip).double().mean()),
        "mean_reward": float(rewards.double().mean()),
        "lattice_share_before": share,
        "lattice_share_after": share_after,
        "command_fraction_zero": float((sample <= 0).float().mean()),
        "command_fraction_one": float((sample >= 1).float().mean()),
        "expert_epochs": epoch_stats,
        "normalizer_count": int(policy.actor.norm.count),
    }
    for key, p in policy.lattice_log.items():
        delta = (p.detach() - prior[key]).abs()
        result[f"lattice_{key}_updated"] = int(delta.count_nonzero())
        result[f"lattice_{key}_max_delta"] = float(delta.max())
    return result
