"""Study 53 ablations. No change to the inference policy or environment."""

import torch

from motionlab.data.artifacts import sha
from motionlab.evaluation.evidence import training_baseline
from motionlab.models import MusclePolicy
from motionlab.models.policies import load_policy
from motionlab.tasks.squat import temporal_credit, terminal
from motionlab.training.ppo import advantages

ARMS = {
    "legacy": (False, False, False),
    "full": (True, True, True),
    "raw": (False, True, True),
    "terminal": (True, False, True),
    "free": (True, True, False),
}


def normalize_pairs(values, active):
    if values.shape != active.shape or values.ndim != 2 or values.shape[1] % 2:
        raise ValueError("Expected decision-by-paired-batch values")
    a, b = values.float().chunk(2, dim=1)
    diff = (a - b) / 2.0
    both = torch.cat((diff, -diff), 1)
    rms = (both.square() * active).sum() / active.sum().clamp_min(1)
    return both / rms.sqrt().clamp_min(1e-6)


@torch.no_grad()
def attach(batch, goal, block, bounded, phase):
    o = batch.outcome
    data = o.pop("measures")
    z = data[:, :, 2]
    legacy = o["score"]
    bounded_score = terminal(
        o["hit"],
        o["depth"],
        o["valid"],
        len(data),
        goal,
        z[-50:].abs().amax(0),
        torch.diff(z[-51:], dim=0).abs().amax(0) * 100.0,
        (data[-50:, :, 4:6] - data[0, :, 4:6]).abs().amax((0, 2)),
    )
    if bounded:
        o["score"] = bounded_score
    a = advantages(o["score"])
    step = temporal_credit(data, o["valid"], goal, block)
    local = normalize_pairs(step, batch.active)
    if phase:
        o["decision_advantage"] = 0.5 * (a[None, :] + local)
    raw = batch.mean + batch.noise * batch.sigma
    mask = batch.active
    log = {
        "legacy_return": float(legacy.mean()),
        "bounded_return": float(bounded_score.mean()),
        "clipped_actions": float(
            (((raw < 0) | (raw > 1)).float().mean(-1) * mask).sum() / mask.sum()
        ),
        "positive_pair_gap": int((a > 0).sum()),
    }
    # Logging by elapsed time is descriptive only; it never enters the policy.
    for i, values in enumerate(local.tensor_split(4, dim=0)):
        part = mask.tensor_split(4, dim=0)[i]
        log[f"credit_abs_{i}"] = float(
            (part * values.abs()).sum() / part.sum().clamp_min(1)
        )
        log[f"active_{i}"] = int(part.sum())
    return log


class Objective:
    def __init__(self, arm, student, certificates, ids, device):
        self.bounded, self.phase, self.keep = ARMS[arm]
        net, meta = load_policy(student)
        self.block = meta["block"]
        self.goal = meta["goal"]
        self.spec = {
            "version": 1,
            "arm": arm,
            "certificates": sha(certificates),
            "anchor_weight": float(self.keep),
        }
        self.reference = (
            MusclePolicy(net).to(device).eval().requires_grad_(False)
            if self.keep
            else None
        )
        protected = training_baseline(certificates).passed
        if not protected.issubset(ids) or not protected:
            raise ValueError("Guard belongs to a different training split")
        self.protected = torch.tensor([k in protected for k in ids], device=device)
        self.spec["original_successes"] = len(protected)

    @torch.no_grad()
    def __call__(self, batch, indices):
        log = attach(batch, self.goal, self.block, self.bounded, self.phase)
        if self.keep:
            # Both policies observe the exact same rollout states. The reference
            # never controls a body or provides a reward at inference.
            old = self.reference
            context = old.context(batch.condition, batch.state[0])
            memory = None
            outputs = []
            for state in batch.state:
                action, memory = old(state, context, memory)
                outputs.append(action)
            ref = torch.stack(outputs)
            weight = self.protected[indices].float()
            batch.outcome.update(anchor=ref, anchor_weight=weight)
            active = batch.active * weight[None, :]
            log["protected_drift_rms"] = float(
                (
                    ((ref - batch.mean).square().mean(-1) * active).sum()
                    / active.sum().clamp_min(1)
                ).sqrt()
            )
        return log
