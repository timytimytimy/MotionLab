"""Separate the training stop from strict certification on identical standing goals."""

from dataclasses import replace

import numpy as np
import torch

from motionlab.evaluation.atg_preview import TRACK
from motionlab.evaluation.decision_trace import describe
from motionlab.evaluation.phase_starts import Start
from motionlab.evaluation.tracking import assess
from motionlab.infra.landmarks import Landmarks
from motionlab.infra.native import NativeWorld
from motionlab.tasks.tracking import Targets
from motionlab.training.tracking_rollout import rollout


@torch.no_grad()
def standing(policy, model, ref, rules, step):
    """Individually restart native, turn off noise and retain the next-frame input."""
    world = NativeWorld(model, 1, 1, trace_limits=rules.progress)
    try:
        reader = Landmarks(world, TRACK, ("sacrum", "lumbar1"))
        starts = [Start(0, 0, 0, ref.standing)]
        plan = Targets(world, [ref], starts, ref.steps, subframes=True)
        weight = torch.tensor(
            [-model.opt.gravity[2] * model.body_subtreemass[1]], dtype=world.dtype
        )
        episode = rollout(policy, reader, plan, weight, rules=rules)
        relaxed = describe(episode, starts, [ref], step)[0]
    finally:
        world.close()
    result = []
    for name, initial in (
        ("recruit", ref.standing),
        ("zero", np.r_[ref.standing[: -model.na], np.zeros(model.na)]),
    ):
        strict = assess(policy.actor, model, replace(ref, standing=initial))
        row = dict(step=step, activation=name, **strict)
        row.update(strict40=strict["valid_ticks"] >= 4)
        # The reference duration alone cannot certify a squat, especially if
        # a too-shallow pose still fits inside the 15 cm marker radius.
        row["reached_and_returned"] = bool(
            strict["full_period"]
            and strict["returned"]
            and strict["depth_mm"] >= strict["reference_mm"]
        )
        if (name == "zero") == rules.zero:
            row.update({"training_" + k: v for k, v in relaxed.items()})
        result.append(row)
    return result
