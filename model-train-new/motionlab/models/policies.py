"""Validated loader for the existing state-dictionary checkpoint formats."""

import mujoco as mj
import torch

from motionlab.models import FamilyMotor, MusclePolicy


def load_policy(weights):
    record = torch.load(weights, map_location="cpu", weights_only=True)
    if record.get("architecture") == "muscle-ppo-v1":
        return MusclePolicy.from_record(record)
    if record.get("architecture") == "family-ppo-v1":
        from motionlab.models.latent import FamilyActor

        return FamilyActor.from_record(record)
    if (
        record.get("architecture") != "conditional-muscle-v1"
        or record.get("mujoco") != mj.__version__
    ):
        raise ValueError("Incompatible policy or physics version")
    return FamilyMotor.from_state(record.pop("state")), record
