"""Experiment 12: three independent binary factors on experiment 11 pulse."""

from itertools import product

FACTORS = ("ground", "progress", "archive")
ARMS = {
    "_".join(k for k, on in zip(FACTORS, bits) if on) or "parent": dict(
        zip(FACTORS, bits)
    )
    for bits in product((False, True), repeat=3)
}
FULL = "_".join(FACTORS)
# Separate, post-hoc test. Keep the original eight-cell matrix immutable.
CANDIDATES = {**ARMS, "screened": {**ARMS[FULL], "min_future": 8}}
NAMES = {"ground": "分脚合力", "progress": "进度对齐", "archive": "真实分叉"}
LABELS = {
    name: "＋".join(NAMES[k] for k in FACTORS if row[k]) or "原脉冲组"
    for name, row in ARMS.items()
}
LABELS[FULL] = "三项组合"


def load_policy(net, path, expected=None):
    """Observation mode travels with the weights. Bare weights remain legacy."""
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    arm = checkpoint.get("cycle")
    if expected is not None and arm != expected:
        raise ValueError(f"Expected {expected}, got {arm}")
    if arm is not None:
        if checkpoint["factors"] != CANDIDATES[arm]:
            raise ValueError("Inconsistent observation or training options")
        net.load_state_dict(checkpoint["policy"])
        net.ground_feedback = CANDIDATES[arm]["ground"]
    else:
        net.load_state_dict(checkpoint)
        net.ground_feedback = False
    return net
