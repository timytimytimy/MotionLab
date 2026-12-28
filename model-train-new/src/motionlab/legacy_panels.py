"""Matching the original latent-policy training conditions in legacy evaluations."""

import torch

from motionlab.anatomy import key
from motionlab.evaluation import evaluate_set
from motionlab.legacy import FamilyActor
from motionlab.models import FamilyMotor
from motionlab.policies import load_policy
from subjects import Shape


def subject_groups(conditions, widths, shape, pairs, all_subjects):
    """Keep the same policy for every independently compiled anatomy."""
    if not all_subjects:
        s = Shape(*shape)
        if not widths or len(set(widths)) != len(widths):
            raise ValueError("Supply unique training widths, or use --all-subjects")
        if any(key(w, s) not in conditions for w in widths):
            raise ValueError("Cannot train on evaluation conditions")
        return [(s, list(widths), pairs)]
    if widths or Shape(*shape) != Shape():
        raise ValueError("--all-subjects cannot take a width or shape override")
    if (
        not conditions
        or pairs % len(conditions)
        or len(set(conditions)) != len(conditions)
    ):
        raise ValueError("Use an equal integer number of pairs per unique condition")
    grouped = {}
    for name in conditions:
        w, f, t, l = name.split("-")
        s = Shape(float(f), float(t), float(l))
        if key(int(w), s) != name:
            raise ValueError("Unexpected subject label")
        grouped.setdefault(s, []).append(int(w))
    return [
        (s, sorted(ww), len(ww) * (pairs // len(conditions)))
        for s, ww in grouped.items()
    ]


def compare(
    weights,
    web,
    output,
    actors,
    widths=None,
    shape=(1, 1, 1),
    seeds=(),
    sigma=0.0015,
    held=False,
):
    """Use identical starts and motor errors for the Student and its RL children."""

    base, cfg = FamilyMotor.load(weights)
    base.eval().requires_grad_(False)
    models = [("student", base)]
    for path in actors:
        policy, meta = load_policy(path)
        label = path.parent.name if path.name == "policy.pt" else path.stem
        if not label or any(name == label for name, _ in models):
            raise ValueError("Use distinct actor names")
        if not isinstance(policy, FamilyActor) or any(
            cfg[k] != meta[k] for k in ("period", "goal", "block", "conditions")
        ):
            raise ValueError("Expected children of the same Student")
        verify_parent(base, policy)
        models.append((label, policy.eval().requires_grad_(False)))
    if widths:
        cases = [(Shape(*shape), widths)]
    else:
        if held or Shape(*shape) != Shape():
            raise ValueError("Specify widths for new subjects or a held test")
        cond = cfg["conditions"]
        cases = [
            (s, ww) for s, ww, _ in subject_groups(cond, None, shape, len(cond), True)
        ]
    return evaluate_set(models, cfg, web, output, cases, seeds, sigma, held=held)


def verify_parent(base, policy):
    parent = base.state_dict()
    student = policy.student.state_dict()
    if parent.keys() != student.keys() or any(
        not torch.equal(v, student[k]) for k, v in parent.items()
    ):
        raise ValueError("PPO started from different student weights")
