"""Dry run only. Existing 2141 observations stay opaque, hand inputs are appended."""

import json
import sys
from pathlib import Path

import torch
from body_cpu import fixture, independent
from check_transfer import row_plan
from w0_weights import Policy, restore


def channels(model):
    names = [model.actuator(i).name for i in range(model.nu)]
    joints = [model.joint(i).name for i in independent(model)]
    return names, joints


def expand(pi, old, new, extra):
    plan = row_plan(old, new)
    obs = len(pi.obs_norm.mean)
    goal = len(pi.goal_norm.mean)
    enlarged = Policy(obs + extra, goal, len(new))
    current = enlarged.state_dict()
    previous = pi.state_dict()
    if current.keys() != previous.keys():
        raise ValueError("state keys")
    for key, v in previous.items():
        dest = current[key]
        if key in ["dec.8.weight", "dec.8.bias"]:
            if key.endswith("weight"):
                dest.zero_()
            for j, i in enumerate(plan):
                if i is not None:
                    dest[j].copy_(v[i])
        elif key == "dec.0.weight":
            dest.zero_()
            dest[:, : v.shape[1]].copy_(v)
        elif key in ("obs_norm.mean", "obs_norm.var"):
            dest[:obs].copy_(v)
        else:
            if dest.shape != v.shape:
                raise ValueError(key)
            dest.copy_(v)
    enlarged.load_state_dict(current, strict=True)
    return enlarged.eval(), plan


@torch.no_grad()
def probe(file):
    torch.manual_seed(17)
    torch.set_num_threads(1)
    _, pi, _, _ = restore(file)
    old, q0 = channels(fixture(False).compile())
    new, q1 = channels(fixture(True).compile())
    fingers = [q for q in q1 if q not in q0]
    if len(fingers) != 40 or len(set(q0) & set(q1)) != 31:
        raise ValueError("unexpected hand chart")
    actor, plan = expand(pi, old, new, len(fingers))
    inverse = [plan.index(i) for i in range(len(old))]
    newonly = [j for j, i in enumerate(plan) if i is None]

    def sample(norm):
        return norm.mean + torch.randn(32, len(norm.mean)) * norm.std()

    obs, goal = sample(pi.obs_norm), sample(pi.goal_norm)
    expected = pi(obs, goal)
    errors = []
    for added in (torch.zeros(32, len(fingers)), torch.randn(32, len(fingers))):
        got = actor(torch.cat([obs, added], dim=1), goal)
        errors.append(float(abs(got[:, inverse] - expected).max()))
        torch.testing.assert_close(
            got[:, newonly], torch.full_like(got[:, newonly], 0.1), atol=1e-6, rtol=0
        )
    misplaced = float(abs(got[:, : len(old)] - expected).max())
    swap = inverse.copy()
    i, j = old.index("LAT1"), old.index("LAT1_left")
    swap[i], swap[j] = swap[j], swap[i]
    wrong_side = float(abs(got[:, swap] - expected).max())
    shifted = float(
        abs(
            actor(torch.cat([obs.roll(1, dims=1), added], dim=1), goal)[:, inverse]
            - expected
        ).max()
    )
    if max(errors) > 1e-5 or min(misplaced, wrong_side, shifted) <= 1e-5:
        raise ValueError("contract")
    return dict(
        compiled_old=len(old),
        compiled_new=len(new),
        input_added=len(fingers),
        output_untrained=len(newonly),
        row_mismatch=sum(n != m for n, m in zip(old, new)),
        max_abs_zero=errors[0],
        max_abs_random=errors[1],
        wrong_positional=misplaced,
        wrong_laterality=wrong_side,
        wrong_feature_shift=shifted,
        scope="synthetic_fp32_no_actuation",
    )


if __name__ == "__main__":
    print(json.dumps(probe(Path(sys.argv[1])), indent=2))
