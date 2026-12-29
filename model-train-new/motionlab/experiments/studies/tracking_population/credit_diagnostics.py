"""Measure the change in the noise law and the response to the next pose."""

import json

import torch

from motionlab.infra.storage import digest
from motionlab.models.dense_expert import DenseExpert
from motionlab.training.output_lattice import joint_kl, law

from .collect import check, number, save


@torch.no_grad()
def decompose(out, step):
    records = json.loads((out / "rolling.json").read_text())["saved"][-2:]
    check(
        [r["step"] for r in records] == [step - 1, step], "Need consecutive checkpoints"
    )
    factors = []
    basis = None
    for rec in records:
        path = out / rec["name"]
        check(rec["sha256"] == digest(path), "Changed checkpoint")
        obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        check(obj["step"] == rec["step"], "Wrong generation")
        model = DenseExpert.restore(obj["policy"])
        locked = model.actor.exploration_basis
        check(
            (locked is not None)
            == obj["config"]["options"].get("fixed_exploration_basis", False),
            "Snapshot disagrees with exploration configuration",
        )
        if basis is not None:
            check(torch.equal(basis, locked), "Fixed noise basis drifted")
        basis = locked
        factors.append(law(model.actor)[0])
        del model
    total = obj["history"][-1]["joint_kl"]
    # The Cholesky factors do not depend on state. Equal means isolate
    # covariance KL exactly, leaving the original population's mean term.
    z = torch.zeros((1, len(factors[0])), dtype=torch.float64)
    noise = joint_kl(factors[0], z, factors[1], z)
    check(-1.0e-8 <= noise <= total + 1.0e-8, "Inconsistent joint KL")
    row = dict(
        step=step,
        previous=records[0]["sha256"],
        current=records[1]["sha256"],
        joint_kl=total,
        noise_kl=noise,
        mean_kl=total - noise,
        noise_fraction=noise / total if total > 1.0e-10 else None,
    )
    (out / f"divergence-{step}.json").write_text(json.dumps(row, indent=2))
    return row


def reversals(starts, clips):
    """Opposite phase of the same reference at a similar COM height, if available."""
    stages = {1: 4, 4: 1}
    pools = {}
    for s in starts:
        pools.setdefault((s.clip, s.phase), []).append(s)
    for s in starts:
        alt = pools.get((s.clip, stages.get(s.phase)), [])
        height = clips[s.clip].com[:, 2]

        def diff(t):
            return abs(height[t.step] - height[s.step]), t.step

        other = min(alt, key=diff) if alt else None
        yield other if other and diff(other)[0] <= 0.005 else None


@torch.no_grad()
def reset_inputs(lib):
    """Prepare the actual reset observations without advancing time or fitting."""
    from motionlab.evaluation.atg_preview import TRACK
    from motionlab.infra.landmarks import Landmarks
    from motionlab.infra.native import NativeWorld
    from motionlab.tasks.tracking import Targets, features, observe

    starts = sorted(lib.starts, key=lambda s: (s.clip, s.step))
    reverse = list(reversals(starts, lib.clips))
    data = []
    for model in lib.unique:
        world = NativeWorld(model, 1, 1)
        try:
            reader = Landmarks(world, TRACK, ("sacrum", "lumbar1"))
            weight = torch.tensor(
                [-model.opt.gravity[2] * model.body_subtreemass[1]], dtype=world.dtype
            )
            for s, alt in zip(starts, reverse, strict=True):
                if lib.models[s.clip] is not model:
                    continue
                plan = Targets(world, lib.clips, [s], 1, subframes=True)
                reader.reset(plan.initial, plan.origin, plan.feet)
                body = reader.observe(first=True)
                actual = observe(body, plan.origin, plan.neutral, plan.at(0).peak)
                goal = plan.tokens(actual, body, 0, weight)
                swapped = goal
                if alt:
                    other = Targets(world, lib.clips, [alt], 1, subframes=True).at(1)
                    swapped = features(
                        actual, other, plan.origin, body.drift, body.loads, weight
                    )
                data.append(
                    (
                        plan.initial,
                        plan.standing,
                        plan.condition,
                        plan.peak,
                        goal,
                        swapped,
                        torch.tensor([alt is not None]),
                        torch.tensor([s.step == 0]),
                    )
                )
        finally:
            world.close()
    return tuple(torch.cat(parts, 0) for parts in zip(*data, strict=True))


@torch.no_grad()
def response(policy, inputs, out, step):
    """Compare the first command only. No substituted goal drives a rollout."""
    from motionlab.training.sagittal import counterparts

    actor = policy.actor
    raw, standing, condition, peak, target, reverse, swap, stand = inputs
    check(
        len(raw) == 1007 and int(stand.sum()) == 10 and bool(swap.any()),
        "Invalid panel",
    )
    layout = actor.layout.muscles
    mate = counterparts(layout)
    legs = {
        "segment:" + n for n in ("femur", "tibia", "talus", "calcn", "toes", "patella")
    }
    right = [
        i
        for i, row in enumerate(layout)
        if row[0] == "side:r" and legs.intersection(row[2:])
    ]
    left = [mate[i] for i in right]
    check(len(right) == 40, "Unexpected number of leg pairs")
    ctx = actor.context(condition, actor.select(standing))

    def rms(x):
        return float(x.double().square().mean().sqrt())

    result = []
    for mode in ("zero", "recruit"):
        state = raw.clone()
        if mode == "zero":
            state[:, -actor.muscles :] = 0

        def action(goal):
            c = actor.tracking(ctx, goal, peak=peak)
            return actor.advance(actor.select(state), c)[1]

        command = action(target)
        counter = action(reverse)
        check(
            torch.equal(command[~swap], counter[~swap]), "Unmatched conditions changed"
        )
        u = command[:, right + left]
        pairs = command[:, right] - command[:, left]
        effect = u[swap] - counter[swap][:, right + left]
        result.append(
            number(
                dict(
                    activation=mode,
                    rows=len(u),
                    paired=int(swap.sum()),
                    mean_stand=float(command[stand].mean()),
                    leg_lr_stand=rms(pairs[stand]),
                    leg_lr_all=rms(pairs),
                    leg_across=rms(u - u.mean(0)),
                    leg_goal_change=rms(effect),
                )
            )
        )
    save(out, f"response-{step}.csv", result)
    return result
