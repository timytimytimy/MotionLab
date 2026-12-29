"""Read the ten standing action distributions without stepping the simulator."""

import argparse
import json
from pathlib import Path

import torch

from motionlab.evaluation.atg_preview import TRACK
from motionlab.evaluation.phase_starts import Start
from motionlab.experiments.tracking import Library
from motionlab.infra.landmarks import Landmarks
from motionlab.infra.native import NativeWorld
from motionlab.infra.storage import digest
from motionlab.models.dense_expert import DenseExpert
from motionlab.tasks.tracking import Targets, observe
from motionlab.tasks.tracking_rules import TrackingRules
from motionlab.training.lattice import Lattice
from motionlab.training.output_lattice import components

from .collect import check, save
from .run import INPUTS, REFERENCES
from .stages import frozen


@torch.no_grad()
def first(policy, model, ref):
    world = NativeWorld(model, 1, 1)
    try:
        reader = Landmarks(world, TRACK, ("sacrum", "lumbar1"))
        plan = Targets(world, [ref], [Start(0, 0, 0, ref.standing)], 1, subframes=True)
        actor = policy.actor
        fresh = TrackingRules(zero=True).initial(plan.initial, actor.muscles)
        x = reader.reset(fresh, plan.origin, plan.feet)
        context = actor.context(plan.condition, actor.select(plan.standing))
        weight = torch.tensor(
            [-model.opt.gravity[2] * model.body_subtreemass[1]], dtype=world.dtype
        )
        body = reader.observe(first=True)
        actual = observe(body, plan.origin, plan.neutral, plan.at(0).peak)
        goal = plan.tokens(actual, body, 0, weight, True).to(actor.center)
        ctx = actor.tracking(context, goal, peak=plan.peak)
        selected = actor.select(x)
        out, _, _ = actor._online(selected, ctx, None, policy.heads_with_motor)
        mean, std, _, motor = out
        if isinstance(policy, DenseExpert):
            factor, independent = components(actor, torch.double)
            diagonal = independent.square()
        else:
            law = Lattice(0.5)
            factor, diagonal = law.components(
                std.double(), law.rows(motor).double(), policy.lattice_log
            )
        shared = factor.square().sum(-1)
        sigma = (shared + diagonal).sqrt()
        mean = mean.double()
        u = mean.clamp(0, 1)
        _, issued, _, _ = actor.advance(selected, ctx)
        torch.testing.assert_close(u, issued.double(), rtol=0, atol=0)
        # Analytical marginal probabilities, no IID approximation across muscles.
        return {
            "mean_excitation": float(u.mean()),
            "std_across_muscles": float(u.std(unbiased=False)),
            "min_excitation": float(u.min()),
            "max_excitation": float(u.max()),
            "mean_preclip_sigma": float(sigma.mean()),
            "shared_fraction": float(shared.sum() / (shared + diagonal).sum()),
            "p_zero": float(torch.special.ndtr(-mean / sigma).mean()),
            "p_one": float(torch.special.ndtr((mean - 1) / sigma).mean()),
            "deterministic_edge_fraction": float(((u == 0) | (u == 1)).double().mean()),
        }
    finally:
        world.close()


def audit(lib, policy, step):
    return [
        dict(first(policy, m, r), step=step, slot=int(row["case"]["slot"]))
        for m, r, row in zip(lib.models, lib.clips, lib.rows, strict=True)
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--wait", type=int, default=0)
    a = p.parse_args()
    torch.set_num_threads(1)
    check(
        not a.output.exists() and all(digest(Path(k)) == v for k, v in INPUTS.items()),
        "Output or inputs changed",
    )
    config = json.loads((a.run / "config.json").read_text())
    opt = argparse.Namespace(**config["options"])
    check(
        opt.seed == 7 and opt.reset_activation == "zero" and opt.control_ms == 40,
        "Wrong comparison",
    )
    if getattr(opt, "expert", None) != "kinesis":
        check(opt.lattice_share == 0.5 and not opt.lattice_center, "Unexpected noise")
    policy, _ = frozen(a.run, 20, config, a.wait)
    opt.threads = 1
    lib = Library(Path(REFERENCES), Path("runs/experiments/65/donor/knee.npz"), opt)
    rows = audit(lib, lib.fresh(opt).eval(), 0) + audit(lib, policy, 20)
    save(a.output.parent, a.output.name, rows)
    print("Standing distributions", len(rows), flush=True)


if __name__ == "__main__":
    main()
