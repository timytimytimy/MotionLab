"""Optional offline parity with a separately installed, pinned KINESIS source tree.
No policy learning. Do not put any external sources inside this repository.
"""

import math
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace as Args

import torch

from motionlab.body.high_flexion import source, tracking_body
from motionlab.body.subjects import Shape
from motionlab.body.token_layout import BodyLayout
from motionlab.data.tracking import partition
from motionlab.evaluation.atg_preview import TRACK
from motionlab.infra.storage import digest
from motionlab.models.dense_expert import UNITS, DenseActor
from motionlab.tasks.tracking import TARGET_SHAPE
from motionlab.training.output_lattice import law, log_probability

from .collect import check
from .run import REFERENCES

SOURCES = {
    "policy": "cd3e5a011a9177044d57bbcca331e4f21802bf65c992fe0f040e1fbdbdff5a8f",
    "policy_lattice": "dc06f73d03b928a54fbb068e540b13e1857f3b25a6cd19ad5b8e6910b21c8588",
    "mlp": "e5318ab5bee9462926258c6584d169908e5395e2b106663166554d2f3db4bdc0",
    "running_norm": "50b7fec13618b3b1989dc2e150bce5993a6142c71294069d02b3fde63447a844",
}


def main():
    torch.set_num_threads(1)
    official_modules = {}
    for name, expected in SOURCES.items():
        module = import_module("src.learning." + name)
        check(
            digest(Path(module.__file__)) == expected, "Use the pinned KINESIS revision"
        )
        official_modules[name] = module
    PolicyLattice = official_modules["policy_lattice"].PolicyLattice
    shape = partition(Path(REFERENCES), TRACK, "train", slots=None)[0]["case"]["shape"]
    layout = BodyLayout.from_model(
        tracking_body(source(Path("runs/experiments/65/donor/knee.npz")), Shape(*shape))
    )
    torch.random.default_generator.manual_seed(7)
    actor = DenseActor(layout, target_shape=TARGET_SHAPE)
    cfg = Args(
        learning=Args(
            fix_std=False, log_std=0, mlp=Args(units=UNITS, activation="silu")
        )
    )
    torch.random.default_generator.manual_seed(7)
    ref = PolicyLattice(cfg, 354, 512, actor.inputs)
    print(
        "input",
        actor.inputs,
        "params actor",
        sum(p.numel() for p in actor.parameters()),
    )
    for ours, official in zip(
        [*actor.net[::2]], [*ref.net.affine_layers, ref.action_mean], strict=True
    ):
        for k, j in zip(ours.parameters(), official.parameters()):
            check(torch.equal(k, j), "Different initial policy tensors")
    print("weights exactly equal")
    for i in range(3):
        x = torch.randn(17, actor.inputs) + i * 0.35
        if i:
            ref.train()
            actor.norm.observe(x)
        else:
            ref.eval()
        y = ref(x)
        m = actor.unbounded(x)
        L, share = law(actor)
        sample = y.sample().detach()
        ours = log_probability(L, m, (sample.double() + 1) * 0.5)
        lograw = ours - 354 * math.log(2)
        probs = y.log_prob(sample)
        errors = [
            (a - b).abs().max().item()
            for a, b in (
                (m, (y.loc + 1) * 0.5),
                (4 * L @ L.T, y.covariance_matrix[0]),
                (lograw, probs),
                (actor.norm.mean, ref.norm.mean),
                (actor.norm.std, ref.norm.std),
            )
        ]
        print(
            "draw", i, "share", share, "max errors mean,cov,lp,obs_mean,obs_std", errors
        )
        check(
            errors[0] < 1e-6
            and errors[1] < 1e-6
            and errors[2] < 0.0003
            and max(errors[3:]) < 1e-6,
            "Official distribution mismatch",
        )
        a = torch.autograd.grad(ours.sum(), (actor.action_weight, actor.log_std))
        b = torch.autograd.grad(probs.sum(), (ref.action_mean.weight, ref.log_std))
        rel = [
            float((q.flatten() - p.flatten()).norm() / p.norm()) for q, p in zip(a, b)
        ]
        print("relative gradient error W,logs", rel)
        check(max(rel) < 1e-5, "Unexpected gradient error")


if __name__ == "__main__":
    main()
