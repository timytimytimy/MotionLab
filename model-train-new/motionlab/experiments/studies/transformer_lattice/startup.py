"""Offline comparison of resets, first decisions, and the KINESIS covariance.

No policy update or rollout. The public KINESIS output law is evaluated on
fresh linear weights, not an imported checkpoint or a simulated KINESIS body.
"""

import csv
import math

import numpy as np
import torch

from motionlab.data.clip_store import catalogue, load_record
from motionlab.training.lattice import Lattice

from .screen import BASE, LIBRARY


def output_law(seed, outputs=290, width=512):
    """KINESIS direct control at zero input to its last linear map.

    The published log standard deviations are initially zero. Compare the
    raw joint density with an independent computation through a factorization
    of the rectangular latent map. Values below are for initialization only.
    """
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        layer = torch.nn.Linear(width, outputs)
        w = layer.weight.detach().double() * 0.1
        variance = w.square().sum(1)
        cov = w @ w.T + torch.eye(outputs, dtype=w.dtype)
        # Feed the true, unnormalized factor to our likelihood primitive.
        # The scalar is an upper bound, not the share of each muscle. The
        # Transformer sampling path instead uses unit rows and a fixed share.
        sd = (1 + variance).sqrt()
        spec = Lattice(float((variance / sd.square()).max()) * 1.01)
        basis = w / (math.sqrt(spec.share) * sd[:, None])
        mu = w.new_zeros(outputs)
        raw = torch.randn(4, 1, outputs, dtype=w.dtype)
        dense = torch.distributions.MultivariateNormal(mu, cov)
        factored = spec.law(
            mu.expand_as(raw),
            sd.expand_as(raw),
            basis.expand(*raw.shape, width),
            raw,
            torch.ones(raw.shape[:2], dtype=torch.bool),
        )
        error = (
            (dense.log_prob(raw[:, 0]) - factored.log_prob(raw[:, 0]))
            .abs()
            .max()
            .item()
        )
        prob = torch.erfc((2 * (1 + variance)).rsqrt())
        return {
            "seed": seed,
            "shared_fraction": (variance / (1 + variance)).mean().item(),
            "std_before_box_01": (0.5 * (1 + variance).sqrt()).mean().item(),
            "clip_probability": prob.mean().item(),
            "max_logp_error": error,
        }


def frozen(root, library, seeds):
    activations = {
        r["case"]["slot"]: load_record(library, r)["standing_activation"]
        for r in catalogue(library)
        if r["case"]["split"] == "train"
    }
    starts = np.stack(list(activations.values()))
    print("train clips / activation mean", starts.shape, float(starts.mean()))
    base = {}
    for arm in "ABCDEF":
        standing = []
        for seed in seeds:
            path = root / f"comparison-{seed}" / f"attempts-{arm}.csv"
            with path.open() as handle:
                for r in csv.DictReader(handle):
                    if r["phase"] != "standing":
                        continue
                    slot = int(r["slot"])
                    first = float(r["mean_base"])
                    if not math.isclose(
                        base.setdefault((seed, slot), first), first, abs_tol=1e-6
                    ):
                        raise ValueError("Paired strategies had different first means")
                    standing.append(r)
        if len(standing) != 4 * len(seeds) * len(activations):
            raise ValueError("Incomplete frozen panel")
        print(
            arm,
            "attempts",
            len(standing),
            "first rewards",
            sorted({float(r["first_reward"]) for r in standing}),
            "survived",
            sum(r["survived40"] == "True" for r in standing),
            "first limit range ms",
            np.percentile([int(r["first_limit_ms"]) for r in standing], [0, 50, 100]),
        )
    gaps = [v - activations[k].mean() for (_, k), v in base.items()]
    print(
        "matched starts", len(gaps), "mean first command", np.mean(list(base.values()))
    )
    print(
        "command mean minus initial activation mean, min/mean/max",
        min(gaps),
        np.mean(gaps),
        max(gaps),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    seeds = (7, 19, 31)
    for seed in seeds:
        print("KINESIS head only", output_law(seed))
    frozen(BASE, LIBRARY, seeds)
