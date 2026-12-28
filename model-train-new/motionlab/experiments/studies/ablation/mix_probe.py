"""Replay the first PPO batch without updating. Measure actual 50 ms exploration."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from motionlab.body.physics import model
from motionlab.experiments.studies._shared.bilateral import SharedAgent
from motionlab.experiments.studies._shared.braking_credit import BrakingCredit
from motionlab.experiments.studies._shared.environment import Batch
from motionlab.experiments.studies._shared.intervention import muscle_groups
from motionlab.experiments.studies._shared.mix_plan import RECIPES, SEEDS
from motionlab.experiments.studies._shared.network import Agent, synergy
from motionlab.experiments.studies._shared.optim import collect
from motionlab.experiments.studies._shared.recipe import MixCoach
from motionlab.experiments.studies._shared.recipe import sampler as build_sampler
from motionlab.experiments.studies._shared.tracking import save
from motionlab.experiments.studies.ablation.mix_eval import origin


class ObservedBatch(Batch):
    def step(self, commands):
        age = self.age.copy()
        result = super().step(commands)
        self.windows.append((age, result[1].copy()))
        return result


@torch.no_grad()
def repeat(m, baseline, source, seed, arm):
    cfg = RECIPES[arm]
    folder = origin(source, baseline, seed, arm)
    with (folder / "train.jsonl").open() as fd:
        logged = json.loads(next(fd))
    raw = dict(np.load(folder.parent / "web.npz"))
    torch.manual_seed(seed)
    net = Agent(synergy(m, raw["stand"]))
    net.load_state_dict(
        torch.load(folder.parent / "warm.pt", map_location="cpu", weights_only=True)
    )
    net = SharedAgent(m, net)
    env = ObservedBatch(
        m,
        raw,
        seed + 10,
        tracking="sign",
        coach=MixCoach(cfg, 20),
        credit=BrakingCredit(m, 20) if cfg.expert else None,
    )
    env.windows = []
    sampler = build_sampler(m, arm, seed + 107, 20)
    data, metrics = collect(
        net, env, 64, torch.Generator().manual_seed(seed + 13), sampler
    )
    if any(logged[k] != v for k, v in metrics.items()):
        raise ValueError(f"Cannot reproduce {seed} {arm} initial rollout")
    # Removing three reward terms leaves this batch's actions unchanged.
    delta = (data["raw"].clip(0, 1) - data["mu"].clip(0, 1)).view(64, 20, -1).numpy()
    age, done = np.asarray(env.windows).transpose(1, 0, 2)
    at, lane = np.where(age[:-4] % 5 == 0)
    t = at[:, None] + np.arange(5)
    valid = ~done[t, lane[:, None]].any(1)
    windows = delta[t, lane[:, None]]
    pulses = {k: windows[:, :, ids].mean((1, 2)) for k, ids in muscle_groups(m).items()}
    # A group-mean diagnostic only. Never use this threshold in a reward.
    q, h, g = (pulses[k] for k in "QHG")
    for category, select in (
        ("all", valid),
        ("standing", valid & (env.role[lane] == 0)),
        ("bottom", valid & (env.role[lane] == 3)),
    ):
        a, b, c = q[select], h[select], g[select]
        effect = np.maximum(np.minimum(a, -b), np.minimum(a, c))
        yield {
            "seed": seed,
            "arm": arm,
            "start": category,
            "windows": len(a),
            "q_h_corr": np.corrcoef(a, b)[0, 1],
            "q_g_corr": np.corrcoef(a, c)[0, 1],
            "q_rms": np.sqrt(np.mean(a**2)),
            "q_h_opposed": int((a * b < 0).sum()),
            "q_g_aligned": int((a * c > 0).sum()),
            "positive_pair": int((effect > 0).sum()),
            "pair_005": int((effect >= 0.005).sum()),
            "pair_010": int((effect >= 0.01).sum()),
            "pair_p95": np.quantile(effect, 0.95),
            "pair_max": effect.max(),
        }


def run(source, baseline, out):
    m = model()
    rows = []
    for arm in ("base", "full", "no_pair", "pulse"):
        for seed in SEEDS:
            rows.extend(repeat(m, baseline, source, seed, arm))
            print(arm, seed, "reproduced", flush=True)
    save(out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for item in ("source", "baseline", "out"):
        p.add_argument(item, type=Path)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
