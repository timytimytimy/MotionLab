"""Does a change in excitation move the forecast in the same direction as MuJoCo?"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from compare import save
from data import HORIZONS
from environment import Batch
from network import Agent, P, synergy
from physics import model


@torch.no_grad()
def paired(m, root, trials):
    seed = json.loads((root / "summary.json").read_text())["seed"]
    raw = dict(np.load(root / "web.npz"))
    raw["reset"] = raw["reset"][raw["reset"][:, 0] == 160]
    net = Agent(synergy(m, raw["stand"]))
    net.load_state_dict(
        torch.load(root / "final.pt", map_location="cpu", weights_only=True)
    )
    net.eval()
    rng = torch.Generator().manual_seed(seed + 613)
    rows = []
    for trial in range(trials):
        # Common initial state and future exploration innovations. Only the first
        # 10 ms excitation differs. Each branch observes its own physical state.
        pair = [Batch(m, raw, 318 + trial) for _ in range(2)]
        x = pair[0].obs()
        torch.testing.assert_close(x, pair[1].obs(), rtol=0, atol=0)
        mu, _, z = net(x)
        noise = net.sample(mu, rng) - mu
        first = [(mu + sign * noise).clip(0, 1) for sign in (1, -1)]
        pa, pb = [net.realized(z, u) for u in first]
        live = np.ones(len(x), dtype=bool)
        for h in range(1, max(HORIZONS) + 1):
            if h == 1:
                commands = first
            else:
                innovation = net.sample(torch.zeros_like(mu), rng)
                commands = [(net(e.obs())[0] + innovation).clip(0, 1) for e in pair]
            states = []
            for e, u in zip(pair, commands, strict=True):
                _, done, after, *_ = e.step(u.numpy())
                live &= ~done
                states.append(after)
            if not live.any():
                break
            if h not in HORIZONS:
                continue
            i = HORIZONS.index(h)
            actual = states[0][live] - states[1][live]
            predicted = (pa - pb)[live, i, :P].numpy()
            for part, scale, cols in (
                ("com_mm", 50, slice(-3, None)),
                ("joints_deg", np.degrees(0.25), slice(0, -3)),
            ):
                a, b = actual[:, cols] * scale, predicted[:, cols] * scale
                norm = lambda v: np.linalg.norm(v, axis=1)
                rows.append(
                    {
                        "seed": seed,
                        "trial": trial,
                        "ms": h * 10,
                        "signal": part,
                        "pairs": len(a),
                        "observed_l2": norm(a).mean(),
                        "forecast_l2": norm(b).mean(),
                        "error_l2": norm(a - b).mean(),
                        "aligned": int(((a * b).sum(1) > 0).sum()),
                    }
                )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--trials", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    m = model()
    rows = [r for path in args.paths for r in paired(m, path, args.trials)]
    save(args.out, rows)
