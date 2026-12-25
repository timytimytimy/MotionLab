"""One-field interventions on a fixed physical trajectory, never applied to physics."""

import os
import sys
from pathlib import Path

import numpy as np
import torch
from feedback_compare import Body, Bridge, Session, restore, save, variants


def swaps(x, y):
    if x.shape != (1, 354) or y.shape != x.shape:
        raise ValueError("force layout")
    z = x.repeat(354, 1)
    z.diagonal().copy_(y[0])
    return z


@torch.no_grad()
def run(folder, lib, weights, ms):
    torch.set_num_threads(1)
    torch.manual_seed(113)
    _, pi, _, _ = restore(weights)
    s = Session(
        folder, lib, ms, 6, squat=True, include_levator=True, fiber_start="static"
    )
    obs = s.reset()
    br = Bridge(s, Body(folder, lib, "chart"), pi)
    prev = np.zeros(438)
    req = torch.tensor([[1.0, 0.0, 0.0]])
    names = br.actor.parts[0]
    lat = [names.index(n) for n in ("LAT1", "LAT1_left")]
    try:
        for tick in range(5):
            p, a, local = br.read(s, obs, prev)
            g = variants(p, a, br.feedback.geo)["G"]

            def decode(force, a=a, local=local):
                n = len(force)
                parts = [v.expand(n, -1) for v in a]
                parts[6] = force
                return br.actor(
                    torch.cat(parts, -1),
                    req.expand(n, -1),
                    *[x.expand(n, -1) for x in local],
                )

            def sat(out):
                return ((out < 0.001) | (out > 0.999)).sum(-1)

            old, new = g[6], a[6]
            base = decode(old)
            full = decode(new)
            add = decode(swaps(old, new))
            remove = decode(swaps(new, old))
            for j in sorted(
                set(lat + [int(sat(add).argmax()), int(sat(remove).argmin())])
            ):
                yield {
                    "ms": ms,
                    "tick": tick,
                    "channel": names[j],
                    "old_N": float(old[0, j]),
                    "new_N": float(new[0, j]),
                    "G": int(sat(base)[0]),
                    "F": int(sat(full)[0]),
                    "G_plus_one": int(sat(add)[j]),
                    "F_minus_one": int(sat(remove)[j]),
                    "max_change": float((add[j] - base[0]).abs().max()),
                    "single_over_340": int((sat(add) > 340).sum()),
                    "tested": len(add),
                }
            prev = full[0].numpy()
            obs, stop, end, _info = s.step(prev)
            if stop or end:
                raise ValueError("terminated")
    finally:
        s.close()


if __name__ == "__main__":
    out, step = sys.argv[1:]
    save(
        Path(out),
        "swap_" + step,
        list(
            run(
                Path(os.environ["TSM_DIR"]),
                os.environ["DN_PROBE"],
                Path(os.environ["W0_WEIGHTS"]),
                float(step),
            )
        ),
    )
