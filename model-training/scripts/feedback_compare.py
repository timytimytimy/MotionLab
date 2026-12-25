"""No optimization. Compare frozen decoder inputs on the same and separate trajectories."""

import os
import sys
from pathlib import Path

import numpy as np
import torch
from feedback_split import Body, Bridge, Session, restore, save
from live_feedback import TERMS


def variants(p, a, geo):
    if len(a) != len(TERMS) or len(p) != len(a) or TERMS[6] != "muscle_force":
        raise ValueError("layout")
    g = a.copy()
    g[6] = geo.force(a[4], a[5], a[8])
    return {"P": p, "G": g, "F": a}


def peak(terms, norm, names):
    z = norm(torch.cat(terms, -1)).abs().flatten()
    if not torch.isfinite(z).all() or len(z) != 2141:
        raise ValueError("normalized")
    off = 0
    j = int(z.argmax())
    for name, x in zip(TERMS, terms, strict=True):
        if j < off + x.numel():
            col = j - off
            return {
                "term": name,
                "col": col,
                "channel": names[col] if x.numel() == 354 else "",
                "raw": float(x[0, col]),
                "std": float(norm.std().flatten()[j]),
                "peak": float(z[j]),
            }
        off += x.numel()
    raise ValueError("index")


@torch.no_grad()
def run(folder, lib, weights, ms, mode):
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
    start = obs["qpos"][2]
    try:
        for tick in range(5):
            p, a, local = br.read(s, obs, prev)
            terms = variants(p, a, br.feedback.geo)
            states = {k: torch.cat(x, -1) for k, x in terms.items()}
            branch = {}
            for key, x in states.items():
                act = br.actor(x, req, *local)
                zero = br.actor.decode(x, torch.zeros(1, 32), *local)
                if not torch.isfinite(act).all():
                    raise ValueError("action")
                branch[key] = act
                sat = lambda u: int(((u < 0.001) | (u > 0.999)).sum())
                yield dict(
                    ms=ms,
                    driver=mode,
                    tick=tick,
                    input=key,
                    **peak(terms[key], br.actor.norm, br.actor.parts[0]),
                    saturated=sat(act),
                    zero_latent_sat=sat(zero),
                    root_mm=1000 * (obs["qpos"][2] - start),
                    speed_max=float(abs(obs["qvel"]).max()),
                )
            prev = branch[mode][0].numpy()
            obs, stop, end, _info = s.step(prev)
            if stop or end:
                raise ValueError("terminated")
    finally:
        s.close()


if __name__ == "__main__":
    out, step, mode = sys.argv[1:]
    save(
        Path(out),
        f"compare_{mode}_{step}",
        list(
            run(
                Path(os.environ["TSM_DIR"]),
                os.environ["DN_PROBE"],
                Path(os.environ["W0_WEIGHTS"]),
                float(step),
                mode,
            )
        ),
    )
