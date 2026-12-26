"""Reconstruct the published middle11 fixture from six frozen 390 ms probes."""

import argparse
import json
from pathlib import Path

import numpy as np
from dip_policy import Dip
from dip_transfer import reconstruct
from shallow_search import DESIGN, expand, probe_values, proposals


def create(data, out):
    out.mkdir(parents=True, exist_ok=True)
    old = out / "cross"
    old.mkdir(exist_ok=True)
    archive = json.loads(
        (
            Path(__file__).resolve().parents[1] / "handbook" / "dip-policy.json"
        ).read_text()
    )
    e = Dip(data)
    try:
        e.reset(seed=7)
        np.savez(old / "decoder.npz", **e.prior)
        np.save(old / "actor.npy", reconstruct(archive, e.prior))
    finally:
        e.close()
    prior, actor = expand(old)
    samples = []
    e = Dip(prior)
    try:
        for i, x in enumerate(DESIGN):
            w = actor.copy()
            w[:3, 0] = x
            o, _ = e.reset(seed=7)
            for _ in range(39):
                o, _, end, cut, info = e.step(w @ o[:2])
                if end or cut or not info["valid_transition"]:
                    raise ValueError((i, info["reason"]))
            samples.append({"matrix": w.tolist(), "probe": probe_values(e)})
            print(i, samples[-1]["probe"], flush=True)
            (out / "private-probes.json").write_text(
                json.dumps(samples, allow_nan=False) + "\n"
            )
    finally:
        e.close()
    fit = actor.copy()
    fit[:3, 0] = list(proposals(samples))[1]
    w = actor + (fit - actor)
    np.savez(out / "decoder.npz", **dict(prior, task="bridge"))
    np.save(out / "middle11.npy", w)
    print("fixture ready", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    create(a.data, a.out)
