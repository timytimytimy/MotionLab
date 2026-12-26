"""Swap sensing inputs at 920 ms without modifying the actual physical state."""

import sys
from pathlib import Path

import numpy as np
from balance_review import load
from bridge_pair import write
from dip_policy import Dip, allocate
from rib_compare import inspect


def run(folder):
    with np.load(folder / "decoder.npz") as f:
        prior = dict(f)
    rates = (0.5, 0.25)
    states = {h: load(folder, f"state-{h}-92") for h in rates}
    saved = {}
    for h in rates:
        with np.load(folder / f"closed-{h}.npz") as f:
            saved[h] = dict(f)
    requests = saved[0.5]["requests"][:93]
    np.testing.assert_array_equal(requests, saved[0.25]["requests"][:93])
    act = np.zeros(8)
    for a in requests:
        act += (a[:-2] - act) / 20
    w = requests[-1, -2:] * Dip.scale
    terms = {}
    mask = None
    for h in rates:
        env = Dip(prior, h)
        try:
            env.reset(seed=7)
            b, L = env.body, env.h
            right = inspect(b)
            if mask is None:
                mask = right
            np.testing.assert_array_equal(mask, right)
            o, _ = b.reset(seed=7, options={"checkpoint": states[h]})
            np.testing.assert_array_equal(o, saved[h]["obs"][92])
            x = (b.fk.qpos[L.position] - prior["q0"]) / L.span
            v = b.fk.qvel[L.speed] / L.span
            terms[h] = (w[0] * x, w[1] * v)
        finally:
            env.close()
    result = []
    for h in rates:
        env = Dip(prior, h)
        try:
            env.reset(seed=7)
            b, L = env.body, env.h

            def command(q, v, L=L, b=b):
                y = terms[q][0] + terms[v][1] + act @ prior["basis"]
                return allocate(L.A, L.A @ b.bias + y, b.bias) - b.bias

            for t in rates:
                np.testing.assert_array_equal(command(t, t), saved[t]["commands"][92])
            other = 0.25 if h == 0.5 else 0.5
            base = command(h, h)
            alt = command(other, other)
            for name, u in [
                ("position", command(other, h)),
                ("velocity", command(h, other)),
                ("right", np.where(mask, alt, base)),
                ("other", np.where(mask, base, alt)),
            ]:
                b.reset(seed=7, options={"checkpoint": states[h]})
                _, _, _, _, info = b.step(u)
                rec = {
                    "source": h,
                    "swap": name,
                    "reason": info["reason"],
                    "valid": info["valid_transition"],
                    "stop_ms": b.session.clock.steps * h,
                    "delta_rms": float(np.mean((u - base) ** 2) ** 0.5),
                    "donor_error_rms": float(np.mean((u - alt) ** 2) ** 0.5),
                    "end_right_mm": b.session.clock.gaps[1],
                    "candidate_mm": info.get("failure", {}).get("candidate_gap_mm"),
                }
                result.append(rec)
                print(rec, flush=True)
        finally:
            env.close()
    diff = saved[0.5]["commands"][92] - saved[0.25]["commands"][92]
    write(
        folder / "feedback.json",
        {
            "right_channels": int(mask.sum()),
            "peak_name": str(prior["names"][np.argmax(abs(diff))]),
            "peak_difference": float(abs(diff).max()),
            "trials": result,
        },
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
