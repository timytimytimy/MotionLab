"""Replay a compatible 354 observation branch without changing the 438 dynamics."""

import os
import sys
from pathlib import Path

import numpy as np
import torch
from compat_feedback import Compatible
from feedback_split import Body, Session, restore, save
from live_feedback import fixture


@torch.no_grad()
def probe(ms):
    torch.set_num_threads(1)
    torch.manual_seed(113)
    folder = Path(os.environ["TSM_DIR"])
    lib = os.environ["DN_PROBE"]
    _, pi, _, _ = restore(Path(os.environ["W0_WEIGHTS"]))
    s = Session(
        folder, lib, ms, 6, squat=True, include_levator=True, fiber_start="static"
    )
    obs = s.reset()
    br = Compatible(s, Body(folder, lib, "chart"), pi)
    req = torch.tensor([[1.0, 0.0, 0.0]])
    previous = np.zeros(438)
    old = fixture(False).compile()
    try:
        for tick in range(5):
            out, real, local = br.infer(s, obs, previous, req)
            p, a, h = br.read(s, obs, previous)
            x = torch.cat(p, -1)
            z = br.actor.command(pi.obs_norm(x), req)
            expected = pi.dec(torch.cat([z, pi.obs_norm(x)], -1)).sigmoid()
            err = (expected - out[:, br.cols[0]]).abs().max()
            torch.testing.assert_close(expected, out[:, br.cols[0]], atol=0, rtol=0)
            for original, passed in zip(
                a + h, list(real.values()) + local, strict=True
            ):
                torch.testing.assert_close(original, passed, atol=0, rtol=0)
            for name in ("LAT1", "LAT1_left"):
                j = br.actor.parts[0].index(name)
                actuator = old.actuator(name)
                lo, hi = actuator.lengthrange
                r0, r1 = actuator.gainprm[:2]
                length = float(p[4][0, j])
                normalized = r0 + (length - lo) * (r1 - r0) / (hi - lo)
                yield {
                    "ms": ms,
                    "tick": tick,
                    "channel": name,
                    "decoder_max": float(err),
                    "saturated": int(((out < 0.001) | (out > 0.999)).sum()),
                    "legacy_length_m": length,
                    "legacy_Lnorm": normalized,
                    "legacy_N": float(p[6][0, j]),
                    "actual_length_m": float(real["muscle_length"][0, j]),
                    "fiber_N": float(real["muscle_force"][0, j]),
                    "activation": float(p[8][0, j]),
                    "norm_scale_N": float(pi.obs_norm.std().flatten()[883 + j]),
                }
            previous = out[0].numpy()
            obs, stop, end, _info = s.step(previous)
            if stop or end:
                raise ValueError("terminated")
    finally:
        s.close()


if __name__ == "__main__":
    save(Path(sys.argv[1]), "compat_" + sys.argv[2], list(probe(float(sys.argv[2]))))
