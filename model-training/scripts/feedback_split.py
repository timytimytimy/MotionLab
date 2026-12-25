"""Private CPU probe. Publish only aggregate differences, never model or replay data."""

import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from body_checkpoint import checksum
from body_rollout import Body
from body_session import Session
from live_feedback import Bridge, Native, TERMS, vectors
from native_report import save
from w0_weights import restore


def recover(packet, names):
    d = packet["data"]
    if checksum(d) != packet["hash"] or d["names"] != list(names):
        raise ValueError("layout or checksum")
    return vectors(d["previous"], d["touch"])


def restart(s, br, prev, u, body, pi):
    side = dict(
        names=list(s.names), previous=prev.tolist(),
        touch=Native.forces(br, s.live.boundary[1]).tolist(),
        snapshot=s.checkpoint(),
    )
    packet = json.loads(json.dumps(dict(data=side, hash=checksum(side)), allow_nan=False))
    buf = io.BytesIO()
    torch.save(br.actor.state_dict(), buf)
    buf.seek(0)
    expected = s.step(u[0].numpy())
    previous, touch = recover(packet, s.names)
    obs = s.reset(snapshot=packet["data"]["snapshot"])
    br = Bridge(s, body, pi)
    br.actor.load_state_dict(torch.load(buf, weights_only=True), strict=True)
    stale = Native.forces(br, s.live.boundary[1])
    terms = br.read(s, obs, previous, saved_touch=touch)
    return br, terms, expected, max(abs(stale - touch))


@torch.no_grad()
def probe(folder, lib, weights, ms):
    torch.set_num_threads(1)
    torch.manual_seed(113)
    _, pi, _, _ = restore(weights)
    s = Session(folder, lib, ms, 6, squat=True, include_levator=True, fiber_start="static")
    obs = s.reset()
    body = Body(folder, lib, "chart")
    br = Bridge(s, body, pi)
    prev = np.zeros(438)
    request = torch.tensor([[1., 0., 0.]])
    fields, split = [], []
    try:
        for tick in range(5):
            p, a, local = br.read(s, obs, prev)

            def action(terms):
                return br.actor(torch.cat(terms, -1), request, *local)

            base, u = action(p), action(a)
            if not torch.isfinite(u).all():
                raise ValueError("output")
            for i, n in enumerate(TERMS):
                mix = p.copy()
                mix[i] = a[i]
                gap = (a[i] - p[i]).abs()
                fields.append(dict(
                    ms=ms, tick=tick, term=n, width=gap.numel(),
                    max_diff=float(gap.max()), column=int(gap.argmax()),
                    single_action_diff=float((action(mix) - base).abs().max()),
                    all_action_diff=float((u - base).abs().max()),
                ))
            other = a.copy()
            other[6] = br.feedback.geo.force(a[4], a[5], a[8])
            freeze = br.actor.command(br.actor.norm(torch.cat(p, -1)), request)

            def decode(x):
                return br.actor.decode(torch.cat(x, -1), freeze, *local)

            j = int((other[6] - a[6]).abs().argmax())
            row = dict(
                ms=ms, tick=tick, muscle=br.actor.parts[0][j],
                projected_N=float(p[6][0, j]), old_law_N=float(other[6][0, j]),
                fiber_N=float(a[6][0, j]),
                geometry_N=float((p[6] - other[6]).abs().max()),
                law_N=float((other[6] - a[6]).abs().max()),
                law_action=float((u - action(other)).abs().max()),
                fixed_latent_law=float((decode(a) - decode(other)).abs().max()),
                geometry_action=float((base - action(other)).abs().max()),
                saturated=int(((u < .001) | (u > .999)).sum()),
                stale_N=None, restored_max=None,
            )
            if tick == 2:
                br, (p2, a2, local2), expected, row["stale_N"] = restart(
                    s, br, prev, u, body, pi
                )
                for x, y in zip(p + a + local, p2 + a2 + local2, strict=True):
                    torch.testing.assert_close(x, y, atol=0, rtol=0)
                local = local2
                torch.testing.assert_close(u, action(a2), atol=0, rtol=0)
            prev = u[0].numpy()
            obs, stop, end, info = s.step(prev)
            if stop or end:
                raise ValueError("terminated")
            if tick == 2:
                for key in obs:
                    np.testing.assert_array_equal(obs[key], expected[0][key])
                if (stop, end, info) != expected[1:]:
                    raise ValueError("report")
                row["restored_max"] = 0
            split.append(row)
    finally:
        s.close()
    return fields, split


if __name__ == "__main__":
    ms = float(sys.argv[2])
    dest = Path(sys.argv[1])
    dest.mkdir(exist_ok=True, parents=True)
    fields, split = probe(
        Path(os.environ["TSM_DIR"]), os.environ["DN_PROBE"],
        Path(os.environ["W0_WEIGHTS"]), ms,
    )
    save(dest, "live_" + str(ms), fields)
    save(dest, "split_" + str(ms), split)
