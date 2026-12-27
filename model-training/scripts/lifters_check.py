"""Compare native BC observations, excitations and tensor dynamics on the same rollout."""

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from dip_batch import Batch
from dip_batch_task import Support
from squat_bank import configure
from web_ppo import EndToEnd, body_context, load, model_id, setup
from whole_body_ab import row


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    ck = load(args.source)
    p = EndToEnd(ck["state"], 0.001).eval()
    t = setup(args.goal, args.stance)
    e = t.env
    if args.precise or ck.get("observation") == "wrap64":
        from live_feedback import PreciseMuscles, fixture

        t.br.feedback.geo = PreciseMuscles(fixture(False).compile())
    try:
        e.reset(seed=7)
        configure(e)
        np.testing.assert_array_equal(ck["names"], e.session.names)
        e.session.live.knee.fast_geometry = True
        e.goal = args.goal / 1000
        context = body_context(e, args.goal)
        if args.replay:
            from high_knee import check_model

            with np.load(args.out) as saved:
                check_model(saved)
                arrays = {
                    k: saved[k][: args.steps] for k in ("q", "u", "next_q", "next_v")
                }
                np.testing.assert_allclose(e.fk.qpos, arrays["q"][0], rtol=0, atol=1e-9)
        else:
            data = []
            for i in range(args.steps):
                x = torch.cat([row(t, i).double(), context], 1)
                u = p(x)[0].mean[0].clamp(0, 1).numpy()
                q = e.fk.qpos.copy()
                v = e.fk.qvel.copy()
                _, _, end, cut, info = e.step(u - e.bias)
                if not info["valid_transition"]:
                    raise ValueError(info)
                data.append((x[0].numpy(), u, q, v, e.fk.qpos.copy(), e.fk.qvel.copy()))
                if end or cut:
                    break
            arrays = dict(
                zip(
                    ("x", "u", "q", "v", "next_q", "next_v"),
                    map(np.stack, zip(*data, strict=True)),
                    strict=True,
                )
            )
            np.savez(args.out, knee_model=model_id(), reason=info["reason"], **arrays)
        if not args.geometry:
            return
        e.reset(seed=7)
        configure(e)
        b = Batch(
            SimpleNamespace(body=e),
            args.worlds,
            args.geometry,
            args.muscle,
            args.device,
            support_factory=Support,
            lifters=True,
        )
        cmds = b.put(arrays["u"])[:, None].expand(-1, b.n, -1).contiguous()
        if args.graph:
            b.capture(cmds[0])
        tic = time.monotonic()
        for i, u in enumerate(cmds):
            for tick in range(20):
                if args.graph:
                    b.replay(u)
                else:
                    b.tick(u)
                if not (b.errors < b.put([1.0, 1e-9, 1e-9, 1e-12, 1e-9, 1e-6])).all():
                    raise ValueError((i, tick, b.errors.amax(0).tolist()))
            dq = (b.q - b.put(arrays["next_q"][i])).abs().max().item()
            dv = (b.v - b.put(arrays["next_v"][i])).abs().max().item()
            print(i + 1, dq, dv, (i + 1) * b.n / (time.monotonic() - tic), flush=True)
    finally:
        e.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--stance", default="520-30")
    ap.add_argument("--goal", type=int, default=400)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--worlds", type=int, default=2)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--geometry", type=Path)
    ap.add_argument("--muscle", type=Path)
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--precise", action="store_true")
    ap.add_argument("--graph", action="store_true")
    run(ap.parse_args())
