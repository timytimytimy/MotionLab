"""Bounded infrastructure gate using only training material, with disposable parameters."""

import argparse
from copy import deepcopy
from pathlib import Path
import time
import torch

from motionlab.experiments.workspace import workdir
from motionlab.training.sequences import recurrent_call
from motionlab.training.ppo import replay
from motionlab.training.sampling import Rollout
from motionlab.training.sequences import fit_step, imitation
from motionlab.training.recurrent_ppo import RecurrentPPO
from .direct import Demonstrations


def tick():
    torch.cuda.synchronize()
    return time.perf_counter()


def gradient(model, loss):
    model.zero_grad(set_to_none=True)
    loss.backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()])


def check(a, run):
    torch.manual_seed(7717)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    data = Demonstrations(a.data)
    actor = data.random(7717).cuda()
    pool = data.pool(actor)
    batch = pool.select(torch.arange(a.people, device="cuda"))
    state, x, c, y, ok = batch
    ctx = actor.context(c, x)
    report = {
        "people": len(c),
        "decisions": len(state),
        "parameters": sum(p.numel() for p in actor.parameters()),
    }
    with torch.no_grad():
        slow, h = recurrent_call(actor, state, ctx, None, vectorized=False)
        fast, g = actor.sequence(state, ctx)
        report.update(
            max_command=float((slow - fast).abs().max()),
            max_memory=float((h - g).abs().max()),
        )
        torch.testing.assert_close(slow, fast, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(h, g, atol=3e-6, rtol=1e-5)
    for label, mask in (
        ("bc", ok),
        (
            "correction",
            ok & ((torch.arange(len(ok), device=ok.device)[:, None] % 6) == 0),
        ),
    ):
        b = (*batch[:4], mask)
        r = gradient(actor, imitation(actor, b, vectorized=False))
        v = gradient(actor, imitation(actor, b))
        rel = float((r - v).norm() / r.norm())
        if rel > 1e-4 or not torch.isfinite(v).all():
            raise ValueError("Different gradients")
        times = {}
        for use in (False, True):
            temp = deepcopy(actor)
            temp.cell.flatten_parameters()
            opt = torch.optim.Adam(temp.parameters(), lr=1e-3, fused=True)
            for _ in range(2):
                fit_step(temp, opt, b, vectorized=use)
            start = tick()
            for _ in range(5):
                loss = fit_step(temp, opt, b, vectorized=use)
            times["batch_s" if use else "step_s"] = (tick() - start) / 5
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
        report[label] = dict(gradient_relative_error=rel, **times)
    eps = torch.randn_like(slow)
    weights = torch.randn_like(ok.float())
    tape = Rollout(state, c, slow, eps, ok, dict(decision_advantage=weights), 0.0005)
    gr = []
    for use in (False, True):

        def one():
            actor.zero_grad(set_to_none=True)
            return replay(actor, tape, grad=True, horizon=16, vectorized=use)

        one()
        begin = tick()
        for _ in range(3):
            stats = one()
        report["ppo_batch_s" if use else "ppo_step_s"] = (tick() - begin) / 3
        report["ppo_initial_kl_" + str(int(use))] = float(stats[1])
        gr.append(torch.cat([p.grad.flatten() for p in actor.parameters()]))
    report["ppo_gradient_relative_error"] = float((gr[0] - gr[1]).norm() / gr[0].norm())
    if (
        report["ppo_gradient_relative_error"] > 0.001
        or report["ppo_initial_kl_1"] > 1e-5
    ):
        raise ValueError(report)
    value = torch.cat([state, h], dim=-1)
    trainer = RecurrentPPO(actor, value.shape[-1])
    done = torch.zeros_like(ok)
    done[-1] = True
    duration = ok.float()
    duration[-1] = 0.25
    out = trainer.update(state, c, value, slow, eps, 0.0005, duration, done, weights)
    if out["epochs_accepted"] != 2 or not all(v > 0 for v in out["change"].values()):
        raise RuntimeError(out)
    report["updated_tensors"] = len(out["change"])
    report["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
    print(report, flush=True)
    run.json("speed.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--people", type=int, default=32)
    a = parser.parse_args()
    with workdir(a.out) as run:
        check(a, run)
