"""Candidate screening in scratch physics. Labels always require native re-simulation."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from motionlab.data.artifacts import sha
from motionlab.infra.candidates import CandidateBatch
from motionlab.infra.projection import StaticProduct
from motionlab.models.inference import Conditional
from motionlab.tasks.squat import strict_terminal
from motionlab.experiments.workspace import workdir
from .population import Population
from .cohort import groups, protocol
from .evaluation import load
from .lesson import Batched, batch_response, proposal, evaluate_proposal
from .mixed import observations


def bank(probes, cfg):
    info = json.loads((probes / "summary.json").read_text())
    path = probes / "responses.npz"
    if (
        info["sha"] != sha(path)
        or info["body"] != cfg["inputs"]["physics"]
        or info["cfg"]["goal"] != cfg["goal"]
        or info["cfg"]["pitch"] != cfg["condition"]["pitch"]
    ):
        raise ValueError("Unrelated physical responses")
    with np.load(path, allow_pickle=False) as f:
        ref = dict(f)
    if (
        ref["ticks"].sum() != cfg["period"]
        or not (ref["ticks"][:-1] == cfg["block"]).all()
    ):
        raise ValueError("Invalid response schedule")
    return info, ref


def labels(y0, y1, targets, legal, late, task, live):
    ok, base, improved = evaluate_proposal(task, y0, y1, targets, legal, late)
    return ok & live, base, improved


def trial_cost(task, y, target, late):
    # Same objective as Bundle.cost. Physical eligibility is checked independently.
    target = torch.as_tensor(target, device=y.device, dtype=y.dtype)
    scale = torch.as_tensor(task.denom, device=y.device, dtype=y.dtype)
    delta = y - target
    score = delta / scale
    if late:
        score[..., task.out.joints] *= 5
    c = task.c
    z = (delta[..., c : c + 2] + 0.26 * delta[..., c + 3 : c + 5]) / 0.003
    return score.square().sum((-2, -1)) + z.square().sum((-2, -1))


def shortlist(batch, ds, tape, ticks, targets, task, late):
    y, m = batch.evaluate(ds, tape, ticks)
    invalid = (strict_terminal(m) | ~torch.isfinite(m).all(-1)).any(-1)
    loss = trial_cost(task, y, targets, late)
    score = loss.masked_fill(invalid | ~torch.isfinite(loss), torch.inf)
    # Even an all-invalid shortlist gets one real test (index zero).
    return score.argmin(0).cpu().numpy(), score.cpu().numpy()


def compare_native(world, tape, i, late, targets):
    full = []
    for alt in tape.transpose(1, 0, 2, 3):
        y, legal = world.forecast(alt, i)
        cost = (world.task.cost(y - targets, late) ** 2).sum((1, 2))
        full.append(np.where(legal & np.isfinite(cost), cost, np.inf))
    return np.stack(full)


def candidates(mode, count):
    if count < 1:
        raise ValueError("Need at least one candidate")
    # Center the line search at the measured Gauss-Newton step.
    factors = np.r_[1.0, np.arange(1, count) / count * 2.0]
    if count % 2 == 0:
        factors[count // 2] = 2.0
    return mode[None] * factors[:, None, None]


def solve(world, batch, infer, i, choices, *, compare=False):
    d = time.perf_counter
    t = d()
    h, x, raw, basis = infer.advance(
        torch.as_tensor(observations(world.ds), device=infer.code.device),
        details="factors",
    )
    x, raw, basis = (v.cpu().numpy() for v in (x, raw, basis))
    task = world.task
    ref = task.ref
    before = world.baseline - ref["values"][0]
    targets, g = task.matrices(i, before)
    length = g.shape[1]
    late = i >= 92
    seq = np.repeat(ref["u"][i : i + length, None], len(world.ds), axis=1)
    seq[0] = raw.clip(0.0, 1.0)
    t1 = d()
    y0, clean0 = world.forecast(seq, i)
    t2 = d()
    mode = proposal(task, g, y0 - targets, y0, basis[world.valid].mean(0), late, i)
    modes = candidates(mode, choices)
    tape = np.repeat(seq[:, None], choices, axis=1)
    tape[0] = np.clip(raw[None] + np.einsum("ijk,bik->bij", basis, modes), 0, 1)
    ticks = ref["ticks"][i : i + length]
    t3 = d()
    sample = np.arange(len(world.ds))
    if batch is None:
        scores = compare_native(world, tape, i, late, targets)
        index = scores.argmin(0)
    else:
        index, scores = shortlist(batch, world.ds, tape, ticks, targets, task, late)
    t4 = d()
    winner = tape[:, index, sample]
    y1, legal = world.forecast(winner, i)
    ok, base, new = labels(y0, y1, targets, legal, late, task, world.valid)
    # A visited, physically valid state is required. A failed *future* branch
    # can be rescued if and only if its alternative improves and passes natively.
    selected = modes[index, sample]
    valid = world.valid.copy()
    cost = dict(
        i=i,
        active=int(valid.sum()),
        valid_labels=int(ok.sum()),
        candidates=int(valid.sum()) * choices,
        before=float(base[ok].sum()),
        after=float(new[ok].sum()),
        rescued=int((ok & ~clean0).sum()),
        predict_s=t1 - t,
        origin_s=t2 - t1,
        proposal_s=t3 - t2,
        screen_s=t4 - t3,
        verify_s=d() - t4,
    )
    if compare:
        ts = d()
        oracle = compare_native(world, tape, i, late, targets)
        minimum = oracle.min(0)
        oracle_ok = valid & (minimum < base) & np.isfinite(minimum) & np.isfinite(base)
        mask = valid & np.isfinite(minimum)
        cost.update(
            native_s=d() - ts,
            audited=int(valid.sum()),
            audited_screen_s=t4 - t3,
            oracle=int(oracle_ok.sum()),
            retained=int((ok & oracle_ok).sum()),
            rank_match=int(((oracle.argmin(0) == index) & mask).sum()),
            rank_total=int(mask.sum()),
            missed=int((~ok & oracle_ok).sum()),
            oracle_drop=float((base[oracle_ok] - minimum[oracle_ok]).sum()),
            screened_drop=float((base[ok] - new[ok]).sum()),
            eligibility_changed=int(
                ((np.isfinite(scores) != np.isfinite(oracle)) & valid).sum()
            ),
        )
    return x, selected, ok, raw, basis, cost


def investigate(a, run):
    from motionlab.infra.warp import warp_scope

    torch.set_num_threads(1)
    t = time.perf_counter()
    actor, cfg, _ = load(a.weights, a.archive)
    spec, ref = bank(a.probes, cfg)
    w = spec["cfg"]["width"]
    center = cfg["condition"]["width"]
    side = [center - 25, center, center + 25].index(w)
    choices = [(s, [ws[side]]) for s, ws in groups("rollin", center)][: a.subjects]
    models, x, tags, c = Population(a.archive, a.web, a.cache, a.workers).setup(
        choices, pitch=cfg["condition"]["pitch"]
    )
    if not set(tags) <= set(protocol(center)["rollin"]) or set(tags) & set(
        cfg["conditions"]
    ):
        raise ValueError("Leak across folds")
    world = Batched(models, x, ref, a.threads, 4, cfg["goal"])
    report = dict(
        weights=sha(a.weights),
        probes=spec["sha"],
        subjects=tags,
        setup_s=time.perf_counter() - t,
    )
    print("subjects prepared", report["setup_s"], flush=True)
    with warp_scope(a.device):
        from .technique import measurements

        infer = Conditional(
            actor.to(a.device), measurements(actor, models, x, c), project=StaticProduct
        )
        task = world.task
        prep = time.perf_counter()
        device = CandidateBatch(
            models, x, task.out.qi, task.out.vi, a.candidates, a.device
        )
        torch.cuda.synchronize()
        report["cuda_s"] = time.perf_counter() - prep
        rows = []
        try:
            for i in range(a.ticks):
                if not world.valid.any():
                    break
                obs, targets, ok, u, axes, row = solve(
                    world,
                    device,
                    infer,
                    i,
                    a.candidates,
                    compare=(i % a.audit_every == 0 or i == a.ticks - 1),
                )
                gain, penalty = batch_response(obs, targets, ok)
                v = obs @ gain.T
                world.advance(np.clip(u + np.einsum("ijk,ik->ij", axes, v), 0, 1), i)
                rows.append(row)
                if not i % 4:
                    print(
                        "decision",
                        i,
                        row["valid_labels"],
                        round(row["screen_s"], 4),
                        round(row.get("native_s", 0.0), 4),
                        flush=True,
                    )
        finally:
            device.close()
            world.close()
        report.update(
            {k: sum(row.get(k, 0) for row in rows) for k in rows[0] if k != "i"}
        )
        report.update(decisions=len(rows), elapsed_s=time.perf_counter() - t)
        run.csv("cost.csv", rows)
        run.json("timing.json", report)
        print({k: v for k, v in report.items() if k != "subjects"}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("web", "archive", "weights", "probes", "cache", "out"):
        p.add_argument(key, type=Path)
    for key, v in (
        ("subjects", 24),
        ("candidates", 16),
        ("ticks", 12),
        ("audit-every", 1),
        ("workers", 8),
        ("threads", 20),
    ):
        p.add_argument("--" + key, type=int, default=v)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    with workdir(a.out) as run:
        investigate(a, run)
