"""DAgger labels from independent branches of an unchanged deployed student.

The sole action applied to each original lane is the student's action.
Candidate continuations share a registered training suffix and identical native
solver state. Only a legal, strictly improving native branch provides a target.
"""

import argparse
from pathlib import Path
from time import perf_counter as now

import numpy as np
import torch

from motionlab.data.artifacts import sha
from motionlab.experiments.workspace import workdir, MIB
from motionlab.infra.candidates import CandidateBatch
from motionlab.training.trajectory_batch import lift
from .branch_grid import shortlist, compare_native, labels
from .direct import Demonstrations, Driver, GOAL, read_actor
from .harvest import SOURCES
from .lesson import Batched
from .mixed import observations
from .population import Population
from .sequence_cases import evaluation
from .turnout import reference


def proposals(task, refs, group, guess, nominal, base, target, i):
    """Use measured impulse responses as search directions only."""
    out = np.empty((8, *guess.shape))
    out[0] = nominal
    out[1] = guess + 0.5 * (nominal - guess)
    out[2] = guess + 1.25 * (nominal - guess)
    for k, ref in enumerate(refs):
        idx = group == k
        if not idx.any():
            continue
        n = base.shape[1]
        jac = ref["J"][i, :n].transpose(1, 0, 2)
        delta = task.delta(jac, base[idx] - target[idx], base[idx], i >= 92, 12.0)[:, 0]
        center = guess[idx]
        modes = ref["axes"][i]
        change = lift(center, modes, delta) - center
        out[3, idx] = center + 0.5 * change
        out[4, idx] = center + change
        out[5, idx] = center + 1.5 * change
        out[6, idx] = nominal[idx] + 0.5 * change
        out[7, idx] = nominal[idx] + change
    return out.clip(0.0, 1.0)


def branch(world, gpu, targets, commands, refs, group, i, guess, audit):
    task = world.task
    late = i >= 92
    t = now()
    h = min(task.horizon, len(commands) - i)
    ticks = task.ref["ticks"][i : i + h]
    start = commands[i : i + h].copy()
    goal = targets[:, i : i + h]
    start[0] = guess
    base, clean = world.forecast(start, i)
    test = proposals(task, refs, group, guess, commands[i], base, goal, i)
    tape = np.repeat(start[:, None], len(test), 1)
    tape[0] = test
    t1 = now()
    idx, cost = shortlist(gpu, world.ds, tape, ticks, goal, task, late)
    t2 = now()
    actual = tape[:, idx, np.arange(len(idx))]
    pred, legal = world.forecast(actual, i)
    live = world.valid.copy()
    ok, before, after = labels(base, pred, goal, legal, late, task, live)
    # Never label the student's unaltered decision or its later failed suffix.
    ok &= (actual[0] != guess).any(-1)
    row = dict(
        decision=i,
        active=int(live.sum()),
        labels=int(ok.sum()),
        recovered_local=int((ok & ~clean).sum()),
        rejected=int((live & ~legal).sum()),
        before=float(before[ok].sum()),
        after=float(after[ok].sum()),
        attempted=int(live.sum()) * len(test),
        proposal_s=t1 - t,
        screen_s=t2 - t1,
        native_s=now() - t2,
        gpu_steps=int(sum(ticks)) * 5 * len(test) * len(guess),
    )
    if audit:
        t3 = now()
        oracle = compare_native(world, tape, i, late, goal)
        use = live & (oracle.min(0) < before) & np.isfinite(before)
        row.update(
            oracle_n=int(use.sum()),
            oracle_retained=int((use & ok).sum()),
            same_winner=int(((idx == oracle.argmin(0)) & use).sum()),
            audited=int(live.sum()),
            oracle_s=now() - t3,
            legal_changes=int(
                ((np.isfinite(oracle) != np.isfinite(cost)) & live).sum()
            ),
        )
    return actual[0], ok, row


@torch.no_grad()
def collect(a, run):
    from motionlab.infra.warp import warp_scope

    t = now()
    torch.set_num_threads(1)
    data = Demonstrations(a.data)
    pop = Population(a.archive, a.web, a.cache)
    cases = evaluation(pop, "saved", data.keys, data.x)
    sources = [reference(a.inputs / k, a.archive, pop) for k in SOURCES]
    if [p["teacher"] for p, _ in sources] != data.meta["sources"]:
        raise ValueError("Unmatched physical teacher")
    refs = [ref for _, ref in sources]
    widths = np.array([p["cfg"]["width"] for p, _ in sources])
    group = np.abs(cases.condition[:, 0, None] * 1000 - widths).argmin(1)
    actor = read_actor(a.policy, data, "cpu")
    driver = Driver(actor, cases.initial, cases.condition, models=cases.models)
    commands = data.u.transpose(1, 0, 2).copy()
    models = cases.models
    world = Batched(models, cases.initial, refs[0], a.workers, 4, GOAL)
    stamp = sha(a.policy)
    meta = dict(
        origin=stamp,
        source=data.meta,
        goal=GOAL,
        probes=[p["sha"] for p, _ in sources],
        horizon=4,
        actions="student only",
        limit=a.limit,
    )
    run.json("config.json", meta)
    try:
        # A stored command sequence is open loop. Even solver roundoff grows
        # during the ascent. Verify *every* sensor and gate required for these
        # local targets, and never consume an unverified later state.
        length = a.limit + world.task.horizon - 1
        if length >= len(commands):
            raise ValueError("Need a recorded next state for every search horizon")
        targets, passed = world.forecast(commands[:length], 0)
        delta = abs(targets[:, :, :75] - data.x[:, 1 : 1 + length, data.index[:75]])
        if not passed.all() or not np.isfinite(delta).all() or delta.max() > 1e-5:
            raise ValueError(
                f"Bad demonstration prefix {np.flatnonzero(~passed)} delta={delta.max()}"
            )
        run.json(
            "prefix.json",
            dict(
                count=int(passed.sum()),
                decisions=length,
                max_abs=float(delta.max()),
                open_loop=True,
                full_success_claimed=False,
            ),
        )
        nominal = world.search_steps
        print("teacher prefixes", int(passed.sum()), "s", now() - t, flush=True)
        rows = []
        examples = []
        with warp_scope(a.device):
            gpu = CandidateBatch(
                models,
                cases.initial,
                world.task.out.qi,
                world.task.out.vi,
                8,
                a.device,
                concurrent=True,
            )
            ready = now()
            try:
                for i in range(a.limit):
                    if not world.valid.any():
                        break
                    inp = observations(world.ds)
                    issued = driver(inp)
                    active = world.valid.copy()
                    desired, valid, row = branch(
                        world,
                        gpu,
                        targets,
                        commands,
                        refs,
                        group,
                        i,
                        issued,
                        audit=i == 1,
                    )
                    # At t=0 the original standing state already has a verified target.
                    if not i:
                        valid[:] = False
                    desired[~valid] = 0.0
                    examples.append((inp, issued, desired, valid, active))
                    row["accepted"] = int(valid.sum())
                    rows.append(row)
                    world.advance(issued, i)
                    if i % 5 == 0 or i == 1:
                        print(row, flush=True)
            finally:
                gpu.close()
        x, u, y, mask, alive = map(np.stack, zip(*examples, strict=True))
        if (
            not mask.any()
            or (mask & ~alive).any()
            or (alive[1:] & ~alive[:-1]).any()
            or not np.isfinite(x).all()
            or not np.array_equal(x[0], cases.initial)
        ):
            raise ValueError("Unusable observation history")
        run.arrays(
            "corrections.npz", state=x, issued=u, target=y, valid=mask, alive=alive
        )
        run.csv("branches.csv", rows)
        total = {
            k: sum(r.get(k, 0) for r in rows)
            for k in (
                "attempted",
                "accepted",
                "screen_s",
                "gpu_steps",
                "proposal_s",
                "native_s",
                "oracle_n",
                "oracle_retained",
                "audited",
                "oracle_s",
                "same_winner",
                "legal_changes",
            )
        }
        total["recovered_local"] = sum(r["recovered_local"] for r in rows[1:])
        report = dict(
            **total,
            origin=stamp,
            source=data.meta["states"],
            accepted_people=int(mask.any(0).sum()),
            visits=int(alive.sum()),
            teacher_steps=nominal,
            student_steps=world.transition_steps,
            native_search_steps=world.search_steps - nominal,
            labels=sha(run.root / "corrections.npz"),
            seconds=now() - t,
            setup_s=ready - t,
            peak_mib=torch.cuda.max_memory_allocated() / MIB,
        )
        run.json("summary.json", report)
        print(report, flush=True)
    finally:
        world.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("web", "archive", "data", "cache", "inputs", "policy", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--limit", type=int, default=36, choices=range(2, 113))
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    with workdir(a.out, peak=160 * MIB) as run:
        collect(a, run)
