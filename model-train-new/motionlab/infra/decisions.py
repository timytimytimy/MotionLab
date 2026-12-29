"""Batch independent native rollouts under a user-provided vector decision function.

Uses the same C lane implementation as the long-running native evaluator. No
task grading, model loading, optimizer or reward enters the schedule.
"""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import numpy as np
from .native_eval_engine import Body, Lane, LaneGroup, binding


def native_trials(models, starts, act, *, block, period, workers, full=False, shards=1):
    """act(states) -> bounded CPU commands in original order.

    The caller owns recurrent memory. Retired rows never step or contribute
    to measurements. Policies must not mix state or statistics between rows.
    """
    n = len(models)
    if not n or len(starts) != n or min(block, period, workers) < 1:
        raise ValueError("Empty or inconsistent batch")
    if type(shards) is not int or shards < 1:
        raise ValueError("Use at least one scheduling shard per worker")
    begin = perf_counter()
    binding()
    cache = {id(m): Body.from_model(m) for m in {id(m): m for m in models}.values()}
    lanes = [
        Lane(cache[id(m)], x, period, full) for m, x in zip(models, starts, strict=True)
    ]
    # Give idle workers another small group when neighbours retire early.
    # Groups are consecutive, so policy row order and recurrent memory never move.
    slots = min(n, workers)
    ids = np.array_split(np.arange(n), min(n, slots * shards))
    groups = [LaneGroup([lanes[i] for i in tag], block) for tag in ids]
    initial = perf_counter() - begin
    physics = inference = 0.0
    decisions = 0
    with ThreadPoolExecutor(slots) as pool:
        active = list(range(len(groups)))
        while active:
            t = perf_counter()
            obs = np.concatenate([g.observations for g in groups])
            commands = act(obs)
            if commands.shape != (n, models[0].nu):
                raise ValueError("Invalid action batch")
            decisions += sum(
                int(np.count_nonzero(groups[i].ended == 0)) for i in active
            )
            inference += perf_counter() - t
            t = perf_counter()
            pending = [
                (i, pool.submit(groups[i].advance, commands[ids[i]])) for i in active
            ]
            active = [i for i, future in pending if future.result()]
            physics += perf_counter() - t
    trials = [lane.trial() for lane in lanes]
    report = dict(
        setup_s=initial,
        inference_s=inference,
        physics_s=physics,
        seconds=perf_counter() - begin,
        steps=sum(5 * len(t["u"]) for t in trials),
        decisions=decisions,
        workers=slots,
        scheduling_groups=len(groups),
    )
    return trials, report
