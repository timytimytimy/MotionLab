"""Stable order for independent setup jobs. Bound peak outstanding work."""

from concurrent.futures import ThreadPoolExecutor
from collections import deque


def prepared(items, build, workers=1):
    if workers < 1:
        raise ValueError("At least one worker required")
    if workers == 1:
        yield from map(build, items)
        return
    todo = iter(items)
    pending = deque()
    with ThreadPoolExecutor(workers) as pool:
        for item in todo:
            pending.append(pool.submit(build, item))
            if len(pending) == workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def prepare_chunks(items, worker, initializer, args, processes):
    """Use isolated CPU processes for cold builds; never fork a live CUDA context."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    if processes < 1 or not items:
        raise ValueError("Non-empty preparation and positive worker count required")
    with ProcessPoolExecutor(
        max_workers=min(processes, len(items)),
        mp_context=get_context("spawn"),
        initializer=initializer,
        initargs=args,
    ) as pool:
        yield from pool.map(worker, items)
