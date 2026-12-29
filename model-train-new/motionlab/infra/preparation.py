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
