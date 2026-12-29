"""Bounded CPU production. Worker processes never publish or remove files."""

from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from collections import deque
from dataclasses import dataclass, field
import multiprocessing as mp
import os


def bounded_map(fn, requests, workers):
    if workers < 1:
        raise ValueError("Need at least one worker")
    queue = requests if isinstance(requests, deque) else deque(requests)
    if workers == 1:
        while queue:
            yield fn(queue.popleft())
        return
    # Spawn with a single numerical thread per job to avoid overloaded BLAS.
    limits = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    )
    original = {k: os.environ.get(k) for k in limits}
    os.environ.update(dict.fromkeys(limits, "1"))
    try:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context("spawn")
        ) as pool:
            pending = set()
            while True:
                while len(pending) < workers and queue:
                    pending.add(pool.submit(fn, queue.popleft()))
                if not pending:
                    break
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for f in done:
                    yield f.result()
    finally:
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@dataclass
class _Search:
    head: int
    sent: int
    ends: deque
    waiting: dict = field(default_factory=dict)
    hit: int | None = None


def ordered_search(fn, groups, workers, *, request, identify, stats):
    """Return each group's sequential prefix up to and including its first hit.

    Each group is (key, first attempt, exclusive stage ends). Give independent
    groups priority, then fill free workers with the same group's next attempts.
    Never schedule the next stage before all earlier attempts have failed.
    Only the parent consumes results, in attempt order within each group.
    """
    source = iter(groups)
    active = {}
    ready = deque()
    requests = deque()
    running = 0
    # A slow early hit must not let fast later rejections consume a whole
    # hundred-attempt budget before the original result comes back.
    lookahead = 2 * workers
    stats.update(computed=0, published=0, peak_per_group=0)

    def fill():
        nonlocal running
        while running < workers:
            for key, first, ends in source:
                stops = deque(end for end in ends if end > first)
                if stops:
                    search = active[key] = _Search(first, first, stops)
                    break
            else:
                if not ready:
                    return
                key = ready.popleft()
                search = active.get(key)
                if search is None or search.hit is not None:
                    continue
            requests.append(request(key, search.sent))
            search.sent += 1
            running += 1
            stats["peak_per_group"] = max(
                stats["peak_per_group"], search.sent - search.head - len(search.waiting)
            )
            if search.sent < min(search.ends[0], search.head + lookahead):
                ready.append(key)

    fill()
    for item in bounded_map(fn, requests, workers):
        running -= 1
        stats["computed"] += 1
        key, index, success = identify(item)
        search = active.get(key)
        # A later speculative result may arrive after an earlier success.
        if search is not None and (search.hit is None or index < search.hit):
            if not search.head <= index < search.sent or index in search.waiting:
                raise RuntimeError("Duplicate or unscheduled search result")
            if success:
                search.hit = index
                # At most one successful, potentially large, result per group.
                search.waiting = {i: r for i, r in search.waiting.items() if i < index}
            search.waiting[index] = item
            while search.head in search.waiting:
                current = search.head
                stats["published"] += 1
                yield search.waiting.pop(current)
                search.head += 1
                if current == search.hit:
                    del active[key]
                    break
                if search.head == search.ends[0]:
                    search.ends.popleft()
                    if search.ends:
                        ready.append(key)
                    else:
                        del active[key]
                    break
                if (
                    search.hit is None
                    and search.sent < search.ends[0]
                    and search.sent - current == lookahead
                ):
                    ready.append(key)
        fill()
    if active or running:
        raise RuntimeError("Search stopped with incomplete groups")
    stats["discarded"] = stats["computed"] - stats["published"]
