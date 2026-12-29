"""Bounded CPU production. Worker processes never publish or remove files."""

from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from collections import deque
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
