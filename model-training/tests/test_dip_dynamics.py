import importlib.util
import multiprocessing as mp
import unittest
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
from dip_dynamics import HEIGHT, ROWS, WIDTH, Channels, N, direct, pack


def fixture(i):
    rng = np.random.default_rng(i)
    B = rng.normal(size=(i, N))
    G = rng.normal(size=(2, N)) * 0.01
    surface = SimpleNamespace(L=G * 0.1, G=G, y=np.array([0.2, -0.1]))
    return (
        np.eye(N),
        rng.normal(size=N),
        B,
        rng.normal(size=i),
        SimpleNamespace(efc_D=rng.random(i)),
        surface,
        np.zeros(N),
    )


def initialize(channels):
    global solve
    solve = channels.attach()


def request(i):
    return solve(*fixture(i))


class Dynamics(unittest.TestCase):
    def test_capacity(self):
        slot = np.empty((HEIGHT, WIDTH))
        self.assertFalse(pack(slot, *fixture(ROWS + 1)))
        args = list(fixture(0))
        args[0].fill(0)
        args[5].y.fill(-1)
        self.assertIsNone(direct(*args))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_dispatch(self):
        ctx = mp.get_context("spawn")
        channels = Channels(ctx, 2)
        sizes = [ROWS, 0, 10, 21, 42, 1]
        with ProcessPoolExecutor(
            2, mp_context=ctx, initializer=initialize, initargs=(channels,)
        ) as pool:
            jobs = [pool.submit(request, i) for i in sizes]
            _, count = channels.serve(jobs, device="cpu")
            self.assertEqual(count, len(sizes))
            for job, i in zip(jobs, sizes):
                np.testing.assert_allclose(
                    job.result(), direct(*fixture(i)), atol=1e-11
                )
