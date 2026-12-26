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

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_stick_slide_separate(self):
        import torch
        from dip_dynamics import projected_step

        # Identity mass, one unit cone and unit weight. The force on a sliding
        # point is the projection of the negated free acceleration divided by 2.
        t = torch.zeros((3, HEIGHT, WIDTH), dtype=torch.double)
        t[:, :N, :N] = torch.eye(N)
        t[:, N + 45 : N + 48, :3] = torch.eye(3)
        t[:, -6, 45:48] = 1
        t[:, :3, N] = torch.tensor([[-3.0, 1.0, 0.0], [0.0, 3.0, 4.0], [3.0, 1.0, 0.0]])
        v = torch.zeros((3, N), dtype=torch.double)
        a, next_v, r, status = projected_step(
            t, torch.zeros_like(t[:, :N, :N]), v, 0.0005
        )
        np.testing.assert_allclose(
            a[:, :3], [[-1.5, 0.5, 0.0], [1.25, 2.25, 3.0], [3.0, 1.0, 0.0]], atol=1e-11
        )
        np.testing.assert_allclose(next_v, a * 0.0005)
        self.assertTrue(float(r.abs().max()) < 1e-11)
        self.assertFalse(status.any())
