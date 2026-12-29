import unittest
from types import SimpleNamespace
import numpy as np
import torch
from .aggregate import apply_delta
from .trust import merge, maps, choose


class Recovery(unittest.TestCase):
    def test_time_and_memory_are_independent(self):
        rng = np.random.default_rng(9)
        repeat, code, steps, dim, cols = 3, 11, 7, 5, 6
        h = torch.tensor(rng.normal(size=(steps, code)))

        def instance():
            return SimpleNamespace(
                body=SimpleNamespace(
                    response=torch.zeros((code, dim * cols), dtype=torch.float64)
                ),
                response_map=torch.randn(
                    ((repeat - 1) * code, 37 + dim * cols), dtype=torch.float64
                ),
            )

        a = instance()
        expected = maps(a).clone()
        axes = a.response_map[:, :37].clone()
        delta = rng.normal(size=(repeat, steps, dim, cols))
        apply_delta(a, h, delta)
        torch.testing.assert_close(
            h @ (maps(a) - expected), torch.tensor(delta).flatten(2)
        )
        torch.testing.assert_close(a.response_map[:, :37], axes)
        b = instance()
        w = maps(b).clone()
        target = maps(a)
        merge(b, a, [0.0, 0.25, 1.0])
        torch.testing.assert_close(
            maps(b), torch.stack((w[0], 0.75 * w[1] + 0.25 * target[1], target[2]))
        )

    def test_rejection_by_whole_learned_group(self):
        old = [1, 0, 1, 0, 0]
        self.assertEqual(
            choose(
                [old, [0, 1, 1, 0, 1], [1, 0, 1, 1, 1]], [0, 0, 1, 1, 1], [0, 0.25, 0.5]
            ),
            [0, 0.5],
        )
