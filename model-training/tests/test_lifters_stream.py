import unittest
from types import SimpleNamespace

import numpy as np
import torch
from lifters_env import Worlds
from lifters_stream import gae, reward
from web_ppo import objective, stability


class StreamTest(unittest.TestCase):
    def test_cut_and_failed_transition_are_not_falls(self):
        valid = torch.tensor([[True], [False], [True], [True]])
        rewards = torch.tensor([[1.0], [999.0], [2.0], [3.0]])
        terminal = torch.tensor([[False], [True], [True], [False]])
        v = torch.tensor([[2.0], [4.0], [6.0], [7.0], [8.0]])
        adv, y = gae(rewards, v, terminal, valid)
        torch.testing.assert_close(adv[:, 0], torch.tensor([3.0, 0.0, -4.0, 4.0]))
        torch.testing.assert_close(y[:, 0], torch.tensor([5.0, 4.0, 2.0, 11.0]))

    def test_online_objective_continues_between_chunks(self):
        rng = np.random.default_rng(7)
        values = rng.random((90, 10))
        values[:, 0] *= 500
        values[:, 2] = values[:, 2] > 0.1
        values[:, 3] = values[:, 3] * 500 - 80
        values[:, 5] = np.arange(90) % 20
        values[:, 6] *= 40
        values[:, 7:9] = 0
        values[-1, 7] = 1
        values[:, 9] = 1
        d, v, s, g, a, l, p = values.T[:7]
        expected = objective(d, v, s.astype(bool), g, a, 400, "fall") + stability(l, p)
        history = torch.zeros(1, 6, dtype=torch.double)
        received = []
        for part in torch.from_numpy(values).split(32):
            for row in part:
                out, history = reward(row[None], history, 400, torch.tensor([False]))
                received.append(float(out[0]))
        np.testing.assert_allclose(received, expected, atol=1e-12)
        self.assertFalse(history.any())

    def test_lane_reset_preserves_sibling(self):
        w = Worlds.__new__(Worlds)
        w.b = SimpleNamespace(state=["q", "v", "act", "fiber", "warm", "shoulder"])
        b = w.b
        b.init = [torch.arange(3.0) for _ in b.state]
        for name in b.state:
            setattr(b, name, torch.ones(2, 3) * 7)
        b.push = b.range_first = torch.ones(2)
        b.errors = torch.ones(2, 6)
        b.window = torch.ones(2, 10)
        w.initial_touch = torch.arange(4.0)
        w.initial = torch.zeros(3)
        w.prev = torch.ones(2, 3)
        for name in ("done", "lock", "count", "bottom"):
            setattr(w, name, torch.ones(2))
        ptr = b.q.data_ptr()
        w.reset_lanes(torch.tensor([True, False]))
        self.assertEqual(ptr, b.q.data_ptr())
        torch.testing.assert_close(b.q[0], b.init[0])
        torch.testing.assert_close(b.q[1], torch.full((3,), 7.0))
        self.assertEqual(w.done.tolist(), [0, 1])
        self.assertEqual(b.window[0, [6, 8, 7, 9]].tolist(), [0.0, 1.0, 2.0, 3.0])
        self.assertTrue((b.window[1] == 1.0).all())
