import unittest
import torch
from motionlab.training.readout_ppo import episode_gae, drift
from motionlab.infra.episodes import mask_prefix
from motionlab.training.online import gae


class ReadoutTests(unittest.TestCase):
    def test_gae_discard_suffix(self):
        gen = torch.Generator().manual_seed(37)
        for period in (17, 461):
            lengths = torch.tensor([0, 3, 4, 7, 15, period - 1, period])
            dur, term = mask_prefix(lengths, period, 4)
            r, v = [torch.randn(dur.shape, generator=gen) for _ in range(2)]
            expected = gae(r, v, dur, term, torch.zeros_like(v[0]))
            actual = episode_gae(r, v, dur, term)
            torch.testing.assert_close(actual, expected, atol=2.0e-5, rtol=2.0e-5)
            with self.assertRaises(ValueError):
                episode_gae(r, v, dur, torch.zeros_like(term))

    def test_two_output_changes_replay_at_equal_hidden_states(self):
        gen = torch.Generator().manual_seed(835)
        h, s, axes, w, k, wp, kp = [
            torch.randn(*shape, generator=gen, dtype=torch.float64)
            for shape in [
                (11, 8),
                (11, 6),
                (11, 13, 3),
                (8, 13),
                (8, 18),
                (8, 13),
                (8, 18),
            ]
        ]

        def read(u, z):
            return h @ u + torch.einsum(
                "nsa,nau,nu->ns", axes, (h @ z).reshape(11, 3, 6), s
            )

        torch.testing.assert_close(
            read(wp, kp) - read(w, k), drift(h, s, axes, wp - w, kp - k)
        )
