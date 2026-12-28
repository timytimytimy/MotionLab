import unittest

import torch

from motionlab.models import MusclePolicy
from motionlab.tasks.squat import credit, temporal_credit, terminal
from motionlab.training.objective import attach
from motionlab.training.ppo import optimize, replay, trainable
from motionlab.training.sampling import Rollout
from motionlab.training.transfer import interpolation_matrix, response_directions
from tests.test_family import synthetic


class Learning(unittest.TestCase):
    def test_terminal_orders_all_hits_ahead_of_failures(self):
        d = torch.tensor([4.0, 301.0, 402.0, 402.0])
        length = torch.tensor([36, 136, 461, 461])
        z = torch.zeros_like(d)
        scores = terminal(torch.tensor([0, 0, 0, 1]), d, length, 461, 400.0, z, z, z)
        assert scores[1] > scores[0] and scores[-1] - scores[2] > 5 * (
            scores[1] - scores[0]
        )
        self.assertAlmostEqual(float(scores[-1] - scores[2]), 1.0, places=5)

    def test_no_invalid_suffix_or_past_credit(self):
        x = torch.zeros((61, 4, 12))
        x[:, :, 8:11] = 1
        x[27:, 0, 0] = 31
        x[18:, 1, 8] = -1
        y = x.clone()
        y[27:, 0, 2:8] = 100
        y[18:, 1, 2:8] = -900
        odds = []
        for a in (x, y):
            o = credit(a, 400)
            mask = torch.arange(0, len(x), 4)[:, None] <= o["valid"]
            batch = Rollout(
                None,
                None,
                torch.zeros((len(mask), 4, 354)),
                torch.zeros((len(mask), 4, 354)),
                mask,
                {**o, "measures": a},
                0.0006,
            )
            attach(batch, 400.0, 4, True, True)
            odds.append(batch.outcome)
        for k in ("score", "decision_advantage"):
            torch.testing.assert_close(odds[0][k], odds[1][k], rtol=0, atol=0)
        y = x.clone()
        y[3:8, :, 0] = 10
        valid = odds[0]["valid"]
        torch.testing.assert_close(
            temporal_credit(x, valid, 400, 4)[3:], temporal_credit(y, valid, 400, 4)[3:]
        )

    def test_anchor_and_phase_can_update_muscles(self):
        torch.manual_seed(11)
        net = synthetic()
        h = len(net.body.bias)
        dims = net.body.axes.shape[1] + net.body.response.shape[1]
        net.response_context = torch.nn.Parameter(torch.randn(8, 2) * 0.001)
        net.response_map = torch.nn.Parameter(torch.randn(h * 2, dims) * 0.001)
        p = MusclePolicy(net)
        state = torch.randn(11, 4, 358)
        c = torch.randn(4, 4)
        with torch.no_grad():
            ctx = p.context(c, state[0])
            means = []
            memory = None
            for x in state:
                y, memory = p(x, ctx, memory)
                means.append(y)
            old = torch.stack(means)
        active = torch.ones(11, 4, dtype=torch.bool)
        result = {
            "score": torch.tensor([0.0, 1.0, 0.0, 0.0]),
            "decision_advantage": torch.randn(11, 4),
            "anchor": old.clone(),
            "anchor_weight": torch.tensor([1, 0, 1, 0]),
        }
        b = Rollout(state, c, old, torch.randn_like(old), active, result, 0.0006)
        baseline = replay(p, b, grad=False, horizon=4)
        self.assertEqual(float(baseline[1]), 0.0)
        opt = torch.optim.Adam(trainable(p).values(), lr=1e-7)
        info = optimize(p, opt, b, epochs=2, max_kl=0.025, horizon=4)
        self.assertGreater(info["command_rms"], 0.0)
        self.assertLessEqual(info["kl"], 0.025)

    def test_fits_anchor_targets_and_preserves_stance(self):
        torch.manual_seed(7)
        f = torch.randn(25, 160, dtype=torch.double)
        W = interpolation_matrix(f, 2.0)
        torch.testing.assert_close(f @ W, torch.eye(len(f), dtype=f.dtype))
        std = f.clone()
        std[:, 5:] = 0
        Q, m = response_directions(f, std, [14, 22])
        torch.testing.assert_close(std @ Q, torch.zeros(len(std), 2, dtype=std.dtype))
        torch.testing.assert_close(f[[14, 22]] @ Q @ m, torch.eye(2, dtype=std.dtype))
