import unittest
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn
from whole_body_ab import JointPolicy, advantages, angles, imitation, update


class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.pi = nn.Module()
        self.pi.enc = nn.Sequential(nn.Linear(277, 4))
        self.pi.dec = nn.Sequential(nn.Linear(4, 438))
        self.pi.goal_norm = nn.Identity()
        self.pi.obs_norm = nn.Identity()

    def raw(self, x, g, h, s):
        return self.pi.dec(self.pi.enc(g)) * 0.01


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.action_net = nn.Linear(438, 438)
        self.value_net = nn.Linear(438, 1)

    def get_distribution(self, x):
        f = self.action_net(x[:, -438:]) * 0.01
        return SimpleNamespace(
            distribution=torch.distributions.Normal(f, torch.ones_like(f) * 0.05)
        )

    def predict_values(self, x):
        return self.value_net(x[:, -438:])


class WholeBody(unittest.TestCase):
    def test_relative_rotations(self):
        R = Rotation.from_rotvec([[0.2, 0.3, 0]]).as_matrix()
        D = Rotation.from_rotvec([[0, 0, 0.2]]).as_matrix()
        np.testing.assert_allclose(angles(D @ R, R, D), 0, atol=1e-7)
        np.testing.assert_allclose(angles(R, R, D), 0.2)
        self.assertEqual(imitation(np.array([0, 0.1, 0.1]), False), 0)
        self.assertLess(imitation(np.array([0, 0.1, 0.1]), True), 0)

    def test_gae_cut(self):
        self.assertEqual(advantages([-5], [1], 0), [-6])
        self.assertAlmostEqual(advantages([1], [0.3], 2)[0], 2.68)

    def test_matched_gradients_and_reset(self):
        torch.manual_seed(7)
        state = torch.randn(12, 5810)
        state[:, -438:] = 0.5
        p = JointPolicy.__new__(JointPolicy)
        nn.Module.__init__(p)
        p.net, p.teacher = Net(), Teacher()
        from copy import deepcopy

        frozen = deepcopy(p)
        frozen.teacher.requires_grad_(False)
        with torch.no_grad():
            d, v = p(state)
            torch.testing.assert_close(frozen(state)[0].loc, d.loc)
            samples = d.sample()
            data = (
                state,
                samples,
                d.log_prob(samples).sum(1),
                d.loc,
                d.scale,
                torch.randn(12),
                v,
            )
        for model in (p, frozen):
            step = update(
                model, torch.optim.Adam(model.parameters(), lr=0.00001), [data]
            )
            self.assertLessEqual(step["kl"], 0.02)
            for name in ("grad", "change"):
                self.assertEqual(all(v > 0 for v in step[name]), model is p)
        modified = state.clone()
        modified[:, 2686 + 2141 : 2686 + 2418] += 1
        self.assertFalse(torch.equal(p(modified)[0].loc, p(state)[0].loc))
