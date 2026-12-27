import unittest
from types import SimpleNamespace

import numpy as np
import torch
from squat_sampling import Scheduler, score
from trc_reduced import solve_geometry
from whole_body_ab import evaluate_rows, update


class Sampling(unittest.TestCase):
    def test_direction_requires_observed_descent_and_loaded_feet(self):
        up = [0.11] * 6
        self.assertFalse(score([60, 59, 58, 57, 56, 55], up, [True] * 6)["reversal"])
        depth = [50, 51, 51, 50, 49, 48, 47, 46]
        speeds = [-0.1, 0, *up]
        r = score(depth, speeds, [True] * 8)
        self.assertTrue(r["brake"] and r["reversal"])
        self.assertFalse(score(depth, speeds, [True] * 3 + [False] * 5)["reversal"])

    def test_adaptive_priority_keeps_full_trials(self):
        d = Scheduler("D", 7)
        for i in range(100):
            for start in (30, 50, 65):
                d.observe(
                    {"start": start, "reversal": start == 30, "success": start == 65}
                )
        trials = [d.choose() for _ in range(400)]
        self.assertEqual(trials[3::4], [0] * 100)
        self.assertGreater(trials.count(50), 250)
        self.assertEqual([Scheduler("A", 7).choose()], [0])

    def test_hard_contact_switch(self):
        surface = SimpleNamespace(
            hard_contact=True,
            axes=[[0]],
            J=np.zeros((1, 1)),
            start=np.zeros((1, 1)),
            linearize=lambda *a: None,
        )

        def refine(m, d, p, a):
            if abs(a[0] - 1) < 1e-12:
                return False
            surface.J[0, 0] = 3 - 2 * a[0]
            return True

        sol, _ = solve_geometry(
            surface,
            None,
            None,
            None,
            np.zeros(1),
            refine,
            lambda a: a - surface.J[0],
            lambda s: s,
        )
        np.testing.assert_allclose(sol.x, [1], atol=1e-12, rtol=0)

        surface.J[:] = 0.0
        checked = []
        fast, _ = solve_geometry(
            surface,
            None,
            None,
            None,
            np.zeros(1),
            refine,
            lambda a: a - surface.J[0],
            lambda s: checked.append(s) or s,
            inner=lambda seed: SimpleNamespace(x=surface.J[0].copy()),
        )
        self.assertGreater(len(checked), 1)
        np.testing.assert_allclose(fast.x, sol.x, atol=1e-12, rtol=0)

    def test_narrow_gaussian_uses_collector_shape_and_rejects_stale(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.head = torch.nn.Linear(32, 438)

            def forward(self, x):
                y = self.head(x) + (0.001 if len(x) > 1 else 0)
                return torch.distributions.Normal(y, torch.full_like(y, 0.001)), y[:, 0]

        torch.manual_seed(9)
        p = Model()
        x = torch.randn(10, 32)
        with torch.no_grad():
            d, v = evaluate_rows(p, x)
            a = d.sample()
            batch = (x, a, d.log_prob(a).sum(1), d.mean, d.scale, torch.randn(10), v)
        opt = torch.optim.Adam(p.parameters(), lr=1e-5)
        result = update(p, opt, [batch])
        self.assertEqual(result["log_error"], 0)
        self.assertLessEqual(result["kl"], 0.02)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            update(p, opt, [batch])

    def test_live_episode_crosses_update_and_bootstraps(self):
        from unittest.mock import Mock, patch

        from squat_sampling import Episode

        env = SimpleNamespace(
            bias=np.zeros(438),
            z0=1.0,
            com=[0.0, 0.0, 1.0],
            vcom=[0.0, 0.0, 0.0],
            fk=SimpleNamespace(qpos=np.zeros(1)),
            session=SimpleNamespace(
                live=SimpleNamespace(drive=SimpleNamespace(history=[np.zeros(438)]))
            ),
            lock=0,
            goal=0.04,
            bottom=False,
            reset=Mock(),
        )
        trial = SimpleNamespace(
            env=env,
            initial=torch.zeros(1, 1),
            motion=SimpleNamespace(measure=lambda d, i: np.zeros(3)),
        )

        def step(action):
            env.com[2] -= 0.001
            done = env.com[2] < 0.9885
            info = {
                "reason": "fall" if done else "running",
                "slip_m": 0.001,
                "terms": {"feet": 1},
                "valid_transition": True,
                "momentum_error_Ns": 0,
            }
            return None, -5, done, False, info

        env.step = step

        def policy(x):
            mean = torch.zeros(1, 438)
            return torch.distributions.Normal(
                mean, torch.ones_like(mean)
            ), torch.tensor([2.0])

        with (
            patch("squat_sampling.configure"),
            patch("squat_sampling.row", lambda t, i, touch: torch.tensor([[i]])),
        ):
            ep = Episode(trial, {}, 0, np.random.default_rng(3))
            ep.progress = SimpleNamespace(reward=lambda *args: 0)
            a, end = ep.take(policy, 7)
            self.assertEqual(ep.slips_mm, [1.0] * 7)
            self.assertIsNone(end)
            self.assertAlmostEqual(float(a[-1][-1]), 1.98, places=5)
            b, end = ep.take(policy, 10)
            self.assertEqual(end, "fall")
            self.assertEqual(float(b[-1][-1]), -5.0)
            self.assertEqual(int(b[0][0, 0]), 7)
            torch.testing.assert_close(a[0][-1, -32:], b[0][0, -32:])
            self.assertFalse(torch.equal(b[0][0, -32:], b[0][3, -32:]))
            env.reset.assert_called_once()

    def test_implicit_normal_uses_same_mass_and_velocity(self):
        from rib_backward import Discrete

        m = SimpleNamespace(
            opt=SimpleNamespace(timestep=0.0005), dof_damping=np.array([30.0, 60.0])
        )
        J = np.array([[0.1, -0.2], [0.0, 0.05]])
        s = SimpleNamespace(
            hard_contact=True, J=J, axes=[[0, 1], [0, 1]], linearize=lambda *args: None
        )
        A = np.array([[0.12, 0.1], [0.1, 0.11]])
        P = np.eye(2)
        Discrete.prepare_step(s, m, None, P, A)
        np.testing.assert_array_equal(s.advance, P)
        response = (
            J
            @ s.advance
            @ np.linalg.solve(A + m.opt.timestep * np.diag(m.dof_damping), P.T @ J.T)
        )
        np.testing.assert_allclose(response, response.T)
        self.assertGreater(np.linalg.eigvalsh(response).min(), 0)
