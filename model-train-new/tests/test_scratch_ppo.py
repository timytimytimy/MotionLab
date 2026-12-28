"""No historical policy or demonstration files required for PPO invariants."""

import unittest
from pathlib import Path
import numpy as np
import torch
from torch.distributions import Normal, kl_divergence

from motionlab.body.anatomy import stand_state
from motionlab.body.subjects import build, standing
from motionlab.evaluation.validation import evaluate
from motionlab.infra.native import NativeWorld
from motionlab.models.short_history import OBS, ShortHistoryActor, Value
from motionlab.tasks.squat_observation import IndependentController
from motionlab.tasks.squat_progress import Progress, PERIOD
from motionlab.training.online import gae, ratio, divergence, Online
from motionlab.training.squat_rollout import SquatRollout


class Update(unittest.TestCase):
    def test_latent_and_bounded_action_density_ratios(self):
        gen = torch.Generator().manual_seed(42)
        old = torch.randn(4, 354, dtype=torch.float64, generator=gen)
        z = old + 0.2 * torch.randn(old.shape, dtype=old.dtype, generator=gen)
        ls0 = torch.full((354,), -1.5, dtype=old.dtype)
        ls = ls0 + 0.003 * torch.arange(354, dtype=old.dtype).sin()
        mean = old + 0.001
        p, q = Normal(old, ls0.exp()), Normal(mean, ls.exp())
        self.assertTrue(torch.equal(ratio(z, old, ls0, old, ls0), torch.ones(4)))
        torch.testing.assert_close(
            kl_divergence(p, q).sum(1), divergence(old, ls0, mean, ls)
        )
        u = z.sigmoid()

        def bounded(d):
            return (d.log_prob(torch.logit(u)) - torch.log(u) - torch.log1p(-u)).sum(1)

        torch.testing.assert_close(
            (bounded(q) - bounded(p)).exp(), ratio(z, old, ls0, mean, ls)
        )

    def test_trace_stops_at_reset_and_ignores_padding(self):
        reward = torch.tensor([[0.5, 0.2], [-0.5, 0.0], [10.0, 0.0]])
        vals = torch.tensor([[0.1, 0.1], [0.2, 20.0], [0.4, 30.0]])
        dur = torch.tensor([[1.0, 0.5], [0.25, 0.0], [1.0, 0.0]])
        done = torch.tensor([[False, False], [True, False], [False, False]])
        a = gae(reward, vals, dur, done, torch.tensor([2.0, 3.0]), gamma=0.81, lam=0.5)
        expected = torch.tensor(
            [
                [0.5 - 0.1 + 0.81 * 0.2 - 0.81 * 0.5 * 0.7, 0.2 - 0.1 + 0.9 * 3],
                [-0.7, 0.0],
                [10.0 - 0.4 + 0.81 * 2, 0.0],
            ]
        )
        torch.testing.assert_close(a, expected)

    def test_rejected_step_reverts_weights_and_adam(self):
        torch.manual_seed(7)
        a = ShortHistoryActor()
        opt = Online(a, Value())
        obs = torch.randn(2, OBS)
        mean = a(obs)
        mean.sum().backward()
        before = {k: v.clone() for k, v in a.state_dict().items()}
        self.assertEqual(
            opt._commit(obs, mean.detach(), a.log_std.detach().clone(), -1), 0.0
        )
        self.assertEqual(len(opt.opt.state), 0)
        for name, t in a.state_dict().items():
            self.assertTrue(torch.equal(before[name], t))

    def test_stationary_no_reward_and_no_post_failure_credit(self):
        p = Progress(2)
        x = np.zeros((2, 531))
        h = torch.zeros((2, 12), dtype=torch.double)
        h[:, 9:11] = 1
        force = np.full((2, 2), 325.0)

        def tick():
            return p.tick(~p.finished, x, h, force)[0]

        for _ in range(4):
            np.testing.assert_array_equal(tick(), 0.0)
        h[1, 2] = 200.0
        h[1, 8] = -0.00001
        np.testing.assert_array_equal(tick(), [0.0, -0.5])
        h[1, 8] = 1
        for _ in range(PERIOD - 5):
            np.testing.assert_array_equal(tick(), 0.0)
        np.testing.assert_array_equal(p.hits, [False, False])
        np.testing.assert_array_equal(p.ticks, [PERIOD, 5])
        np.testing.assert_array_equal(p.peak, [0.0, 0.0])

    def test_only_new_progress_and_overshoot_cannot_pass(self):
        p = Progress(3)
        h = torch.zeros((3, 12), dtype=torch.double)
        h[:, 9:11] = 1.0
        h[:, 6:8] = -1.0
        force = np.full((3, 2), 350.0)
        x = np.zeros((3, 531))
        for i in range(PERIOD):
            z = (
                torch.tensor([400.0, 405.1, 150.0])
                if 1 <= i <= 10 or 20 <= i <= 30
                else torch.zeros(3)
            )
            h[:, 2] = z
            h[:, 4:6] = z[:, None] * 0.2
            reward, _ = p.tick(~p.finished, x, h, force)
            if 20 <= i <= 31:
                np.testing.assert_array_equal(reward, 0.0)
        np.testing.assert_array_equal(p.hits, [True, False, False])
        np.testing.assert_allclose(p.scores[0], [0.30, 0.15, 0.40, 0.15, 1.0, 0.0])
        self.assertEqual(p.scores[1, 4], 0.0)


WEB = Path(__file__).resolve().parents[1] / "runs" / "web-source"


@unittest.skipUnless(WEB.exists(), "requires local Web motion source")
class Physical(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = build()
        cls.x = stand_state(cls.m, standing(cls.m, WEB, 350))

    def test_sensor_and_command_match_scalar_physics(self):
        torch.manual_seed(7)
        actor = ShortHistoryActor()
        actor.initialize_stance(self.x[-354:])
        ctrl = IndependentController(self.m, self.x, actor)
        native = evaluate(
            dict(initial=self.x, period=PERIOD),
            ctrl,
            reps=1,
            m=self.m,
            observe_contact=ctrl.contact,
            max_steps=48,
        )
        world = NativeWorld(self.m, 1, 1)
        self.addCleanup(world.close)
        sampling = SquatRollout(world, self.x, None, seed=7)
        for i in range(12):
            obs, _ = sampling.observe()
            np.testing.assert_array_equal(obs.numpy(), ctrl.observations[i])
            a = actor(obs).sigmoid().detach()
            np.testing.assert_array_equal(a.numpy()[0], native["u"][i * 4])
            sampling.advance(a, np.ones(1, bool))
            np.testing.assert_array_equal(world.x[0], native["states"][(i + 1) * 4])

    def test_reset_one_lane_isolation_and_exact_budget(self):
        torch.manual_seed(7)
        world = NativeWorld(self.m, 2, 1)
        self.addCleanup(world.close)
        sampling = SquatRollout(world, self.x, None, seed=7)
        before = sampling.observe()[0]
        actor = ShortHistoryActor()
        actor.initialize_stance(self.x[-354:])
        a = actor(before).sigmoid().detach()
        sampling.advance(a, np.ones(2, bool))
        after = sampling.observe()[0]
        self.assertFalse(torch.equal(after[0], before[0]))
        untouched_time = world.ds[1].time
        sampling.reset(np.array([0]))
        now = sampling.observe()[0]
        torch.testing.assert_close(now[0], before[0], atol=0, rtol=0)
        torch.testing.assert_close(now[1], after[1], atol=0, rtol=0)
        self.assertEqual(world.ds[0].time, 0.0)
        self.assertEqual(world.ds[1].time, untouched_time)
        self.assertAlmostEqual(untouched_time, world.m.opt.timestep * 20, places=14)
        # Artificially narrow cut tests partial last actions and time accounting.
        v = Value()
        _, a = sampling.collect(actor, v, 19, final=False)
        _, b = sampling.collect(actor, v, 33, final=True)
        self.assertLess(a["budget_carry"], 4)
        self.assertEqual(b["steps"], 33 * 5)
        self.assertEqual(a["batch_steps"] + b["batch_steps"], (33 - 8) * 5)
