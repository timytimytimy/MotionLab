import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from dip_evaluate import TorsoPulse
from dip_train import TEST, conditions, timeout_actor, update


class Training(unittest.TestCase):
    def test_balanced_training_and_unseen_grid(self):
        from collections import Counter

        from dip_batch_train import balanced_jobs
        from dip_checkpoint_eval import probes

        jobs = balanced_jobs(1008, 7, 0)
        self.assertEqual(jobs, balanced_jobs(1008, 7, 0))
        self.assertNotEqual(jobs, balanced_jobs(1008, 7, 1))
        self.assertEqual(len(jobs), 1008)
        for (f, t), n in Counter(jobs).items():
            self.assertEqual(n, 42 if f else 84)
            self.assertEqual(Counter(jobs)[-f, t], n)
        self.assertFalse({t for _, t in jobs} & {t for *_, t in probes()})

    def test_training_budget_keeps_whole_valid_episodes(self):
        from dip_batch_train import training_prefix

        batch = [
            ({"valid": v, "steps": s}, None)
            for v, s in [(True, 8), (False, 40), (True, 5), (True, 7), (True, 8)]
        ]
        self.assertEqual(training_prefix(batch, 1), 3)
        self.assertEqual(training_prefix(batch, 13), 3)
        self.assertEqual(training_prefix(batch, 14), 4)
        self.assertEqual(training_prefix(batch, 60), 5)

    def test_unseen_pulses(self):
        rng = np.random.default_rng(7)
        for index in range(12):
            batch = conditions(rng, index)
            self.assertEqual(len(batch), 6)
            self.assertEqual(sum(force for force, _ in batch), 0)
            self.assertEqual(sum(not force for force, _ in batch), 2)
            for force, start in batch:
                self.assertNotIn(start, {j for _, j in TEST})
                self.assertLessEqual(abs(force), 16)
                TorsoPulse(force, start)
        for force, start in [(21, 200), (1, 311), (float("nan"), 300), (-1, -10)]:
            with self.assertRaises(ValueError):
                TorsoPulse(force, start)

    def test_timeout_initialization(self):
        actor = timeout_actor({"w": np.array([-1.0, -0.03])})
        self.assertEqual(actor.shape, (4, 2))
        np.testing.assert_allclose(
            actor[0], [0.31271975288969667, 0.0024057441038975395]
        )
        np.testing.assert_allclose(
            actor[1], [-0.08428995717469931, 0.04020645736663601]
        )

    @unittest.skipUnless(
        importlib.util.find_spec("stable_baselines3"), "optional PPO dependency"
    )
    def test_no_invalid_prefix_or_cross_episode_credit(self):
        import torch
        from gymnasium.spaces import Box

        policy = Mock()
        policy.evaluate_actions.return_value = (torch.zeros(2, 1), torch.zeros(2), None)
        policy.predict_values.return_value = torch.tensor([[4.0]])
        policy.parameters.return_value = []
        model = SimpleNamespace(
            policy=policy,
            gamma=0.5,
            gae_lambda=1.0,
            num_timesteps=0,
            observation_space=Box(-1.0, 1.0, (2,)),
            action_space=Box(-1.0, 1.0, (1,)),
            train=Mock(),
        )

        def episode(cut, r):
            return (
                {"cut": cut, "valid": True, "steps": 2},
                {
                    "states": np.zeros((3, 2), np.float32),
                    "actions": np.array([[1.2], [0.0]], np.float32),
                    "rewards": np.array([0.0, r]),
                },
            )

        invalid = ({"valid": False, "steps": 91}, None)
        self.assertEqual(
            update(model, [episode(True, 1.0), invalid, episode(False, -2.0)]), 4
        )
        self.assertEqual(model.num_timesteps, 4)
        policy.predict_values.assert_called_once()
        model.train.assert_called_once()
        buf = model.rollout_buffer
        np.testing.assert_allclose(buf.returns[:, 0], [1.5, 3.0, -1.0, -2.0])
        np.testing.assert_allclose(buf.actions[:, 0, 0], [1.2, 0.0, 1.2, 0.0])
        with self.assertRaises(RuntimeError):
            update(model, [episode(False, 1.0), invalid])
        model.train.assert_called_once()
