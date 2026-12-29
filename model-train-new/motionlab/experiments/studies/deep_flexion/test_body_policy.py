"""Exercise the physical actor adapters without a training run or an existing policy."""

import io
from functools import partial
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from motionlab.body.physics import model
from motionlab.body.subjects import Shape
from motionlab.body.token_sensors import BodySensors, SensorBatch
from .direct import Driver, Demonstrations, measured, read_actor
from .direct_correct import courses
from .direct_rl import episode


class BodyPolicyAdapters(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.m = m = model()
        self.pop = SimpleNamespace(bodies={Shape(): m})
        s = BodySensors(m)
        x = np.r_[m.qpos0, np.zeros(m.nv), np.full(m.na, 0.12)]
        data = self.data = Demonstrations.__new__(Demonstrations)
        data.keys = ["450-1-1-1"]
        data.meta = {"actions": "demo", "states": "physical"}
        data.index = s.ids
        data.x = np.tile(x, (1, 3, 1))
        data.c = s.condition(x)[None, :6]
        data.u = np.full((1, 3, m.nu), 0.26)

    @torch.no_grad()
    def test_driver_read_and_replay(self):
        data = self.data
        for kind in ("body", "body-full", "body-no-action"):
            with self.subTest(kind=kind):
                actor = data.random(57, kind=kind, body=self.m).eval()
                buf = io.BytesIO()
                torch.save(dict(actor.record(), source="demo", states="physical"), buf)
                buf.seek(0)
                other = read_actor(buf, data, "cpu")
                state, x, c, _, _ = data.pool(actor, population=self.pop).tensors
                driver = Driver(other, data.x[:, 0], data.c, models=[self.m])
                issued = torch.tensor(
                    np.stack([driver(row) for row in data.x.transpose(1, 0, 2)])
                ).float()
                mu, _ = actor.sequence(state, actor.context(c, x), executed=issued)
                torch.testing.assert_close(mu, issued)
                self.assertEqual(mu.shape, (3, 1, 354))

    @torch.no_grad()
    def test_full_correction_and_rollout_observations(self):
        data = self.data
        actor = data.random(57, kind="body-full", body=self.m).eval()
        obs = data.x[:, :2].transpose(1, 0, 2)
        sent = data.u[:, :2].transpose(1, 0, 2)
        labels = np.zeros_like(sent)
        labels[1] = 0.6
        mask = np.array([[False], [True]])
        record = dict(labels="example"), (obs, sent, labels, mask)
        with patch(__package__ + ".direct_correct.verified", return_value=record):
            base, extra, _ = courses(
                data,
                ["in-memory"],
                "cpu",
                False,
                measure=partial(measured, actor, self.pop),
            )
        state, _, c, _, _ = base.tensors[:5]
        self.assertEqual(state.shape, (3, 1, 1515))
        self.assertEqual(c.shape, (1, 47))
        torch.testing.assert_close(extra.tensors[0], state)
        self.assertAlmostEqual(float(extra.tensors[5][1, 0, 0]), 0.26)
        self.assertAlmostEqual(float(extra.tensors[3][1, 0, 0]), 0.6)
        sensors = SensorBatch(actor.layout, [self.m])
        with self.assertRaises(ValueError):
            sensors.condition(data.x[:, 0], data.c + 0.1)

        def replay(env, initial, act, block, period):
            for k in range(2):
                act(initial, k)
            # A synthetic strict stop at tick six, for checking shapes and masking.
            metrics = torch.zeros((period, 1, 12))
            metrics[:5, :, 9:11] = 1
            return metrics, dict(active_ticks=6, computed_ticks=8)

        initial = torch.tensor(data.x[:, 0])
        with patch(__package__ + ".direct_rl.batch_rollout", side_effect=replay):
            x, features, mu, issued, dt, *_ = episode(
                actor, None, initial, c, torch.zeros(2, 1, 354), sensors=sensors
            )
        torch.testing.assert_close(x, state[:2])
        self.assertEqual(features.shape, (2, 1, 429 + 6 + actor.memory_size + 15))
        self.assertEqual(float(dt.sum()), 1.5)
        predicted, _ = actor.sequence(x, actor.context(c, x[0]), executed=issued)
        torch.testing.assert_close(predicted, mu)
