"""Exercise the actual Episode, Stream and Judge. Physics here is a test double."""

import unittest
from dataclasses import replace

import numpy as np
from squat_batch import advantages, collect, log_density
from squat_transition import Episode
from test_squat_transition import LOW, TOP, fixed_review, info, stream

NAMES = tuple(f"fixture_{i}" for i in range(438))


class Fixture:
    full_domain = True
    squat = True
    args = (None, None, 1)

    def __init__(self, history, stop=None):
        self.history = history
        self.stop = stop
        self.names = NAMES

    def reset(self):
        self.actions = []
        self.closed = False
        return self.obs(np.full(438, 0.2))

    def obs(self, u):
        return {
            "qpos": np.array([len(self.actions), 1.0]),
            "qvel": np.zeros(1),
            "activation": u.copy(),
        }

    def step(self, u):
        assert not self.closed
        self.actions.append(u.copy())
        i = len(self.actions)
        return self.obs(u), i == self.stop, i == len(self.history), info(i)

    def close(self):
        self.closed = True

    def episode(self):
        def review(obs, data):
            i = data["substep"] // 10
            return fixed_review("synthetic", i, self.history[i - 1])

        s = stream()
        return Episode(self, s.judge.spec, s.rules, review)


def actor(x):
    return np.zeros(438), np.zeros(438)


def run(f, names=NAMES, policy=actor):
    return collect(f.episode(), names, policy, lambda x: x[0],
                   np.random.default_rng(23), lam=1.0)


class Batch(unittest.TestCase):
    def test_unchecked_session(self):
        f = Fixture([TOP, TOP])
        f.full_domain = False
        with self.assertRaisesRegex(ValueError, "range checks"):
            run(f)

    def test_complete(self):
        f = Fixture([TOP] + [LOW] * 3 + [TOP] * 50)
        result = run(f)
        self.assertEqual(result.status, "success")
        b = result.batch
        self.assertTrue(f.closed)
        self.assertEqual(b["obs"].shape, (53, 444))
        np.testing.assert_array_equal(f.actions[0], np.full(438, 0.2))
        np.testing.assert_array_equal(b["excitation"], f.actions[1:])
        np.testing.assert_array_equal(b["obs"][1:], b["next_obs"][:-1])
        np.testing.assert_array_equal(b["obs"][:, -3], [1] + [0] * 52)
        np.testing.assert_array_equal(b["obs"][:, -1], [0] * 3 + [1] * 50)
        self.assertTrue(np.all(b["obs"][:, -2] == 0.01))
        self.assertAlmostEqual(b["return"][0], 2 * 0.997**2 + 8 * 0.997**52)
        self.assertTrue(b["terminated"][-1] and not b["bootstrap"][-1])
        raw = b["raw"]
        independent = -0.5 * ((raw**2).sum(axis=1) + 438 * np.log(2 * np.pi))
        np.testing.assert_allclose(b["old_logp"], independent)
        for k, v in run(f).batch.items():
            np.testing.assert_array_equal(v, b[k])

    def test_truncated(self):
        b = run(Fixture([TOP, LOW, LOW, LOW])).batch
        self.assertTrue(b["truncated"][-1] and b["bootstrap"][-1])
        self.assertFalse(b["terminated"].any())
        self.assertEqual(b["next_obs"][-1, 0], 4)
        self.assertEqual(b["next_obs"][-1, -1], 1)
        self.assertAlmostEqual(b["return"][-1], b["reward"][-1] + 0.997 * 4)

    def test_fall_and_deadline(self):
        b = run(Fixture([TOP, LOW, replace(LOW, fell=True)])).batch
        self.assertEqual(b["status"][-1], "fall")
        self.assertAlmostEqual(b["return"][0], -5 * 0.997)
        self.assertFalse(b["bootstrap"][-1])
        b = run(Fixture([TOP] * 601)).batch
        self.assertEqual(b["status"][-1], "timeout")
        self.assertEqual(b["return"][-1], -2)
        self.assertFalse(b["truncated"][-1] or b["bootstrap"][-1])

    def test_no_fabricated_data(self):
        for f, status in (
            (Fixture([TOP]), "waiting"),
            (Fixture([LOW, LOW]), "rejected"),
            (Fixture([TOP, LOW, LOW], stop=3), "invalid"),
            (Fixture([TOP, LOW, replace(LOW, physical=False)]), "invalid"),
        ):
            result = run(f)
            self.assertEqual(result.status, status)
            self.assertIsNone(result.batch)
            self.assertTrue(f.closed)

    def test_distribution_and_order(self):
        f = Fixture([TOP, TOP])
        with self.assertRaisesRegex(ValueError, "action order"):
            run(f, NAMES[::-1])
        self.assertFalse(f.actions)
        with self.assertRaisesRegex(ValueError, "distribution"):
            run(f, policy=lambda x: (np.full(438, np.nan), np.zeros(438)))
        self.assertEqual(len(f.actions), 1)
        self.assertTrue(f.closed)
        b = run(f, policy=lambda x: (np.full(438, 60.0), np.zeros(438))).batch
        self.assertTrue((b["excitation"] == 1).all())
        self.assertTrue(np.isfinite(b["old_logp"]).all())
        self.assertNotEqual(b["raw"].std(), 0)
        with self.assertRaises(ValueError):
            log_density([0], [0], [0, 0])

    def test_gae(self):
        r, v = [2, -1, 3], [3, -5, 0]
        for lam in (0, 0.7, 1):
            a = advantages(r, v, 2, 0.9, lam)
            td = [-5.5, 4.0, 4.8]
            expected = [
                sum(u * (0.9 * lam)**j for j, u in enumerate(td[i:]))
                for i in range(3)
            ]
            np.testing.assert_allclose(a, expected)
