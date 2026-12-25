import unittest
from dataclasses import replace
from test_squat_transition import stream, step, info, LOW, TOP, fixed_review
from squat_transition import Review


class Depth(unittest.TestCase):
    def test_middle_breaks_lock(self):
        s = stream()
        step(s, TOP)
        for _ in range(3):
            step(s, LOW)
        for _ in range(49):
            step(s, TOP)
        i = s.tick + 1
        samples = list(fixed_review("synthetic", i, TOP).depth_samples)
        samples[4] = (samples[4][0], -0.4, 0.0)
        event = s.step(info(i), Review("synthetic", i, TOP, tuple(samples)))
        self.assertEqual(event.status, "up")
        self.assertEqual(s.judge.lock, 0)
        self.assertLess(event.phi, 2.0)

    def test_summary_cannot_hide_dips(self):
        for row in [
            (5, -0.4, -0.8),
            (6, -0.4, -0.4),
            (5, True, -0.4),
            (5, float("nan"), -0.4),
        ]:
            s = stream()
            sample = list(fixed_review("synthetic", 1, TOP).depth_samples)
            sample[4] = row
            with self.assertRaises(ValueError):
                s.step(info(1), Review("synthetic", 1, TOP, tuple(sample)))

    def test_missing(self):
        with self.assertRaises(ValueError):
            stream().step(info(1), Review("synthetic", 1, TOP))

    def test_all_steps(self):
        for n in (10, 20, 40):
            samples = tuple((j, -0.4, -0.4) for j in range(1, n + 1))
            self.assertEqual(
                Review("synthetic", 1, TOP, samples).certified(n).depth_max, TOP.depth
            )
            with self.assertRaises(ValueError):
                Review(
                    "synthetic", 1, replace(TOP, depth_max=(1.0, 1.0)), samples
                ).certified(n)
