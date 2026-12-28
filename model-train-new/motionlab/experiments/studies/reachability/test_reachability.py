"""Isolated checks for reachability."""

import unittest

import numpy as np

from motionlab.body.subjects import Shape, build
from motionlab.data.reference import Posture
from motionlab.experiments.studies.reachability.squat_reach import objective


class JointEvents(unittest.TestCase):
    def test_analytic_kinematic_jacobian(self):
        m = build(Shape(1.02, 1.01, 0.96))
        p = Posture(m, m.qpos0)
        rng = np.random.default_rng(11)
        y = p.start + rng.normal(size=len(p.start)) * 0.06
        vec = rng.normal(size=len(y))
        eps = 1e-6
        for loose in (False, True):

            def value(v, task=loose):
                return objective(p, v, p.start, 1, task_only=task)

            predicted = objective(p, y, p.start, 1, True, task_only=loose) @ vec
            actual = (value(y + eps * vec) - value(y - eps * vec)) / (2 * eps)
            np.testing.assert_allclose(predicted, actual, rtol=2e-6, atol=1e-5)
