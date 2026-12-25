import unittest

import numpy as np
from d0_ground import Retarget
from d0_pelvis import evaluate, solve


class PelvicIK(unittest.TestCase):
    def test_derivatives(self):
        r = Retarget()
        r.feet = [r.m.body("calcn_" + s).id for s in "lr"]
        r.goal_pos = r.d.xpos[r.feet].copy()
        r.goal_R = r.d.xmat[r.feet].reshape(2, 3, 3).copy()
        neutral = np.random.default_rng(33).normal(size=(9, 3)) * 0.1
        x = r.x0.copy()
        goal = r.fk(x)
        args = (goal, neutral, neutral)
        np.testing.assert_allclose(solve(r, x, *args), x, atol=1e-8)
        x[3:6] = [0.1, -0.15, 0.2]
        x[6:] = 0.25 * r.bounds[0, 6:] + 0.75 * r.bounds[1, 6:]
        e, J, c, A = evaluate(r, x, *args)

        def f(q):
            a, _, b, _ = evaluate(r, q, *args)
            return np.r_[a, b]

        h = 1e-6
        numeric = np.column_stack(
            [(f(x + dx) - f(x - dx)) / (2 * h) for dx in h * np.eye(len(x))]
        )
        np.testing.assert_allclose(np.vstack((J, A)), numeric, atol=1e-8, rtol=1e-7)
