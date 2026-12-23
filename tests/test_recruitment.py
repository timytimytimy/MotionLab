import unittest
import numpy as np
from src.simulation.recruitment import ReactionCone, recruit_moments, solve_equilibrium


class RecruitmentTests(unittest.TestCase):
    def test_multiarticular(self):
        # The second path contributes to two axes.
        r = recruit_moments([[.04, .02, 0], [0, -.01, .05]],
                            [1000, 900, 600], [0, 10, 0], [32, 9])
        np.testing.assert_allclose(r['residual_Nm'], 0, atol=1e-6)
        self.assertTrue(np.all(r['activation'] > 0))

    def test_passive(self):
        r = recruit_moments([[.05]], [500], [20], [11])
        self.assertAlmostEqual(r['active_N'][0], 200)

    def test_capacity(self):
        self.assertAlmostEqual(solve_equilibrium([[1,1]], [3], 2, demand=True),1.5)
        with self.assertRaises(RuntimeError):
            solve_equilibrium([[1,1]], [3], 2)

    def test_cone(self):
        # Reaction (1,x[0],0) must remain within atan(0.25) of +X.
        limit=ReactionCone(np.array([[0,0],[1,0],[0,0]]),np.array([1,0,0]),
                           np.array([1,0,0]),np.degrees(np.arctan(.25)))
        x=solve_equilibrium([[1,1]], [1], 2, limits=[limit])
        np.testing.assert_allclose(x,[.25,.75],atol=1e-5)

    def test_bad_system(self):
        for matrix in ([[0,0]], [[0,float('nan')]], [[1,1],[2,2]]):
            with self.assertRaises(ValueError):
                solve_equilibrium(matrix, np.ones(len(matrix)), 2)
