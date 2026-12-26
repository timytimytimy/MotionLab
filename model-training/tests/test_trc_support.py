import unittest

import numpy as np
from trc_balance import admissible
from trc_cross import error
from trc_thorax import cluster, select


class Support(unittest.TestCase):
    def test_six_equations_do_not_imply_two_heels(self):
        zero = np.zeros(6)
        self.assertTrue(admissible(zero, np.array([[10.0, 0], [20.0, 0]])))
        for x in [
            [[0, 0], [20, 1]],
            [[20, 0], [0, 20]],
            [[10, 1], [np.nan, 2]],
            [[30, -1], [20, 0]],
        ]:
            self.assertFalse(admissible(zero, np.array(x)))
        for i in range(6):
            self.assertFalse(admissible(np.eye(6)[i], np.ones((2, 2))))

    def test_separate_clusters(self):
        data = {
            "C7": np.array([[1.0, 0, 0]]),
            "T10": np.array([[0.0, 0, 1]]),
            "RBAK": np.array([[0.0, 0, 0]]),
        }
        points = select(data, "back")
        np.testing.assert_allclose(points.mean(1), 0, atol=1e-14)
        with self.assertRaises(KeyError):
            select(data, "front")
        with self.assertRaises(ValueError):
            cluster(np.zeros((1, 3, 3)))
        np.testing.assert_allclose(error(data["C7"], data["T10"]), 90)

    def test_static_capacity(self):
        from trc_capacity import capacity

        G = np.array([[1.0, 0, 0, 0, 0, 0, 0]]).T
        M = np.array([[0.0, 0, 0, 0, 0, 0, 2]]).T
        self.assertAlmostEqual(
            capacity(G, M, np.array([1.0, 0, 0, 0, 0, 0, 3]))[0], 1.0
        )
        self.assertAlmostEqual(
            capacity(G, M, np.array([1.0, 0, 0, 0, 0, 0, 1]))[0], 0.0
        )
        with self.assertRaises(ValueError):
            capacity(G, M, np.array([-1.0, 0, 0, 0, 0, 0, 1]))

    def test_child_veto(self):
        import mujoco as mj
        from trc_ranges import violations

        m = mj.MjModel.from_xml_string(
            '<mujoco><compiler angle="radian"/><worldbody><body><joint name="Abs_r3" limited="true" range="-.7 .7"/><geom type="sphere" size=".1"/></body></worldbody></mujoco>'
        )
        self.assertEqual(list(violations(m, np.array([-0.7]))), [])
        self.assertEqual(next(iter(violations(m, np.array([-0.785398]))))[0], "Abs_r3")
        with self.assertRaises(ValueError):
            list(violations(m, np.array([np.nan])))

    def test_axis_witness(self):
        from trc_capacity import capacity

        G = np.array([[1.0, 0, 0, 0, 0, 0, 0]]).T
        M = np.array([[0.0, 0, 0, 0, 0, 0, 2]]).T
        proof = []
        capacity(
            G,
            M,
            np.array([1.0, 0, 0, 0, 0, 0, 3]),
            witness=lambda w, b: proof.append((w[-1], b)),
        )
        np.testing.assert_allclose(proof, [[1.0, 1.0]])

    def test_child_restricts_source_without_clipping(self):
        from trc_domain import preimage

        np.testing.assert_allclose(
            preimage([-2, 1], [-0.7, 0.7], 0.125 * 5.14285606, 0), [-1.08888912, 1]
        )
        np.testing.assert_allclose(preimage([-3, 3], [0, 2], -2, 1), [-0.5, 0.5])
        for gain in [0, np.nan, 1]:
            with self.assertRaises(ValueError):
                preimage([2, 3], [-1, 1], gain, 0)
