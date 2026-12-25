import unittest

import numpy as np
from d0_ground import qc
from d0_trc import parse
from trc_centers import register
from trc_check import row


def sample():
    return b"""PathFileType\t4\t(X/Y/Z)\tX.trc
DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames
120\t120\t3\t2\tm\t200\t1\t3
Frame#\tTime\tA\t\t\tB
\t\tX1\tY1\tZ1\tX2\tY2\tZ2
1\t0\t1\t2\t3\t4\t5\t6
2\t0.008333\t1\t2\t3\t4\t5\t6
3\t0.016667\t1\t2\t3\t4\t5\t6
"""


class Optical(unittest.TestCase):
    def test_timing(self):
        raw = sample()
        self.assertEqual(parse(raw)[2].shape, (3, 2, 3))
        for bad in (
            raw.replace(b"0.008333", b"0.008"),
            raw.replace(b"\tB", b"\tA"),
            raw.replace(b"\tm\t", b"\tmm\t"),
            raw.replace(b"1\t2\t3", b"0\t0\t0"),
            b"\n".join(raw.splitlines()[:6] + raw.splitlines()[7:]),
        ):
            with self.assertRaises(ValueError):
                parse(bad)

    def test_swap_and_scale(self):
        p = np.zeros((4, 2, 6, 3))
        p[:, 0, :, 1] = 0.15
        p[:, 1, :, 1] = -0.15
        p[:, :, :3, 2] = [0.9, 0.5, 0.1]
        p[:, :, 4, 0] = 0.2
        np.testing.assert_array_equal(qc(p), np.eye(3))
        for q in (p[:, ::-1], p * 1000):
            with self.assertRaises(ValueError):
                qc(q)

    def test_registration(self):
        a = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        b = a @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]) + [3, 4, 5]
        np.testing.assert_allclose(register(a, b[None], a)[0], b)
        x = register(a, (b * [-1, 1, 1])[None], a)[0]
        self.assertGreater(np.linalg.det(x[1:] - x[0]), 0)

    def test_boundaries(self):
        x = np.array([0.0, 1.0])
        r = row(1, "hip", x, x, [-0.5, 0.9], [-1, 1])
        self.assertEqual((r["host_outside"], r["source_outside"]), (1, 0))
        with self.assertRaises(ValueError):
            row(1, "hip", x, x + 0.01, [-0.5, 0.9], [-1, 1])
