import os
import unittest
from pathlib import Path

import numpy as np
from body_session import Session


class Tests(unittest.TestCase):
    def test_invalid_window(self):
        for ms, n in [(3, 1), (0.25, 0), (1, True)]:
            with self.assertRaises(ValueError):
                Session(None, None, ms, n)

    def test_closed(self):
        s = Session(None, None, 1, 1)
        with self.assertRaises(RuntimeError):
            s.step(np.zeros(436))

    @unittest.skipUnless(os.getenv("TSM_DIR") and os.getenv("DN_PROBE"), "body assets")
    def test_restart(self):
        s = Session(Path(os.environ["TSM_DIR"]), os.environ["DN_PROBE"], 1, 1)
        first = s.reset()
        self.assertEqual(set(first), {"qpos", "qvel", "activation"})
        self.assertEqual(len(set(s.names)), 436)
        initial = first["qpos"].copy()
        first["qpos"][:] = np.nan
        for bad in [
            np.zeros(416),
            np.full(436, np.nan),
            np.full(436, -0.01),
            np.ones((1, 436)),
        ]:
            with self.assertRaises(ValueError):
                s.step(bad)
        a, stop, end, info = s.step(np.zeros(436))
        self.assertFalse(stop)
        self.assertTrue(end)
        self.assertEqual(info["substep"], 10)
        with self.assertRaises(RuntimeError):
            s.step(np.zeros(436))
        np.testing.assert_array_equal(s.reset()["qpos"], initial)
        b, *_ = s.step(np.zeros(436))
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
