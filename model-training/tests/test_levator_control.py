import os
import unittest
from pathlib import Path

import numpy as np
from body_session import Session
from combined_drive import Combined
from wm_window import Trace


class Layout(unittest.TestCase):
    def test_bad_layout(self):
        with self.assertRaises(ValueError):
            Session(None, None, 1, 1, include_levator=1)
        for n, k in [(436, 438), (438, 436), (437, 437)]:
            with self.assertRaises(ValueError):
                Combined(None, list(map(str, range(n))), np.zeros((2, k)), 0.01)

    @unittest.skipUnless(os.getenv("TSM_DIR") and os.getenv("DN_PROBE"), "assets")
    def test_isolation(self):
        def make(enabled):
            return Session(
                Path(os.environ["TSM_DIR"]),
                os.environ["DN_PROBE"],
                1,
                2,
                squat=True,
                fiber_start="static",
                include_levator=enabled,
            )

        a, b = make(True), make(False)
        u = a.reset()["activation"]
        self.assertEqual(len(u), 438)
        with self.assertRaises(ValueError):
            a.step(u[:436])
        with self.assertRaises(ValueError):
            Trace(a)
        a.step(u)
        state = a.checkpoint()
        a.close()
        b.reset()
        self.assertEqual(b.names, a.names[:436])
        with self.assertRaises(ValueError):
            b.step(u)
        with self.assertRaisesRegex(ValueError, "checkpoint/config mismatch"):
            b.reset(snapshot=state)
        b.close()
