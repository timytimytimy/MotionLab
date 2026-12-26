"""A physically invalid start must stop before any reviewer or policy call."""

import os
import unittest
from pathlib import Path

import numpy as np
from body_session import Session
from squat_batch import collect
from squat_transition import Episode
from test_squat_transition import stream


class Live(unittest.TestCase):
    def test_monitor_requires_squat(self):
        with self.assertRaises(ValueError):
            Session(None, None, 0.5, 2, full_domain=True)

    @unittest.skipUnless(os.getenv("TSM_DIR") and os.getenv("DN_PROBE"), "body assets")
    def test_invalid_before_first_action(self):
        s = Session(
            Path(os.environ["TSM_DIR"]),
            os.environ["DN_PROBE"],
            0.5,
            2,
            squat=True,
            fiber_start="static",
            include_levator=True,
            full_domain=True,
        )

        def forbidden(*args):
            self.fail("policy or synthetic depth used on invalid start")

        template = stream()
        ep = Episode(s, template.judge.spec, template.rules, forbidden)
        s.reset()
        names = s.names
        s.close()
        result = collect(
            ep, names, forbidden, forbidden, np.random.default_rng(0), lam=1
        )
        self.assertEqual(result.status, "invalid")
        self.assertIsNone(result.batch)
        self.assertEqual(s.clock.steps, 1)
        self.assertTrue(s.clock.reason.startswith("joint_range "))
        self.assertIsNone(s.run)
