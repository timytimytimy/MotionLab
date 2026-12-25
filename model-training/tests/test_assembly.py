import os
import unittest
from pathlib import Path

from body_cpu import fixture
from pelvis_assembly import attachments, model, sources
from pelvis_load import guard, loads
from wrist_mass import audit, cases, exclude


class Assembly(unittest.TestCase):
    @unittest.skipUnless(
        os.getenv("OLD_TORSO") and os.getenv("MECHANICS_DIR"), "sources"
    )
    def test_alignment(self):
        folder, old = map(Path, (os.environ["MECHANICS_DIR"], os.environ["OLD_TORSO"]))
        shift, _, origin = sources(folder, old)
        rows = list(attachments(model(folder), origin, shift))
        self.assertEqual(len(rows), 116)
        self.assertEqual(sum(r["translated_frame_mm"] < 0.01 for r in rows), 111)
        r = list(loads(folder, old))[11]
        self.assertAlmostEqual(r["base_torque_Nm"], 49.73732, places=4)
        self.assertLess(r["max_internal_SI"], 1e-9)

    def test_wrist(self):
        for full in (False, True):
            r = guard(full, True)
            self.assertEqual(r["changed"], 2)
            self.assertAlmostEqual(r["before_kg"] - r["after_kg"], 0.325160842)
        s = fixture()
        m = s.compile()
        s.compiler.boundinertia = 0
        raw = s.compile()
        self.assertEqual((raw.body_inertia != m.body_inertia).any(axis=1).sum(), 24)
        exclude(s)
        evidence = []
        self.assertEqual(len(list(audit(raw, s.compile(), evidence))), 28)
        s.compiler.boundinertia = fixture().compiler.boundinertia
        self.assertEqual(len(list(cases(m, s.compile(), 3))), 4)
