import unittest
from pathlib import Path

from probe_mp import fixture, reaction, reference


class ProbeTest(unittest.TestCase):
    def test_hash(self):
        with self.assertRaises(ValueError):
            reference(Path(__file__))

    def test_static(self):
        m = fixture(False, True)
        for k in range(2, 6):
            with self.assertRaises(ValueError):
                reaction(m, k, float("nan"))
            self.assertGreater(reaction(m, k, 4), reaction(m, k, 3))

    def test_inertia_changes_response(self):
        f = reaction(fixture(False, True), 3, 3)
        self.assertGreater(f, reaction(fixture(True, False), 3, 3))
