"""Exercise public measurements without the private development body."""

import unittest

from lift_wrist_review import BASE, FILES, read, verify


class Wrist(unittest.TestCase):
    def setUp(self):
        self.rows = {k: read(BASE, k) for k in FILES}

    def test_public(self):
        verify(self.rows)

    def test_physical_inconsistency(self):
        for name, column, value in (
            ("contacts", "vertical_N", "0"),
            ("thumb", "fd_mm", "0"),
            ("moments", "muscle_Nm", "nan"),
            ("moments", "constraint_Nm", "1"),
            ("remove", "outer_Nm", "2"),
            ("shoulder", "rib_r_mm", "-1"),
            ("mcp", "target_constraint_Nm", "0"),
            ("rollouts", "max_joint_error_Nm", "0.001"),
        ):
            with self.subTest(name=name, column=column):
                new = [{**self.rows[name][0], column: value}, *self.rows[name][1:]]
                with self.assertRaises(ValueError):
                    verify({**self.rows, name: new})

    def test_missing_and_duplicate(self):
        for name, rows in self.rows.items():
            with self.subTest(name=name):
                for bad in (rows[1:], rows + rows[:1]):
                    with self.assertRaises(ValueError):
                        verify({**self.rows, name: bad})
