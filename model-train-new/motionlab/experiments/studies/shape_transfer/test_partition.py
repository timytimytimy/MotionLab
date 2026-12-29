"""The same body or neighbouring frames must not migrate into held-out evaluation."""

import unittest

from motionlab.body.subjects import Shape
from motionlab.data.cohort import labels
from .population import design
from .transfer import cases
from .student import panel


class UnseenConditions(unittest.TestCase):
    def test_reserved(self):
        fit = sum((design(key) for key in ("axes", "local", "mixed", "inner")), []) + [
            (Shape(), [350])
        ]
        dev = panel("near", []) + cases("validation") + cases("diagnosis")
        blind = cases("held") + cases("outer")
        self.assertFalse(set(labels(blind)) & set(labels(fit + dev)))
        self.assertFalse(
            set(labels(panel("near", []) + cases("validation"))) & set(labels(fit))
        )
        self.assertEqual(len(set(labels(blind))), 152)

        def subjects(g):
            return {s for s, _ in g if s != Shape()}

        self.assertFalse(subjects(blind) & subjects(fit + dev))
