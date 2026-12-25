import unittest

import numpy as np
from handle_inertia import fingers, models, mounted


class Cases(unittest.TestCase):
    def test_isolated_changes(self):
        m, _ = mounted(29)
        before = m.body_inertia.copy()
        variants = models(m)
        digits = list(fingers(m))
        others = np.setdiff1d(np.arange(m.nbody), digits)
        for v in variants.values():
            np.testing.assert_array_equal(m.body_mass, v.body_mass)
            np.testing.assert_array_equal(m.body_ipos, v.body_ipos)
            np.testing.assert_array_equal(before[others], v.body_inertia[others])
            for attr in (
                "geom_size",
                "geom_friction",
                "geom_solimp",
                "geom_solref",
                "jnt_range",
            ):
                np.testing.assert_array_equal(getattr(m, attr), getattr(v, attr))
        np.testing.assert_array_equal(m.body_inertia, before)
        for dest, src in (("both", "host"), ("host", "both")):
            v = variants[dest + "_cross"]
            np.testing.assert_array_equal(
                v.body_invweight0[digits], variants[src].body_invweight0[digits]
            )
            np.testing.assert_array_equal(v.dof_armature, variants[dest].dof_armature)
            np.testing.assert_array_equal(v.body_inertia, variants[dest].body_inertia)
