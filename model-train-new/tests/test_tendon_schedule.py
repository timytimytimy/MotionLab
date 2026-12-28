"""The schedule never assumes straight paths for wrapping muscles."""

import unittest
from types import SimpleNamespace

from motionlab.infra.tendon_schedule import paths


def geometry():
    # The left site and the guide share body 1. The second site and a
    # separate direct segment terminate on body 3. Tendon 1 has a sparse row
    # without the pelvis coordinate.
    return SimpleNamespace(
        body_parentid=[0, 0, 1, 2],
        body_dofadr=[-1, 0, 1, 2],
        body_dofnum=[0, 1, 1, 2],
        site_bodyid=[1, 3],
        geom_bodyid=[1],
        ten_J_colind=[0, 1, 2, 3, 1, 2, 3],
        ten_J_rowadr=[0, 4],
        ten_J_rownnz=[4, 3],
        wrap_objid=[0, 1, 0, 0, 1],
        wrap_site_pair_adr=[0],
        tendon_site_pair_adr=[0],
        wrap_geom_adr=[3],
        tendon_geom_adr=[1],
    )


class TopologyTests(unittest.TestCase):
    def test_complete_geometry(self):
        jobs, addresses = paths(geometry())
        self.assertEqual(addresses.tolist(), [0, 3, 3, 3])
        self.assertEqual(
            jobs[jobs[:, 0] == 0].tolist(),
            [[0, 0, 0, 0], [0, 1, 3, 3], [0, 1, 2, 2], [0, 1, 1, 1], [0, 1, 0, 0]],
        )
        for segment in (1, 3):
            self.assertEqual(
                jobs[jobs[:, 0] == segment, 1:].tolist(),
                [[1, 3, 6], [1, 2, 5], [1, 1, 4]],
            )
        self.assertFalse((jobs[:, 0] == 2).any())

    def test_changed_shape_and_malformed_chain(self):
        for field, value in (
            ("body_parentid", [0, 0, 1, 3]),
            ("wrap_geom_adr", []),
            ("site_bodyid", [[1, 3], [1, 2]]),
            ("ten_J_colind", [0, 1, 2, 3, 1, 1, 3]),
        ):
            m = geometry()
            setattr(m, field, value)
            with self.subTest(field=field), self.assertRaises(ValueError):
                paths(m)
