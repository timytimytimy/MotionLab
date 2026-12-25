import unittest

import numpy as np
from handle_meter import mounted
from handle_reset import place


class Reset(unittest.TestCase):
    def test_keep_valid_start(self):
        m, d = mounted(29)
        q = d.qpos.copy()
        p = d.mocap_pos.copy()
        place(m, d)
        np.testing.assert_array_equal(q, d.qpos)
        np.testing.assert_array_equal(p, d.mocap_pos)

    def test_large_handle(self):
        m, d = mounted(48)
        rod = m.geom("rod").id
        self.assertLess(min(c.dist for c in d.contact if rod in c.geom), -0.008)
        wrist = d.qpos[:2].copy()
        controls = d.ctrl.copy()
        stats = place(m, d)
        np.testing.assert_array_equal(d.qpos[:2], wrist)
        np.testing.assert_array_equal(d.ctrl, controls)
        self.assertGreater(stats["start_plane_mm"], 0)
        self.assertFalse(any(c.efc_address >= 0 for c in d.contact))
