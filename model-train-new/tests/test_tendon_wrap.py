"""Replay private near-tangency regression cases without modifying geometry or state."""

import os
import unittest
from pathlib import Path

import numpy as np

from motionlab.body.physics import mj, model


class TendonWrapping(unittest.TestCase):
    def test_near_tangency(self):
        root = Path(os.environ.get("MOTIONLAB_WRAP_CASES", "runs/accel-check"))
        if not (root / "19" / "atfail.npz").exists():
            self.skipTest("Private near-tangency states unavailable")
        if mj.__version__ == "3.6.0":
            self.skipTest(
                "Known MuJoCo 3.6.0 defect. Use 3.16.0 for regression testing."
            )
        m = model()
        for case, expected in [("19", 0.31022906402), ("42", 0.42780219439)]:
            with self.subTest(case=case):
                frozen = dict(np.load(root / case / "atfail.npz"))
                d = mj.MjData(m)
                d.qpos[:] = frozen["q"]
                d.qvel[:] = frozen["v"]
                mj.mj_forward(m, d)
                self.assertTrue(np.isfinite(d.qacc).all())
                self.assertAlmostEqual(
                    d.ten_length[int(frozen["tid"])], expected, places=8
                )
                # Fixed-pose checks alone cannot detect an implicit solver reset.
                seq = dict(np.load(root / case / "fail.npz"))
                mj.mj_resetData(m, d)
                mj.mj_setState(
                    m, d, np.r_[0.0, seq["row"][5:]], mj.mjtState.mjSTATE_FULLPHYSICS
                )
                d.ctrl[:] = d.act
                mj.mj_forward(m, d)
                for command in seq["cmd"]:
                    d.ctrl[:] = command
                    for _ in range(5):
                        mj.mj_step(m, d)
                        self.assertTrue(np.isfinite(d.ten_length).all())
                        self.assertTrue(np.isfinite(d.qacc).all())
                        self.assertFalse(any(w.number for w in d.warning))
                    mj.mj_forward(m, d)
                self.assertAlmostEqual(d.time, len(seq["cmd"]) * 0.01)
