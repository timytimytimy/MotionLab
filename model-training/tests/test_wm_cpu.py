import os
import unittest
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from wm_activation import Activation
from wm_fit import integrate
from wm_window import Trace


class TestCPU(unittest.TestCase):
    def test_pose(self):
        from body_cpu import fixture

        m = fixture().compile()
        q = m.qpos0.copy()
        v = np.random.default_rng(16).normal(size=m.nv)
        actual = integrate(torch.tensor(q), torch.tensor(v))
        mj.mj_integratePos(m, q, v, 0.01)
        np.testing.assert_allclose(q, actual.numpy(), atol=1e-12, rtol=0)

    def test_activation(self):
        p = np.tile([0.01, 0.04, 0.0], (436, 1))
        p[416:, 2] = 0.01
        names = [str(i) for i in range(436)]
        block = Activation.from_cpu_trace(p, names)
        a = torch.full((1, 436), 0.01, dtype=torch.float64)
        out = block(a, torch.zeros_like(a))
        self.assertTrue((out[:, :416] < 0.01).all())
        self.assertTrue((out[:, 416:] == 0.01).all())
        with self.assertRaises(ValueError):
            block(a, torch.full_like(a, -0.2))
        p[1, 2] = 0.001
        with self.assertRaises(ValueError):
            Activation.from_cpu_trace(p, names)

    @unittest.skipUnless(os.getenv("TSM_DIR") and os.getenv("DN_PROBE"), "body assets")
    def test_reset(self):
        from body_session import Session

        s = Session(
            Path(os.environ["TSM_DIR"]), os.environ["DN_PROBE"], 1, 2, squat=True
        )
        start = s.reset()
        t = Trace(s)
        t.step(start["activation"])
        with self.assertRaises(ValueError):
            list(t.windows(1))
        s.step(start["activation"])
        with self.assertRaises(RuntimeError):
            t.step(start["activation"])
        self.assertTrue(t.invalid)
        with self.assertRaises(ValueError):
            list(t.windows(1))
