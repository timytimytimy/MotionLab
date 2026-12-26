import unittest

import mujoco as mj
import numpy as np
from body_cpu import fixture
from excitation import Excitation


class TestDrive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = fixture().compile()
        cls.ids = np.arange(416)
        cls.names = [cls.m.actuator(i).name for i in cls.ids]
        cls.h = 0.0005

    def test_native_activation(self):
        m = self.m
        d = mj.MjData(m)
        m.opt.timestep = self.h
        rng = np.random.default_rng(39)
        u = rng.random((3, 416))
        act = rng.random(416)
        d.act[m.actuator_actadr] = act
        drive = Excitation(self.names[::-1], u[:, ::-1], 0.002)
        drive.bind(m, self.ids, self.names, act, self.h, 12)
        for k in range(12):
            d.ctrl[:] = u[k // 4]
            mj.mj_step(m, d)
            act = drive.advance(k, act)
            np.testing.assert_allclose(
                d.act[m.actuator_actadr], act, rtol=0, atol=1e-14
            )
        self.assertFalse(d.warning.number.any())

    def test_invalid(self):
        u = np.zeros((1, 416))
        for bad in (u[:, :354], u + 1.01, u - 0.01, u + np.nan):
            with self.assertRaises(ValueError):
                Excitation(self.names, bad, 0.01)
        with self.assertRaises(ValueError):
            Excitation(self.names[:1] * 416, u, 0.01)
        cmd = Excitation(self.names, u, 0.01)
        for ids, h, ticks in [
            (self.ids[::-1], self.h, 20),
            (self.ids, 0.003, 3),
            (self.ids, self.h, 19),
        ]:
            with self.assertRaises(ValueError):
                cmd.bind(self.m, ids, self.names, u[0], h, ticks)
        cmd.bind(self.m, self.ids, self.names, u[0], self.h, 20)
        with self.assertRaises(ValueError):
            cmd.advance(1, u[0])
        with self.assertRaises(ValueError):
            cmd.advance(0, u[0] + 0.1)

    def test_vectorized_rate(self):
        rng = np.random.default_rng(76)
        commands = rng.random((5, 416))
        initial = rng.random(416)

        def trajectory(fast):
            drive = Excitation(self.names, commands, 0.01)
            drive.bind(self.m, self.ids, self.names, initial, self.h, 100)
            drive.vectorized = fast
            act = initial
            for k in range(100):
                act = drive.advance(k, act)
            return drive.history

        np.testing.assert_allclose(
            trajectory(True), trajectory(False), rtol=0, atol=1e-14
        )
