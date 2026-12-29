"""Native batch fixture and API guardrails."""

import unittest

import numpy as np

from motionlab.body.physics import mj
from motionlab.data.web import FEET
from motionlab.infra.native_batch import NativeBatch


def fixture():
    # Independent blocks exercise both feet and the non-foot contact channel
    # without private body assets. A different command drives each lane.
    bodies = "".join(
        f'<body name="{name}" pos="{i} 0 0.099"><joint type="slide" axis="0 0 1" '
        f'name="j{i}"/><geom type="sphere" size="0.1" mass="{i + 1}"/></body>'
        for i, name in enumerate((*FEET, "other"))
    )
    return mj.MjModel.from_xml_string(
        '<mujoco><worldbody><geom name="floor" type="plane" size="10 10 0.1"/>'
        + bodies
        + '</worldbody><actuator><motor joint="j0"/></actuator></mujoco>'
    )


def states(ds):
    return np.hstack(
        [
            np.stack([getattr(d, k) for d in ds])
            for k in ("qpos", "qvel", "act", "qacc_warmstart", "sensordata")
        ]
    )


class NativeTests(unittest.TestCase):
    def test_limits_and_warnings(self):
        m = fixture()
        ds = [mj.MjData(m) for _ in range(2)]
        with self.assertRaises(ValueError):
            NativeBatch(m, [ds[0], ds[0]], 2)
        with self.assertRaises(ValueError):
            NativeBatch(fixture(), ds, 1)
        b = NativeBatch(m, ds, 2)
        self.addCleanup(b.close)
        with self.assertRaises(ValueError):
            b.integrate(np.full((2, 1), np.nan))
        with self.assertRaises(ValueError):
            b.integrate(np.zeros((2, 2)))
        ds[1].warning[mj.mjtWarning.mjWARN_BADQPOS].number = 1
        with self.assertRaisesRegex(RuntimeError, "slot=1.*mjWARN_BADQPOS"):
            b.integrate(np.zeros((2, 1)))

    def test_multi_tick_branch_exact(self):
        from motionlab.infra.native_batch import Window

        m = fixture()
        ds = [mj.MjData(m) for _ in range(6)]
        for i, d in enumerate(ds):
            d.qpos[0] = i * 0.0001
            mj.mj_forward(m, d)
        origin = [mj.MjData(m) for _ in ds]
        for a, b in zip(origin, ds, strict=True):
            mj.mj_copyData(a, m, b)
        other = [mj.MjData(m) for _ in ds]
        ref = NativeBatch(m, ds, 3)
        fork = NativeBatch(m, other, 3)
        self.addCleanup(fork.close)
        self.addCleanup(ref.close)
        controls = np.random.default_rng(52).uniform(size=(3, len(ds), 1))
        live = np.array([1, 0, 1, 1, 0, 1], dtype=bool)
        w = Window(fork, [0], [0], [1])
        holds = [1, 4, 2]
        traces = w.collect(controls, holds, active=live, sources=origin)
        for t, u in enumerate(np.repeat(controls, holds, axis=0)):
            load = ref.integrate(u, active=live)
            np.testing.assert_array_equal(
                traces[live, t, -16:-1].reshape(-1, 5, 3), load[live]
            )
            for i in np.flatnonzero(live):
                d = ds[i]
                mj.mj_subtreeVel(m, d)
                row = np.r_[
                    d.qpos[0],
                    d.qvel[0],
                    d.subtree_com[1],
                    d.subtree_linvel[1],
                    d.xpos[1],
                ]
                np.testing.assert_array_equal(traces[i, t, :-16], row)
        self.assertTrue(all(d.time == 0 for d in origin))
        self.assertTrue((traces[~live] == 0).all())
        with self.assertRaises(ValueError):
            w.collect(controls, holds, sources=other)
        with self.assertRaises(ValueError):
            w.collect(controls, [1, -1, 1])
