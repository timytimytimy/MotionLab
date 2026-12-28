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
