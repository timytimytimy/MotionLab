import unittest

import mujoco as mj
import numpy as np
import torch

from feedback_split import recover, checksum
from live_feedback import (
    body_sites, fixture, BODIES, SkeletonKinematics, quat_to_mat, tensor,
    rel_sites, joint_ids,
)


class Tests(unittest.TestCase):
    def test_saved(self):
        names = [str(i) for i in range(438)]
        d = dict(previous=[0.] * 438, names=names, touch=[2, 3, 7, 10])
        packet = {"data": d, "hash": checksum(d)}
        prev, touch = recover(packet, names)
        np.testing.assert_array_equal(touch, d["touch"])
        np.testing.assert_array_equal(prev, d["previous"])
        with self.assertRaises(ValueError):
            recover(packet, names[::-1])
        d["touch"][0] = -1
        with self.assertRaises(ValueError):
            recover(packet, names)
        packet["hash"] = checksum(d)
        with self.assertRaises(ValueError):
            recover(packet, names)

    def test_old_fk(self):
        torch.set_num_threads(1)
        m = fixture(False).compile()
        kin = SkeletonKinematics(BODIES, "cpu", m)
        rng = np.random.default_rng(113)
        d = mj.MjData(m)
        with self.assertRaises(ValueError):
            joint_ids(m, [m.joint(1).name] * 2)
        for _ in range(4):
            q = tensor(rng.uniform(-.12, .12, kin.num_q))
            v = tensor(rng.normal(size=kin.num_q))
            a, b = kin.full_joint_state(q, v)
            d.qpos[7:] = a[0].numpy()
            d.qvel[6:] = b[0].numpy()
            d.qvel[:6] = rng.normal(size=6)
            d.qpos[3:7] = rng.normal(size=4)
            mj.mj_normalizeQuat(m, d.qpos)
            mj.mj_forward(m, d)
            R = quat_to_mat(tensor(d.qpos[3:7]))
            old = kin.forward(
                tensor(d.qpos[:3]), R @ kin.R_off, tensor(d.qvel[:3]),
                (R @ tensor(d.qvel[3:6])[..., None]).squeeze(-1), q, v,
            )
            for actual, expected in zip(body_sites(m, d), rel_sites(*old), strict=True):
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
