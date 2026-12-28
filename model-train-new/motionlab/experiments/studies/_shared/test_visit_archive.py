"""The archive is a reset source only, including contact and reward history."""

import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from motionlab.body.physics import mj, model
from motionlab.data.web import STARTS
from motionlab.experiments.studies._shared.braking_credit import BrakingCredit
from motionlab.experiments.studies._shared.environment import Batch
from motionlab.experiments.studies._shared.mix_plan import FULL
from motionlab.experiments.studies._shared.recipe import MixCoach
from motionlab.experiments.studies._shared.visit_archive import STATE, VisitArchive


class VisitTests(unittest.TestCase):
    def test_selection_and_isolation(self):
        m = mj.MjModel.from_xml_string("<mujoco/>")
        n = len(STARTS)
        a = VisitArchive(m, STARTS, 7)
        env = SimpleNamespace(
            m=m,
            role=STARTS,
            ds=[mj.MjData(m) for _ in STARTS],
            pool=np.column_stack((np.full(n, 60), STARTS)),
            rows=np.arange(n),
            goal=np.full(n, 60),
            peak=np.zeros(n),
            rise=np.zeros(n),
            hold=np.zeros(n),
            age=np.ones(n, int),
            coach=MixCoach(FULL, n),
            credit=None,
            motion=None,
        )
        np.testing.assert_array_equal(np.bincount(STARTS[a.eligible]), [0, 2, 3, 2, 1])
        cur = {"v": np.zeros((n, 3)), "depth": np.zeros(n)}
        cur["v"][:, 2] = -100
        loads = np.ones((n, 5, 3))
        # Only standing lane 0 is valid. All intermediate lanes are excluded
        # even when they contain the original row number after restoration.
        done = np.zeros(n, bool)
        done[1:4] = True
        for depth in (0, 23.9999, 38.9999, 58):
            cur["depth"][:] = env.peak[:] = depth
            a.capture(env, cur, done, loads)
            env.age += 1
        env.coach.turned[0] = True
        env.coach.turn_age[0] = env.age[0]
        cur["v"][:, 2] = 80
        cur["depth"][:] = 57
        a.capture(env, cur, done, loads)
        a.capture(env, cur, done, loads)
        self.assertEqual(a.stats()["saved"], [0, 1, 1, 1, 1])
        self.assertFalse(a.restore(env, 0))
        self.assertFalse(a.restore(env, 5))
        env.goal[4] = 160
        self.assertFalse(a.restore(env, 4))
        self.assertEqual(a.stats()["restored"], [0, 0, 0, 0, 0])
        self.assertTrue(a.restore(env, 18))
        self.assertTrue(env.coach.turned[18])
        self.assertEqual(env.coach.turn_age[18], -1)
        self.assertTrue(a.active[18])
        done[:4] = True
        a.capture(env, cur, done, loads)
        self.assertEqual(a.stats()["saved"], [0, 1, 1, 1, 1])
        self.assertEqual(a.stats()["steps"], [0, 0, 0, 0, 1])
        self.assertEqual(a.stats()["turns"], [0, 0, 0, 0, 0])
        env.goal[18] = 160
        self.assertFalse(a.restore(env, 18))
        self.assertFalse(a.active[18])

    def test_online_reset_matches_next_transition(self):
        path = Path(os.environ.get("MOTIONLAB_DATA", "runs/verified/web.npz"))
        if not path.is_file():
            self.skipTest("Requires the private Web export")
        raw = dict(np.load(path))
        keep = raw["reset"][:, 0] == 60
        raw.update({k: raw[k][keep] for k in ("reset", "reset_ref")})
        m = model()
        n = 6
        env = Batch(
            m,
            raw,
            17,
            n=n,
            tracking="sign",
            coach=MixCoach(FULL, n),
            credit=BrakingCredit(m, n),
            ground=True,
            progress=True,
            archive=True,
        )
        rng = np.random.default_rng(42)
        for _ in range(130):
            commands = np.clip(
                env.current["act"] + rng.normal(0, 0.002, (n, m.nu)), 0, 1
            )
            env.step(commands)
            if env.archive.stats()["saved"][1]:
                break
        self.assertTrue(env.archive.stats()["saved"][1])
        budget = env.physical_steps
        env.reset(4)
        env.current = env.sense.read(env.ds)
        self.assertTrue(env.archive.active[4])
        # Exactly one uninterrupted standing trajectory must match the fork.
        (root,) = np.flatnonzero(env.peak[:4] == env.peak[4])
        self.assertEqual(env.age[4], env.age[root])
        self.assertGreater(env.age[4], 0)
        self.assertEqual(env.rows[4], env.rows[root])
        self.assertEqual(env.coach.reset_roles[4], 1)
        self.assertEqual(env.noise_age[4], 0)
        self.assertEqual(env.physical_steps, budget)
        pair = np.empty((2, mj.mj_stateSize(m, STATE)))
        for x, d in zip(pair, (env.ds[root], env.ds[4]), strict=True):
            mj.mj_getState(m, d, x, STATE)
        np.testing.assert_array_equal(pair[0], pair[1])
        np.testing.assert_array_equal(env.obs()[root], env.obs()[4])
        np.testing.assert_array_equal(env.credit.mean[root], env.credit.mean[4])
        terms, done, *_ = env.step(env.current["act"])
        self.assertFalse(done[root] or done[4])
        self.assertEqual(env.physical_steps, budget + 5 * n)
        for name, values in terms.items():
            self.assertEqual(values[root], values[4], name)
        np.testing.assert_array_equal(env.obs()[root], env.obs()[4])
