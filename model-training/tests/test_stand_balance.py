"""Exercise the strict 438 path, including a restored partial episode."""

import os
import unittest

import numpy as np


@unittest.skipUnless(os.getenv("TSM_DIR") and os.getenv("DN_PROBE"), "native Gym")
class TestStanding(unittest.TestCase):
    def test_guard_and_resume(self):
        from squat_env import SquatEnv
        from stand_balance import instrument
        from stand_verify import witness

        e = SquatEnv()
        try:
            e.reset(seed=7)
            trace = instrument(e)
            zero = np.zeros(438)
            for _ in range(7):
                out = e.step(zero)
                self.assertTrue(out[-1]["valid_transition"])
                self.assertGreater(min(out[-1]["rib_gap_mm"]), 0)
            self.assertEqual(len(trace), 40)
            self.assertAlmostEqual(
                trace[0]["net"], trace[0]["discrete_acc"] * trace[0]["diag"], places=6
            )
            checkpoint = e.checkpoint()
            bad = e.step(zero)
            self.assertEqual(bad[2:4], (True, False))
            self.assertFalse(bad[-1]["valid_transition"])
            self.assertEqual(bad[-1]["substep"], 156)
            self.assertEqual(bad[-1]["reason"], "scapula_rib l r")
            self.assertTrue(all(witness(e)))
            e.reset(options={"checkpoint": checkpoint})
            again = e.step(zero)
            np.testing.assert_array_equal(again[0], bad[0])
            self.assertEqual(again[1:], bad[1:])
            other = SquatEnv(posture="girdle")
            with self.assertRaises(ValueError):
                other.reset(options={"checkpoint": checkpoint})
            other.close()
        finally:
            e.close()

    def test_opposing_elbow_actions(self):
        from squat_env import SquatEnv

        e = SquatEnv(posture="girdle")
        try:
            angles = []
            for channel in (None, "BRA", "TRImed"):
                e.reset(seed=7)
                for i in range(5):
                    a = np.zeros(438)
                    if channel and not i:
                        for suffix in ("", "_left"):
                            a[e.session.names.index(channel + suffix)] = 0.1
                    info = e.step(a)[-1]
                    self.assertTrue(info["valid_transition"])
                angles.append(
                    np.degrees([e.fk.joint("elbow_flex_" + s).qpos[0] for s in "lr"])
                )
            print("50ms L/R degrees: hold, BRA, TRImed", np.array(angles), flush=True)
            self.assertTrue(np.all(angles[1] > angles[0]))
            self.assertTrue(np.all(angles[2] < angles[0]))
        finally:
            e.close()

    def test_policy_coordinates(self):
        from squat_env import SquatEnv
        from stand_balance import Stretch

        command = np.zeros(438, dtype=np.float32)
        results = []
        saved = None
        for mapping in ("linear", "quadratic"):
            e = SquatEnv(posture="girdle", action_map=mapping)
            try:
                if mapping == "quadratic":
                    with self.assertRaises(ValueError):
                        e.reset(options={"checkpoint": saved})
                obs, _ = e.reset(seed=7)
                command[e.session.names.index("BRA")] = 0.25
                command[e.session.names.index("TRImed")] = -0.25
                if mapping == "linear":
                    policy = Stretch(e)
                    start = policy.predict(obs)[0]
                    self.assertLess(max(abs(start)), 1e-4)
                    out = e.step(command * abs(command))
                    saved = e.checkpoint()
                    self.assertTrue(np.any(policy.predict(out[0])[0] != start))
                else:
                    out = e.step(command)
                self.assertTrue(out[-1]["valid_transition"])
                results.append((out[0], e.last))
                e.reset(seed=7)
                edge = np.tile([-1.0, 1.0], 219)
                e.step(edge)
                np.testing.assert_array_equal(e.last, (edge + 1) / 2)
            finally:
                e.close()
        for a, b in zip(*results, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_discrete_policy_resume(self):
        from rib_backward import DiscreteTrial
        from stand_residual import ResidualStand

        env = ResidualStand()
        try:
            env.reset(seed=7)
            a = np.zeros(438, dtype=np.float32)
            for _ in range(20):
                self.assertTrue(env.step(a)[-1]["valid_transition"])
            save = env.checkpoint()
            expected = env.step(a)
            self.assertLessEqual(env.surface.peak, 1e-9)
            env.reset(options={"checkpoint": save})
            actual = env.step(a)
            np.testing.assert_array_equal(expected[0], actual[0])
            self.assertEqual(expected[1:], actual[1:])
            other = DiscreteTrial(posture="girdle")
            with self.assertRaises(ValueError):
                other.reset(options={"checkpoint": save})
            other.close()
        finally:
            env.close()
