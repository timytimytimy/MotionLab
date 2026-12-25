import unittest
from dataclasses import replace

from squat_judge import Interval, Spec
from squat_transition import Review, Rules, Stream

TOP = Interval((-0.4, -0.4), (0.0,) * 4, 0.0, 0.0, (True, True), True, False, True)
LOW = replace(TOP, depth=(0.02, 0.02), extension=(1.0,) * 4)


def stream(bar=False):
    return Stream(
        Spec(
            "synthetic", 100, 0.01, -0.05, 0.03, 0.05, 0.1, 0.02, 0.1 if bar else None
        ),
        Rules(10.0, 1.0, 2.0, 0.001, 0.4, 0.997),
        1,
    )


def info(i):
    rows = [
        {
            "side": s,
            "tick": i,
            "n": 10,
            "min_N": 30.0,
            "min_rear_N": 5.0,
            "hip_peak_rad": 0.0,
            "knee_peak_rad": 0.0,
            "torso_peak_rad_s": 0.0,
            "max_move_mm": 0.0,
            "floor_peak_mm": 0.0,
        }
        for s in "rl"
    ]
    return {
        "time_s": i / 100,
        "substep": 10 * i,
        "support": rows,
        "diagnostic": {
            "lumbar_margin_rad": 0.1,
            "lumbar_coupling_rad": 0.0,
            "lumbar_stops": 0,
            "center_depth_m": (0.5, 0.5),
        },
    }


def fixed_review(calibration, i, x):
    return Review(
        calibration,
        i,
        x,
        tuple((j, *x.depth) for j in range((i - 1) * 10 + 1, i * 10 + 1)),
    )


def step(s, x, **kw):
    i = s.tick + 1
    return s.step(info(i), fixed_review("synthetic", i, x), command=i == 2, **kw)


class Transitions(unittest.TestCase):
    def test_window(self):
        for lock in (49, 50):
            s = stream()
            self.assertFalse(step(s, TOP).eligible)
            rewards = []
            for i in range(600):
                t = step(s, TOP if i >= 600 - lock else LOW, end=i == 599)
                rewards.append(t.reward)
            self.assertEqual(t.status, "success" if lock == 50 else "timeout")
            self.assertTrue(t.terminated)
            self.assertFalse(t.bootstrap or t.truncated)
            self.assertEqual(t.phi, 0)
            self.assertAlmostEqual(
                sum(0.997**i * r for i, r in enumerate(rewards)),
                2 * 0.997**2 + (8 if lock == 50 else -2) * 0.997**599,
            )
            with self.assertRaises(RuntimeError):
                step(s, TOP)

    def test_missing_and_stale(self):
        for x in (
            None,
            fixed_review("obsolete", 1, TOP),
            fixed_review("synthetic", 2, TOP),
        ):
            s = stream()
            with self.assertRaises(ValueError):
                s.step(info(1), x)
            with self.assertRaises(RuntimeError):
                step(s, TOP)

    def test_alternation_and_cut(self):
        s = stream()
        step(s, TOP)
        for i in range(8):
            t = step(
                s,
                replace(LOW, depth=((0.02, 0.005) if i % 2 else (0.005, 0.02))),
                end=i == 7,
            )
            self.assertEqual(t.status, "down")
        self.assertTrue(t.truncated and t.bootstrap)
        self.assertFalse(t.terminated)
        self.assertGreater(t.phi, 0)

    def test_veto(self):
        for key, val, reason in [
            ("floor_peak_mm", 3.0, "invalid"),
            ("min_rear_N", 0.0, "support"),
            ("max_move_mm", 21.0, "support"),
        ]:
            s = stream()
            step(s, TOP)
            d = info(2)
            d["support"][0][key] = val
            t = s.step(d, fixed_review("synthetic", 2, LOW), command=True)
            self.assertEqual(t.status, reason)
            self.assertFalse(t.bootstrap)
        s = stream()
        self.assertFalse(s.step({}, None, stop=True).eligible)

    def test_drop(self):
        s = stream(True)
        top = replace(TOP, bar_speed=0.0, retained=True)
        step(s, top)
        for _ in range(3):
            step(s, replace(LOW, bar_speed=0.2, retained=True))
        for _ in range(49):
            step(s, top)
        self.assertEqual(step(s, replace(top, retained=False)).status, "drop")

    def test_intermediate_peak(self):
        s = stream()
        step(s, TOP)
        for _ in range(3):
            step(s, LOW)
        for _ in range(49):
            step(s, TOP)
        d = info(s.tick + 1)
        d["support"][1]["knee_peak_rad"] = 0.2
        t = s.step(d, fixed_review("synthetic", s.tick + 1, TOP))
        self.assertEqual(t.status, "up")
        self.assertEqual(s.judge.lock, 0)

    def test_domain_and_vertical_translation(self):
        import os
        from pathlib import Path

        import mujoco as mj
        from squat_clock import SquatClock
        from upper_contact import build

        if not os.getenv("TSM_DIR"):
            self.skipTest("donors")
        path = Path(os.environ["TSM_DIR"])
        m = build(path).m
        d = mj.MjData(m)
        c = SquatClock(path)
        self.assertFalse(c.invalid(m, d, 0))
        d.qpos[2] -= 0.55
        self.assertFalse(c.invalid(m, d, 0))
        d.joint("axial_rotation").qpos[0] = 0.2
        self.assertTrue(c.invalid(m, d, 0))
        self.assertEqual(c.reason, "lumbar_domain")

    def test_episode_uses_actual_veto(self):
        import os
        from pathlib import Path

        from body_session import Session
        from squat_transition import Episode

        if not os.getenv("TSM_DIR") or not os.getenv("DN_PROBE"):
            self.skipTest("donors")
        batch = stream()
        session = Session(
            Path(os.environ["TSM_DIR"]), os.environ["DN_PROBE"], 1, 2, squat=True
        )

        def tamper(obs, data):
            obs["qpos"][:] = 0
            data["support"][0]["knee_peak_rad"] = 0.0
            data["support"][1]["knee_peak_rad"] = 0.0
            return fixed_review("synthetic", 1, TOP)

        live = Episode(session, batch.judge.spec, batch.rules, tamper)
        o = live.reset()
        obs, t, report = live.step(o["activation"])
        self.assertGreater(report["support"][0]["knee_peak_rad"], 0.05)
        self.assertGreater(obs["qpos"][2], 0)
        self.assertEqual(t.status, "rejected")
        self.assertFalse(t.eligible)
        with self.assertRaises(RuntimeError):
            live.step(o["activation"])
