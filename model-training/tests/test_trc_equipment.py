import unittest
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import opensim as os
from squat_judge import Interval, Spec
from squat_transition import Review, Rules
from trc_equipment import Shaft
from trc_grasp import radial
from trc_resume import Task
from trc_rig import source_pose


class Equipment(unittest.TestCase):
    def test_cylinder_axis(self):
        m = mj.MjModel.from_xml_string(
            '<mujoco><worldbody><geom type="capsule" size=".01 .08" pos=".1 0 0"/><geom type="ellipsoid" size=".03 .02 .01" pos=".1 0 0"/></worldbody></mujoco>'
        )
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        self.assertAlmostEqual(radial(m, d, 0, np.zeros(3), np.eye(3)), 75.5)
        self.assertAlmostEqual(radial(m, d, 1, np.zeros(3), np.eye(3)), 55.5)

    def test_angle_roundtrip(self):
        ex = SimpleNamespace(curves={"flexion": ("flexion", os.LinearFunction(0.5, 0))})
        pose = source_pose(ex, {"flexion": 0}, [0.3])
        self.assertAlmostEqual(pose["flexion"], 0.6)

    def test_mass(self):
        for x in [0, -1, np.nan]:
            with self.assertRaises(ValueError):
                Shaft(x)

    def test_dropped_bar(self):
        from test_squat_transition import info

        class Fake:
            r = SimpleNamespace(equipment=object())

            def reset(self, f, w):
                self.k = 0

            def close(self):
                self.closed = True

            def step(self, u):
                self.k += 1
                data = info(self.k)
                data["substep"] = self.k * 20
                for row in data["support"]:
                    row["n"] = 20
                return np.zeros(712), False, False, data

        def review(x, data):
            k = data["substep"] // 20
            interval = Interval(
                (-0.4, -0.4),
                (0.0,) * 4,
                0.0,
                0.0,
                (True, True),
                True,
                False,
                True,
                0.0,
                k == 1,
            )
            return Review(
                "synthetic",
                k,
                interval,
                tuple((i, -0.4, -0.4) for i in range(20 * k - 19, 20 * k + 1)),
            )

        task = Task(
            Fake(),
            Spec("synthetic", 100, 0.01, -0.05, 0.03, 0.05, 0.1, 0.02, 0.1),
            Rules(10.0, 1.0, 2.0, 0.001, 0.4, 0.997),
            review,
        )
        task.reset(0, 2)
        self.assertEqual(task.step(None)[1].status, "waiting")
        ev = task.step(None, command=True)[1]
        self.assertEqual(ev.status, "drop")
        self.assertTrue(ev.terminated and task.session.closed)
        self.assertEqual(ev.reward, -5)

    def test_task_resume(self):
        import json
        from dataclasses import replace

        from test_squat_transition import LOW, TOP, info, stream

        class Fake:
            r = SimpleNamespace(equipment=object())

            def reset(self, f, w):
                self.actions = []
                self.active = True
                return np.zeros(712)

            def close(self):
                self.active = False

            def step(self, u):
                self.actions.append(u.tolist())
                k = len(self.actions)
                data = info(k)
                data["substep"] = k * 20
                for row in data["support"]:
                    row["n"] = 20
                return np.zeros(712), False, False, data

            def checkpoint(self):
                return {
                    "record": {
                        "frame": 0,
                        "windows": 60,
                        "commands": list(self.actions),
                    }
                }

        def review(x, data):
            k = data["substep"] // 20
            v = replace(LOW if 2 <= k <= 4 else TOP, bar_speed=0.0, retained=True)
            return Review(
                "synthetic",
                k,
                v,
                tuple((j, *v.depth) for j in range(k * 20 - 19, k * 20 + 1)),
            )

        example = stream(True)
        task = Task(Fake(), example.judge.spec, example.rules, review)
        task.reset(0, 60)
        a = np.zeros(428)
        for i in range(4):
            task.step(a, command=i == 1)
        snap = json.loads(json.dumps(task.checkpoint()))

        def finish():
            return [task.step(a)[1] for _ in range(50)]

        expected = finish()
        self.assertEqual(expected[-1].status, "success")
        self.assertFalse(task.session.active)
        task.restore(snap)
        self.assertEqual(expected, finish())
        task.reviewer = lambda x, d: replace(
            review(x, d), interval=replace(review(x, d).interval, bar_speed=0.01)
        )
        with self.assertRaises(ValueError):
            task.restore(snap)
        self.assertFalse(task.session.active)
        snap["record"]["phi"] = 99
        with self.assertRaises(ValueError):
            task.restore(snap)
