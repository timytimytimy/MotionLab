import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from trunk_frames import restore_glutes
from web_pressure import costs, pressure, targets, timing


class PressureTest(unittest.TestCase):
    def test_momentum_projection(self):
        force = np.array([20.0, -5.0, 700.0])
        p = np.array([0.02, 0.04, 0.0])
        c = np.array([0.1, -0.08, 0.8])
        rate = np.cross(p - c, force)
        np.testing.assert_allclose(pressure(c, force, rate), p[:2], atol=1e-12)
        with self.assertRaises(ValueError):
            pressure(c, -force, rate)

    def test_static_contact_and_wrench(self):
        m = mj.MjModel.from_xml_string("""<mujoco><option cone="elliptic" jacobian="dense"/>
          <worldbody><geom name="floor" type="plane" size="0 0 .1"/>
          <body pos="0 0 .0999"><freejoint/><geom type="box" size=".2 .1 .1" mass="10"/></body></worldbody></mujoco>""")
        q = np.tile(m.qpos0, (21, 1))
        v = np.zeros((len(q), m.nv))
        course = targets(m, q, v)
        np.testing.assert_allclose(course[0][:, 2], 98.1)
        np.testing.assert_allclose(course[3], 0.1)
        np.testing.assert_allclose(timing(m, q, v), np.arange(21) * 0.01, atol=1e-12)
        np.testing.assert_allclose(
            timing(m, q, v, steps=24), np.linspace(0, 0.2, 25), atol=1e-12
        )
        d = mj.MjData(m)
        mj.mj_step1(m, d)
        prediction = np.zeros((d.nefc, 1))
        for c in d.contact:
            prediction[c.efc_address] = 98.1 / d.ncon
        A, b = costs(m, d, d.efc_J.reshape(-1, m.nv), prediction, course, 0, 1)
        np.testing.assert_allclose(A[:, 0], b, atol=1e-10)

    def test_only_middle(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "test.xml"
            root = ET.Element("tendon")
            for side in "rl":
                for n in (1, 2):
                    name = f"glmax{n}_{side}"
                    t = ET.SubElement(root, "spatial", name=name + "_tendon")
                    for i in range(1, 5):
                        ET.SubElement(t, "site", site=f"{name}-P{i}")
            ET.ElementTree(root).write(p)
            restore_glutes(p)
            tree = ET.parse(p)
            self.assertEqual(
                [n.get("geom") for n in tree.iter("geom")],
                ["Gmax2_at_pelvis_r_wrap", "Gmax2_at_pelvis_l_wrap"],
            )
            with self.assertRaises(ValueError):
                restore_glutes(p)
