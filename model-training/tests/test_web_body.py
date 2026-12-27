import json
import tempfile
import unittest
from pathlib import Path

import mujoco as mj
import numpy as np
from web_body import load, tag, transform, verified_subject
from web_recovery import Pulse, perturb


class TestWebBody(unittest.TestCase):
    def test_identity_and_dimensions(self):
        subject = {
            "engine": "src/human/personal.js",
            "extrapolated": False,
            "scale": {"upper": 1, "lower": 1, "h": 1, "shoulder": 1},
            "mass": {"kg": 75},
            "actual": {
                "femur": 0.42,
                "tibia": 0.40,
                "hipWidth": 0.18,
                "hipToNeck": 0.55,
            },
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "clip.json"
            path.write_text(json.dumps({"clips": [{"subject": subject}]}))
            self.assertEqual(load(path), subject)
        self.assertEqual(
            tag(subject), tag(json.loads(json.dumps(subject, sort_keys=True)))
        )
        d = {
            "knee_model": "lifters" + tag(subject),
            "web_subject": json.dumps(subject),
            "web_kg": 75,
            "web_measured": json.dumps(subject["actual"]),
        }
        self.assertEqual(verified_subject(d), subject)
        for wrong in [
            {"web_kg": 84},
            {"knee_model": "lifters"},
            {"knee_model": d["knee_model"].replace("-web4-", "-web3-")},
            {"web_measured": json.dumps(dict(subject["actual"], femur=0.4))},
        ]:
            with self.assertRaises(ValueError):
                verified_subject(dict(d, **wrong))

    def test_inertia_scaling(self):
        m = mj.MjModel.from_xml_string(
            '<mujoco><worldbody><body><freejoint/><geom type="box" size=".1 .2 .3" mass="3"/><site pos="0 .2 0"/></body></worldbody></mujoco>'
        )
        transform(m, 1, [1, 1.1, 1], 2.0)
        np.testing.assert_allclose(m.body_mass[1], 6.0)
        np.testing.assert_allclose(m.site_pos[0], [0, 0.22, 0])
        a = np.square([0.1, 0.22, 0.3])
        np.testing.assert_allclose(m.body_inertia[1], np.sort(2 * (a.sum() - a)))

        # The tensor in body coordinates must agree with MuJoCo dynamics,
        # including when diagonalization permutes originally aligned axes.
        d = mj.MjData(m)
        mj.mj_setConst(m, d)
        mj.mj_forward(m, d)
        full = np.empty((m.nv, m.nv))
        mj.mj_fullM(m, full, d.qM)
        np.testing.assert_allclose(
            full[3:, 3:], np.diag(2 * (a.sum() - a)), atol=1e-14, rtol=0
        )

    def test_disturbance_is_bounded(self):
        m = mj.MjModel.from_xml_string(
            '<mujoco><option timestep=".0005"/><worldbody><body name="torso"><freejoint/><geom size=".2"/></body></worldbody></mujoco>'
        )
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        p = Pulse(2, [0, 4])
        for k in range(180):
            d.qfrc_applied[:] = 0
            p.apply(m, d, k)
            np.testing.assert_allclose(
                d.qfrc_applied[:3], [0, 4 if 40 <= k < 140 else 0, 0]
            )
        np.testing.assert_allclose(p.impulse, [0, 0.2, 0])
        u = np.ones((12, 2)) * 0.5
        v = perturb(u, ["a_r", "a_l"], "asymmetry", 4)
        np.testing.assert_array_equal(v[:4], u[:4])
        np.testing.assert_array_equal(v[:, 1], u[:9, 1])
        self.assertTrue((v[4:, 0] < 0.5).all())
        np.testing.assert_array_equal(u, np.full((12, 2), 0.5))

    def test_native_paths(self):
        """Run against a private Web clip when the native resources are installed."""
        from web_body import record, subject

        if not subject():
            self.skipTest("requires MOTIONLAB_WEB_BODY and native lifters resources")
        from high_knee import model_id
        from mechanics import arms
        from rib_backward import DiscreteTrial

        e = DiscreteTrial(task="dip", posture="girdle", ms=0.5, horizon=300)
        self.addCleanup(e.close)
        e.enable_contact()
        e.reset(seed=7)
        b, ex = e.session.cache["reset"][:2]
        m = ex.m
        d = mj.MjData(m)
        info = record(e)
        verified_subject({**info, "knee_model": model_id()})
        self.assertEqual(len(e.session.names), 438)
        np.testing.assert_allclose(b.ex.web_ratio, ex.web_ratio, atol=1e-10)
        pose = {k: float(e.fk.joint(k).qpos[0]) for k in ex.names}

        def sample(change):
            columns = ex.forward(d, pose | change)
            b.routes.apply(m, d)
            return d.actuator_length.copy(), arms(m, d, columns)

        _, R = sample({})
        # Guard against stale compiled frame flags on scaled bodies.
        from scipy.spatial.transform import Rotation

        local = Rotation.from_quat(np.roll(m.body_iquat, -1, axis=1)).as_matrix()
        np.testing.assert_allclose(
            d.xmat.reshape(-1, 3, 3) @ local,
            d.ximat.reshape(-1, 3, 3),
            atol=1e-11,
            rtol=0,
        )
        for joint in (
            "hip_flexion",
            "hip_adduction",
            "hip_rotation",
            "knee_angle",
            "ankle_angle",
        ):
            for side in "rl":
                key = joint + "_" + side
                value = pose[key]
                h = 1e-6
                deriv = (sample({key: value + h})[0] - sample({key: value - h})[0]) / (
                    2 * h
                )
                np.testing.assert_allclose(
                    deriv, -R[:, ex.names.index(key)], rtol=0, atol=1e-6
                )
