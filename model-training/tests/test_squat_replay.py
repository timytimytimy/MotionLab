"""Public development statistics and analytic force-plate fixtures."""
import tempfile
import unittest
from pathlib import Path
from shutil import copytree

import numpy as np
from squat_replay import ROOT, external, render, summary, trace


def fixture():
    # Three synthetic dips with a known 10 N load at each plate and one
    # free moment. Used only for the renderer and shape/clock checks.
    n = 1501
    t = np.arange(n)
    points = np.zeros((n, 2, 6, 3))
    points[..., 2] = [1, 0.5, 0.1, 0.05, 0.05, 1.6]
    points[:, 0, :, 1] = 0.15
    points[:, 1, :, 1] = -0.15
    points[:, :, 3:5, 0] = [-0.1, 0.2]
    for i in (250, 750, 1250):
        z = 0.5 * np.maximum(1 - abs(t-i) / 200, 0)
        points[:, :, [0, 5], 2] -= z[:, None, None]
        points[:, :, 0, 0] -= 0.6 * z[:, None]
        points[:, :, 1, 0] += 0.5 * z[:, None]
    # Every dip reaches 95% recovery at 190 samples either side of the minimum.
    receipts = [
        dict(first=i-190, bottom=i, end=i+190, impulse_Ns=[15.2]*2)
        for i in (250, 750, 1250)
    ]
    def repeat(a):
        return np.tile(np.array(a, float)[:, None], (1, n*8))

    p = dict(force=repeat([0, 0, 10]), center_of_pressure=repeat([200, 0, 0]),
             Tz=repeat([0, 0, 1000]), moment=repeat([0, -1000, 1000]),
             corners=np.array([[0, 200, 200, 0], [-100, -100, 100, 100], [0]*4]))
    return points, 0, np.eye(3), np.zeros(3), [0, 1], [p, p], receipts


class Replay(unittest.TestCase):
    def test_receipts(self):
        a = summary()
        self.assertEqual(len(a), 6)
        self.assertEqual(a[0]["descent_ms"], 956)
        self.assertAlmostEqual(a[0]["mean_force_N"][0], 356.698205, places=5)
        self.assertIn('"clips": null', render(a))

    def test_clock(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for v in (18, 43, 57):
                copytree(ROOT / f"cpu-v{v}", root / f"cpu-v{v}")
            f = root / "cpu-v43/plates.csv"
            f.write_text(f.read_text().replace(",3712,", ",3720,", 1))
            with self.assertRaisesRegex(ValueError, "clocks"):
                summary(root)

    def test_moment(self):
        points, _, _, _, _, p, _ = fixture()
        R = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        origin = np.array([1, 3, 0])
        markers = (points[:, 0, :3] - origin) @ R.T
        force, moment = external(p[0], R, origin, markers)
        np.testing.assert_allclose(force[0], [0, 0, 10])
        # In world axes, (0.2, -0.15, -1) x (0, 0, 10) + (0, 0, 1).
        np.testing.assert_allclose(moment[0, 0], [-2, 1.5, 1])
        p[0]["moment"][0, 7] += 0.1
        with self.assertRaises(AssertionError):
            external(p[0], R, origin, markers)

    def test_trace(self):
        args = fixture()
        clips = trace(*args)
        self.assertEqual(len(clips), 3)
        self.assertEqual(len(clips[0]["markers_m"]), 381)
        self.assertEqual(len(clips[0]["force_N"]), 380)
        self.assertAlmostEqual(clips[0]["external_Nm"][190][0][0][1], -5)
        args[-1][0]["impulse_Ns"][0] += 1
        with self.assertRaises(AssertionError):
            trace(*args)

    def test_decoder_to_plates(self):
        # Reordered fake platforms. Only the file decoder and test source
        # inventory are replaced; point selection, frame and plate IDs are live.
        import hashlib
        from unittest.mock import patch

        from ground_trial import read
        from plate_pair import paired

        raw = {}
        for s, y in (("l", 300), ("r", -300)):
            for site, z in (("hip_grtr", 1000), ("knee_lat", 550), ("knee_med", 550),
                            ("ank_lat", 100), ("ank_med", 100)):
                raw[s + "_" + site] = [20, y, z]
            raw["trunk_" + s + "_acro"] = [20, y, 1400]
            for j, tag in enumerate(("heel", "lat", "m5", "m2", "toe", "m1", "med", "navi")):
                raw[s + "_foot_" + tag] = [10 + 25*j, y, 50]

        def plate(y, force):
            return dict(
                corners=np.array([[-250, 250, 250, -250],
                                  [y-200, y-200, y+200, y+200], [0]*4]),
                unit_position="mm", unit_force="N", unit_moment="Nmm",
                moment=np.zeros((3, 16)), Tz=np.zeros((3, 16)),
                force=np.tile([[0], [0], [force]], (1, 16)),
                center_of_pressure=np.tile([[0], [y], [0]], (1, 16)),
            )

        c = dict(
            header={"points": {"first_frame": 50}},
            parameters={
                "POINT": {"LABELS": {"value": list(raw)}, "UNITS": {"value": ["mm"]},
                          "RATE": {"value": [250]}},
                "ANALOG": {"RATE": {"value": [2000]}},
            },
            data={
                "points": np.repeat(np.array(list(raw.values())).T[..., None], 2, axis=2),
                "meta_points": {"residuals": np.zeros((1, len(raw), 2))},
                "platform": [plate(-300, 310), plate(300, 300)],
            },
        )
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "fixture.c3d"
            f.write_bytes(b"fixture")
            with patch.dict("ground_trial.SOURCES", {"fixture": hashlib.sha256(b"fixture").hexdigest()}), \
                    patch("ground_c3d.c3d", return_value=c):
                points, offset, basis, origin, indices, *_ = paired(f)
                self.assertEqual((offset, indices), (50, [1, 0]))
                np.testing.assert_allclose(basis, np.eye(3))
                np.testing.assert_allclose(origin, [0.02, 0, 0])
                np.testing.assert_allclose(points[0, 0, 2], [0, 0.3, 0.1])
                np.testing.assert_allclose(read(f)[1][:, 2], [610, 610])
                f.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "unapproved"):
                    read(f)
