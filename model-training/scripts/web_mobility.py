"""Offline IK sensitivity only. Export scalars, never poses or training inputs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from web_reference import DiscreteTrial, WebScreen, fit, profile


class Probe(WebScreen):
    def bounds(self):
        limits = super().bounds()
        for i, j in enumerate(self.legs):
            if j.name.startswith("ankle_angle_") and self.cap is not None:
                limits[i, 1] = np.radians(self.cap)
        return limits


def scan(root, src, out):
    e = DiscreteTrial(task="dip", posture="girdle", ms=0.5, horizon=300)
    e.reset(seed=7)
    try:
        with np.load(root / "squat/analysis.npz") as data:
            s = Probe(e, data)
        s.allow_balance()
        s.enable_trunk()
        original = s.m.jnt_range.copy()
        with out.open("x") as file:
            w = csv.writer(file, lineterminator="\n")
            w.writerow(
                [
                    "stance",
                    "aligned",
                    "ik_cap",
                    "goal",
                    "drop",
                    "com_forward_mm",
                    "heel_error_mm",
                    "rotation_error_deg",
                    "lumbar_flexion",
                    "abduction",
                    "external_rotation",
                    "ankle",
                    "knee",
                    "hip",
                ]
            )
            for c in json.loads(src.read_text())["clips"]:
                key = f"{c['mm']}-{c['toe']}"
                with np.load(root / f"stance5/{key}.npz") as a:
                    seed = a["qpos"]
                for s.aligned, s.cap in [
                    (False, None),
                    (True, None),
                    (True, 35),
                    (True, 40),
                ]:
                    curve, base, heel, rot = fit(
                        s, seed, profile(c), maximum=0.46, smooth=True
                    )
                    for goal in (360, 400, 440, 460):
                        x = curve(goal / 1000)
                        com, p, r = s.fk(s.pose(x))
                        angles = np.degrees((x[6:12] + x[12:18]) / 2)
                        hip, add, yaw, knee, ankle, _ = angles
                        err = np.degrees(
                            np.arccos(np.clip(((r * rot).sum((1, 2)) - 1) / 2, -1, 1))
                        ).max()
                        metrics = [
                            1000 * (base[2] - com[2]),
                            1000 * (com[0] - base[0]),
                            1000 * np.linalg.norm(p - heel, axis=1).max(),
                            err,
                            np.degrees((curve(0)[-1] - x[-1]) * s.spine_gain),
                            -add,
                            -yaw,
                            ankle,
                            knee,
                            hip,
                        ]
                        w.writerow(
                            [
                                key,
                                int(s.aligned),
                                s.cap or "source",
                                goal,
                                *np.round(metrics, 3),
                            ]
                        )
                    file.flush()
                    np.testing.assert_array_equal(original, s.m.jnt_range)
    finally:
        e.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "src", "out"):
        p.add_argument(key, type=Path)
    scan(**vars(p.parse_args()))
