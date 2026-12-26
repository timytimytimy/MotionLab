"""Source-native knee motion for retargeting. Never extrapolate the 438 host."""

import argparse
import csv
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import opensim as osim
from body_cpu import digest
from joint_source import couple, local, transform
from passive_audit import RAJ
from web_technique import closure

LAI = "8f30d0b64750b87eb7f705907862590535212b4afd7e919faa3fd7d1683d22ec"
MUSCLES = (
    "vasint",
    "vasmed",
    "vaslat",
    "recfem",
    "semimem",
    "semiten",
    "bflh",
    "bfsh",
    "gasmed",
    "gaslat",
)


class KneeSource:
    def __init__(self, path):
        if digest(path) not in (RAJ, LAI):
            raise ValueError("unknown OpenSim source")
        self.model = osim.Model(str(path))
        self.state = self.model.initSystem()
        self.coords = self.model.getCoordinateSet()
        self.knots = {}
        root = ET.parse(path)
        for side in "rl":
            j = root.find(f".//CustomJoint[@name='patellofemoral_{side}']")
            self.knots[side] = min(
                np.fromstring(x.text, sep=" ")[-1] for x in j.findall(".//SimmSpline/x")
            )

    def set_pose(self, side, knee, hip, ankle):
        for name, q in zip(
            ("knee_angle", "hip_flexion", "ankle_angle"),
            (knee, hip, ankle),
            strict=True,
        ):
            c = self.coords.get(name + "_" + side)
            if not c.getRangeMin() <= q <= c.getRangeMax():
                raise ValueError(name + " outside donor range")
            c.setValue(self.state, float(q), False)
        couple(self.model, self.state)

    def segments(self, side):
        def frame(b):
            return transform(self.model.getBodySet().get(b + "_" + side), self.state)

        hip = frame("femur")
        return {name: local(hip, frame(name)) for name in ("tibia", "patella", "talus")}

    def sample(self, side, knee, hip, ankle):
        c = self.coords.get("knee_angle_" + side)
        muscles = [self.model.getMuscles().get(n + "_" + side) for n in MUSCLES]

        def lengths(q):
            self.set_pose(side, q, hip, ankle)
            return np.array([m.getLength(self.state) for m in muscles])

        h = 1e-5
        lo, hi = max(c.getRangeMin(), knee - h), min(c.getRangeMax(), knee + h)
        fd = (lengths(lo) - lengths(hi)) / (hi - lo)
        length = lengths(knee)
        frames = self.segments(side)
        angle, distance = closure(np.zeros(3), frames["tibia"][0], frames["talus"][0])
        arms = np.array([m.computeMomentArm(self.state, c) for m in muscles])
        if not np.isfinite([fd, length, arms]).all():
            raise ValueError("invalid muscle path")
        row = {
            "side": side,
            "knee_deg": np.rad2deg(knee),
            "inside_patella_knots": knee <= self.knots[side],
            "fold_deg": angle,
            "hip_ankle_mm": distance,
            "worst_muscle": MUSCLES[np.argmax(abs(arms - fd))],
            "max_arm_error_mm": 1000 * abs(arms - fd).max(),
        }
        for name, L, r in zip(MUSCLES, length, arms, strict=True):
            row[name + "_length_mm"] = 1000 * L
            row[name + "_arm_mm"] = 1000 * r
        return row, frames


def stance(source, width, toe, balance):
    """Symmetric unloaded pose search, both foot frames fixed. Not dynamic validation."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    model, state = source.model, source.state
    names = [
        "pelvis_tx",
        "pelvis_ty",
        "pelvis_tilt",
        "lumbar_extension",
        "hip_flexion",
        "hip_adduction",
        "hip_rotation",
        "arm_flex",
        "knee_angle",
        "subtalar_angle",
        "ankle_angle",
    ]
    joints = [
        [
            source.coords.get(key + suffix)
            for suffix in (("",) if i < 4 else ("_r", "_l"))
        ]
        for i, key in enumerate(names)
    ]
    # Offline only, matching the mobile subtalar axis of the 438 host.
    for c in joints[-2]:
        c.setLocked(state, False)
    initial = osim.State(state)
    for group in joints:
        for c in group:
            c.setValue(initial, c.getDefaultValue(), False)
    couple(model, initial)
    feet = [model.getBodySet().get("calcn_" + s) for s in "rl"]
    neutral = [transform(b, initial) for b in feet]
    target = [
        (
            np.array([p[0], p[1], sign * width / 2000]),
            Rotation.from_euler("y", -sign * toe, degrees=True).as_matrix() @ r,
        )
        for sign, (p, r) in zip((1, -1), neutral, strict=True)
    ]
    bounds = np.array([(g[0].getRangeMin(), g[0].getRangeMax()) for g in joints])
    bounds[-2, 0] = max(bounds[-2, 0], -np.deg2rad(20))
    bounds[-2, 1] = min(bounds[-2, 1], np.deg2rad(20))
    bounds[-1, 1] = min(bounds[-1, 1], np.deg2rad(30))

    def residual(x, report=False):
        for group, q in zip(joints, x, strict=True):
            for c in group:
                c.setValue(state, float(q), False)
        couple(model, state)
        poses = [transform(b, state) for b in feet]
        dp, dr = map(
            np.asarray,
            zip(
                *[local(a, b) for a, b in zip(target, poses, strict=True)], strict=True
            ),
        )
        angles = Rotation.from_matrix(dr).as_rotvec()
        com = model.calcMassCenterPosition(state).to_numpy()
        offset = com[0] - target[0][0][0]
        hip, knee = [
            np.mean(
                [
                    transform(model.getBodySet().get(n + "_" + s), state)[0][1]
                    for s in "rl"
                ]
            )
            for n in ("femur", "tibia")
        ]
        if report:
            fold, span = np.mean(
                [
                    closure(
                        *[
                            transform(model.getBodySet().get(n + "_" + side), state)[0]
                            for n in ("femur", "tibia", "talus")
                        ]
                    )
                    for side in "rl"
                ],
                axis=0,
            )
            return {
                "fold_deg": fold,
                "hip_ankle_mm": span,
                "stance_mm": width,
                "toe_deg": toe,
                "hip_above_knee_mm": 1000 * (hip - knee),
                "hip_above_calcn_mm": 1000 * (hip - target[0][0][1]),
                "com_from_calcn_mm": 1000 * offset,
                "foot_error_mm": 1000 * np.linalg.norm(dp, axis=1).max(),
                "foot_error_deg": np.degrees(np.linalg.norm(angles, axis=1).max()),
                **{
                    n + "_deg": np.degrees(q)
                    for n, q in zip(names[2:], x[2:], strict=True)
                },
            }
        return np.r_[
            dp.ravel(),
            0.15 * angles.ravel(),
            offset - balance,
            0.001 * x[3],
            0.00025 * x[7],
            0.005 * (hip - target[0][0][1]),
        ]

    start = np.r_[-0.07, 0.48, np.deg2rad([-15, -20, 110, -20, -15, 30, 115, 8, 28])]
    result = least_squares(
        residual, np.clip(start, *bounds.T), bounds=bounds.T, max_nfev=500, gtol=1e-11
    )
    return {**residual(result.x, True), "converged": result.success}


def export(paths, out):
    osim.Logger.setLevelString("error")
    out.mkdir(exist_ok=True, parents=True)
    with (out / "flexion.csv").open("w") as f, (out / "stance.csv").open("w") as g:
        sw = None
        writer = None
        for path in paths:
            source = digest(path)
            src = KneeSource(path)
            for width, toe in ((280, 15), (400, 15), (400, 30), (520, 15), (520, 30)):
                test = stance(src, width, toe, 0.05)
                test["source"] = source[:12]
                if sw is None:
                    sw = csv.DictWriter(g, list(test), lineterminator="\n")
                    sw.writeheader()
                sw.writerow(test)
            src = KneeSource(path)
            for side in "rl":
                data = []
                limit = src.coords.get("knee_angle_" + side).getRangeMax()
                for deg in range(141):
                    q = np.deg2rad(deg)
                    if q > limit + 1e-12:
                        break
                    row, frames = src.sample(
                        side, min(limit, q), *np.deg2rad([119, 30])
                    )
                    row["source"] = source[:12]
                    if writer is None:
                        writer = csv.DictWriter(f, list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    data.append(frames)
                np.savez(
                    out / f"{row['source']}-{side}.npz",
                    knee_rad=np.minimum(limit, np.deg2rad(np.arange(len(data)))),
                    **{
                        name + "_" + key: np.stack([d[name][i] for d in data])
                        for name in data[0]
                        for i, key in enumerate(("xyz_m", "rotation"))
                    },
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("paths", nargs="+", type=Path)
    a = p.parse_args()
    export(a.paths, a.out)
