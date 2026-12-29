"""Export joint-local measurements from the pinned OpenSim high-flexion donor.

This reads the user's private .osim file. Generated arrays stay in runs/.
The official donor coordinate is 0–140 degrees. No distal muscle is read
from outside this range, and patellar spline validity is reported separately.
"""

import argparse
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from motionlab.data.artifacts import sha, store

DONOR = "8f30d0b64750b87eb7f705907862590535212b4afd7e919faa3fd7d1683d22ec"
MONO = ("vasint", "vasmed", "vaslat", "bfsh")
CROSS = ("recfem", "bflh", "semimem", "semiten", "gasmed", "gaslat")


def measure(path):
    if sha(path) != DONOR:
        raise ValueError("Require the pinned OpenSim 2023 donor")
    # The source has relative mesh filenames, and OpenSim writes a log in
    # the current working directory. Use the caller's private output folder.
    import opensim as osim

    osim.Logger.setLevelString("error")
    model = osim.Model(str(path))
    state = model.initSystem()
    coords = model.getCoordinateSet()
    xml = ET.parse(path)
    couplers = [
        osim.CoordinateCouplerConstraint.safeDownCast(k)
        for k in model.getConstraintSet()
    ]

    def pose(side, knee):
        coords.get("knee_angle_" + side).setValue(state, float(knee), False)
        for link in couplers:
            masters = link.getIndependentCoordinateNames()
            if masters.getSize() != 1:
                raise ValueError("Unexpected joint coupling")
            x = coords.get(masters.get(0)).getValue(state)
            y = link.getFunction().calcValue(osim.Vector(1, x))
            coords.get(link.getDependentCoordinateName()).setValue(state, y, False)
        model.realizePosition(state)

    def frame(name):
        x = model.getBodySet().get(name).getTransformInGround(state)
        return x.p().to_numpy(), np.array(
            [[x.R().get(i, j) for j in range(3)] for i in range(3)]
        )

    out = dict(donor=DONOR)
    for side in "rl":
        j = coords.get("knee_angle_" + side)
        grid = np.linspace(j.getRangeMin(), j.getRangeMax(), 281)
        np.testing.assert_allclose(np.degrees(grid[[0, -1]]), [0.0, 140.0], atol=1e-6)
        out["angle"] = grid
        patella = xml.find(f".//CustomJoint[@name='patellofemoral_{side}']")
        stop = min(
            np.fromstring(k.text, sep=" ")[-1]
            for k in patella.findall(".//SimmSpline/x")
        )
        out["knots_" + side] = stop
        base = xml.find(f".//CustomJoint[@name='walker_knee_{side}']")
        for name in ["rotation2", "rotation3"]:
            series = np.fromstring(
                base.findtext(f".//TransformAxis[@name='{name}']//coefficients"),
                sep=" ",
            )
            out[name + "_" + side] = np.polyval(series, grid) * (
                -1 if side == "l" and name == "rotation3" else 1
            )
        muscles = [model.getMuscles().get(k + "_" + side) for k in MONO + CROSS]
        for k in MONO + CROSS:
            muscle = xml.find(f".//*[@name='{k}_{side}']")
            for site in muscle.findall(".//PathPointSet/objects/PathPoint"):
                out["site_" + site.attrib["name"]] = np.fromstring(
                    site.findtext("location"), sep=" "
                )
            for target in muscle.findall(".//wrap_object"):
                geometry = xml.find(f".//*[@name='{target.text}']")
                if geometry.tag != "WrapCylinder":
                    raise ValueError("Unexpected donor wrapping shape")
                out["cylinder_" + target.text] = np.r_[
                    np.fromstring(geometry.findtext("translation"), sep=" "),
                    float(geometry.findtext("radius")),
                ]

        pose(side, 0.0)

        def collect(k):
            pose(side, k)
            p, r = frame("femur_" + side)
            row = {"lengths": np.array([m.getLength(state) for m in muscles])}
            for part in ("tibia", "patella", "talus"):
                q, b = frame(part + "_" + side)
                row[part + "_xyz"] = r.T @ (q - p)
                row[part + "_rot"] = r.T @ b
            return row

        rows = [collect(k) for k in grid]
        for key in rows[0]:
            out[key + "_" + side] = np.stack([row[key] for row in rows])
        pose(side, 0.0)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    target = a.path.resolve()
    os.chdir(a.out)
    data = measure(target)
    output = Path("knee.npz")
    np.savez(output, **data)
    info = dict(
        source=DONOR,
        sha=sha(output),
        muscles=MONO + CROSS,
        angles=len(data["angle"]),
        chart=np.degrees(data["angle"][[0, -1]]).tolist(),
        patella_last_knot=np.degrees([data["knots_" + side] for side in "rl"]).tolist(),
    )
    store(Path("digest.json"), info)
    print(info)


if __name__ == "__main__":
    main()
