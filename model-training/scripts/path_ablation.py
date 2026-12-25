"""One-factor geometry diagnostics, not interventions in dynamics."""

import json
import sys
from pathlib import Path

import numpy as np
import opensim as os
from mechanics import POSES, build, project, setup
from paired_mechanics import FILES, axes, digest


def scan(m, folder, group):
    os.Logger.setLevelString("error")
    file, sha = FILES[group]
    if digest(folder / file) != sha:
        raise ValueError(file)
    o = os.Model(str(folder / file))
    s = o.initSystem()
    _, pairs = axes(group)
    arm = group == "arm"
    name, coord = ("DELT2", "shoulder_elv_r") if arm else ("EO1_r", "lat_bending")
    a = o.getMuscles().get(name)
    i = m.actuator(name).id
    for p in range(len(POSES)):
        d, _ = setup(m, p)

        def local(b, x):
            body = d.body(b)
            return body.xpos + body.xmat.reshape(3, 3) @ x

        def length(q):
            d.joint(coord).qpos[0] = q
            project(m, d)
            for h, n in pairs.items():
                o.getCoordinateSet().get(n).setValue(s, d.joint(h).qpos[0], False)
            o.assemble(s)
            o.realizePosition(s)
            actual = a.getLength(s)
            if arm:
                pts = np.array([d.site(f"DELT2_DELT2-P{j}").xpos for j in range(1, 5)])
                fixed = sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))
                loc = (
                    a.getGeometryPath()
                    .getPathPointSet()
                    .get(1)
                    .getLocation(s)
                    .to_numpy()
                )
                pts[1] = local("clavicle_r", loc)
                swapped = sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))
            else:
                # Supply the same abdominal pose relative to the sacrum without L5 motion.
                dest = d.site("EO1_r_EO1_r-P2").xpos
                fixed = np.linalg.norm(d.site("EO1_r_EO1_r-P1").xpos - dest)
                q3 = d.joint("Abs_r3").qpos[0]
                x = m.site("EO1_r_EO1_r-P1").pos
                c, z = np.cos(q3), np.sin(q3)
                offset = m.body("lumbar5").pos + m.body("Abdomen").pos
                start = local(
                    "sacrum", offset + np.array([[c, -z, 0], [z, c, 0], [0, 0, 1]]) @ x
                )
                swapped = np.linalg.norm(start - dest)
            return np.array([actual, d.actuator_length[i], fixed, swapped])

        q = d.joint(coord).qpos[0]
        h = 1e-5
        R = (length(q - h) - length(q + h)) / (2 * h)
        yield dict(name=name, p=p, axis=coord, L=length(q).tolist(), R=R.tolist())


if __name__ == "__main__":
    m = build(False)
    for group in ("arm", "torso"):
        for row in scan(m, Path(sys.argv[1]), group):
            print(json.dumps(row))
