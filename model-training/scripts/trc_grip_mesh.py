"""How close are the 35 bilateral hand solutions to a real upper-body mesh?"""

import csv
import sys
from pathlib import Path

import fcl
import numpy as np
from native_report import save
from rib_blade import mesh
from trc_grasp import Rig, Shaft, scan
from upper_contact import meshes


def test(r, folder, records, refit=False):
    from trc_interior import Interior

    interior = Interior(r) if refit else None
    out = []

    def check(r, f, deg, level, center, R, sides):
        if interior:
            interior.solve(r, f, deg, level, center, R)
        cyl = fcl.CollisionObject(fcl.Cylinder(0.0145, 2.2), fcl.Transform(R, center))
        distances = {}
        for body, name, _ in meshes(r.m, r.d, center, R):
            if not name:
                continue
            obj, _ = mesh(r.m, r.d, name)
            dist = fcl.distance(obj, cyl, fcl.DistanceRequest(), fcl.DistanceResult())
            res = fcl.CollisionResult()
            fcl.collide(obj, cyl, fcl.CollisionRequest(), res)
            if not np.isfinite(dist) or (dist < 0) != bool(res.is_collision):
                raise ValueError("mesh")
            distances[name] = dist * 1000
        if len(distances) != 18:
            raise ValueError("coverage")
        closest = min(distances, key=distances.get)
        out.append(
            {
                "frame": f,
                "chart": deg,
                "level": level,
                "meshes": len(distances),
                "closest": closest,
                "intersects": " ".join(
                    sorted(n for n, g in distances.items() if g < 0)
                ),
                "gap_mm": distances[closest] if distances[closest] >= 0 else None,
            }
        )

    list(scan(r, folder, records, check))
    if len(out) != 35:
        raise ValueError("hand coverage")
    return out


if __name__ == "__main__":
    folder, lib, source, path, poses, dest = map(Path, sys.argv[1:7])
    with poses.open() as fp:
        records = list(csv.DictReader(fp))
    save(
        dest,
        "grip_mesh",
        test(
            Rig(folder, lib, source, thumb=True, equipment=Shaft(20)),
            path,
            records,
            "--interior" in sys.argv,
        ),
    )
