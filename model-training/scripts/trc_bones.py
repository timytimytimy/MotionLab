"""Independent mesh checks at the free-bar initial boundary. Never feed into the solver."""

import sys
from pathlib import Path

import fcl
import numpy as np
from native_report import save
from rib_blade import mesh
from trc_equipment import Shaft
from trc_rig import FRAMES, Rig
from upper_contact import meshes


def audit(r, path):
    m, d = r.m, r.d
    for i, f in enumerate(FRAMES, 1):
        r.read(f)
        with np.load(path / f"dev01_{i}.npz") as z:
            if z["allow_training"] or z["frames"].tolist() != [f]:
                raise ValueError("input")
            r.forward(z["qpos"][0])
        shaft = d.geom("bar_load")
        R = shaft.xmat.reshape(3, 3)
        cyl = fcl.CollisionObject(
            fcl.Cylinder(0.0145, 2.2), fcl.Transform(R, shaft.xpos)
        )
        for body, name, _ in meshes(m, d, shaft.xpos, R):
            if not name:
                continue
            obj, _ = mesh(m, d, name)
            dist = fcl.distance(obj, cyl, fcl.DistanceRequest(), fcl.DistanceResult())
            result = fcl.CollisionResult()
            fcl.collide(obj, cyl, fcl.CollisionRequest(), result)
            if not np.isfinite(dist) or (dist < 0) != bool(result.is_collision):
                raise ValueError("inconsistent mesh")
            yield {
                "frame": f,
                "body": body,
                "mesh": name,
                "intersects": bool(result.is_collision),
                "gap_mm": dist * 1000 if dist >= 0 else None,
            }


if __name__ == "__main__":
    folder, lib, source, path, dest = map(Path, sys.argv[1:6])
    save(
        dest,
        "bones",
        list(
            audit(
                Rig(
                    folder,
                    lib,
                    source,
                    thumb=True,
                    equipment=Shaft(20, blades="--thorax-only" not in sys.argv),
                ),
                path,
            )
        ),
    )
