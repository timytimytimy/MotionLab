"""Diagnose forced branch selection on donor cylinder paths. Never alter baseline files."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from native_report import save
from paired_mechanics import FILES, digest
from trc_capacity import Captured, Static, probe
from trc_split import Split


def paths(m, folder):
    file, sha = FILES["torso"]
    if digest(folder / file) != sha:
        raise ValueError("donor")
    root = ET.parse(folder / file)
    wrap = root.find(".//Body[@name='torso']//WrapCylinder[@name='Cylinder']")
    if wrap.findtext("quadrant") != "all" or wrap.findtext("active") != "true":
        raise ValueError("source quadrant")
    names = [
        a.get("name")
        for a in root.find(".//ForceSet/objects")
        if any(w.text == "Cylinder" for w in a.iter("wrap_object"))
    ]
    if sorted(names) != sorted(f"IL_L{i}_{s}" for i in [2, 3, 4] for s in "lr"):
        raise ValueError("source paths")
    out = {}
    for n in names:
        t = m.actuator(n).trnid[0]
        k = m.tendon_adr[t] + 1
        if (
            m.tendon_num[t] != 3
            or list(m.wrap_type[k - 1 : k + 2])
            != [
                mj.mjtWrap.mjWRAP_SITE,
                mj.mjtWrap.mjWRAP_CYLINDER,
                mj.mjtWrap.mjWRAP_SITE,
            ]
            or m.geom(m.wrap_objid[k]).name != "back_cylinder_l"
            or m.wrap_prm[k] < 0
        ):
            raise ValueError(n)
        out[n] = k
    return out


def install(m, folder):
    idx = list(paths(m, folder).values())
    from il_boundary import allow_both_sides

    allow_both_sides(m, folder)
    if not np.all(m.wrap_prm[idx] == -1):
        raise ValueError("unverified branch")


def shortest(p, r):
    # Unroll the cylindrical surface between both tangent points.
    if p.shape != (2, 3) or not np.isfinite(p).all() or not np.isfinite(r) or r <= 0:
        raise ValueError("invalid cylinder input")
    a, b = p[:, :2]
    u, v = np.linalg.norm([a, b], axis=1)
    if min(u, v) < r:
        raise ValueError("endpoint inside")
    angle = (
        np.arccos(np.clip(a @ b / (u * v), -1, 1)) - np.arccos(r / u) - np.arccos(r / v)
    )
    if angle <= 0:
        return np.linalg.norm(p[1] - p[0])
    arc = np.sqrt(u * u - r * r) + np.sqrt(v * v - r * r) + r * angle
    return np.hypot(arc, p[0, 2] - p[1, 2])


class Candidate(Split):
    def load_start(self, m, d):
        install(m, self.folder)
        super().load_start(m, d)

    def __call__(self, *args):
        try:
            Split.__call__(self, *args)
        except Captured:
            self.split = self.rows
        Static.__call__(self, *args)


if __name__ == "__main__":
    folder, lib, source, dest = map(Path, sys.argv[1:])
    rows = []
    proof = []
    detail = []
    for i, f in enumerate([240, 654, 1080, 1496, 1911], 1):
        audit = Candidate()
        audit.folder = folder
        try:
            probe(folder, str(lib), source / f"dev01_{i}.npz", f, 0.5, audit=audit)
        except Captured:
            for destrows, data in [
                (rows, audit.rows),
                (proof, audit.evidence),
                (detail, audit.split),
            ]:
                destrows.extend(dict(frame=f, **r) for r in data)
            print(f, audit.rows[-1], flush=True)
        else:
            raise RuntimeError("missing probe")
    for key, data in [("capacity", rows), ("proof", proof), ("split", detail)]:
        save(dest, "auto_" + key, data)
