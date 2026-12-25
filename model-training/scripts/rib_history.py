"""Cross-check old ribcage against the current composite. Never delete mesh pieces."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from joint_audit import limits
from joint_source import digest, model
from mechanics import TRUNK, project
from native_report import save
from path_inventory import topology
from rect_guides import NAMES, candidate
from rib_surface import Rib

OLD = "062916b7ac3c0239b4f4c46fb68edc2d164957102c7d7ffbf116eac4dea88cdb"


def historical(file):
    if digest(file) != OLD:
        raise ValueError("version")
    m = mj.MjModel.from_xml_string(
        """<mujoco><asset><mesh name="ribcage_s" file="rib.stl" scale=".87 .87 .87"/></asset>
    <worldbody><geom name="torso_geom_13" type="mesh" mesh="ribcage_s"/></worldbody></mujoco>""",
        assets={"rib.stl": file.read_bytes()},
    )
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    return Rib(m), d


def inspect(folder, file, N=2048):
    old, data = historical(file)
    base = model(folder)
    m = candidate(folder, base, [f"lumbar{k}" for k in range(5, 0, -1)])
    d = mj.MjData(m)
    cur = Rib(m)
    dom, _ = limits(base, folder)
    jj = [m.joint(n).id for n in TRUNK]
    lo, hi = np.array([dom[j][0] for j in jj]).T
    sites = [
        [m.site(x[0]).id for x in topology(m, m.actuator(n).id)[0]] for n in NAMES[:2]
    ]
    for k, q in enumerate(
        np.vstack([np.zeros(6), np.random.default_rng(2801).uniform(lo, hi, (N, 6))])
    ):
        d.qpos[m.jnt_qposadr[jj]] = q
        project(m, d)
        body = d.body("torso")
        for n, pts in zip(NAMES, d.site_xpos[sites]):
            local = (pts - body.xpos) @ body.xmat.reshape(3, 3)
            for key, mesh, st, p in [
                ("prior", old, data, local),
                ("current", cur, d, pts),
            ]:
                cuts = list(mesh.trace(st, p))
                closed = [x for x, j, _ in cuts if mesh.boundary[j] == 0]
                opened = [x for x, j, _ in cuts if mesh.boundary[j] != 0]
                yield dict(
                    name=n,
                    sample=k,
                    source=key,
                    parts=mesh.n,
                    closed=sum(mesh.boundary == 0),
                    open_edges=sum(mesh.boundary),
                    closed_hits=len(closed),
                    open_hits=len(opened),
                    closed_mm=1000 * max(closed, default=0),
                    open_mm=1000 * max(opened, default=0),
                )


def report(rows):
    for key in ("prior", "current"):
        for n in NAMES[:2]:
            a = [r for r in rows if r["source"] == key and r["name"] == n]
            yield dict(
                name=n,
                source=key,
                N=len(a),
                **{k: a[0][k] for k in ("parts", "closed", "open_edges")},
                no_hits=sum(not (r["open_hits"] + r["closed_hits"]) for r in a),
                multiple_closed=sum(r["closed_hits"] > 1 for r in a),
                any_open=sum(r["open_hits"] > 0 for r in a),
                max_closed_mm=max(r["closed_mm"] for r in a),
                max_open_mm=max(r["open_mm"] for r in a),
            )


if __name__ == "__main__":
    save(
        Path(sys.argv[3]),
        "history",
        list(report(list(inspect(Path(sys.argv[1]), Path(sys.argv[2]))))),
    )
