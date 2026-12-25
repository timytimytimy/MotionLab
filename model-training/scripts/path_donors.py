"""Ancestry and independent directional derivatives. Never edit upstream geometry."""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from joint_source import armature, couple, digest, model
from mechanics import arms, independent, project
from moving_routes import Routes
from path_inventory import alias, refs, topology


def trunk(folder, models):
    path = models / "torso/assets"
    chain = path / "myotorso_chain.xml"
    tendon = path / "myotorso_tendon.xml"
    if (
        digest(chain)
        != "463b08ad4243923050d3b49996af8ae74e163f982d232d4bfb478cc7fb4b6812"
        or digest(tendon)
        != "1b55ca88a70daccd9bc1cc010b9cb40a15bca288fd091cb43a617830206ec628"
    ):
        raise ValueError(path)
    xml = ET.parse(chain)
    sites = {
        x.get("name"): (b.get("name"), np.fromstring(x.get("pos"), sep=" "))
        for b in xml.iter("body")
        for x in b.findall("site")
    }
    m = model(folder)
    reference = refs(folder)
    data = mj.MjData(m)
    names = [m.joint(i).name for i in independent(m)]
    keys = ["flex_extension", "T12_L1_FE"]
    columns = [names.index(k) for k in keys]
    rows = []
    for t in ET.parse(tendon).iter("spatial"):
        n = t.get("name").removesuffix("_tendon")
        i = m.actuator(n).id
        pts, ws = topology(m, i)
        donor = [sites[x.get("site")] for x in t.findall("site")]
        if len(pts) != len(donor):
            raise ValueError(n)
        reversed_order = False
        if (
            not ws
            and [v[1] for v in pts] != [x[0] for x in donor]
            and [v[1] for v in pts] == [x[0] for x in reversed(donor)]
        ):
            donor.reverse()
            reversed_order = True
        rows.append(
            dict(
                name=n,
                reversed_order=reversed_order,
                missing=alias(n) not in reference,
                points=len(pts),
                owner_diff=sum(a[1] != b[0] for a, b in zip(pts, donor)),
                local_mm=1000
                * max(np.linalg.norm(a[2] - b[1]) for a, b in zip(pts, donor)),
                wrap_diff=len(ws) - len(t.findall("geom")),
            )
        )
    ids = [m.actuator(r["name"]).id for r in rows]
    if len(set(ids)) != 210:
        raise ValueError(len(ids))
    for key, c, bounds in zip(keys, columns, [(-0.12, 0.05), (-0.25, 0.25)]):
        samples = []
        lengths = []
        paths = []
        for x in np.linspace(*bounds, 101):
            data.joint(key).qpos[0] = x
            B = project(m, data)
            lengths.append(data.actuator_length[ids].copy() * 1000)
            paths.append(data.ten_wrapnum[m.actuator_trnid[ids, 0]].copy())
            samples.append(arms(m, data, B)[ids, c] * 1000)
        data.joint(key).qpos[0] = 0
        for i, (row, v) in enumerate(zip(rows, np.array(samples).T)):
            row[key] = [min(v), max(v)]
            dz = (bounds[1] - bounds[0]) / 100
            row[key + "_closure_mm"] = max(
                abs(np.diff(np.array(lengths)[:, i]) + dz * (v[1:] + v[:-1]) * 0.5)
            )
            row[key + "_switches"] = int(
                np.count_nonzero(np.diff(np.array(paths)[:, i]))
            )
    yield from rows


def shoulder(folder):
    o, s = armature(folder, "arm")
    m = model(folder)
    d = mj.MjData(m)
    routes = Routes(m, folder / "mob7.osim")
    names = ["DELT2", "INFSP"]
    ms = [o.getMuscles().get(n) for n in names]
    ids = [m.actuator(n).id for n in names]
    for plane, rot in [(0, 0), (0.6, -0.4), (1.2, 0.2)]:

        def sample(x):
            for name, val in [
                ("elv_angle", plane),
                ("shoulder_rot", rot),
                ("shoulder_elv", x),
            ]:
                d.joint(name + "_r").qpos[0] = val
                o.getCoordinateSet().get(name).setValue(s, val, False)
            couple(o, s)
            project(m, d)
            ref = [a.getLength(s) for a in ms]
            old = d.actuator_length[ids].copy()
            routes.apply(m, d)
            return np.array([ref, old, d.actuator_length[ids]])

        for x in np.linspace(0.05, 1.6, 63):
            lengths = sample(x)
            h = 1e-5
            fd = (sample(x - h) - sample(x + h)) / (2 * h)
            fine = (sample(x - h / 2) - sample(x + h / 2)) / h
            for i, n in enumerate(names):
                yield dict(
                    name=n,
                    plane=plane,
                    rot=rot,
                    elv=x,
                    ref_mm=1000 * lengths[0, i],
                    host_mm=1000 * lengths[1, i],
                    candidate_mm=1000 * lengths[2, i],
                    ref_arm=1000 * fd[0, i],
                    host_arm=1000 * fd[1, i],
                    candidate_arm=1000 * fd[2, i],
                    fd_change=1000 * max(abs(fine[:, i] - fd[:, i])),
                )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    for r in (
        shoulder(folder) if sys.argv[2] == "arm" else trunk(folder, Path(sys.argv[2]))
    ):
        print(json.dumps(r, allow_nan=False), flush=True)
