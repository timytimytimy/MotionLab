"""Trace MyoArm hand path ownership, radial penetration and actual wrap activation."""

import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from joint_audit import MYO
from joint_source import digest, model
from mechanics import project
from path_inventory import topology
from scipy.spatial.transform import Rotation


def check(folder, models):
    path = models / "arm/assets"
    chain = path / "myoarm_r_chain.xml"
    tendon = path / "myoarm_r_tendon.xml"
    if (
        digest(chain) != MYO
        or digest(tendon)
        != "82859c1a3286002cd6795024ee22cd2c56eee8544f3577386695dbd5bf3b73b2"
    ):
        raise ValueError(path)
    m = model(folder)
    d = mj.MjData(m)
    xml = ET.parse(chain)
    ts = ET.parse(tendon)
    parent = {x: y for y in xml.iter() for x in y}

    def vec(x, k):
        return np.fromstring(x.get(k), sep=" ")

    names = ["OP"] + [n + k for n in ("UI_UB", "LU_RB", "RI") for k in "2345"]
    entries = []
    alternatives = {}
    for s in "rl":
        S = np.diag([1, 1, 1 if s == "r" else -1])
        for n in names + ["INFSP", "DELT2"]:
            a = m.actuator(n + ("_left" if s == "l" else ""))
            t = int(a.trnid[0])
            pts, wraps = topology(m, a.id)
            if n in names:
                src = ts.find(f".//spatial[@name='{n}_tendon']")
                sites = src.findall("site")
                for pt, site in zip(pts, sites, strict=True):
                    x = xml.find(f".//site[@name='{site.get('site')}']")
                    owner = re.sub(
                        r"^midph([2-5])_", r"\1midph_", parent[x].get("name")
                    )
                    if owner[:-1] + s != pt[1]:
                        raise ValueError(pt)
                    np.testing.assert_allclose(S @ vec(x, "pos"), pt[2], atol=1e-10)
                yield dict(name=a.name, kind="anchors", count=len(pts))
                if len(src.findall("geom")) != len(wraps):
                    raise ValueError(n)
            for k, (j, g, owner, shape, _, r) in enumerate(wraps):
                geom = m.geom(g)
                delta = None
                if n in names:
                    tag = src.findall("geom")[k]
                    x = xml.find(f".//geom[@name='{tag.get('geom')}']")
                    if list(src).index(tag) - k - 1 != j:
                        raise ValueError(g)
                    axis = (
                        Rotation.from_euler("XYZ", vec(x, "euler")).as_matrix()[:, 2]
                        if x.get("euler")
                        else Rotation.from_quat(
                            np.roll(vec(x, "quat"), -1)
                        ).as_matrix()[:, 2]
                    )
                    R = Rotation.from_quat(np.roll(geom.quat, -1)).as_matrix()
                    if n == "RI2":
                        alternatives[geom.id] = S @ vec(x, "pos")
                    delta = [
                        np.linalg.norm(geom.pos - S @ vec(x, "pos")),
                        abs(vec(x, "size")[0] - r),
                        np.linalg.norm(np.cross(S @ axis, R[:, 2])),
                    ]
                for b in [j, j + 1]:
                    entries.append(
                        (
                            dict(
                                kind="wrap",
                                name=a.name,
                                geom=g,
                                site=pts[b][0],
                                same_body=pts[b][1] == owner,
                                source_delta=delta,
                                min_radial_mm=1e6,
                                min_finite_mm=1e6,
                                active=0,
                                inside=0,
                            ),
                            t,
                            geom.id,
                            m.site(pts[b][0]).id,
                            r,
                            shape,
                        )
                    )
    for u in np.linspace(0, 1, 101):
        for s in "rl":
            for k in "2345":
                for n in ("mcp", "pm", "md"):
                    d.joint(n + k + "_flexion_" + s).qpos[0] = 1.5 * u
            d.joint("shoulder_elv_" + s).qpos[0] = 1.6 * u
        project(m, d)
        obj = d.wrap_obj.ravel()
        for row, t, g, site, r, shape in entries:
            x = d.geom_xmat[g].reshape(3, 3).T @ (d.site_xpos[site] - d.geom_xpos[g])
            gap = np.linalg.norm(x if shape == "sphere" else x[:2]) - r
            finite = (
                gap if shape == "sphere" else max(gap, abs(x[2]) - m.geom_size[g, 1])
            )
            row["min_radial_mm"] = min(row["min_radial_mm"], 1000 * gap)
            row["min_finite_mm"] = min(row["min_finite_mm"], 1000 * finite)
            row["inside"] += int(gap < 0)
            start = d.ten_wrapadr[t]
            row["active"] += int(g in obj[start : start + d.ten_wrapnum[t]])
    for row, *_ in entries:
        yield row
    affected = [
        i
        for i in range(m.nu)
        if any(m.geom(w[1]).id in alternatives for w in topology(m, i)[1])
    ]
    old = {g: m.geom(g).pos.copy() for g in alternatives}
    for mode, centres in [("host", old), ("myoarm", alternatives)]:
        for g, v in centres.items():
            m.geom(g).pos[:] = v
        active = dict.fromkeys(affected, 0)
        lengths = []
        gap = []
        for u in np.linspace(0, 1, 101):
            for side in "rl":
                for n in ("mcp", "pm", "md"):
                    d.joint(n + "2_flexion_" + side).qpos[0] = 1.5 * u
            project(m, d)
            lengths.append(d.actuator_length[affected].copy())
            for i in affected:
                t = m.actuator(i).trnid[0]
                start = d.ten_wrapadr[t]
                active[i] += int(
                    any(
                        g in alternatives
                        for g in d.wrap_obj.ravel()[start : start + d.ten_wrapnum[t]]
                    )
                )
            g = m.geom("2ndmcp_ellipsoid_wrap").id
            x = d.geom_xmat[g].reshape(3, 3).T @ (
                d.site("RI2-P3").xpos - d.geom_xpos[g]
            )
            gap.append(1000 * (np.linalg.norm(x[:2]) - m.geom_size[g, 0]))
        if mode == "host":
            base = np.array(lengths)
        for k, i in enumerate(affected):
            yield dict(
                kind="ablation",
                name=m.actuator(i).name,
                mode=mode,
                active=active[i],
                max_length_change_mm=1000
                * max(abs(np.array(lengths)[:, k] - base[:, k])),
                right_ri2_gap_mm=min(gap),
            )


if __name__ == "__main__":
    for r in check(*map(Path, sys.argv[1:3])):
        print(json.dumps(r), flush=True)
