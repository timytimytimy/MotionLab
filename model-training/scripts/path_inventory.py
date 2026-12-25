"""One record per actuator. Inspect compiled transmission, OpenSim and a second export separately."""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from mechanics import build, independent, project, setup
from paired_mechanics import FILES, alias, digest, key

DNS = "921de6b48ba6c8afd9eb16088bce0e35588ebb1953d5b1f5bd9a082670193759"


def refs(folder):
    result = {}
    for group, (file, sha) in FILES.items():
        path = folder / file
        if digest(path) != sha:
            raise ValueError(path)
        root = ET.parse(path)
        shapes = {
            x.get("name"): x.tag
            for x in root.iter()
            if x.tag in ("WrapSphere", "WrapCylinder", "WrapEllipsoid", "WrapTorus")
        }
        for a in root.iter():
            if a.find("optimal_fiber_length") is None or a.get("name") == "default":
                continue
            pts = []
            for x in a.iter():
                if not x.tag.endswith("PathPoint"):
                    continue
                parent = (
                    x.findtext("socket_parent_frame") or x.findtext("body")
                ).split("/")[-1]
                coords = sorted(
                    set(
                        (v.text or "").strip().split("/")[-1]
                        for v in x.iter()
                        if v.tag.endswith("coordinate")
                    )
                )
                pts.append(
                    [
                        x.tag,
                        parent,
                        coords,
                        np.fromstring(x.findtext("location", ""), sep=" ").tolist(),
                    ]
                )
            wraps = [
                (v.findtext("wrap_object").strip(), v.findtext("range", "").strip())
                for v in a.iter("PathWrap")
            ]
            n = key(a.get("name"))
            if n in result:
                raise ValueError(n)
            result[n] = dict(
                group=group,
                name=a.get("name"),
                points=pts,
                wraps=[[obj, shapes.get(obj, "unknown"), r] for obj, r in wraps],
            )
    return result


def topology(m, i):
    if m.actuator_trntype[i] != mj.mjtTrn.mjTRN_TENDON:
        raise ValueError(i)
    t = m.actuator_trnid[i, 0]
    points = []
    wraps = []
    for j in range(m.tendon_adr[t], m.tendon_adr[t] + m.tendon_num[t]):
        el = m.wrap_objid[j]
        kind = m.wrap_type[j]
        if kind == mj.mjtWrap.mjWRAP_SITE:
            b = m.site_bodyid[el]
            points.append([m.site(el).name, m.body(b).name, m.site_pos[el].tolist()])
        elif kind in (mj.mjtWrap.mjWRAP_CYLINDER, mj.mjtWrap.mjWRAP_SPHERE):
            side = int(m.wrap_prm[j])
            wraps.append(
                [
                    len(points) - 1,
                    m.geom(el).name,
                    m.body(m.geom_bodyid[el]).name,
                    "sphere" if kind == mj.mjtWrap.mjWRAP_SPHERE else "cylinder",
                    m.site(side).name if side >= 0 else None,
                    float(m.geom_size[el, 0]),
                ]
            )
        else:
            raise ValueError(kind)
    if len(points) < 2 or any(not 0 <= v[0] < len(points) - 1 for v in wraps):
        raise ValueError(i)
    return points, wraps


def scan(m):
    # Independent sweeps start from a common interior pose. Track actual routing, not just declarations.
    d, B = setup(m, 1)
    q = d.qpos.copy()
    t = m.actuator_trnid[:, 0]
    counts = np.zeros(m.nu, int)
    switches = np.zeros(m.nu, int)
    lo = np.full(m.nu, np.inf)
    hi = np.zeros(m.nu)
    peak = np.zeros(m.nu)
    axes = [""] * m.nu
    # Each compiled wrap is checked against its neighboring fixed sites.
    segments = []
    for i in range(m.nu):
        pts, ws = topology(m, i)
        for k, g, _, shape, _, radius in ws:
            segments.append(
                (
                    i,
                    m.geom(g).id,
                    m.site(pts[k][0]).id,
                    m.site(pts[k + 1][0]).id,
                    shape == "sphere",
                    radius,
                )
            )
    owner, gid, start, end, sphere, radius = map(np.asarray, zip(*segments))
    clearance = np.full(len(owner), np.inf)
    samples = 0
    for j in independent(m):
        d.qpos[:] = q
        last = None
        prev = None
        for x in np.linspace(*m.jnt_range[j], 21):
            d.joint(m.joint(j).name).qpos[0] = x
            project(m, d)
            lengths = d.actuator_length.copy()
            if np.any(~np.isfinite(lengths)) or min(lengths) <= 0:
                raise ValueError(j)
            for idx in (start, end):
                delta = d.site_xpos[idx] - d.geom_xpos[gid]
                uvw = np.einsum("ij,ijk->ik", delta, d.geom_xmat[gid].reshape(-1, 3, 3))
                uvw[~sphere, 2] = 0
                clearance = np.minimum(clearance, np.linalg.norm(uvw, axis=1) - radius)
            active = d.ten_wrapnum[t].copy()
            if last is not None:
                switches += active != last
                delta = abs(lengths - prev)
                for k in np.flatnonzero(delta > peak):
                    axes[k] = m.joint(j).name
                peak = np.maximum(peak, delta)
            last = active
            prev = lengths
            lo = np.minimum(lo, lengths)
            hi = np.maximum(hi, lengths)
            counts = np.maximum(counts, active)
            samples += 1
    return [
        dict(
            clearances=clearance[owner == i].tolist(),
            samples=samples,
            lo=lo[i],
            hi=hi[i],
            max_nodes=int(counts[i]),
            switches=int(switches[i]),
            step=peak[i],
            axis=axes[i],
        )
        for i in range(m.nu)
    ]


def inventory(folder):
    ref = refs(folder)
    path = folder / "M416.dnmodel"
    if digest(path) != DNS:
        raise ValueError(path)
    dn = json.loads(path.read_text())
    other = {x["name"]: x for x in dn["muscles"]}
    m = build(False)
    if set(other) != {m.actuator(i).name for i in range(m.nu)}:
        raise ValueError("coverage")
    probe = scan(m)
    for i in range(m.nu):
        name = m.actuator(i).name
        pts, ws = topology(m, i)
        a = ref.get(alias(name))
        dnrow = other[name]
        owners = [dn["bodies"][v["body"]]["name"] for v in dnrow["path"]]
        bones = [v[1] for v in pts]
        flags = []
        if "Abdomen" in bones:
            flags.append("abdomen")
        local = []
        if a:
            src = [v[1] for v in a["points"]]
            if a["group"] == "arm":
                side = "_l" if name.endswith("_left") else "_r"
                src = ["thorax" if n == "ground" else n + side for n in src]
            for j in [0, -1] + (
                list(range(1, len(src) - 1)) if len(src) == len(bones) else []
            ):
                refpoint = a["points"][j]
                if (
                    src[j] == bones[j]
                    and refpoint[0] == "PathPoint"
                    and len(refpoint[-1]) == 3
                ):
                    mirror = [1, 1, -1 if name.endswith("_left") else 1]
                    local.append(
                        [
                            j,
                            float(
                                np.linalg.norm(
                                    np.multiply(refpoint[-1], mirror) - pts[j][-1]
                                )
                            ),
                        ]
                    )
            if len(src) != len(bones):
                flags.append("count")
            if src[0] != bones[0] or src[-1] != bones[-1]:
                flags.append("ends")
            if src[1:-1] != bones[1:-1]:
                flags.append("via")
            if len(ws) != len(a["wraps"]):
                flags.append("wrap-count")
            if any(v[0] == "MovingPathPoint" for v in a["points"]):
                flags.append("moving")
            if any(v[0] == "ConditionalPathPoint" for v in a["points"]):
                flags.append("conditional")
        else:
            flags.append("no-osim")
        if owners != bones:
            flags.append("dn-chain")
        if len(dnrow["wrap"]) != len(ws):
            flags.append("dn-wrap")
        if probe[i]["max_nodes"] == len(pts) and ws:
            flags.append("no-engagement-observed")
        dn_delta = (
            None
            if owners != bones
            else max(
                np.linalg.norm(np.array(k["off"]) - v[-1])
                for k, v in zip(dnrow["path"], pts)
            )
        )
        yield dict(
            name=name,
            dn_delta=dn_delta,
            local=local,
            points=pts,
            wraps=ws,
            parents={b: m.body(m.body(b).parentid[0]).name for b in sorted(set(bones))},
            flags=flags,
            ref=a,
            dn_owners=owners,
            dn_wrap=len(dnrow["wrap"]),
            scan=probe[i],
        )


if __name__ == "__main__":
    for r in inventory(Path(sys.argv[1])):
        print(json.dumps(r, allow_nan=False))
