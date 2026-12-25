"""Paired right-hand geometry audit. No integration or control."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from body_cpu import HAND, digest, fixture, project
from dn_case import load
from native_report import save
from path_inventory import topology

MAP = {
    "OP": ["OPP"],
    "RI2": ["1stDI_MC1", "1stDI_MC2"],
    "UI_UB2": ["1stPI"],
    "RI3": ["2ndDI"],
    "UI_UB3": ["3rdDI"],
    "RI4": ["2ndPI"],
    "UI_UB4": ["4thDI"],
    "RI5": ["3rdPI"],
    "UI_UB5": ["ADM"],
    **{"LU_RB" + str(k): ["LUM" + v] for k, v in enumerate("IMRL", 2)},
}


def donor(folder):
    for p, h in {
        **HAND,
        "ms-muscle.xml": "cbebbef44e5c910b42c9b6f76dfb3d0d1036efcf039ca859c0a918dce7944e8b",
    }.items():
        if digest(folder / p) != h:
            raise ValueError(p)
    root = ET.fromstring(
        '<mujoco><compiler angle="radian"/><worldbody/><tendon/></mujoco>'
    )
    arm = ET.parse(folder / "ms-hand.xml").find("body")
    root.find("worldbody").append(arm)
    for b in arm.iter("body"):
        b.attrib.pop("childclass", None)
        for node in list(b):
            if node.tag == "inertial" or (
                node.tag == "geom" and node.get("name") != "_5thmcp_r"
            ):
                b.remove(node)
            else:
                node.attrib.pop("class", None)
        ET.SubElement(b, "inertial", pos="0 0 0", mass="1", diaginertia="1 1 1")
    tendons = ET.parse(folder / "ms-tendon.xml")
    acts = ET.parse(folder / "ms-muscle.xml")
    force = {}
    for names in MAP.values():
        for name in names:
            a = acts.find(f".//general[@name='{name}']")
            force[name] = float(a.get("gainprm").split()[2])
            root.find("tendon").append(
                tendons.find(f".//spatial[@name='{a.get('tendon')}']")
            )
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode")), force


def connection(name):
    if name == "OP":
        return [
            (n, n) for n in ("cmc_flexion", "cmc_abduction", "mp_flexion", "ip_flexion")
        ]
    n = name[-1]
    return [
        (kind + n + "_" + action, n + kind + "_" + action)
        for kind, action in [
            ("mcp", "flexion"),
            ("mcp", "abduction"),
            ("pm", "flexion"),
            ("md", "flexion"),
        ]
    ]


def axes(m, d, ref, e):
    mapped = {}
    for n in MAP:
        for host, src in connection(n):
            i, j = m.joint(host + "_r").id, ref.joint(src).id
            dot = (d.xaxis[i] @ d.body("capitate_r").xmat.reshape(3, 3)) @ (
                e.xaxis[j] @ e.body("capitate").xmat.reshape(3, 3)
            )
            sign = np.sign(dot)
            a, b = m.jnt_range[i]
            c, f = sorted(sign * ref.jnt_range[j])
            if abs(dot) < 0.5 or max(a, c) >= min(b, f):
                raise ValueError((n, host, dot))
            mapped[host] = (
                i,
                j,
                sign,
                max(a, c),
                min(b, f),
                np.degrees(np.arccos(min(1, abs(dot)))),
            )
    return mapped


def arms(m, d, ts, ids):
    if d.ten_J.size != m.ntendon * m.nv:
        A = np.zeros((m.ntendon, m.nv))
        mj.mju_sparse2dense(A, d.ten_J, m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind)
    else:
        A = d.ten_J.reshape(m.ntendon, m.nv)
    return -A[np.ix_(ts, m.jnt_dofadr[ids])] * 1000


def check(m, d, ts, ids, eps):
    jac = arms(m, d, ts, ids)
    fd = []
    for i in ids:
        p = m.jnt_qposadr[i]
        q = d.qpos[p]
        lo, hi = np.clip([q - eps, q + eps], *m.jnt_range[i])
        if hi <= lo:
            raise ValueError(m.joint(i).name)
        d.qpos[p] = lo
        mj.mj_forward(m, d)
        v = d.ten_length[ts].copy()
        d.qpos[p] = hi
        mj.mj_forward(m, d)
        fd.append(1000 * (v - d.ten_length[ts]) / (hi - lo))
        d.qpos[p] = q
    mj.mj_forward(m, d)
    return float(np.max(np.abs(jac - np.array(fd).T)))


def split_model(ref):
    """Two unloaded native tendons, no changes to any actuator."""
    spec = fixture()
    for head in MAP["RI2"]:
        tendon = spec.add_tendon(name=head)
        for k in (1, 2, 3):
            site = ref.site(f"{head}-P{k}")
            owner = ref.body(site.bodyid[0]).name
            spec.body(owner + "_r").add_site(name=site.name, pos=site.pos)
            tendon.wrap_site(site.name)
    return spec.compile()


def frame(d, name, suffix):
    c = d.body("capitate" + suffix)
    b = d.body(name + suffix)
    return c.xmat.reshape(3, 3).T @ np.column_stack(
        (b.xmat.reshape(3, 3), b.xpos - c.xpos)
    )


def audit(folder, dest):
    ref, force = donor(folder)
    m = split_model(ref)
    raw = load(folder)[0]
    dn = {r["name"]: r for r in raw["muscles"]}
    d, e = mj.MjData(m), mj.MjData(ref)
    project(m, d)
    mj.mj_forward(m, d)
    mj.mj_forward(ref, e)
    for bone in ("firstmc", "secondmc", "2proxph"):
        np.testing.assert_allclose(
            frame(d, bone, "_r"), frame(e, bone, ""), atol=1e-10, rtol=0
        )
    mapped = axes(m, d, ref, e)
    host_ids, J, S, *_ = map(list, zip(*mapped.values()))
    ts = [m.actuator_trnid[m.actuator(k).id, 0] for k in MAP]
    names = list(force)
    us = [ref.tendon(k + "_tendon").id for k in names]
    W = np.array(
        [[force[k] if k in group else 0 for k in names] for group in MAP.values()]
    )
    F = W.sum(axis=1)
    config = []
    for n, f in zip(MAP, F):
        pts, _ = topology(m, m.actuator(n).id)
        ends = []
        for key in MAP[n]:
            u = ref.tendon(key + "_tendon").id
            ends.append(
                ref.body(
                    ref.site_bodyid[
                        ref.wrap_objid[ref.tendon_adr[u] + ref.tendon_num[u] - 1]
                    ]
                ).name
            )
        config.append(
            dict(
                channel=n,
                proxy="+".join(MAP[n]),
                end=pts[-1][1],
                proxy_end="+".join(ends),
                dn_N=dn[n]["max_isometric_force"],
                proxy_N=f,
            )
        )
    checks = []
    for n, row in raw["_conversion"]["m0_current_body"]["interossei_override"][
        "muscles"
    ].items():
        fields = row["new"]
        L = d.actuator(n).length[0]
        projection = fields["optimal_fiber_length"] * np.cos(
            fields["pennation_angle_at_optimal"]
        )
        ls = fields["tendon_slack_length"]
        checks.append(
            dict(
                channel=n,
                counterpart=row["arms_counterpart"],
                old_N=row["old"]["max_isometric_force"],
                new_N=fields["max_isometric_force"],
                neutral_mm=L * 1000,
                slack_mm=ls * 1000,
                residual_mm=1000 * (L - projection - 1.033 * ls),
            )
        )
    fd = []
    rng = np.random.default_rng(351)
    A, B = [], []
    split = [m.tendon(key).id for key in MAP["RI2"]]
    heads = [names.index(key) for key in MAP["RI2"]]
    parts = []
    import copy

    shifted = copy.copy(m)
    temp = mj.MjData(shifted)
    shifts = {}
    for joint, (i, j, *_) in mapped.items():
        R = d.body("capitate_r").xmat.reshape(3, 3)
        delta = (e.xanchor[j] - e.body("capitate").xpos) @ e.body(
            "capitate"
        ).xmat.reshape(3, 3) - (d.xanchor[i] - d.body("capitate_r").xpos) @ R
        shifts[joint] = dict(
            anchor_mm=1000 * np.linalg.norm(delta),
            perp_mm=1000 * np.linalg.norm(np.cross(delta, d.xaxis[i] @ R)),
        )
        if joint == "cmc_flexion":
            shifted.jnt_pos[i] += delta @ R.T @ d.xmat[m.jnt_bodyid[i]].reshape(3, 3)
    for k in range(129):
        if k:
            for i, j, sign, lo, hi, _ in mapped.values():
                q = rng.uniform(lo, hi)
                d.qpos[m.jnt_qposadr[i]] = q
                e.qpos[ref.jnt_qposadr[j]] = sign * q
            mj.mj_forward(m, d)
            mj.mj_forward(ref, e)
        A.append(arms(m, d, ts, host_ids))
        B.append((W @ arms(ref, e, us, J)) * S / F[:, None])
        temp.qpos[:] = d.qpos
        mj.mj_forward(shifted, temp)
        parts.append(
            [
                arms(m, d, split, host_ids),
                arms(ref, e, us, J)[heads] * S,
                arms(shifted, temp, split, host_ids),
            ]
        )
        if k in (0, 32, 64, 96, 128):
            for eps in (1e-6, 5e-7):
                fd.append(
                    dict(
                        pose=k,
                        eps=eps,
                        host_mm=check(m, d, ts + split, host_ids, eps),
                        shifted_mm=check(shifted, temp, split, host_ids, eps),
                        proxy_mm=check(ref, e, us, J, eps),
                    )
                )
    A, B = np.array(A), np.array(B)
    result = []
    for i, n in enumerate(MAP):
        for j, key in enumerate(mapped):
            a, b = A[:, i, j], B[:, i, j]
            result.append(
                dict(
                    channel=n,
                    joint=key,
                    host_mm=a[0],
                    proxy_mm=b[0],
                    peak_host_mm=max(abs(a)),
                    peak_proxy_mm=max(abs(b)),
                    peak_delta_Nm=max(abs(a - b)) * F[i] / 1000,
                )
            )
    dest.mkdir(exist_ok=True, parents=True)
    parts = np.array(parts)
    rows = []
    for i, key in enumerate(MAP["RI2"]):
        for j, joint in enumerate(mapped):
            a, b, shifted_arm = parts[:, :, i, j].T
            rows.append(
                dict(
                    head=key,
                    joint=joint,
                    scale_N=force[key],
                    peak_host_Nm=max(abs(a)) * force[key] / 1000,
                    peak_delta_mm=max(abs(a - b)),
                    shifted_delta_mm=max(abs(shifted_arm - b)),
                )
            )
    save(dest, "heads", rows)
    save(dest, "intrinsic", config)
    save(dest, "override", checks)
    save(dest, "arms", result)
    save(dest, "fd", fd)
    save(
        dest,
        "axes",
        [
            dict(joint=k, sign=s, lo_rad=low, hi_rad=h, angle_deg=a, **shifts[k])
            for k, (_, _, s, low, h, a) in mapped.items()
        ],
    )


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
