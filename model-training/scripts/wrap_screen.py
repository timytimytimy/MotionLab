"""Paired direction sensitivity on all tendons. Direction-free is a diagnostic only."""

import copy
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from joint_audit import limits, random_pose
from joint_source import model
from native_report import save
from path_inventory import topology


def inventory(m):
    records = []
    for i in range(m.nu):
        pts, ws = topology(m, i)
        t = m.actuator_trnid[i, 0]
        if len(set(w[0] for w in ws)) != len(ws):
            raise ValueError("multi-object segment")
        for k, (j, g, owner, kind, side, r) in enumerate(ws):
            idx = m.tendon_adr[t] + j + 1 + k
            geom = m.geom(g).id
            if m.wrap_objid[idx] != geom:
                raise ValueError("index")
            records.append(
                (i, j, idx, geom, m.site(pts[j][0]).id, m.site(pts[j + 1][0]).id)
            )
    return np.array(records).T


def compare(folder, N=1024):
    m = model(folder)
    ids, js, indices, geom, a, b = inventory(m)
    u = copy.copy(m)
    u.wrap_prm[indices] = -1
    if np.shares_memory(m.wrap_prm, u.wrap_prm):
        raise ValueError("alias")
    d, e = mj.MjData(m), mj.MjData(u)
    dom, _ = limits(m, folder)
    rng = np.random.default_rng(26)
    radius = m.geom_size[geom, 0]
    cyl = m.geom_type[geom] == mj.mjtGeom.mjGEOM_CYLINDER
    z = m.geom_size[geom, 1]
    direct = []
    delta = []
    same = []
    inside = []
    cap = []
    for _ in range(N):
        random_pose(m, d, dom, rng)
        e.qpos[:] = d.qpos
        mj.mj_forward(u, e)
        V = (d.site_xpos[np.stack((a, b), 1)] - d.geom_xpos[geom, None]) @ d.geom_xmat[
            geom
        ].reshape(-1, 3, 3)
        cap.append(cyl & (abs(V[:, :, 2]).max(1) > z))
        V[cyl, :, 2] = 0
        inside.append(np.linalg.norm(V, axis=2).min(1) < radius)
        direct.append(d.actuator_length.copy())
        delta.append(d.actuator_length - e.actuator_length)
        t = m.actuator_trnid[:, 0]
        same.append(d.ten_wrapnum[t] == e.ten_wrapnum[t])
    direct, delta, same, inside, cap = map(
        np.asarray, (direct, delta, same, inside, cap)
    )
    for k, i in enumerate(ids):
        yield (
            "objects",
            dict(
                name=m.actuator(i).name,
                segment=js[k],
                geom=m.geom(geom[k]).name,
                kind="cylinder" if cyl[k] else "sphere",
                side=int(m.wrap_prm[indices[k]] >= 0),
                inside=int(inside[:, k].sum()),
                axial_out=int(cap[:, k].sum()),
            ),
        )
    for i in range(m.nu):
        bad = inside[:, ids == i].any(1)
        diff = delta[:, i]
        j = np.argmax(abs(diff))
        yield (
            "tendons",
            dict(
                name=m.actuator(i).name,
                n=sum(ids == i),
                poses=N,
                inside=sum(bad),
                max_mm=1000 * diff[j],
                sample=j,
                original_mm=1000 * direct[j, i],
                equal_count=int(same[j, i]),
                external_max_mm=1000 * max(abs(diff[~bad]), default=None)
                if not bad.all()
                else None,
                same_max_mm=1000 * max(abs(diff[same[:, i]]), default=0),
            ),
        )


if __name__ == "__main__":
    dst = Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    data = list(compare(Path(sys.argv[1])))
    for key in ("objects", "tendons"):
        save(dst, key, [v for k, v in data if k == key])
