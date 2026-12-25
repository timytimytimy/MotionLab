"""Paired source attachment, inertial and mesh checks. Do not edit installed assets."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from body_cpu import SOURCE
from dn_case import load
from joint_audit import limits, random_pose
from joint_source import armature, digest, host, local, model, transform
from lumbar_chart import CH, restore_chart
from mechanics import project
from native_report import save
from scipy.spatial.transform import Rotation
from side_check import correct
from trunk_frames import variant

HASHES = {
    "myoTorso_assets.xml": "e810a1f690db5ffbea5c5715f30eaf718d1114549458df39ff44e7db48509685",
    "myoTorso_body.xml": "d8dc0379a995cb513a231bbb341621a463dbb858363919920866e2e4ddf6ce0c",
    "r_pelvis.stl": "6eb7bbe904ce85566fc6afcde0935eda11ae12da341965616c7c798c9b2d7ee4",
    "l_pelvis.stl": "6998661b30f05288f018ca3e4934ae45560b1fd62f638f339fcf4881aa16c1a4",
    "sacrum.stl": "927ddbb64e811b2b03ad64eddb570cd40c0493f5b8cd5213d8d15a4502bfde10",
}


def sources(folder, old):
    for n, h in HASHES.items():
        if (
            digest(old / n) != h
            or n.endswith(".stl")
            and digest(SOURCE.parents[1] / "meshes" / n) != h
        ):
            raise ValueError(n)
    if digest(folder / "ch9.osim") != CH:
        raise ValueError("donor")
    tree = ET.parse(old / "myoTorso_body.xml")
    bodies = [tree.find(f".//body[@name='{n}']") for n in ("pelvis", "sacrum")]
    xyz = [np.fromstring(b.get("pos"), sep=" ") for b in bodies]
    os.Logger.setLevelString("error")
    o = os.Model(str(folder / "ch9.osim"))
    s = o.initSystem()
    o.realizePosition(s)

    def offset(o, s):
        return local(
            *[transform(o.getBodySet().get(n), s) for n in ("pelvis", "sacrum")]
        )[0]

    shift = offset(o, s)
    np.testing.assert_allclose(shift, [0, xyz[1][2] - xyz[0][2], 0], atol=1e-10)
    r, t = armature(folder, "torso")
    r.realizePosition(t)
    return shift, offset(r, t), bodies[0]


def attachments(m, original, shift):
    for child in original.findall("site"):
        n = child.get("name")
        pt = m.site(n)
        if m.body(pt.bodyid[0]).name != "sacrum":
            raise ValueError(n)
        pos = np.fromstring(child.get("pos"), sep=" ")
        same = 1000 * np.linalg.norm(pt.pos - pos)
        adjusted = 1000 * np.linalg.norm(pt.pos + shift - pos)
        yield dict(site=n, unchanged_frame_mm=same, translated_frame_mm=adjusted)


def mass_rows(m, folder):
    raw = load(folder)[0]["bodies"]
    final = {b["name"]: b for b in raw}
    if set(final) != {m.body(i).name for i in range(m.nbody)}:
        raise ValueError("inventory")
    for i in range(m.nbody):
        b = m.body(i)
        ref = final[b.name]
        extra = [a for a in raw if a is not ref and a["name"] == b.name]
        R = Rotation.from_quat(np.roll(b.iquat, -1)).as_matrix()
        tensor = R @ np.diag(b.inertia) @ R.T
        vals = tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
        yield dict(
            name=b.name,
            mass=b.mass[0],
            source_kg=ref["mass"],
            com_error_mm=1000 * np.linalg.norm(b.ipos - ref["com"]),
            inertia_error=np.max(abs(vals - ref["inertia"])),
            extra=len(extra),
            extra_kg=sum(a["mass"] for a in extra),
            extra_trace=sum(sum(a["inertia"][:3]) for a in extra),
        )


def mesh(m, d, g):
    i = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[i] : m.mesh_vertadr[i] + m.mesh_vertnum[i]]
    f = m.mesh_face[m.mesh_faceadr[i] : m.mesh_faceadr[i] + m.mesh_facenum[i]]
    e = np.unique(
        np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [0, 2]]]), axis=1), axis=0
    )
    return (v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[e]


def crossings(m, d, g, h):
    count = 0
    for a, b in mesh(m, d, g):
        length = np.linalg.norm(b - a)
        if length > 0:
            s = mj.mj_rayMesh(m, d, h, a, (b - a) / length)
            count += int(0 < s < length)
    return count


def shifted(folder, shift):
    def edit(spec):
        b = spec.body("sacrum")
        R = (
            Rotation.from_euler("XYZ", b.alt.euler).as_matrix()
            if b.alt.type == mj.mjtOrientation.mjORIENTATION_EULER
            else Rotation.from_quat(np.roll(b.quat, -1)).as_matrix()
        )
        b.pos[:] = R @ shift

    m = variant(folder, spec_hook=edit)
    correct(m)
    restore_chart(m, folder)
    return m


def geometry(m, tag):
    d = mj.MjData(m)
    project(m, d)
    p = local(host(d, "pelvis"), host(d, "sacrum"))[0]
    g = m.geom("sacrum_geom_1").id
    for side in "rl":
        h = m.geom(side + "_pelvis").id
        yield dict(
            mode=tag,
            side=side,
            x_mm=p[0] * 1000,
            y_mm=p[1] * 1000,
            z_mm=p[2] * 1000,
            sac_edges=crossings(m, d, g, h),
            pelvis_edges=crossings(m, d, h, g),
            total_kg=sum(m.body_mass),
            root_kg=sum(m.body_mass[m.body_weldid == m.body("Full Body").id]),
        )


def compare(m, u, folder):
    d, e = mj.MjData(m), mj.MjData(u)
    dom, _ = limits(m, folder)
    rng = np.random.default_rng(3001)
    for k in range(65):
        if k:
            random_pose(m, d, dom, rng)
        else:
            project(m, d)
        e.qpos[:] = d.qpos
        project(u, e)
        delta = e.subtree_com[1] - d.subtree_com[1]
        yield dict(
            sample=k,
            max_length_mm=1000 * max(abs(d.actuator_length - e.actuator_length)),
            com_shift_mm=1000 * np.linalg.norm(delta),
            gravity_error=max(abs(d.qfrc_bias - e.qfrc_bias)),
            hand_shift_mm=1000
            * np.linalg.norm(e.body("capitate_r").xpos - d.body("capitate_r").xpos),
            foot_shift_mm=1000
            * np.linalg.norm(e.body("calcn_r").xpos - d.body("calcn_r").xpos),
        )


def run(folder, old, dst):
    dst.mkdir(exist_ok=True, parents=True)
    shift, other, owner = sources(folder, old)
    m = model(folder)
    save(dst, "mass", list(mass_rows(m, folder)))
    save(dst, "anchors", list(attachments(m, owner, shift)))
    u = shifted(folder, shift)
    np.testing.assert_allclose(m.body_mass, u.body_mass, atol=1e-12)
    save(
        dst,
        "geometry",
        list(geometry(m, "host"))
        + list(geometry(u, "historical"))
        + list(geometry(shifted(folder, other), "rt_translation")),
    )
    save(dst, "shift", list(compare(m, u, folder)))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
