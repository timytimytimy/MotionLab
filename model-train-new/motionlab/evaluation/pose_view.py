"""Self-contained local 3D review. Only reads native FK and the audited metrics."""

from base64 import b64encode
import hashlib
import json
from pathlib import Path

import numpy as np

from motionlab.body.physics import mj

TEMPLATE = Path(__file__).with_name("viewer")


def encoded(a):
    return b64encode(a.tobytes()).decode("ascii")


def geometry(m, library):
    """Reuse identical mesh buffers, preserving each body's native geometry transforms."""
    bones = []
    for i in np.flatnonzero(m.geom_type == mj.mjtGeom.mjGEOM_MESH):
        if not m.geom_rgba[i, 3]:
            continue
        j = m.geom_dataid[i]
        v = m.mesh_vertadr[j]
        f = m.mesh_faceadr[j]
        xyz = m.mesh_vert[v : v + m.mesh_vertnum[j]].astype("<f4")
        tri = m.mesh_face[f : f + m.mesh_facenum[j]].astype("<u4")
        key = hashlib.sha256(xyz.tobytes() + tri.tobytes()).hexdigest()
        if key not in library:
            library[key] = [encoded(xyz), encoded(tri)]
        bones.append([int(m.geom_bodyid[i]), key, *m.geom_pos[i], *m.geom_quat[i]])
    return bones


def subject(m, case, data, library):
    frames = np.arange(0, len(data["qpos"]), 5)  # native 500 Hz -> playback 100 Hz
    d = mj.MjData(m)
    fk = np.empty((len(frames), m.nbody, 7), dtype="<f4")
    for i, k in enumerate(frames):
        d.qpos[:] = data["qpos"][k]
        mj.mj_kinematics(m, d)
        fk[i, :, :3] = d.xpos
        fk[i, :, 3:] = d.xquat[:, [1, 2, 3, 0]]
    chart = np.array(
        [
            data[name][frames]
            if data[name].ndim == 1
            else data[name][frames].mean(axis=1)
            for name in (
                "depth_mm",
                "knee_angle_deg",
                "hip_flexion_deg",
                "ankle_angle_deg",
                "lumbar_relative_deg" if "lumbar_relative_deg" in data else "lumbar_deg",
            )
        ]
    )
    return dict(
        **case,
        bodies=[m.body(i).name for i in range(m.nbody)],
        bones=geometry(m, library),
        poses=encoded(fk),
        metrics=chart.round(3).tolist(),
        duration=data["time_s"][-1],
        bottom=[int(i) for i in np.flatnonzero(data["web_phase"] == 1)[[0, -1]]],
        finish=len(data["web_phase"]) - 1,
    )


def page(cases, library, three):
    three = Path(three)
    src = three / "build"
    imports = {}
    for module, file in (
        ("three-core", "three.core.min.js"),
        ("three", "three.module.min.js"),
    ):
        code = (src / file).read_text().replace("./three.core.min.js", "three-core")
        imports[module] = (
            "data:text/javascript;base64," + b64encode(code.encode()).decode()
        )
    payload = json.dumps(
        dict(cases=cases, library=library),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    return (
        (TEMPLATE / "review.html")
        .read_text()
        .replace("/*LICENSE*/", (three / "LICENSE").read_text())
        .replace("/*IMPORTS*/", json.dumps({"imports": imports}))
        .replace("/*VIEWER*/", (TEMPLATE / "review.js").read_text())
        .replace("/*DATA*/", payload)
    ).encode("utf8")
