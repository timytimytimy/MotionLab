"""Rebuild recorded poses. Project each arm bone onto the shaft normal plane."""

import csv
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull
from upper_contact import AC, SC, Exact, build, save, sweep
from upper_reach import JOINTS, endpoints


def gap(v):
    if abs(v[:, 2]).max() >= 1.1:
        raise ValueError("outside shaft")
    h = ConvexHull(v[:, :2])
    if h.equations[:, 2].max() <= 0:
        return -0.0145
    a = v[h.vertices, :2]
    b = np.roll(a, 1, axis=0) - a
    t = np.clip(-(a * b).sum(1) / (b * b).sum(1), 0, 1)
    return np.linalg.norm(a + t[:, None] * b, axis=1).min() - 0.0145


def replay(folder, records, *, span=0.78):
    ex = build(folder)
    link = Exact(folder)
    d = mj.MjData(ex.m)
    src = mj.MjData(link.m)
    m = ex.m
    for deg in (0, 30, 60, 90):
        link.forward(src, {"shoulder_elv_" + s: np.deg2rad(deg) for s in "rl"})
        q = {k + "_" + s: src.joint(k + "_" + s).qpos[0] for s in "rl" for k in SC + AC}
        for n in ex.names:
            if n.startswith(("mcp", "pm", "md")) and "flexion" in n:
                q[n] = 0.6
            if n.startswith("cmc_flexion"):
                q[n] = 0.7
        for level in (2, 4):
            rows = [
                r
                for r in records
                if int(r["chart_deg"]) == deg and int(r["level"]) == level
            ]
            if (
                len(rows) != 2
                or {r["side"] for r in rows} != {"l", "r"}
                or len({r["shift_mm"] for r in rows}) != 1
            ):
                raise ValueError("grid")
            pose = q | {
                j + "_" + r["side"]: np.deg2rad(float(r[j]))
                for r in rows
                for j in JOINTS
            }
            B = ex.forward(d, pose)
            a = next(
                x
                for x in sweep(ex, d, B, deg)
                if x["face"] == "back" and x["level"] == level
            )
            R = d.body("torso").xmat.reshape(3, 3)
            center = (
                np.array([a["x_mm"] - float(rows[0]["shift_mm"]), a["height_mm"], 0])
                / 1000
            )
            base = d.body("torso").xpos + R @ center
            for r in rows:
                s = r["side"]
                expected = np.array(
                    [
                        [0, 0, (1 if s == "r" else -1) * z]
                        for z in [span / 2 + 0.09, span / 2 - 0.09]
                    ]
                )
                err = (
                    np.linalg.norm(
                        (endpoints(d, s) - base) @ R - expected, axis=1
                    ).max()
                    * 1000
                )
                np.testing.assert_allclose(err, float(r["err_mm"]), atol=2e-5)
                results = {}
                for i in np.flatnonzero(m.geom_type == mj.mjtGeom.mjGEOM_MESH):
                    name = m.body(m.geom_bodyid[i]).name
                    if not name.endswith("_" + s) or name[:-2] in (
                        "femur",
                        "tibia",
                        "talus",
                        "calcn",
                        "toes",
                        "patella",
                    ):
                        continue
                    k = m.geom_dataid[i]
                    start = m.mesh_vertadr[k]
                    v = m.mesh_vert[start : start + m.mesh_vertnum[k]].astype(float)
                    v = (v @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i] - base) @ R
                    results[name] = (
                        1000 * gap(v),
                        1000 * (np.linalg.norm(v[:, :2], axis=1).min() - 0.0145),
                    )
                if len(results) != 32:
                    raise ValueError("missing meshes")
                blade = results.pop("scapula_" + s)
                worst = min(results, key=results.get)
                yield {
                    "chart_deg": deg,
                    "level": level,
                    "side": s,
                    "err_mm": err,
                    "blade_gap_mm": blade[0],
                    "other": worst,
                    "hull_gap_mm": results[worst][0],
                    "min_vertex_mm": min(t[1] for t in results.values()),
                }


if __name__ == "__main__":
    out = Path(sys.argv[2])
    mode = sys.argv[3]
    if mode not in ("reset", "continuation", "joint", "tangent"):
        raise ValueError(mode)
    with (out / (mode + ".csv")).open() as f:
        records = list(csv.DictReader(f))
    save(out, mode + "_replay", list(replay(Path(sys.argv[1]), records)))
