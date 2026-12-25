"""Simultaneous bilateral pregrasp and scapular clearance. No muscle or force objective."""

import csv
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull
from upper_contact import AC, SC, Exact, build, meshes, save, sweep
from upper_reach import JOINTS, endpoints


def closest(v):
    h = ConvexHull(v[:, :2])
    if h.equations[:, 2].max() <= 0:
        raise ValueError("axis inside blade")
    a = v[h.vertices]
    b = np.roll(a, 1, axis=0) - a
    t = np.clip(-(a[:, :2] * b[:, :2]).sum(1) / (b[:, :2] ** 2).sum(1), 0, 1)
    points = a + t[:, None] * b
    return points[np.argmin(np.linalg.norm(points[:, :2], axis=1))]


def optimize(ex, d, q, rows, a, tangent, *, domain=None, span=0.78):
    m = ex.m
    R = d.body("torso").xmat.reshape(3, 3).copy()
    base = d.body("torso").xpos.copy()
    names = [j + "_" + s for s in "rl" for j in JOINTS]
    idx = [ex.names.index(n) for n in names]
    start = {j + "_" + r["side"]: np.deg2rad(float(r[j])) for r in rows for j in JOINTS}
    ranges = ex.source_ranges if domain is None else domain
    bounds = np.array([ranges[n] for n in names] + [[0, np.inf]])
    x0 = np.r_[[start[n] for n in names], float(rows[0]["shift_mm"]) / 1000].clip(
        *bounds.T
    )

    def eval_at(x):
        if np.array_equal(x, eval_at.last):
            return eval_at.result
        B = ex.forward(d, q | dict(zip(names, x[:-1], strict=True)))[:, idx]
        origin = base + R @ [a["x_mm"] / 1000 - x[-1], a["height_mm"] / 1000, 0]

        def deriv(p, name):
            J = np.zeros((3, m.nv))
            mj.mj_jac(m, d, J, None, p, m.body(name).id)
            return np.column_stack((R.T @ J @ B, [1, 0, 0]))

        residual = []
        jac = []
        blades = {
            b: v for b, _, v in meshes(m, d, origin, R) if b.startswith("scapula_")
        }
        for s, sign in zip("rl", [1, -1], strict=True):
            pts = endpoints(d, s)
            for i, z in enumerate([span / 2 + 0.09, span / 2 - 0.09]):
                count = 3 - i
                residual.extend(((pts[i] - origin) @ R - [0, 0, z * sign])[:count])
                jac.extend(deriv(pts[i], "capitate_" + s)[:count])
        for s in "rl":
            name = "scapula_" + s
            p = closest(blades[name])
            n = np.linalg.norm(p[:2])
            residual.append(n - 0.0145)
            jac.append(p[:2] @ deriv(origin + R @ p, name)[:2] / n)
        eval_at.last = x.copy()
        eval_at.result = np.array(residual), np.array(jac)
        return eval_at.result

    eval_at.last = None

    def constraint(sl, kind):
        return {
            "type": kind,
            "fun": lambda x: eval_at(x)[0][sl],
            "jac": lambda x: eval_at(x)[1][sl],
        }

    ans = minimize(
        lambda x: 0.5 * ((x - x0) @ (x - x0)),
        x0,
        jac=lambda x: x - x0,
        bounds=bounds,
        method="SLSQP",
        constraints=[
            constraint(slice(10), "eq"),
            constraint(slice(10, None), "eq" if tangent else "ineq"),
        ],
        options={"ftol": 1e-12, "maxiter": 80},
    )
    residual, _ = eval_at(ans.x)
    # Serialize the outward coordinate to integer micrometres, then remeasure both hands.
    shift = np.ceil(ans.x[-1] * 1e6) / 1000
    for i, s in enumerate("rl"):
        sign = 1 if s == "r" else -1
        target = np.array(
            [
                [(a["x_mm"] - shift) / 1000, a["height_mm"] / 1000, z * sign]
                for z in [span / 2 + 0.09, span / 2 - 0.09]
            ]
        )
        err = np.linalg.norm((endpoints(d, s) - base) @ R - target, axis=1).max() * 1000
        yield dict(
            chart_deg=a["elevation_deg"],
            level=a["level"],
            side=s,
            shift_mm=shift,
            err_mm=err,
            success=int(ans.success),
            status=ans.status,
            iterations=ans.nit,
            raw_gap_mm=residual[10 + i] * 1000,
            **{j: np.rad2deg(ans.x[names.index(j + "_" + s)]) for j in JOINTS},
        )


def run(folder, records, tangent, *, domain=None, span=0.78):
    ex = build(folder)
    link = Exact(folder)
    d = mj.MjData(ex.m)
    src = mj.MjData(link.m)
    for deg in (0, 30, 60, 90):
        link.forward(src, {"shoulder_elv_" + s: np.deg2rad(deg) for s in "rl"})
        q = {k + "_" + s: src.joint(k + "_" + s).qpos[0] for s in "rl" for k in SC + AC}
        for n in ex.names:
            if n.startswith(("mcp", "pm", "md")) and "flexion" in n:
                q[n] = 0.6
            if n.startswith("cmc_flexion"):
                q[n] = 0.7
        B = ex.forward(d, q)
        for a in list(sweep(ex, d, B, deg)):
            if a["face"] != "back" or a["level"] not in (2, 4):
                continue
            rows = [
                r
                for r in records
                if int(r["chart_deg"]) == deg and int(r["level"]) == a["level"]
            ]
            if len(rows) != 2 or {r["side"] for r in rows} != {"r", "l"}:
                raise ValueError("grid")
            yield from optimize(ex, d, q, rows, a, tangent, domain=domain, span=span)


if __name__ == "__main__":
    out = Path(sys.argv[2])
    with (out / "continuation.csv").open() as f:
        records = list(csv.DictReader(f))
    mode = sys.argv[3]
    if mode not in ("joint", "tangent"):
        raise ValueError(mode)
    save(out, mode, list(run(Path(sys.argv[1]), records, mode == "tangent")))
