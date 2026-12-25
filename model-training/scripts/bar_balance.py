"""Optimistic static upper-limb test: free hand wrenches, no hidden assistance."""

import sys
from pathlib import Path
import numpy as np
from scipy.linalg import null_space
from upper_common import read, save, JOINTS
from upper_joint import closest, meshes, SC, AC, endpoints
from free_blade import (
    Body,
    Joint,
    wrist,
    Exact,
    install,
    mj,
    arms,
    Bank,
    solve,
    mesh,
    fcl,
)
from radius_routes import RadiusRoutes


def balance(A, lo, hi, t, C, G, w):
    # Gf=w: bar equilibrium. Only self-equilibrated increments may reduce residual.
    f0 = np.linalg.lstsq(G, w, rcond=None)[0]
    if np.linalg.norm(G @ f0 - w) > 1e-8:
        raise ValueError("load")
    N = null_space(G)
    H = C @ N
    P = null_space(H.T, rcond=1e-10)
    force, _, _, cert, _ = solve(P.T @ A, lo, hi, P.T @ (t - C @ f0))
    f = f0 + N @ np.linalg.lstsq(H, t - A @ force - C @ f0, rcond=1e-10)[0]
    e = t - A @ force - C @ f
    if abs(np.linalg.norm(e) - cert) > 1e-6 or np.linalg.norm(G @ f - w) > 1e-7:
        raise ValueError("closure")
    return cert, e, f


def run(folder, lib, source, *, inspect=None, geometry=None, verify=None):
    data = read(source / "poses.csv")
    b = Body(folder, lib, "chart")
    b.fiber_start = "static"
    drive = Joint(folder)
    drive.include_levator = True

    def add(s):
        wrist(s)
        drive.add(s)

    ex = Exact(folder, free_shoulders="chart", probe_hook=add)
    install(ex)
    m = ex.m
    d = mj.MjData(m)
    routes = RadiusRoutes(m, folder / "mob7.osim")
    link = Exact(folder)
    src = mj.MjData(link.m)
    axes = [k + "_" + s for s in "rl" for k in (*SC, *AC, *JOINTS)]
    ix = [ex.names.index(k) for k in axes]
    drive.ids = [m.tendon(n).id for n in drive.forces]
    banks = []
    for s in "rl":
        ids = np.array([i for i, k in enumerate(drive.forces) if k.endswith("_" + s)])
        banks.append((ids, Bank(folder, [list(drive.forces)[i][6:-2] for i in ids])))
    for deg in (0, 30, 60, 90):
        link.forward(src, {"shoulder_elv_" + s: np.deg2rad(deg) for s in "rl"})
        for level in (2, 4):
            rows = [
                r
                for r in data
                if int(r["chart_deg"]) == deg and int(r["level"]) == level
            ]
            if len(rows) != 2:
                raise ValueError("grid")
            if any(not int(r["success"]) or float(r["err_mm"]) > 0.001 for r in rows):
                continue
            q = {
                k + "_" + s: src.joint(k + "_" + s).qpos[0]
                for s in "rl"
                for k in SC + AC
            }
            for n in ex.names:
                if n.startswith(("mcp", "pm", "md")) and "flexion" in n:
                    q[n] = 0.6
                if n.startswith("cmc_flexion"):
                    q[n] = 0.7
            q.update(
                {
                    k + "_" + r["side"]: np.deg2rad(float(r[k]))
                    for r in rows
                    for k in JOINTS
                }
            )
            B = ex.forward(d, q)
            routes.apply(m, d)
            A = np.vstack([arms(m, d, B)[b.ids], drive.matrix(m, d) @ B]).T[ix]
            t = (B.T @ (d.qfrc_bias - d.qfrc_passive))[ix]
            limits = []
            for u in (0.0, 1.0):
                F = np.empty(438)
                F[:416] = b.equilibrate(d.actuator_length[b.ids], np.full(416, u))[1]
                for ids, bank in banks:
                    F[416 + ids] = bank.forces(
                        d.ten_length[drive.ids][ids], max(0.01, u)
                    )[:, 0]
                limits.append(F)
            lo, hi = limits
            if (hi < lo - 1e-6).any():
                raise ValueError("force")
            R = d.body("torso").xmat.reshape(3, 3)
            hands = [endpoints(d, s).mean(0) for s in "rl"]
            center = np.mean(hands, axis=0)
            if geometry is not None:
                yield from geometry(deg, level, m, d, center, R)
                continue
            rib, _ = mesh(m, d, "torso_geom_13")
            blades = {
                n: v for n, _, v in meshes(m, d, center, R) if n.startswith("scapula_")
            }
            gaps = []
            for s in "rl":
                blade, _ = mesh(m, d, "scapula_" + s)
                gaps.append(
                    fcl.distance(
                        rib, blade, fcl.DistanceRequest(), fcl.DistanceResult()
                    )
                )
            for mode in ("hands", "points", "wrenches"):
                J = []
                G = []

                def block(name, x, rot):
                    p = np.zeros((3, m.nv))
                    r = p.copy()
                    mj.mj_jac(m, d, p, r, x, m.body(name).id)
                    J.append(p @ B[:, ix])
                    G.append(np.vstack([np.eye(3), np.cross(x - center, np.eye(3)).T]))
                    if rot:
                        J.append(r @ B[:, ix])
                        G.append(np.vstack([np.zeros((3, 3)), np.eye(3)]))

                for s, x in zip("rl", hands):
                    block("capitate_" + s, x, True)
                    if mode != "hands":
                        name = "scapula_" + s
                        block(
                            name, center + R @ closest(blades[name]), mode == "wrenches"
                        )
                C = np.vstack(J).T
                W = np.hstack(G)
                if verify is not None:
                    if mode == "points":
                        yield from verify(deg, level, ex, d, q, axes, C, W, center)
                    continue
                if inspect is not None:
                    if mode == "points":
                        normals = []
                        for side in "rl":
                            v = closest(blades["scapula_" + side])
                            v[2] = 0
                            normals.append(R @ v / np.linalg.norm(v))
                        yield from inspect(
                            deg, level, A, lo, hi, t, C, W, m.opt.gravity, normals
                        )
                    continue
                for kg in [0, 5, 20]:
                    v, e, f = balance(
                        A, lo, hi, t, C, W, np.r_[kg * m.opt.gravity, np.zeros(3)]
                    )
                    yield dict(
                        chart_deg=deg,
                        level=level,
                        mode=mode,
                        kg=kg,
                        min_rib_mm=min(gaps) * 1000,
                        isolated_Nm=solve(A, lo, hi, t)[3],
                        residual_Nm=v,
                        worst=axes[abs(e).argmax()],
                        max_Nm=max(abs(e)),
                        bar_residual=np.linalg.norm(
                            W @ f - np.r_[kg * m.opt.gravity, np.zeros(3)]
                        ),
                    )


if __name__ == "__main__":
    folder, lib, src, out = sys.argv[1:]
    save(Path(out), "balance", list(run(Path(folder), lib, Path(src))))
