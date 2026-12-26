"""Upper limb plus cylinder equilibrium at fixed poses. No contact applied to simulation."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from grip_audit import duplicates
from native_report import save
from scipy.optimize import linprog
from trc_arm_audit import axes
from trc_fixture import build, hand, starts
from trc_touch import finger
from upper_joint import closest, meshes


def cone(n, mu, outer, sides=16):
    n = n / np.linalg.norm(n)
    t = np.linalg.svd(n[None, :])[2][1:]
    a = (np.arange(sides) * 2 + int(outer)) * np.pi / sides
    return n + mu * (np.stack([np.cos(a), np.sin(a)], axis=1) @ t) / (
        np.cos(np.pi / sides) if outer else 1.0
    )


def sites(r):
    m, d = r.m, r.d
    bar = m.geom("bar_load").id
    O = d.geom_xpos[bar]
    skip = set(duplicates(m))
    digits = set()
    for c in d.contact:
        if bar not in c.geom or abs(c.dist) > 1e-8:
            continue
        g = c.geom1 if c.geom2 == bar else c.geom2
        if g in skip:
            continue
        side = hand(m, g)
        if m.body(m.geom_bodyid[g]).name.startswith("scapula_"):
            continue
        if not side or c.dim != 3 or abs(c.friction[0] - c.friction[1]) > 1e-10:
            raise ValueError(("contact type", side, c.dim, c.friction))
        body = m.body(m.geom_bodyid[g]).name
        digits.add((side, finger(body)))
        n = c.frame[:3].copy() * (1 if c.geom2 == bar else -1)
        if n @ (O - c.pos) < 0.01449:
            raise ValueError("normal")
        yield side, body, c.pos.copy(), n, c.friction[0], 0.0
    if len(digits) != 10:
        raise ValueError(("digits", digits))
    yield from back_sites(r)


def back_sites(r):
    m, d = r.m, r.d
    bar = m.geom("bar_load").id
    O = d.geom_xpos[bar]
    R = d.geom_xmat[bar].reshape(3, 3)
    for body, name, v in meshes(m, d, O, R):
        if body.startswith("scapula_") and name:
            pt = closest(v)
            dist = np.linalg.norm(pt[:2])
            n = R @ np.r_[-pt[:2] / dist, 0.0]
            # Hypothetical back-support patch extended to shaft surface, never counted as actual support.
            mu = max(m.geom(name).friction[0], m.geom(bar).friction[0])
            yield (
                "back",
                body,
                O + R @ pt + n * (dist - 0.0145),
                n,
                mu,
                (dist - 0.0145) * 1000,
            )


def columns(r, idx, contacts, outer):
    m, d = r.m, r.d
    blocks = []
    for _, body, pt, n, mu, _ in contacts:
        jac = np.empty((3, m.nv))
        mj.mj_jac(m, d, jac, None, pt, m.body(body).id)
        F = cone(n, mu, outer)
        W = np.cross(pt - d.geom("bar_load").xpos, F)
        blocks.append(np.vstack([-(jac @ r.P[:, idx]).T @ F.T, F.T, W.T]))
    return np.hstack(blocks)


def balance(M, y, columns, load):
    k, n = M.shape
    m = columns.shape[1]
    J = np.c_[M, columns[:k]]
    G = columns[k:]
    result = linprog(
        np.r_[np.zeros(n + m), 1.0],
        A_ub=np.c_[np.vstack([J, -J]), -np.ones(2 * k)],
        b_ub=np.r_[y, -y],
        A_eq=np.c_[np.zeros((6, n)), G, np.zeros(6)],
        b_eq=load,
        bounds=[(0.0, 1.0)] * n + [(0.0, None)] * (m + 1),
        method="highs",
    )
    if result.status == 2:
        return None
    if not result.success:
        raise ValueError(result.message)
    w = np.subtract(*np.split(result.ineqlin.marginals, 2))
    v = result.eqlin.marginals
    dual = w @ y + v @ load - np.maximum(w @ M, 0).sum()
    gap = max(abs(J @ result.x[:-1] - y))
    f = result.x[n:-1]
    check = max(
        max(abs(G @ f - load)),
        abs(result.fun - dual),
        abs(result.fun - gap),
        max(w @ columns[:k] + v @ G),
        sum(abs(w)) - 1,
        -min(f),
    )
    if not np.isfinite([gap, dual, check]).all() or check > 1e-6:
        raise ValueError(("dual mismatch", check))
    return gap, dual, w, check


def run(r, cases):
    names, idx = axes(r)
    for row, q in cases:
        r.read(row["frame"])
        r.equipment.target_pose = q[-7:]
        r.forward(q[:-7])
        r.endpoint()
        M = r.M[idx]
        M = M[:, np.any(M != 0, axis=0)]
        y = r.target[idx]
        contacts = list(sites(r))
        if sum(z[0] == "back" for z in contacts) != 2:
            raise ValueError("back")
        for back in (False, True):
            subset = [z for z in contacts if back or z[0] != "back"]
            for outer in (False, True):
                J = columns(r, idx, subset, outer)
                for kg in [5, 20]:
                    load = np.r_[-kg * r.m.opt.gravity, np.zeros(3)]
                    result = balance(M, y, J, load)
                    gap, dual, w, check = result or (None, None, np.zeros(64), None)
                    yield {
                        "frame": row["frame"],
                        "chart": row["chart"],
                        "kg": kg,
                        "back_hypothesis": back,
                        "max_back_gap_mm": max(z[-1] for z in contacts),
                        "contacts": len(subset),
                        "outer": outer,
                        "shaft_balanced": result is not None,
                        "peak_Nm": gap,
                        "dual_Nm": dual,
                        "max_check": check,
                        "axes": " ".join(
                            names[j] for j in np.flatnonzero(abs(w) > 1e-7)
                        ),
                    }


if __name__ == "__main__":
    folder, lib, source, root, poses, cache, dest = map(Path, sys.argv[1:])
    rig = build(folder, lib, source, 20)
    cases = starts(rig, root, poses, cache)
    save(dest, "equilibrium", list(run(rig, cases)))
