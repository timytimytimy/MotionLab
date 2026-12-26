"""Finite-shaft first contacts from analytical projections instead of contact-list membership."""

import mujoco as mj
import numpy as np
from grip_audit import duplicates
from scipy.optimize import brentq
from trc_grasp import hand, radial
from trc_touch import finger


def point(m, d, g, O, R):
    h = (d.geom_xpos[g] - O) @ R
    A = R.T @ d.geom_xmat[g].reshape(3, 3)
    s = m.geom_size[g]
    if m.geom_type[g] == mj.mjtGeom.mjGEOM_CAPSULE:
        v = A[:2, 2]
        t = np.clip(-h[:2] @ v / max(v @ v, 1e-20), -s[1], s[1])
        pt = h + t * A[:, 2]
        pt[:2] -= s[0] * pt[:2] / np.linalg.norm(pt[:2])
    elif m.geom_type[g] == mj.mjtGeom.mjGEOM_ELLIPSOID:
        B = A * s
        D = B[:2]
        H = D @ D.T

        def unit(lam):
            return -D.T @ np.linalg.solve(H + lam * np.eye(2), h[:2])

        lam = brentq(lambda z: np.linalg.norm(unit(z)) - 1, 0.0, 1.0, xtol=1e-16)
        pt = h + B @ unit(lam)
    else:
        raise ValueError("pad")
    if abs(np.linalg.norm(pt[:2]) - 0.0145) > 1e-8 or abs(pt[2]) >= 1.1:
        raise ValueError("invalid point")
    return O + R @ pt, -R[:, :2] @ pt[:2] / np.linalg.norm(pt[:2])


def pads(r):
    m, d = r.m, r.d
    bar = m.geom("bar_load").id
    O = d.geom_xpos[bar]
    R = d.geom_xmat[bar].reshape(3, 3)
    skip = set(duplicates(m))
    digits = set()
    for g in np.flatnonzero(m.geom_contype):
        if g in skip:
            continue
        side = hand(m, g)
        if not side:
            continue
        gap = radial(m, d, g, O, R)
        if gap < -1e-5:
            raise ValueError(("initial overlap", g, gap))
        if gap > 1e-5:
            continue
        if (
            m.geom_priority[g] != m.geom_priority[bar]
            or max(m.geom_condim[g], m.geom_condim[bar]) != 3
        ):
            raise ValueError("contact parameters")
        body = m.body(m.geom_bodyid[g]).name
        digits.add((side, finger(body)))
        pt, n = point(m, d, g, O, R)
        yield (
            side,
            body,
            pt,
            n,
            max(m.geom_friction[g, 0], m.geom_friction[bar, 0]),
            0.0,
        )
    if len(digits) != 10:
        raise ValueError("digits")
