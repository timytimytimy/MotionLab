"""Conservative surface separation along a linear joint-coordinate edge."""

import numpy as np
import fcl


def certify(a, b, dist, bound, depth=14):
    mid = (a + b) / 2
    gap = dist(mid)
    if gap <= 0:
        return "hit"
    if gap > bound(a, b) / 2 + 1e-10:
        return "separated"
    if depth == 0:
        return "unknown"
    left = certify(a, mid, dist, bound, depth - 1)
    if left == "hit":
        return left
    right = certify(mid, b, dist, bound, depth - 1)
    if right == "hit":
        return right
    return "unknown" if "unknown" in (left, right) else "separated"


def motion_bound(m, side, keys, points, x0):
    if keys[6] != "shoulder_elv_" + side:
        raise ValueError("chart")
    radius = np.linalg.norm(points - x0, axis=-1).max()
    arm = np.linalg.norm(m.body("clavphant_" + side).pos)
    chain = ["scapula_" + side, "clavphant_" + side, "clavicle_" + side]
    axes = [
        m.joint(i).name
        for b in chain
        for i in np.flatnonzero(m.jnt_bodyid == m.body(b).id)
    ]
    if len(axes) != 7 or set(axes) - set(keys[:5]) != {
        f"unrotscap_r{i}_{side}" for i in (2, 3)
    }:
        raise ValueError("chain")
    if (
        any(np.linalg.norm(m.joint(k).pos) > 1e-12 for k in axes)
        or np.linalg.norm(m.body(chain[0]).pos) > 1e-12
    ):
        raise ValueError("offset")
    if any(m.body(chain[i]).parentid[0] != m.body(chain[i + 1]).id for i in range(2)):
        raise ValueError("parent")
    master = m.joint("shoulder_elv_" + side)
    origin = m.qpos0[master.qposadr[0]]
    co = []
    for n in axes:
        if n.startswith("unrotscap"):
            (eq,) = np.flatnonzero(m.eq_obj1id == m.joint(n).id)
            if m.eq_obj2id[eq] != master.id:
                raise ValueError("coupler")
            co.append(abs(m.eq_data[eq, 1:5]))
    coef = np.sum(co, axis=0) * np.arange(1, 5)

    def bound(a, b):
        change = abs(b - a)
        span = max(abs(a[6] - origin), abs(b[6] - origin))
        slope = coef @ np.power(span, np.arange(4))
        return (radius + arm) * sum(change[:2]) + radius * (
            sum(change[2:5]) + slope * change[6]
        )

    return bound


def make(m, side, keys, points, x0, rib, blade, clear):
    bound = motion_bound(m, side, keys, points, x0)

    def dist(z):
        if not clear(z):
            return 0.0
        return fcl.distance(rib, blade, fcl.DistanceRequest(), fcl.DistanceResult())

    return lambda a, b: certify(a, b, dist, bound)
