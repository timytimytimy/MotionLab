"""Lazy bottleneck graph with forbidden edges. Never fill gaps or skip frames."""

import numpy as np


def solve(nodes, blocked):
    if not nodes or any(not row for row in nodes):
        raise ValueError("gap")
    prev = [(0.0, d) for z, d in nodes[0]]
    parents = []
    for i, (before, after) in enumerate(zip(nodes, nodes[1:])):
        result = []
        for k, (z, d) in enumerate(after):
            candidates = [
                (max(c, max(abs(z - y))), v + d, j)
                for j, ((y, _), (c, v)) in enumerate(zip(before, prev, strict=True))
                if np.isfinite(c) and (i, j, k) not in blocked
            ]
            result.append(min(candidates, default=(np.inf, np.inf, None)))
        parents.append([r[2] for r in result])
        prev = [r[:2] for r in result]
    j = min(range(len(prev)), key=prev.__getitem__)
    if not np.isfinite(prev[j][0]):
        return None
    order = [j]
    for row in reversed(parents):
        j = row[j]
        order.append(j)
    return order[::-1]


def reroute(nodes, certify):
    cache = {}
    while True:
        bad = {k for k, v in cache.items() if v != "separated"}
        order = solve(nodes, bad)
        if order is None:
            return None, cache
        for i, (u, v) in enumerate(zip(order, order[1:])):
            key = i, u, v
            if key not in cache:
                cache[key] = certify(nodes[i][u][0], nodes[i + 1][v][0])
        if all(v == "separated" or k in bad for k, v in cache.items()):
            return order, cache
