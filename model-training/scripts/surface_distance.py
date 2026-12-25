"""Independent, vectorized distance between triangular surfaces. SI lengths."""

import numpy as np
from scipy.spatial import cKDTree


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a), where=b != 0)


def candidates(X, Y):
    # A vertex pair supplies an upper bound independent of FCL. Any closer triangles
    # must overlap after inflating both centroid spheres by the pairwise allowance.
    upper = cKDTree(X.reshape(-1, 3)).query(Y.reshape(-1, 3))[0].min()
    a, b = X.mean(1), Y.mean(1)
    r, s = [
        np.linalg.norm(t - center[:, None, :], axis=2).max(1)
        for t, center in [(X, a), (Y, b)]
    ]
    hits = cKDTree(a).query_ball_point(b, s + r.max() + upper + 1e-12)
    i = np.concatenate(hits).astype(int)
    j = np.repeat(np.arange(len(Y)), [len(t) for t in hits])
    keep = np.linalg.norm(a[i] - b[j], axis=1) <= r[i] + s[j] + upper + 1e-12
    return i[keep], j[keep]


def point_face(P, T):
    x = T[:, 0]
    u, v = T[:, 1] - x, T[:, 2] - x
    n = np.cross(u, v)
    scale = dot(n, n)

    def inside(p):
        a, b = dot(np.cross(p - x, v), n), dot(np.cross(u, p - x), n)
        return (scale > 0) & (a >= 0) & (b >= 0) & (a + b <= scale)

    for i in range(3):
        p = P[:, i]
        q = p - divide(dot(p - x, n), scale)[:, None] * n
        yield p, q, inside(q)
        d = P[:, (i + 1) % 3] - p
        h = dot(d, n)
        t = divide(dot(x - p, n), h)
        z = p + t[:, None] * d
        yield z, z, (h != 0) & (t >= 0) & (t <= 1) & inside(z)
        for k in range(3):
            y = T[:, k]
            e = T[:, (k + 1) % 3] - y
            z = y + divide(dot(p - y, e), dot(e, e)).clip(0, 1)[:, None] * e
            yield p, z, None


def edge_edge(X, Y):
    for i in range(3):
        x = X[:, i]
        u = X[:, (i + 1) % 3] - x
        for j in range(3):
            y = Y[:, j]
            v = Y[:, (j + 1) % 3] - y
            n = np.cross(u, v)
            scale = dot(n, n)
            t = divide(dot(np.cross(y - x, v), n), scale)
            s = divide(dot(np.cross(y - x, u), n), scale)
            yield (
                x + t[:, None] * u,
                y + s[:, None] * v,
                (scale > 0) & (t >= 0) & (t <= 1) & (s >= 0) & (s <= 1),
            )


def nearest(X, Y):
    i, j = candidates(X, Y)
    best = np.inf
    for start in range(0, len(i), 8192):
        a, b = X[i[start : start + 8192]], Y[j[start : start + 8192]]
        for generator, swap in [
            (point_face(a, b), False),
            (point_face(b, a), True),
            (edge_edge(a, b), False),
        ]:
            for x, y, mask in generator:
                ds = dot(x - y, x - y)
                if mask is not None:
                    ds[~mask] = np.inf
                k = ds.argmin()
                if ds[k] < best:
                    best = ds[k]
                    points = (y[k], x[k]) if swap else (x[k], y[k])
    if not np.isfinite(best):
        raise ValueError("no facets")
    return np.sqrt(best), *points
