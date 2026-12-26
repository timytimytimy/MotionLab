"""Lexicographic baseline: minimize hand normal force, then muscle effort."""

import numpy as np
from scipy.optimize import linprog
from trc_effort import effort


def squeeze(M, y, A, weight, nh):
    k, n = M.shape
    m = A.shape[1]
    c = np.r_[np.ones(nh), np.zeros(m - nh)]
    if not 0 < nh < m or A.shape[0] != k + 6:
        raise ValueError("contacts")
    E = np.vstack([np.c_[M, A[:k]], np.c_[np.zeros((6, n)), A[k:]]])
    b = np.r_[y, weight]
    obj = np.r_[np.zeros(n), c]
    fit = linprog(
        obj, A_eq=E, b_eq=b, bounds=[(0, 1)] * n + [(0, None)] * m, method="highs"
    )
    if not fit.success:
        raise ValueError(fit.message)
    w = fit.eqlin.marginals
    delta = E.T @ w - obj
    dual = w @ b - np.maximum(delta[:n], 0).sum()
    if max(abs(dual - fit.fun), max(delta[n:]), max(abs(E @ fit.x - b))) > 1e-6:
        raise ValueError("squeeze certificate")
    x, F, check = effort(
        np.vstack([M, np.zeros(n)]),
        np.r_[y, fit.fun],
        np.vstack([A[:k], c, A[k:]]),
        weight,
    )
    if abs(c @ F - fit.fun) > 1e-6:
        raise ValueError("squeeze level")
    return x, F, check
