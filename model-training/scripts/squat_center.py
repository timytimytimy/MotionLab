"""Functional center cross-check within one development recording."""

import numpy as np


def cluster(p, names):
    X = np.stack([p[n] for n in names], axis=1)
    origin = X.mean(1)
    x = X - origin[:, None]
    ref = x[:50].mean(0)
    U, S, V = np.linalg.svd(x.transpose(0, 2, 1) @ ref)
    if min(S[:, 1]) < 1e-9:
        raise ValueError("collinear")
    U[:, :, -1] *= np.linalg.det(U @ V)[:, None]
    rot = U @ V
    fit = np.linalg.norm(x - ref @ rot.transpose(0, 2, 1), axis=-1)
    return origin, rot, fit


def center(a, b, ids):
    u, A, _ = a
    v, B, _ = b
    X = np.concatenate([A[ids], -B[ids]], axis=2).reshape(-1, 6)
    y = (v[ids] - u[ids]).ravel()
    t, _, rank, s = np.linalg.lstsq(X, y, rcond=None)
    if rank < 6:
        raise ValueError("unobservable center")
    return u + A @ t[:3], v + B @ t[3:], s[0] / s[-1]


def compare(p, default, intervals):
    slices = [np.arange(a, b + 1) for a, _, b in intervals]
    first, second, third = slices
    combined = np.r_[second, third]
    pel = cluster(p, [n for n in p if n.startswith("pelvis_")])
    results = {}
    candidates = []
    knees = []
    for i, side in enumerate("lr"):
        thigh = cluster(
            p,
            [
                side + "_thigh_" + s
                for s in ("antprox", "postprox", "antdist", "postdist")
            ],
        )
        p1, t1, cond = center(pel, thigh, combined)
        p2, _, _ = center(pel, thigh, second)
        p3, _, _ = center(pel, thigh, third)

        def rms(v, ix=first):
            return float(1000 * np.sqrt(np.mean((v[ix] ** 2).sum(axis=1))))

        knee = 0.5 * (p[side + "_knee_med"] + p[side + "_knee_lat"])

        def drift(u, knee=knee):
            length = np.linalg.norm(u - knee, axis=1)
            return float(1000 * np.max(abs(length[first] - length[:50].mean())))

        results[side] = {
            "condition": float(cond),
            "train_gap_mm": rms(p1 - t1, combined),
            "rep1_gap_mm": rms(p1 - t1),
            "rep2_vs_rep3_mm": rms(p2 - p3),
            "delta_mm": rms(p1 - default[:, i]),
            "standing_shift_mm": (1000 * (p1 - default[:, i])[:50].mean(0)).tolist(),
            "default_length_drift_mm": drift(default[:, i]),
            "estimated_length_drift_mm": drift(p1),
            "thigh_fit_mm": float(1000 * np.sqrt((thigh[2][first] ** 2).mean())),
        }
        shank = cluster(
            p,
            [
                side + "_shank_" + s
                for s in ("antprox", "postprox", "antdist", "postdist")
            ],
        )

        def propagate(rig, landmark):
            origin, Q, _ = rig
            ref = (
                Q[:50].transpose(0, 2, 1) @ (landmark[:50] - origin[:50])[:, :, None]
            ).mean(0)[:, 0]
            return origin + Q @ ref

        tk = propagate(thigh, knee)
        sk = propagate(shank, knee)
        results[side].update(
            knee_thigh_peak_mm=float(
                1000 * np.max(np.linalg.norm((tk - knee)[first], axis=1))
            ),
            functional_thigh_knee_drift_mm=drift(p1, tk),
            knee_thigh_mm=rms(tk - knee),
            knee_shank_mm=rms(sk - knee),
            knee_disagreement_mm=rms(sk - tk),
            hip_thigh_mm=rms(propagate(thigh, default[:, i]) - default[:, i]),
        )
        candidates.append(p1)
        knees.append(tk)
    return np.stack(candidates, axis=1), np.stack(knees, axis=1), results
