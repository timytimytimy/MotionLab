"""Paired offline sensitivity to skin vs joint targets. No joint locks or force changes."""

import sys
from pathlib import Path

import numpy as np
import opensim as osim
from d0_chart import Source
from d0_ground import unit
from d0_trc import intervals, read
from knee_stops import schema
from native_report import save


def landmarks(folder):
    list(schema(folder))
    osim.Logger.setLevelString("error")
    model = osim.Model(str(folder / "raj.osim"))
    s = model.initSystem()
    model.realizePosition(s)

    def get(tag):
        return np.array(
            [
                model.getMarkerSet().get(side + tag).getLocationInGround(s).to_numpy()
                for side in "LR"
            ]
        )

    return {tag: get(tag) for tag in ["ASI", "PSI", "HJC", "LFC", "KJC", "LMAL", "AJC"]}


def register(a, b, v):
    # Proper rigid transform from four donor pelvic markers to observed surfaces.
    c = a.mean(0)
    d = b.mean(1, keepdims=True)
    U, _, V = np.linalg.svd((a - c).T @ (b - d))
    U[:, :, -1] *= np.linalg.det(U @ V)[:, None]
    return (v - c) @ (U @ V) + d


def centers(obs, ref):
    pelvis = np.stack([ref["ASI"], ref["PSI"]], axis=1).reshape(4, 3)
    hip = register(pelvis, obs[:, :, :2].reshape(-1, 4, 3), ref["HJC"])
    knee, ankle, heel, toe, shoulder = np.moveaxis(obs[:, :, 2:], 2, 0)
    # Foot heading is only a proxy for shank heading. Avoid deriving an axial label.
    axis = unit(np.cross(knee - ankle, toe - heel)) * np.array([1, -1])[None, :, None]

    def offset(a, b):
        return np.linalg.norm(ref[a] - ref[b], axis=1)[:, None]

    return np.stack(
        [
            hip,
            knee - axis * offset("LFC", "KJC"),
            ankle - axis * offset("LMAL", "AJC"),
            heel,
            toe,
            shoulder,
        ],
        axis=2,
    )


def goals(rig, p):
    target = rig.targets(p)
    # Transfer the pitch change relative to observed standing, not the marker mounting angle.
    v = unit(p[:, :, 4] - p[:, :, 3])
    pitch = np.arcsin(v[:, :, 2])
    pitch -= pitch[:50].mean(0)
    f = v.copy()
    f[:, :, 2] = 0
    f = unit(f)
    lateral = np.cross([0, 0, 1], f)
    forward = f * np.cos(pitch)[:, :, None]
    forward[:, :, 2] = np.sin(pitch)
    up = np.cross(forward, lateral)
    R = np.stack([forward, lateral, up], axis=2)
    for k in (3, 4):
        target[:, :, k] = target[:, :, 2] + np.einsum(
            "ij,tijk->tik", rig.neutral[:, k] - rig.neutral[:, 2], R
        )
    return target


def compare(folder, archive, private):
    t, p, raw, sha = read(archive)
    rig = Source(folder)
    c = centers(raw, landmarks(folder))
    target = goals(rig, c)
    private.mkdir(parents=True, exist_ok=True)
    for i, (a, k, b) in enumerate(intervals(p), 1):
        ids = np.arange(a, b + 1)
        q, e, d, pred, margin = rig.fit(target[ids])
        np.savez_compressed(
            private / f"dev01_{i}.npz",
            time=t[ids],
            frames=ids + 1,
            qpos=q,
            markers=raw[ids],
            target=target[ids],
            source=p[ids],
            sha=sha,
            allow_training=False,
        )
        drift = np.linalg.norm(pred[:, :, 3:5, :2] - pred[0, :, 3:5, :2], axis=-1)
        hits = {}
        for j, n in enumerate(rig.names):
            v = q[:, rig.index[j]] / rig.factors.get(n, 1)
            lo, hi = rig.bounds[:, 6 + j]
            hits[n] = int(np.sum((v < lo + 1e-5) | (v > hi - 1e-5)))
        yield dict(
            rep=i,
            frames=len(q),
            mean_mm=1000 * e.mean(),
            worst_mm=1000 * e.max(),
            worst_frame=a + 1 + e.reshape(len(ids), -1).max(1).argmax(),
            model_drift_mm=1000 * drift.max(),
            penetration_mm=1000 * max(0, -d.min()),
            at_limit=int(sum(margin < 1e-5)),
            **hits,
            decision="review",
        )
        if i == 5:
            return


if __name__ == "__main__":
    folder, archive, private, out = map(Path, sys.argv[1:])
    save(out, "centers", list(compare(folder, archive, private)))
