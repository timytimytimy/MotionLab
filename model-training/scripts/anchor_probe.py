"""One-landmark registration counterfactual, never applied to training assets."""

import sys
from pathlib import Path

import numpy as np
from joint_source import host
from native_report import save
from scapula_reference import Girdle
from shoulder_motor import AC, assess


def probe(folder, lib):
    points = Girdle(folder).points
    offsets = []

    def register(ex, d, forces):
        ex.forward(d, {})
        m = ex.m
        for side in "rl":
            pivots = np.array([d.xanchor[m.joint(k + "_" + side).id] for k in AC])
            spread = np.linalg.norm(pivots - pivots[0], axis=1).max()
            for body, p in zip(["clavicle", "scapula"], points):
                owner = body + "_" + side
                x, R = host(d, owner)
                shift = R.T @ (pivots[0] - x) - p * [1, 1, 1 if side == "r" else -1]
                count = 0
                for name in forces:
                    for i in range(2):
                        site = m.site(name + str(i))
                        if site.bodyid[0] == m.body(owner).id:
                            site.pos[:] += shift
                            count += 1
                offsets.append(
                    dict(
                        owner=owner,
                        sites=count,
                        spread_mm=spread * 1000,
                        shift_mm=np.linalg.norm(shift) * 1000,
                        dx=shift[0],
                        dy=shift[1],
                        dz=shift[2],
                    )
                )

    rows = []
    for mode, hook in [("raw", None), ("AC_only", register)]:
        axes, details = assess(folder, lib, hook)
        for a in axes:
            if a["axis"].startswith(AC[0]):
                side = a["axis"][-1]
                f = a["frac"]
                group = [x for x in details if x["side"] == side and x["frac"] == f]
                rows.append(
                    dict(
                        mode=mode,
                        side=side,
                        frac=f,
                        residual_Nm=a["joint8_error_Nm"],
                        max_rest_N=max(x["rest_N"] for x in group),
                        total_rest_N=sum(x["rest_N"] for x in group),
                    )
                )
    return offsets, rows


if __name__ == "__main__":
    for name, data in zip(["offset", "anchor"], probe(Path(sys.argv[1]), sys.argv[2])):
        save(Path(sys.argv[3]), name, data)
