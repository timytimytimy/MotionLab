"""Same palm pose does not ensure the same wrist mechanics. Aggregate development statistics."""

from pathlib import Path
import os, sys
import numpy as np
from palm_redundancy import inputs, Arm, save, mj
from mechanics import arms


def sample(p, side, pose):
    m, d = p.m, p.d
    B = p.ex.forward(d, pose)
    ix = [p.ex.names.index(k + "_" + side) for k in ("deviation", "flexion")]
    names = ["ECRB", "ECRL", "ECU", "FCR", "FCU"]
    ids = [m.actuator(k + ("" if side == "r" else "_left")).id for k in names]
    x = d.joint("mcp3_flexion_" + side).xanchor.copy()
    J = np.zeros((3, m.nv))
    mj.mj_jac(m, d, J, None, x, m.body("capitate_" + side).id)
    return x, J @ B[:, ix], d.actuator_length[ids].copy(), arms(m, d, B[:, ix])[ids]


def run(folder, files, side):
    a = Arm(folder, side)
    rows = []
    for model, Q in inputs(files):
        for q in Q[:, [model.joint(k + "_" + side).qposadr[0] for k in a.base.keys]]:
            a.target(q)
            z = a.solve("free")
            if z is None:
                raise ValueError("missing solution")
            original = dict(zip(a.keys, a.seed))
            changed = dict(zip(a.keys, z))
            x, J, L, A = sample(a.p, side, original)
            y, K, M, D = sample(a.p, side, changed)
            if np.linalg.norm(x - y) > 2e-8:
                raise ValueError("MCP")
            rows.append(
                np.r_[
                    np.linalg.norm(x - y) * 1000,
                    np.linalg.norm(J - K, ord=2) * 1000,
                    np.max(abs(M - L)) * 1000,
                    np.max(abs(A - D)) * 1000,
                    np.degrees(abs(z[-2:] - a.seed[-2:])),
                ]
            )
    data = np.array(rows)
    for label, select in [
        ("all", np.ones(len(rows), bool)),
        ("wrist_changed", data[:, 4:].max(1) > 1e-6),
    ]:
        for i, k in enumerate(
            [
                "mcp_position_mm",
                "unit_force_gain_mm",
                "worst_length_mm",
                "worst_arm_mm",
                "deviation_deg",
                "flexion_deg",
            ]
        ):
            v = data[select, i]
            yield dict(
                side=side,
                group=label,
                n=len(v),
                metric=k,
                median=np.median(v),
                p95=np.percentile(v, 95),
                maximum=max(v),
            )


if __name__ == "__main__":
    files = list(map(Path, os.environ["KIT_DEV_FILES"].split(os.pathsep)))
    save(
        Path(sys.argv[2]),
        "cost_" + sys.argv[3],
        list(run(Path(sys.argv[1]), files, sys.argv[3])),
    )
