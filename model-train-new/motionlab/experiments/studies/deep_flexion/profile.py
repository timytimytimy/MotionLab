"""Compare nominal and wide squat conditions, ranking by unassisted support residual."""

import argparse
from pathlib import Path

import numpy as np
from motionlab.body.subjects import standing
from motionlab.data.artifacts import write_csv
from motionlab.data.reference import Posture, feasibility
from .anatomy import assemble, source
from .reach import shortening, angles, bottom


def assess(
    m,
    body,
    seed,
    goal,
    compression,
    reserve,
    drift,
    spine,
    balance=0.3,
    minimum_head=0.0,
):
    y = bottom(
        body, seed, goal, compression, reserve, drift, spine, balance, minimum_head
    )
    delta, feet, hip = body.measure()
    d = body.d
    f = feasibility(m, d.qpos, np.zeros(m.nv), np.zeros(m.nv))
    lumbar = int(list(body.ids).index(m.joint("flex_extension").id)) + 6
    return dict(
        goal=goal,
        depth=delta[2],
        drift=abs(delta[:2]).max(),
        max_foot=np.linalg.norm(feet, axis=1).max(),
        min_compression=shortening(body).min(),
        worst_hip=hip.max(),
        lumbar_change=np.degrees(y[lumbar] - body.start[lumbar]),
        residual_nm=f["joint_Nm"],
        root_n=f["root_force_N"],
        moment_nm=f["root_moment_Nm"],
        contacts=f["contacts"],
        head=d.body("head").xpos[2],
        **angles(body),
    ), y


def hint(web, body):
    with np.load(web / "web-320.npz", allow_pickle=False) as data:
        q = data["qpos"]
        descent = np.argmax(data["checks"][:, 0])
        return body.start + body.flat(q[descent]) - body.flat(q[0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("web", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--widths", nargs="+", type=int, default=[350, 410, 470, 290])
    p.add_argument("--pitches", nargs="+", type=int, default=[15, 30, 42])
    p.add_argument(
        "--goals", nargs="+", type=float, default=[460.0, 480.0, 500.0, 520.0]
    )
    p.add_argument("--compression", type=float, default=3.0)
    p.add_argument("--reserve", type=float, default=2.0)
    p.add_argument("--spine", type=float, default=32.0)
    p.add_argument("--drift", type=float, default=15.0)
    p.add_argument("--balance", type=float, default=0.3)
    p.add_argument("--head", type=float, default=0.0)
    a = p.parse_args()
    m = assemble(source(a.archive))
    rows = []
    for pitch in a.pitches:
        for width in a.widths:
            try:
                reset = standing(m, a.web, width, pitch=pitch)
            except ValueError as exc:
                print("Rejected reset", width, pitch, exc, flush=True)
                continue
            body = Posture(m, reset["stand"])
            seed = hint(a.web, body)
            for goal in a.goals:
                row, y = assess(
                    m,
                    body,
                    seed,
                    goal,
                    a.compression,
                    a.reserve,
                    a.drift,
                    a.spine,
                    a.balance,
                    a.head,
                )
                row = dict(width=width, pitch=pitch, **row)
                print(
                    *(round(float(k), 2) for k in list(row.values())[:12]), flush=True
                )
                rows.append(row)
                write_csv(a.out, rows)


if __name__ == "__main__":
    main()
