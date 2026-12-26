"""Nonlinear force replay at a feet-hands-back equilibrium with a subsequent free bar."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from knee_support import Audit
from trc_combined import dynamic
from trc_effort import effort
from trc_fixture import build, starts, surface
from trc_points import pads
from trc_realize import attach, invert
from trc_rig import FRAMES, collect
from trc_seat import limits, seat
from trc_static_bar import back_sites, columns, save
from trc_whole_load import direction


def run(r, root, cases, dest, mass, verify=None):
    box = limits(r.folder)
    donors = {}
    collect(r.folder, r.source, lambda *args: attach(donors, *args))
    r.preserve_margin = True
    shift = direction(dest)
    rows = []
    traces = []
    for row, q in cases:
        if row["chart"] != 60:
            continue
        f = row["frame"]
        q1, info = seat(r, row, q, box, shift)
        if (
            info["other_mesh_collisions"]
            or info["outward_hits"]
            or info["inward_hits"] != 2
        ):
            raise ValueError("mesh")
        r.endpoint()
        floor = Audit()
        floor.support(r.d, r.P, None, None, None, None)
        G = floor.inside
        contacts = list(pads(r)) + list(back_sites(r))
        if len(contacts) != 12 or max(abs(c[-1]) for c in contacts) > 1e-6:
            raise ValueError("contact")
        k = len(r.target)
        if k != 90 or r.M.shape != (90, 428):
            raise ValueError("shape")
        J = columns(r, np.arange(k), contacts, False)
        A = np.c_[J, np.vstack([G, np.zeros((6, G.shape[1]))])]
        weight = np.r_[-mass * r.m.opt.gravity, np.zeros(3)]
        x, F, check = effort(r.M, r.target, A, weight)
        force = r.low + x * (r.high - r.low)
        act, actual = invert(
            lambda u, f=f: r.force(u, donors[f]), r.start, r.end, force, r.low, r.high
        )
        residue = r.C @ actual + A[:k] @ F - r.rhs
        if max(abs(residue)) > 1e-6 or max(abs(A[k:] @ F - weight)) > 1e-6:
            raise ValueError("nonlinear equilibrium")
        side_force = {"l": 0.0, "r": 0.0}
        j = 0
        for c in r.d.contact:
            if r.floor in c.geom:
                name = r.m.body(int(max(r.m.geom_bodyid[c.geom]))).name
                if not name.startswith(("calcn_", "toes_")):
                    raise ValueError("foreign support")
                side_force[name[-1]] += sum(
                    F[J.shape[1] + 4 * j : J.shape[1] + 4 * (j + 1)]
                )
                j += 1
        if 4 * j != G.shape[1] or min(side_force.values()) <= 0:
            raise ValueError("feet")
        Z = J[k + 2] * F[: J.shape[1]]
        parts = {
            key: sum(
                Z[16 * i : 16 * i + 16].sum()
                for i, c in enumerate(contacts)
                if c[0] == key
            )
            for key in ("l", "r", "back")
        }
        print("static", f, check, max(abs(residue)), side_force, flush=True)
        margins = r.m.geom_margin.copy()
        gaps = r.m.geom_gap.copy()
        try:
            surface(r)
            if verify:
                from trc_load_check import check

                result = check(r, f, q1, act, actual, verify)
                print(result, flush=True)
                rows.append(result)
                save(dest, "half_" + str(mass), rows)
                continue
            track = []
            with TemporaryDirectory() as tmp, TemporaryDirectory() as data:
                name = f"dev01_{FRAMES.index(f) + 1}.npz"
                np.savez_compressed(
                    Path(data) / name, frames=[f], act=act, allow_training=False
                )
                (trial,) = dynamic(
                    r, Path(tmp), Path(data), [(row, q1)], 10, track, False
                )
        finally:
            r.m.geom_margin[:] = margins
            r.m.geom_gap[:] = gaps
        trial.update({a + "_plan_N": v for a, v in parts.items()})
        trial.update({a + "_actual_N": np.mean([z[a] for z in track]) for a in parts})
        trial.update(
            foot_l_plan_N=side_force["l"],
            foot_r_plan_N=side_force["r"],
            peak_activation=max(act),
            peak_fraction=max(x),
            max_root_error=max(abs(residue[:6])),
            max_joint_Nm=max(abs(residue[6:])),
            qp_residual=check,
            end_together=track[-1]["together"],
        )
        rows.append(trial)
        traces.extend(track)
        save(dest, "body_" + str(mass), rows)
        save(dest, "history_" + str(mass), traces)


if __name__ == "__main__":
    folder, lib, source, root, poses, cache, dest = map(Path, sys.argv[1:8])
    kg = int(sys.argv[8])
    rig = build(folder, lib, source, kg)
    verify = None
    if len(sys.argv) > 9:
        if len(sys.argv) != 11 or sys.argv[9] != "--verify":
            raise ValueError("options")
        verify = Path(sys.argv[10])
        verify.mkdir(parents=True, exist_ok=False)
    run(rig, root, starts(rig, root, poses, cache), dest, kg, verify)
