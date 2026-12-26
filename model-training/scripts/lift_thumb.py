"""Separate wrist excursion from grip geometry and test full-body equilibrium."""

import sys
from pathlib import Path

import numpy as np
from lift_capacity import matrices, prepare, whole
from lift_palm import check
from lift_transfer import screen
from lift_wrist import setup
from native_report import save
from trc_effort import effort
from trc_points import pads
from trc_rig import source_pose
from trc_static_bar import columns

JOINTS = ("cmc_flexion", "cmc_abduction", "mp_flexion", "ip_flexion")
MUSCLES = ("FPL", "EPL")


def path_only(r, tag, qi, neutral):
    # Counterfactual combinations for path length only. No contact or loading claims.
    d = r.d
    p = source_pose(r.ex, r.idx, qi)
    pivot = source_pose(r.ex, r.idx, neutral)
    for wrist in (False, True):
        for thumb in (False, True):
            pose = p.copy()
            for s in "rl":
                for k in (("flexion", "deviation") if wrist else ()) + (
                    JOINTS if thumb else ()
                ):
                    pose[k + "_" + s] = pivot[k + "_" + s]
            r.ex.forward(d, pose)
            length = d.actuator_length[r.b.ids].copy()
            fiber, force = r.b.equilibrate(length, np.zeros(416))
            for s in "rl":
                name = "FPL" + ("_left" if s == "l" else "")
                i = r.b.case.names.index(name)
                yield {
                    "variant": tag,
                    "side": s,
                    "neutral_wrist": int(wrist),
                    "neutral_thumb": int(thumb),
                    "length_mm": length[i] * 1000,
                    "fiber_ratio": fiber[i] / r.b.case.t["lopt"][i],
                    "passive_N": force[i],
                }


def thumb_table(r, tag):
    # Project to the exact wrist chart. Independently difference the physical
    # tendon length at the same start, including the geometric wraps.
    d = r.d
    p = source_pose(r.ex, r.idx, d.qpos)
    case = r.b.case
    keep = np.flatnonzero(r.keep)
    for side in "rl":
        suffix = "_" + side
        ids = np.array(
            [case.names.index(n + ("_left" if side == "l" else "")) for n in MUSCLES]
        )
        loc = np.array([np.flatnonzero(keep == i).item() for i in ids])
        for joint in ("flexion", "deviation", *JOINTS):
            key = joint + suffix
            idx = 6 + r.names.index(key)
            grad = []
            for h in (1e-5, 5e-6):
                ll = []
                for sign in (-1, 1):
                    r.ex.forward(d, {**p, key: p[key] + sign * h})
                    ll.append(d.actuator_length[r.ids[loc]].copy())
                grad.append((ll[0] - ll[1]) / (2 * h))
            r.ex.forward(d, p)
            for i, k, a, b in zip(ids, loc, *grad, strict=True):
                arm = r.C[idx, k]
                yield {
                    "variant": tag,
                    "side": side,
                    "axis": joint,
                    "muscle": case.names[i].split("_")[0],
                    "angle_deg": np.degrees(p[key]),
                    "length_mm": r.L[i] * 1000,
                    "low_N": r.low[k],
                    "high_N": r.high[k],
                    "arm_mm": arm * 1000,
                    "fd_mm": b * 1000,
                    "err_mm": 1000 * max(abs(b - arm), abs(a - arm)),
                    "low_Nm": arm * r.low[k],
                    "high_Nm": arm * r.high[k],
                    "required_Nm": r.rhs[idx],
                }


def selected(r, tag):
    sites = list(pads(r))
    J, G = matrices(r, "bench")
    load = np.r_[-20 * r.m.opt.gravity, np.zeros(3)]
    A = np.c_[J, np.vstack([G, np.zeros((6, G.shape[1]))])]
    _u, f, err = effort(r.M, r.target, A, load)
    if J.shape[1] != 16 * len(sites):
        raise ValueError("contact inventory")
    rec = []
    for k, (s, b, _, normal, mu, _) in enumerate(sites):
        sl = slice(k * 16, k * 16 + 16)
        force = J[90:93, sl] @ f[sl]
        fn = normal @ force
        tangent = np.linalg.norm(force - fn * normal)
        if fn < -1e-8 or tangent > mu * fn + 1e-7:
            raise ValueError("cone")
        rec.append(
            {
                "variant": tag,
                "side": s,
                "body": b,
                "vertical_N": force[2],
                "normal_N": fn,
                "tangent_N": tangent,
                "mu": mu,
                "qp_error": err,
            }
        )
    if abs(sum(z["vertical_N"] for z in rec) - load[2]) > 1e-6:
        raise ValueError("load")
    exclusions = {
        "all": (),
        "without_index_proximal": ("2proxph",),
        "without_first_mc": ("firstmc",),
        "without_fifth_mc": ("fifthmc",),
        "without_prox_mid": ("proxph", "midph"),
    }
    effects = []
    for label, names in exclusions.items():
        remaining = [c for c in sites if not any(n in c[1] for n in names)]
        row = {"variant": tag, "contacts": label, "retained": len(remaining)}
        for outer in (False, True):
            mat = columns(r, np.arange(90), remaining, outer)
            _, support = matrices(r, "bench", outer)
            val, _, _ = whole(r.M, r.target, mat, support, load)
            row["outer_Nm" if outer else "inner_Nm"] = val
        effects.append(row)
    return rec, effects


def main(folder, lib, source, out):
    r, sp = setup(folder, lib, source, 20)
    with np.load(out / "wrist.npz", allow_pickle=False) as z:
        if z["allow_training"].item() is not False:
            raise ValueError("archive")
        poses = {k: z[k] for k in z.files if k != "allow_training"}
    eq = r.m.eq_data.copy()
    tables = {
        k: [] for k in ("bones", "capacity", "thumb", "contacts", "remove", "paths")
    }
    for tag, qi in poses.items():
        r.m.eq_data[:] = eq
        prepare(r, sp, "bench", qi, palms=True)
        tables["bones"].extend(check(r, tag))
        for kg in (0, 5, 20):
            rec = screen(r, "bench", kg)
            rec["variant"] = tag
            tables["capacity"].append(rec)
        if tag.startswith("index"):
            rec, effects = selected(r, tag)
            tables["contacts"].extend(rec)
            tables["remove"].extend(effects)
        tables["thumb"].extend(thumb_table(r, tag))
        if tag == "baseline":
            tables["paths"].extend(path_only(r, tag, qi, poses["wrist0"]))
        print(tag, tables["capacity"][-1]["strict_inner_Nm"], flush=True)
    for key, rows in tables.items():
        save(out, key, rows)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
