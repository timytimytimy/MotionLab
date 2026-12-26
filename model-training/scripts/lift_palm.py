"""Bench-only comparison, metacarpals in addition to all ten fingertips."""

import sys
from pathlib import Path

import fcl
import numpy as np
import opensim as os
from bone_rod import certificate
from grip_audit import duplicates
from lift_capacity import prepare, recruit
from lift_ik import Fast, inside
from lift_probe import bench_vertical, reset
from lift_receipt import summarize
from lift_station import Station
from lift_transfer import screen, trial
from native_report import save
from rib_blade import mesh
from scipy.optimize import minimize
from trc_arm_audit import axes
from trc_dynamic import Spine
from trc_fixture import surface
from trc_grasp import hand, radial
from trc_hand_mesh import audit, geometry
from trc_points import pads
from trc_rig import Rig, source_pose
from trc_spacing import Fit
from upper_common import limits


def palm(r, s, goal, *, wrist_deg=None, single_tip=False, bounds=None, approach=False):
    m, d = r.m, r.d
    f = Fit(m, d, s)
    names = [n for n in axes(r)[0] if n.endswith("_" + s)][5:]
    p = source_pose(r.ex, r.idx, d.qpos)
    bounds = limits(r.folder) if bounds is None else bounds
    lo, hi = np.array([bounds[n] if n in bounds else m.joint(n).range for n in names]).T
    x0 = np.array([p[n] for n in names])
    fs = Fast(r).geometry()
    omit = set(duplicates(m))
    ids = [
        i for i in np.flatnonzero(m.geom_contype) if i not in omit and hand(m, i) == s
    ]
    cap = d.body("capitate_" + s)
    y0 = cap.xpos[1]
    blade = m.geom("scapula_" + s).id
    k = m.geom_dataid[blade]
    start = m.mesh_vertadr[k]
    verts = m.mesh_vert[start : start + m.mesh_vertnum[k]].astype(float)
    extras = [
        j for j, i in enumerate(ids) if m.body(m.geom_bodyid[i]).name[:-2] in goal
    ]

    def distances():
        return np.array([radial(m, d, i, f.origin, f.R) for i in ids])

    hits = np.flatnonzero(abs(distances()) < 1e-5)
    if approach and wrist_deg is not None:
        raise ValueError("free wrist required")
    if wrist_deg is not None or approach:
        if names[6] != "flexion_" + s:
            raise ValueError("wrist order")
        # Retain the ten fingertip contacts, allow incidental proximal patches
        # to separate. The second fit only needs one contact per fingertip.
        bodies = m.geom_bodyid[ids]
        hits = np.array(
            [
                j
                for j in hits
                if "distph" in m.body(bodies[j]).name
                or "distal_thumb" in m.body(bodies[j]).name
            ]
        )
        if len(set(bodies[hits])) != 5:
            raise ValueError("missing fingertip")
        if single_tip:
            hits = np.unique(
                [
                    next(i for i in hits if bodies[i] == b)
                    for b in np.unique(bodies[hits])
                ]
            )
    req = np.union1d(hits, extras).astype(int)
    free = np.setdiff1d(np.arange(len(ids)), req)
    print(s, "targets", [m.geom(ids[i]).name for i in req])

    thumb = d.body("distal_thumb_" + s)
    index = d.body("2distph_" + s)

    def calc(x):
        if np.array_equal(x, calc.prev):
            return calc.last
        p.update(zip(names, x))
        fs.forward(p, geoms=True)
        dis = distances()
        h = (verts @ d.geom_xmat[blade].reshape(3, 3)[2]).min() + d.geom_xpos[blade, 2]
        calc.prev = x.copy()
        equal = np.r_[dis[req], 1000 * (h - 0.43), 1000 * (cap.xpos[1] - y0)]
        if wrist_deg is not None:
            equal = np.r_[100 * (x[6] - np.radians(wrist_deg)), equal]
        calc.last = (
            equal,
            np.r_[dis[free], f.clearance() - f.ref, f.separation()],
            1000 * (thumb.xpos[1] - index.xpos[1]),
        )
        return calc.last

    calc.prev = None
    margin = min(np.r_[x0 - lo, hi - x0])
    ans = minimize(
        (lambda x: 0.5 * (calc(x)[2] / 80) ** 2)
        if approach
        else (lambda x: 0.5 * np.sum((x - x0) ** 2)),
        x0,
        jac=None if approach else (lambda x: x - x0),
        method="SLSQP",
        bounds=list(zip(lo + margin, hi - margin)),
        constraints=[
            {"type": "eq", "fun": lambda x: calc(x)[0]},
            {"type": "ineq", "fun": lambda x: calc(x)[1]},
        ],
        options={"ftol": 1e-9, "maxiter": 100 if approach else 40},
    )
    a, b, _ = calc(ans.x)
    fs.verify(p)
    print(
        s,
        goal,
        margin,
        ans.success,
        ans.nit,
        max(abs(a)),
        min(b),
        np.degrees(ans.x[:7]).round(1),
        flush=True,
    )
    return ans.success and max(abs(a)) <= 1e-6 and min(b) >= -1e-6


def check(r, tag):
    m, d = r.m, r.d
    base, _ = mesh(m, d, "torso_geom_13")
    pose = source_pose(r.ex, r.idx, d.qpos)
    rod = d.geom("bar_load")
    for s in "rl":
        scap, _ = mesh(m, d, "scapula_" + s)
        rib = fcl.distance(base, scap, fcl.DistanceRequest(), fcl.DistanceResult())
        table = bench_vertical(r, m.geom("scapula_" + s).id)
        checks = audit(m, d, s)
        _, _, verts = geometry(m, d, m.body("fifthmc_" + s).id)
        _, lb = certificate((verts - rod.xpos) @ rod.xmat.reshape(3, 3), 0.0145, 1.1)
        if (
            not np.isfinite([lb, rib, table]).all()
            or min(lb, rib, checks["rod_lower_mm"]) <= 0
            or abs(table) > 1e-5
            or checks["hits"]
        ):
            raise ValueError(("geometry", s, rib, table, lb, checks))
        yield dict(
            variant=tag,
            side=s,
            rib_mm=rib * 1000,
            bench_mm=table,
            mc5_rod_mm=lb * 1000,
            wrist_source_deg=np.degrees(pose["flexion_" + s]),
            patches=sum(c[0] == s for c in pads(r)),
            **checks,
        )


def main(folder, lib, source, out):
    with np.load(out / "bench.npz", allow_pickle=False) as z:
        if z["allow_training"].item() is not False:
            raise ValueError("archive")
        init = z["bench_blades"]
    poses = {"bench_blades": init}
    rows = []
    static = []
    traces = []
    checks = []
    for kg in (20, 5):
        r = Rig(folder, lib, source, thumb=True, equipment=Station(kg))
        surface(r)
        m, d = r.m, r.d
        r.read(240)
        sp = Spine(r)
        for _, bank in r.extra.banks:
            bank.clean_state = os.State(bank.state)
        eq = m.eq_data.copy()
        if kg == 20:
            reset(r, "bench", init)
            inside(r, "bench", init, bench_blades=True, mirror_left=True)
            poses["bilateral"] = d.qpos.copy()
            for base, tag in (
                ("bench_blades", "palm"),
                ("bilateral", "bilateral_palm"),
            ):
                reset(r, "bench", poses[base])
                for s in "rl":
                    if not palm(r, s, ["firstmc", "fifthmc"]):
                        raise ValueError("grip")
                poses[tag] = d.qpos.copy()
            np.savez_compressed(out / "palm.npz", allow_training=False, **poses)
        for tag, q in poses.items():
            patch = tag.endswith("palm")
            m.eq_data[:] = eq
            fn = prepare(r, sp, "bench", q, palms=patch)
            if kg == 20:
                checks.extend(check(r, tag))
                save(out, "bones", checks)
                for w in (0, 5, 20):
                    rec = screen(r, "bench", w)
                    rec["variant"] = tag
                    static.append(rec)
                save(out, "patch", static)
            act, force, res, err = recruit(r, fn, "bench", kg)
            for h in (0.0005, 0.00025):
                m.eq_data[:] = eq
                data = trial(r, sp, "bench", q, h, act, force, palms=patch)
                for x in data:
                    x["variant"] = tag
                    x["plan_kg"] = kg
                rec = summarize(data, kg)
                rec.update(max_joint_error_Nm=res, max_force_error_N=err)
                print(
                    tag,
                    kg,
                    h,
                    rec["valid_ms"],
                    rec["axes"],
                    rec["peak_human_N"],
                    flush=True,
                )
                rows.append(rec)
                traces.extend(data)
            save(out, "palm_transfer", traces)
            save(out, "palm_summary", rows)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
