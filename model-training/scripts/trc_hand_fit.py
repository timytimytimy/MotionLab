"""Independent signed geometry, static feasibility and private nonlinear equilibrium."""

import sys
from pathlib import Path

import numpy as np
from knee_support import Audit
from trc_effort import effort
from trc_fixture import build
from trc_hand_mesh import audit
from trc_loaded_session import FRAMES
from trc_points import pads
from trc_realize import attach, invert
from trc_rig import collect
from trc_spacing import Fit, state
from trc_static_bar import back_sites, columns, save
from trc_whole_load import whole


def plan(r, kg, minimal=False):
    r.endpoint()
    foot = Audit()
    foot.support(r.d, r.P, None, None, None, None)
    sites = list(pads(r)) + list(back_sites(r))
    if (
        len(sites) < 12
        or sum(v[0] == "back" for v in sites) != 2
        or max(abs(z[-1]) for z in sites) > 1e-6
    ):
        raise ValueError("tangency")
    print("support", [x[1] for x in sites], flush=True)
    weight = np.r_[-kg * r.m.opt.gravity, np.zeros(3)]
    J = columns(r, np.arange(90), sites, False)
    v, w, _err = whole(r.M, r.target, J, foot.inside, weight)
    if v > 1e-7:
        outside = columns(r, np.arange(90), sites, True)
        bound, _, _ = whole(r.M, r.target, outside, foot.Q, weight)
        return {
            "sites": len(sites),
            "inner_Nm": v,
            "outer_Nm": bound,
            "hand_N": None,
            "witness": " ".join(np.array(r.names)[abs(w) > 1e-7]),
        }, None
    A = np.c_[J, np.vstack([foot.inside, np.zeros((6, foot.inside.shape[1]))])]
    from trc_squeeze import squeeze

    nh = 16 * (len(sites) - 2)
    x, F, _check = (
        squeeze(r.M, r.target, A, weight, nh)
        if minimal
        else effort(r.M, r.target, A, weight)
    )
    return {
        "sites": len(sites),
        "inner_Nm": v,
        "outer_Nm": 0,
        "witness": "",
        "hand_N": sum(F[:nh]),
    }, (r.low + x * (r.high - r.low), A[:90] @ F)


def run(
    folder, lib, source, directory, out, private, kg, minimal=False, interior=False
):
    r = build(folder, lib, source, kg)
    donors = {}
    collect(folder, source, lambda *args: attach(donors, *args))
    cache = {}
    geometry, results = [], []
    private.mkdir(exist_ok=False, parents=True)
    for i, f in enumerate(FRAMES, 1):
        q0 = state(r, directory / f"private_{kg}", f)
        metrics = []
        for side in "lr":
            fit = Fit(r.m, r.d, side)
            for mode in ("baseline", "ordered"):
                if mode == "ordered":
                    if side not in cache:
                        cache[side] = fit.interior() if interior else fit.solve()
                    fit.set(cache[side])
                row = dict(
                    kg=kg,
                    frame=f,
                    side=side,
                    mode=mode,
                    **fit.report(),
                    **audit(r.m, r.d, side),
                )
                metrics.append(row)
                geometry.append(row)
                print(row, flush=True)
        save(out, f"mesh_{kg}", geometry)
        q1 = r.d.qpos.copy()
        allowed = {k for n, k in r.idx.items() if n.startswith(("mcp", "pm", "md"))}
        if not set(np.flatnonzero(q1 != q0)).issubset(allowed):
            raise ValueError("moved another axis")
        r.forward(q1[:-7])
        stats, solution = plan(r, kg, minimal)
        row = dict(kg=kg, frame=f, **stats, peak=None, residual=None, admit=False)
        if solution is not None:
            force, support = solution
            act, actual = invert(
                lambda u, f=f: r.force(u, donors[f]),
                r.start,
                r.end,
                force,
                r.low,
                r.high,
            )
            err = max(abs(r.C @ actual + support - r.rhs))
            if err > 1e-6:
                raise ValueError("residual")
            row.update(peak=max(act), residual=err)
            if all(
                t["bad"] == 0
                and t["tip_spacing_mm"] > 0
                and t["hits"] == 0
                and t["rod_lower_mm"] > 0
                for t in metrics
                if t["mode"] == "ordered"
            ):
                with (private / f"dev01_{i}.npz").open("xb") as fp:
                    np.savez_compressed(
                        fp,
                        qpos=q1[None, :-7],
                        shaft=q1[-7:],
                        mass=kg,
                        frames=[f],
                        act=act,
                        forces=actual,
                        allow_training=False,
                    )
                row["admit"] = True
        print(row, flush=True)
        results.append(row)
        save(out, f"balance_{kg}", results)


if __name__ == "__main__":
    run(
        *map(Path, sys.argv[1:7]),
        int(sys.argv[7]),
        "--minimal" in sys.argv,
        "--interior" in sys.argv,
    )
