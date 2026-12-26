"""Trace actual MCP moments. Column deletion is limited to the inverse fit."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from lift_capacity import matrices, prepare
from lift_receipt import summarize
from lift_station import Station
from lift_transfer import trial
from lift_wrist import setup
from native_report import save
from trc_effort import effort
from trc_points import pads
from trc_realize import invert
from trc_static_bar import columns


class Meter(Station):
    trace = None

    def human_force(self, m, d, h):
        result = super().human_force(m, d, h)
        if self.trace is None:
            return result
        j = m.joint("mcp2_flexion_r")
        k = j.dofadr[0]
        q = d.qpos[j.qposadr[0]]
        M = np.empty((m.nv, m.nv))
        mj.mj_fullM(m, M, d.qM)
        mass = M[k] @ d.qacc
        muscle = d.qfrc_applied[k]
        support = d.qfrc_constraint[k]
        other = d.qfrc_passive[k] - d.qfrc_bias[k]
        error = abs(mass - muscle - support - other)
        if not np.isfinite(error) or error > 1e-6:
            raise ValueError(("joint balance", error))
        prox = 0.0
        for i, c in enumerate(d.contact):
            if self.geom not in c.geom or c.efc_address < 0:
                continue
            g = c.geom2 if c.geom1 == self.geom else c.geom1
            if m.body(m.geom_bodyid[g]).name == "2proxph_r":
                local = np.empty(6)
                mj.mj_contactForce(m, d, i, local)
                prox += local[0]
        self.trace.append(
            {
                "before_ms": 1000 * d.time,
                "angle_deg": np.degrees(q),
                "low_deg": np.degrees(j.range[0]),
                "high_deg": np.degrees(j.range[1]),
                "muscle_Nm": muscle,
                "constraint_Nm": support,
                "other_Nm": other,
                "inertial_Nm": mass,
                "error_Nm": error,
                "proximal_N": prox,
            }
        )
        return result


def plan(r, fn, omit):
    sites = list(pads(r))
    if omit:
        sites = [c for c in sites if not c[1].startswith("2proxph")]
    J = columns(r, np.arange(90), sites, False)
    _, G = matrices(r, "bench")
    load = np.r_[-20 * r.m.opt.gravity, np.zeros(3)]
    A = np.c_[J, np.vstack([G, np.zeros((6, G.shape[1]))])]
    u, f, _ = effort(r.M, r.target, A, load)
    act, force = invert(fn, r.start, r.end, r.low + u * (r.high - r.low), r.low, r.high)
    err = max(abs(np.r_[r.C @ force - r.rhs, -load] + A @ f))
    if err > 1e-6:
        raise ValueError("real force")
    j = 6 + r.names.index("mcp2_flexion_r")
    return act, force, err, A[j] @ f


def main(folder, lib, source, out):
    r, sp = setup(folder, lib, source, 20, station=Meter)
    eq = r.m.eq_data.copy()
    stats = []
    steps = []
    with np.load(out / "wrist.npz", allow_pickle=False) as z:
        if z["allow_training"].item() is not False:
            raise ValueError("archive")
        for tag in ("index0", "index-10"):
            q = z[tag]
            for omit in (False, True):
                r.m.eq_data[:] = eq
                fn = prepare(r, sp, "bench", q, palms=True)
                act, force, err, target = plan(r, fn, omit)
                for h in (0.00025, 0.000125):
                    r.m.eq_data[:] = eq
                    r.equipment.trace = []
                    data = trial(r, sp, "bench", q, h, act, force, palms=True)
                    meta = {"variant": tag, "omit_plan": int(omit), "dt_ms": h * 1000}
                    for row, rec in zip(data, r.equipment.trace, strict=True):
                        if not row["axes"] and (
                            len(steps) == 0
                            or rec["before_ms"] == 0
                            or abs(row["ms"] - round(row["ms"])) < 1e-8
                            or row is data[-1]
                        ):
                            steps.append(
                                {**meta, **rec, "human_on_bar_N": row["human_on_bar"]}
                            )
                    rec = {
                        **summarize(data, 20),
                        **meta,
                        "fit_Nm": err,
                        "target_constraint_Nm": target,
                    }
                    print(
                        meta,
                        rec["valid_ms"],
                        rec["axes"],
                        rec["peak_human_N"],
                        flush=True,
                    )
                    stats.append(rec)
                    save(out, "mcp", stats)
                    save(out, "moments", steps)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
