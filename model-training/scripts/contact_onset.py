"""Pre-lift constraint power audit on CPU31 jig, input speeds before mj_step."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from digit_inertia import change
from floor_grip import initial, model
from native_report import save


def probe(side, mode, ms, level, integrator="EULER"):
    m = model(side, 5, wrist=True)
    reference = m.body_invweight0.copy()
    if mode == "host_shape_R":
        import copy

        alt = copy.copy(m)
        change(alt, True, False)
        reference = alt.body_invweight0.copy()
    change(
        m,
        mode in ("shape", "both", "both_host_R"),
        mode in ("host", "shape", "host_shape_R"),
    )
    if mode in ("host_shape_R", "both_host_R"):
        # Diagnostic only. Cross the reference contact weights, not the mass matrix.
        m.body_invweight0[:] = reference
    m.opt.integrator = getattr(mj.mjtIntegrator, "mjINT_" + integrator)
    m.opt.timestep = h = ms / 1000
    m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
    d = initial(m, side, level)
    z = d.qpos[0]
    rod = m.geom("rod").id
    seen = set()
    totals = dict.fromkeys(("muscle", "passive", "limit", "rod", "self", "other"), 0.0)
    peak = 0
    worst = 0
    max_err = 0
    for tick in range(round(300 / ms)):
        d.qpos[0] = z
        d.qvel[0] = 0
        d.qfrc_applied[0] = m.body_subtreemass[m.jnt_bodyid[0]] * 9.81
        v = d.qvel.copy()
        v[-6:] = 0
        mj.mj_step(m, d)
        power = np.empty(d.nefc)
        mj.mj_mulJacVec(m, d, power, v)
        power *= d.efc_force
        max_err = max(max_err, abs(power.sum() - d.qfrc_constraint @ v))
        limit = d.efc_type == mj.mjtConstraint.mjCNSTR_LIMIT_JOINT
        labels = np.where(limit, "limit", "other")
        depth = 0
        normal = 0
        for c in d.contact:
            if c.efc_address < 0:
                continue
            if rod in c.geom:
                depth = max(depth, -1000 * c.dist)
                normal += d.efc_force[c.efc_address]
                labels[c.efc_address : c.efc_address + c.dim] = "rod"
            elif 0 not in m.geom_bodyid[c.geom]:
                labels[c.efc_address : c.efc_address + c.dim] = "self"
        peak = max(peak, depth)
        q = d.qpos[1:-7]
        low, high = m.jnt_range[1:-1].T
        over = np.maximum(low - q, q - high)
        worst = max(worst, np.rad2deg(max(over)))
        events = {
            "touch": normal > 0,
            "limit": any(limit),
            "over5": worst >= 5,
            "depth2": peak >= 2,
            "depth10": peak >= 10,
            "end": tick == round(300 / ms) - 1,
        }
        for name, flag in events.items():
            if flag and name not in seen:
                seen.add(name)
                yield dict(
                    side=side,
                    mode=mode,
                    ms=ms,
                    level=level,
                    integrator=integrator,
                    event=name,
                    t_ms=tick * ms,
                    peak_mm=peak,
                    worst_deg=worst,
                    joint=m.joint(np.argmax(over) + 1).name,
                    speed_rad_s=max(abs(v)),
                    normal_N=normal,
                    power_err_W=max_err,
                    **{k + "_J": a for k, a in totals.items()},
                )
        totals["muscle"] += h * (d.qfrc_actuator @ v)
        totals["passive"] += h * (d.qfrc_passive @ v)
        for key in ("rod", "limit", "self", "other"):
            totals[key] += h * power[labels == key].sum()
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise ValueError(tick)


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    side = sys.argv[2]
    rows = []
    for mode, level, method in [
        ("host_shape_R", 0.15, "EULER"),
        ("both_host_R", 0.15, "EULER"),
        ("both", 0.15, "EULER"),
        ("both", 0, "EULER"),
        ("host", 0.15, "EULER"),
        ("both", 0.15, "IMPLICITFAST"),
    ]:
        for ms in (0.5, 0.25, 0.125):
            rows.extend(probe(side, mode, ms, level, method))
            save(dest, "onset_" + side, rows)
