"""Isolated hand, fixed wrist. Free 29 mm cylinder under gravity."""

import mujoco as mj
import numpy as np
from body_cpu import fixture


def hand_spec(side, opposition=False, *, wrist=False):
    if side not in ("r", "l"):
        raise ValueError("invalid fixture")
    s = fixture()
    for x in list(s.equalities) + list(s.pairs) + list(s.sensors):
        s.delete(x)
    for j in list(s.joints):
        if not (
            j.name.endswith("_" + side)
            and (
                j.name.startswith(("cmc", "mp_", "ip_", "mcp", "pm", "md"))
                or (wrist and j.name in ("flexion_" + side, "deviation_" + side))
            )
        ):
            s.delete(j)
    for g in s.geoms:
        g.conaffinity = 0
        b = g.parent
        while b.name not in ("world", "lunate_" + side) and b.parent is not None:
            b = b.parent
        if b.name != "lunate_" + side:
            g.contype = 0
    if opposition:
        for g in s.geoms:
            if not g.contype:
                continue
            if "thumb" in g.parent.name:
                g.contype = 4
            elif "ph" in g.parent.name:
                g.conaffinity = 4
    return s


def jig(side, mass, *, rack=False, opposition=False):
    if mass <= 0:
        raise ValueError("invalid mass")
    s = hand_spec(side, opposition)
    if rack:
        support = s.worldbody.add_body(name="rack", mocap=True, pos=[0, 0, -5])
        for x in (-0.078, 0.078):
            support.add_geom(
                name=f"rack{x}",
                type=mj.mjtGeom.mjGEOM_BOX,
                pos=[x, -0.0195, 0],
                size=[0.006, 0.005, 0.055],
                contype=2,
                conaffinity=0,
            )
    b = s.worldbody.add_body(name="load")
    b.add_freejoint()
    b.add_geom(
        name="rod",
        type=mj.mjtGeom.mjGEOM_CYLINDER,
        size=[0.0145, 0.09, 0],
        mass=mass,
        contype=0,
        conaffinity=(3 if rack else 1) | (4 if opposition else 0),
    )
    m = s.compile()
    if m.nv != 26 or m.neq or m.jnt_type[-1] != mj.mjtJoint.mjJNT_FREE:
        raise ValueError("fixture")
    return m


def initial(m, side):
    d = mj.MjData(m)
    for i in range(20):
        name = m.joint(i).name
        if "flexion" in name and name.startswith(("mc", "pm", "md")):
            d.qpos[i] = 0.6
    d.joint("cmc_flexion_" + side).qpos[0] = 0.7
    mj.mj_forward(m, d)
    w = d.body("lunate_" + side)
    R = w.xmat.reshape(3, 3).copy()
    m.opt.gravity[:] = R @ [0, -9.81, 0]
    p = w.xpos + R @ [0, -0.075, -0.035 if side == "r" else 0.035]
    d.qpos[-7:-4] = p
    mj.mju_mat2Quat(d.qpos[-4:], R[:, [1, 2, 0]].flatten())
    mj.mj_forward(m, d)
    if d.ncon:
        raise ValueError("initial cylinder overlap")
    return d, R, p


def trial(m, side, ms, mode):
    m.opt.timestep = ms * 0.001
    d, R, p = initial(m, side)
    suffix = "_left" if side == "l" else ""

    def controls(names, level):
        d.ctrl[:] = 0
        for n in names:
            d.ctrl[m.actuator(n + suffix).id] = level

    if mode in ("hold", "release", "open"):
        controls(
            [f"{k}{i}" for k in ("FDP", "FDS") for i in range(2, 6)] + ["FPL", "OP"],
            0.15,
        )
    elif mode != "passive":
        raise ValueError(mode)
    peak = 0
    max_excess = 0
    tail = []
    dropped = None
    for t in range(0, 1500, ms):
        if t == 1000 and mode == "release":
            controls(["EDC2", "EDC3", "EDC4", "EDC5", "EPL"], 0.15)
        if t == 1000 and mode == "open":
            controls(["EDC2", "EDC3", "EDC4", "EDC5", "EPL", "EPB", "EIP", "EDM"], 1.0)
        mj.mj_step(m, d)
        if not np.isfinite(d.qpos).all() or d.warning.number.any():
            raise ValueError("unstable")
        dist = np.linalg.norm(d.qpos[-7:-4] - p)
        peak = max(peak, max((-c.dist for c in d.contact), default=0))
        q = d.qpos[:20]
        max_excess = max(
            max_excess, max(q - m.jnt_range[:20, 1]), max(m.jnt_range[:20, 0] - q)
        )
        if 750 <= t < 1000:
            force = np.zeros(3)
            thumb = False
            for i, c in enumerate(d.contact):
                wrench = np.zeros(6)
                mj.mj_contactForce(m, d, i, wrench)
                sign = 1 if c.geom[1] == m.geom("rod").id else -1
                force += sign * (wrench[:3] @ c.frame.reshape(3, 3))
                thumb |= (
                    any("thumb" in m.geom(int(g)).name for g in c.geom)
                    and wrench[0] > 0
                )
            tail.append(
                (
                    dist,
                    np.linalg.norm(d.qvel[-6:-3]),
                    d.ncon,
                    float(force @ R[:, 1]),
                    int(thumb),
                )
            )
        if dist > 0.1:
            dropped = t + ms
            break
    return dict(
        tail_mean_support_N=float(np.mean([x[3] for x in tail])) if tail else None,
        thumb_fraction=float(np.mean([x[4] for x in tail])) if tail else None,
        side=side,
        mass_kg=float(m.body("load").mass[0]),
        step_ms=ms,
        mode=mode,
        drop_ms=dropped,
        peak_overlap_mm=peak * 1000,
        limit_excess_deg=np.rad2deg(max_excess),
        tail_peak_mm=max((x[0] * 1000 for x in tail), default=None),
        tail_peak_speed_mm_s=max((x[1] * 1000 for x in tail), default=None),
        tail_min_contacts=min((x[2] for x in tail), default=None),
    )
