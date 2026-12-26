"""Development configurations only. No transfer of cached spine forces to new poses."""

import mujoco as mj
import numpy as np
import opensim as os
from lift_station import HEIGHT, horizontal
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation
from trc_rig import source_pose
from upper_common import limits
from upper_joint import closest
from upper_reach import JOINTS, endpoints


def gap(r, i, j):
    return mj.mj_geomDistance(r.m, r.d, i, j, 2.0, None)


def group(m, *names):
    return [
        i
        for i in np.flatnonzero(m.geom_contype)
        if m.body(m.geom_bodyid[i]).name in names
    ]


def prepare(r, q, variant, offset=0.0):
    m, d = r.m, r.d
    mj.mj_resetData(m, d)
    pose = source_pose(r.ex, r.idx, q)
    bench = variant == "bench"
    sumo = variant == "sumo"
    squat = variant in ("high_bar", "low_bar")
    if squat:
        d.qpos[:7] = q[:7]
    else:
        if bench:
            d.qpos[0] = offset
        for n in r.names[:6]:
            pose[n] = 0.0
        angle = -90 if bench else 45 if sumo else 60
        root = Rotation.from_euler("y", angle, degrees=True) * Rotation.from_quat(
            np.roll(m.qpos0[3:7], -1)
        )
        d.qpos[3:7] = np.roll(root.as_quat(), 1)
        values = (
            [0, -12, -10, 90, 0, 0, 0]
            if bench
            else [100, -36, -30, 75, 15, 0, 0]
            if sumo
            else [95, -5, -5, 55, 20, 0, 0]
        )
        for s in "rl":
            pose.update(
                zip(
                    [n for n in r.names[-14:] if n.endswith("_" + s)],
                    np.deg2rad(values),
                )
            )
    r.ex.forward(d, pose)
    gear = r.equipment
    gear.select(variant, horizontal(0, 1.9))
    gear.place(m, d, d.qpos[:-7])
    feet = group(m, "calcn_r", "toes_r", "calcn_l", "toes_l")
    back = group(m, "thorax", "torso", "scapula_l", "scapula_r")
    if squat:
        level = 2 if variant == "high_bar" else 4
        z = d.geom(f"torso_geom_{13 - level}").xpos[2]
        base = d.body("torso").xpos
        axis = d.body("torso").xmat.reshape(3, 3)[:, 0]
        p = base.copy()
        p[2] = z
        p[1] = 0
        p[0] = d.geom(f"torso_geom_{13 - level}").xpos[0]
        lo, hi = 0.0, 0.4
        for _ in range(40):
            mid = (lo + hi) / 2
            d.qpos[-7:-4] = p - axis * mid
            mj.mj_forward(m, d)
            if min(gap(r, g, gear.geom) for g in back) < 0:
                lo = mid
            else:
                hi = mid
        bar = d.qpos[-7:].copy()
    elif bench:
        d.qpos[2] -= min(
            gap(r, g, gear.bench) for g in back + group(m, "pelvis", "head")
        )
        mj.mj_forward(m, d)
        bar = horizontal(
            d.body("humerus_r").xpos[0], d.body("humerus_r").xpos[2] + 0.55
        )
    else:
        d.qpos[2] -= min(gap(r, g, gear.floor) for g in feet)
        mj.mj_forward(m, d)
        bar = horizontal(
            np.mean([d.body("calcn_" + s).xpos[0] for s in "rl"]) + 0.11, HEIGHT
        )
    gear.select(variant, bar)
    gear.place(m, d, d.qpos[:-7])
    return pose


class Fast:
    def __init__(self, r):
        self.r = r
        m = r.m
        self.ids = np.array(list(r.idx.values()))
        self.dep = m.jnt_qposadr[m.eq_obj1id]
        self.src = m.jnt_qposadr[m.eq_obj2id]
        self.coef = m.eq_data[:, :5]
        self.calls = [
            (r.idx[parent], m.joint(k).qposadr[0], f)
            for k, (parent, f) in r.ex.curves.items()
        ]

    def forward(self, pose, *, geoms=False):
        m, d = self.r.m, self.r.d
        v = d.qpos
        v[self.ids] = [pose[n] for n in self.r.names]
        x = np.where(m.eq_obj2id < 0, 0, (v - m.qpos0)[self.src])
        v[self.dep] = m.qpos0[self.dep] + (self.coef * x[:, None] ** np.arange(5)).sum(
            1
        )
        mapped = [
            (dest, f.calcValue(os.Vector(1, float(v[src]))))
            for src, dest, f in self.calls
        ]
        for dest, val in mapped:
            v[dest] = val
        mj.mj_kinematics(m, d)
        if geoms:
            A = d.xmat[m.geom_bodyid].reshape(-1, 3, 3)
            d.geom_xpos[:] = d.xpos[m.geom_bodyid] + (A @ m.geom_pos[..., None])[..., 0]
            d.geom_xmat[:] = (A @ self.G).reshape(-1, 9)

    def geometry(self):
        self.G = Rotation.from_quat(np.roll(self.r.m.geom_quat, -1, axis=1)).as_matrix()
        return self

    def verify(self, pose):
        self.forward(pose, geoms=True)
        d = self.r.d
        arrays = (d.qpos, d.xpos, d.geom_xpos, d.geom_xmat)
        ref = [a.copy() for a in arrays]
        self.r.ex.forward(d, pose)
        for a, b in zip(ref, arrays):
            np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)


def solve(r, q, v, *, head=False, offset=0.0):
    m, d = r.m, r.d
    gear = r.equipment
    p = prepare(r, q, v, offset)
    fast = Fast(r).geometry()
    bench = v == "bench"
    squat = v.endswith("_bar")
    sumo = v == "sumo"
    span = {
        "bench": 0.65,
        "high_bar": 0.78,
        "low_bar": 0.78,
        "conventional": 0.44,
        "sumo": 0.4,
    }[v]
    bounds = limits(r.folder)
    names = []
    low = []
    high = []
    for s in "rl":
        if not squat:
            arm = [60, 80, 0, 45, 60, 0, 0] if bench else [80, 65, -20, 5, 70, 0, 0]
            p.update({n + "_" + s: x for n, x in zip(JOINTS, np.radians(arm))})
            legs = (
                [-15, -10, 5, 75, 0, 0, 0]
                if bench
                else [110, -45, -15, 86, 13, 0, 0]
                if sumo
                else [105, -13, -5, 67, 14, 0, 0]
            )
            p.update(
                zip([n for n in r.names[-14:] if n.endswith("_" + s)], np.radians(legs))
            )
        for key in (
            list(r.names[6:11])
            + [n + "_r" for n in JOINTS]
            + ([] if squat else r.names[-14:-8])
        ):
            n = key[:-1] + s
            names.append(n)
            a1, a2 = (
                bounds[n]
                if n in bounds
                else (r.ex.source_ranges[n] if n in r.names[-14:] else m.joint(n).range)
            )
            low.append(a1)
            high.append(a2)
    if not squat:
        names.append("flex_extension")
        low.append(m.joint("flex_extension").range[0])
        high.append(m.joint("flex_extension").range[1])
        p["flex_extension"] = 0 if bench else -0.05
        if not bench:
            for s in "rl":
                k = "elbow_flex_" + s
                i = names.index(k)
                p[k] = 0.0
                del names[i], low[i], high[i]
    if squat:
        extra = [0.0]
        low += [-0.025]
        high += [0.025]
    else:
        extra = [
            np.deg2rad(-87 if bench else 47 if sumo else 54),
            0.60 if bench else 0.67,
            d.qpos[-7],
            d.qpos[-5],
        ]
        low += [
            np.deg2rad(-110 if bench else 30),
            0.3,
            -0.60 + offset if bench else -0.5,
            0.9 if bench else HEIGHT - 1e-10,
        ]
        high += [
            np.deg2rad(-75 if bench else 90),
            0.95,
            -0.35 + offset if bench else 0.5,
            1.35 if bench else HEIGHT + 1e-10,
        ]
    base = d.qpos[-7:-4].copy()
    x0 = np.clip([p[n] for n in names] + extra, low, high)
    side_info = []
    for s, sign in zip("rl", [-1, 1]):
        blade = m.geom("scapula_" + s).id
        k = m.geom_dataid[blade]
        start = m.mesh_vertadr[k]
        verts = m.mesh_vert[start : start + m.mesh_vertnum[k]].astype(float)

        leg = group(m, "tibia_" + s)
        targets = np.outer(
            np.array([span / 2 + 0.09, span / 2 - 0.09]) * sign, [0, 1, 0]
        )
        side_info.append((s, sign, targets, blade, verts, leg))
    regions = {s: (group(m, "calcn_" + s), group(m, "toes_" + s)) for s in "rl"}
    support = {
        n: group(m, n) for n in ("pelvis", "thorax", "head", "femur_r", "femur_l")
    }
    fore = {s: group(m, "radius_" + s, "ulna_" + s) for s in "rl"}

    def fun(x):
        p.update(zip(names, x))
        if squat:
            d.qpos[-7:-4] = base - d.body("torso").xmat.reshape(3, 3)[:, 0] * x[-1]
        else:
            angle, h, u, z = x[-4:]
            d.qpos[2] = h
            d.qpos[3:7] = np.roll(
                (
                    Rotation.from_euler("y", angle)
                    * Rotation.from_quat(np.roll(m.qpos0[3:7], -1))
                ).as_quat(),
                1,
            )
            d.qpos[-7] = u
            d.qpos[-5] = z if bench else HEIGHT
        fast.forward(p, geoms=True)
        center = d.qpos[-7:-4]
        out = []
        for s, sign, targets, blade, verts, leg in side_info:
            out.extend((endpoints(d, s) - center - targets).ravel()[[0, 1, 2, 3, 5]])
            if squat:
                points = (
                    verts @ d.geom_xmat[blade].reshape(3, 3).T
                    + d.geom_xpos[blade]
                    - center
                )
                out.append(np.linalg.norm(closest(points[:, [0, 2, 1]])[:2]) - 0.0145)
            else:
                out.extend(
                    [
                        min(gap(r, i, gear.floor) for i in regions[s][0]),
                        min(gap(r, i, gear.floor) for i in regions[s][1]),
                    ]
                )
                out.append(
                    d.body("calcn_" + s).xpos[1]
                    - sign * (0.22 if bench else 0.42 if sumo else 0.12)
                )
                if not bench:
                    i = leg[1]
                    a = d.geom_xmat[i].reshape(3, 3)[[0, 2], 2]
                    normal = np.array([a[1], -a[0]]) * np.sign(a[1]) / np.linalg.norm(a)
                    out.append(
                        normal @ (center - d.geom_xpos[i])[[0, 2]]
                        - m.geom_size[i, 0]
                        - 0.0145
                        - 0.005
                    )
                    out.append(
                        min(
                            0.0,
                            min(
                                gap(r, i, j)
                                for i in fore[s]
                                for j in leg + support["femur_" + s]
                            )
                            - 0.002,
                        )
                    )

        if bench:
            for segments in (["pelvis"], ["thorax"]):

                def lower(i):
                    a = d.geom_xmat[i].reshape(3, 3)[2]
                    sz = m.geom_size[i]
                    return (
                        d.geom_xpos[i, 2]
                        - (
                            np.linalg.norm(a * sz)
                            if m.geom_type[i] == 4
                            else sz[0] + sz[1] * abs(a[2])
                        )
                        - 0.43
                    )

                out.append(min(lower(i) for i in support[segments[0]]))
            head_gap = min(lower(i) for i in support["head"])
            out.append(head_gap if head else min(0.0, head_gap))
            for side in "rl":
                out.append(
                    min(
                        0.0,
                        min(gap(r, i, gear.bench) for i in support["femur_" + side]),
                    )
                )
        return out

    opt = least_squares(
        fun, x0, bounds=(low, high), gtol=1e-12, xtol=1e-12, ftol=1e-12, max_nfev=62
    )
    if not squat or np.max(np.abs(fun(opt.x))) > 1e-9:
        opt = least_squares(
            fun,
            opt.x,
            bounds=(low, high),
            method="dogbox",
            gtol=1e-13,
            ftol=1e-13,
            xtol=1e-13,
            max_nfev=70,
        )
    res = np.array(fun(opt.x)) * 1000
    fast.verify(p)
    gear.select(v, d.qpos[-7:])
    gear.place(m, d, d.qpos[:-7])
    if np.max(np.abs(res)) > 1e-5 or not np.isfinite(res).all():
        raise ValueError(("fit residual x1000", v, res))
    return span


def inside(r, v, q, *, bench_blades=False, mirror_left=False):
    m, d = r.m, r.d
    d.qpos[:] = q
    mj.mj_forward(m, d)
    p = source_pose(r.ex, r.idx, q)
    fast = Fast(r).geometry()
    bounds = limits(r.folder)
    names = [
        n[:-1] + s
        for s in "rl"
        for n in list(r.names[6:11]) + [k + "_r" for k in JOINTS]
    ]
    x0 = np.array([p[n] for n in names])
    lo, hi = np.array([bounds[n] if n in bounds else m.joint(n).range for n in names]).T
    pts = {s: endpoints(d, s).copy() for s in "rl"}
    if mirror_left:
        if not bench_blades or v != "bench":
            raise ValueError("bench only")
        x0[:12] = x0[12:]
    hull = {}
    for s in "rl":
        blade = m.geom("scapula_" + s).id
        k = m.geom_dataid[blade]
        start = m.mesh_vertadr[k]
        hull[s] = (blade, m.mesh_vert[start : start + m.mesh_vertnum[k]].astype(float))

    def eq(y):
        p.update(zip(names, y[:-1]))
        fast.forward(p, geoms=True)
        out = []
        for s in "rl":
            out.extend((endpoints(d, s) - pts[s]).ravel()[[0, 1, 2, 3, 5]])
            if v.endswith("_bar"):
                blade, verts = hull[s]
                points = (
                    verts @ d.geom_xmat[blade].reshape(3, 3).T
                    + d.geom_xpos[blade]
                    - q[-7:-4]
                )
                out.append(np.linalg.norm(closest(points[:, [0, 2, 1]])[:2]) - 0.0145)
            elif v == "bench" and bench_blades:
                blade, verts = hull[s]
                height = (
                    verts @ d.geom_xmat[blade].reshape(3, 3)[2] + d.geom_xpos[blade, 2]
                )
                out.append(height.min() - 0.43)
        return out

    def margins(y):
        return np.r_[y[:-1] - lo, hi - y[:-1]] - y[-1]

    res = minimize(
        lambda y: 0.5 * np.sum((y[:-1] - x0) ** 2) - y[-1],
        np.r_[x0, 0.0],
        method="SLSQP",
        bounds=[*zip(lo, hi), (0, None)],
        constraints=[{"type": "eq", "fun": eq}, {"type": "ineq", "fun": margins}],
        options={"ftol": 1e-12, "maxiter": 80},
    )
    if (
        not res.success
        or max(abs(np.array(eq(res.x)))) > 1e-9
        or min(margins(res.x)) < -1e-9
    ):
        raise ValueError("interior fit")
    fast.verify(p)
    for s in "rl":
        np.testing.assert_allclose(endpoints(d, s), pts[s], atol=1e-9, rtol=0)
    return np.degrees(res.x[-1])
