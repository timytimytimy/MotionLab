"""Test finite work around branch boundaries with coupled six-axis kinematics."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from joint_audit import limits
from joint_source import checked, model
from mechanics import TRUNK, independent, project
from native_report import save
from path_inventory import topology


def allow_both_sides(m, folder):
    """Diagnostic candidate on a fresh CPU model only. Not a complete endpoint fix."""
    root = ET.parse(checked(folder, "torso"))
    cyl = root.find(".//Body[@name='torso']//WrapCylinder[@name='Cylinder']")
    if cyl.findtext("quadrant") != "all" or cyl.findtext("active") != "true":
        raise ValueError("donor")
    indices = []
    for level in (2, 3, 4):
        for side in "rl":
            name = f"IL_L{level}_{side}"
            obj = root.find(f".//Thelen2003Muscle[@name='{name}']//PathWrap")
            if obj.findtext("wrap_object") != "Cylinder" or obj.findtext(
                "range"
            ).split() != ["-1", "-1"]:
                raise ValueError(name)
            i = m.actuator(name).id
            pts, ws = topology(m, i)
            if (
                len(pts) != 2
                or len(ws) != 1
                or ws[0][:4] != [0, "back_cylinder_l", "torso", "cylinder"]
                or not ws[0][4]
            ):
                raise ValueError(name)
            t = m.actuator_trnid[i, 0]
            indices.append(m.tendon_adr[t] + 1)
    if len(set(indices)) != 6:
        raise ValueError("shared tendon")
    m.wrap_prm[indices] = -1


class Probe:
    def __init__(self, folder, free_side=False):
        m = self.m = model(folder)
        self.d = mj.MjData(m)
        self.names = [f"IL_L{k}_{side}" for k in (2, 3, 4) for side in "rl"]
        self.ids = np.array([m.actuator(n).id for n in self.names])
        shapes = [topology(m, i) for i in self.ids]
        if any(len(p) != 2 or len(w) != 1 or w[0][3] != "cylinder" for p, w in shapes):
            raise ValueError("paths")
        if free_side:
            allow_both_sides(m, folder)
        self.sites = np.array([[m.site(t[0]).id for t in p] for p, _ in shapes])
        self.geoms = np.array([m.geom(w[0][1]).id for _, w in shapes])
        self.radius, self.half = m.geom_size[self.geoms, :2].T
        domains, _ = limits(m, folder)
        ids = [m.joint(n).id for n in TRUNK]
        self.cols = [list(independent(m)).index(i) for i in ids]
        self.adr = m.jnt_qposadr[ids]
        self.lo, self.hi = np.array([domains[i][0] for i in ids]).T

    def sample(self, q):
        m, d = self.m, self.d
        if np.any((q < self.lo) | (q > self.hi)):
            raise ValueError("outside joint domain")
        d.qpos[self.adr] = q
        B = project(m, d)
        pos = (d.site_xpos[self.sites] - d.geom_xpos[self.geoms, None]) @ d.geom_xmat[
            self.geoms
        ].reshape(-1, 3, 3)
        gap = np.linalg.norm(pos[:, :, :2], axis=2) - self.radius[:, None]
        J = np.zeros((m.nu, m.nv))
        mj.mju_sparse2dense(
            J, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind
        )
        return (
            d.ten_wrapnum[m.actuator_trnid[self.ids, 0]],
            d.actuator_length[self.ids],
            J[self.ids] @ B[:, self.cols],
            gap.min(1),
            self.half - abs(pos[:, :, 2]).max(1),
            pos,
        )


def outside(X, r):
    """Shortest path ignoring end caps; invalid when an endpoint is inside."""
    a, b = X[:, :2]
    u, v = np.linalg.norm([a, b], axis=1)
    if min(u, v) < r:
        return np.nan
    angle = (
        np.arccos(np.clip(a @ b / (u * v), -1, 1)) - np.arccos(r / u) - np.arccos(r / v)
    )
    if angle <= 0:
        return np.linalg.norm(X[1] - X[0])
    return np.hypot(
        np.sqrt(u * u - r * r) + np.sqrt(v * v - r * r) + r * angle, X[1, 2] - X[0, 2]
    )


def rays(p):
    yield np.array([0, 0, 0, 0.49, 0, 0])
    rng = np.random.default_rng(25)
    yield from rng.uniform(0.98 * p.lo, 0.98 * p.hi, size=(32, 6))


def audit(p):
    for k, q in enumerate(rays(p)):
        grid = np.linspace(0, 1, 65)
        n = np.stack([p.sample(x * q)[0] for x in grid])
        for a, i in zip(*np.where(np.diff(n, axis=0) != 0)):
            left, r = grid[a : a + 2]
            for _ in range(36):
                mid = (left + r) / 2
                if p.sample(mid * q)[0][i] == n[a, i]:
                    left = mid
                else:
                    r = mid
            t = (left + r) / 2
            for h in (1e-4, 1e-6, 1e-8):
                if not h < t < 1 - h:
                    raise ValueError("edge")
                A, C = [p.sample((t + s * h) * q) for s in (-1, 1)]
                if A[0][i] == C[0][i]:
                    raise ValueError("unresolved")
                wrapped = A if A[0][i] > 2 else C
                direct = C if wrapped is A else A
                delta = C[1][i] - A[1][i]
                work = h * ((A[2][i] + C[2][i]) @ q)
                xyz = wrapped[5][i]
                geo = outside(xyz, p.radius[i])
                yield dict(
                    ray=k,
                    name=p.names[i],
                    fraction=t,
                    h=h,
                    before=A[0][i],
                    after=C[0][i],
                    jump_mm=1000 * delta,
                    integral_mm=1000 * work,
                    residual_mm=1000 * (delta - work),
                    arm_change_mm=1000 * np.max(abs(A[2][i] - C[2][i])),
                    direct_gap_mm=1000 * direct[3][i],
                    wrapped_gap_mm=1000 * wrapped[3][i],
                    cap_margin_mm=1000 * min(A[4][i], C[4][i]),
                    analytic_error_mm=1000 * (geo - wrapped[1][i]),
                    straight_error_mm=1000
                    * (np.linalg.norm(np.diff(direct[5][i], axis=0)) - direct[1][i]),
                )


if __name__ == "__main__":
    p = Probe(Path(sys.argv[1]), free_side="--all" in sys.argv[3:])
    dst = Path(sys.argv[2])
    dst.mkdir(exist_ok=True, parents=True)
    save(
        dst, "rays", [dict(ray=i, **dict(zip(TRUNK, q))) for i, q in enumerate(rays(p))]
    )
    save(dst, "switch", list(audit(p)))
