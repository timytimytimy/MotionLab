"""Free uniform 29 mm cylinder against existing proxies. No anatomical certification."""

import mujoco as mj
import numpy as np


class Shaft:
    joint = "equipment_free"

    def __init__(self, mass, *, blades=True):
        self.blades = blades
        if not np.isfinite(mass) or mass <= 0:
            raise ValueError("mass")
        self.mass = mass
        self.launch = 0.0
        self.target = "thorax_coll3"

    def add(self, s):
        if self.blades:
            for side in "lr":
                geom = s.geom("scapula_" + side)
                if geom.contype or geom.conaffinity:
                    raise ValueError("mask")
                geom.contype = 2
        b = s.worldbody.add_body(name="equipment", pos=[0, 0, 3])
        b.add_freejoint(name=self.joint)
        b.add_geom(
            name="bar_load",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            size=[0.0145, 1.1, 0],
            mass=self.mass,
            contype=0,
            conaffinity=3 if self.blades else 1,
        )

    def place(self, m, d, q):
        j = m.joint(self.joint)
        if int(j.qposadr[0]) != len(q) or m.nq != len(q) + 7 or j.dofadr[0] != m.nv - 6:
            raise ValueError("free joint layout")
        before = d.qpos[:-7].copy()
        self.geom = m.geom("bar_load").id
        self.floor = m.geom("floor").id
        self.history = []
        target = m.geom(self.target).id
        x, y, z = d.geom_xpos[target]
        d.qpos[-7:] = [x, y, z, 2**-0.5, 2**-0.5, 0, 0]

        def touching(height):
            d.qpos[-5] = height
            mj.mj_forward(m, d)
            return any(self.geom in c.geom for c in d.contact)

        lo, hi = z, z + 0.5
        if touching(hi) or not touching(lo):
            raise ValueError("contact bracket")
        for _ in range(34):
            mid = (hi + lo) / 2
            if touching(mid):
                lo = mid
            else:
                hi = mid
        if touching(hi + 1e-6):
            raise ValueError("initial overlap")
        self.start = d.qpos[-7:-4].copy()
        d.qvel[-4] = self.launch
        mj.mj_forward(m, d)
        np.testing.assert_array_equal(before, d.qpos[:-7])

    def human_force(self, m, d, h):
        if np.any(d.qfrc_applied[-6:]) or np.any(d.xfrc_applied):
            raise ValueError("external load")
        self.v = d.qvel[-6:-3].copy()
        force = np.zeros(3)
        parts = set()
        penetration = 0.0
        self.remote = 0.0
        self.margin = 0.0
        for i, c in enumerate(d.contact):
            if self.geom not in c.geom or c.efc_address < 0:
                continue
            other = c.geom1 if c.geom2 == self.geom else c.geom2
            if other == self.floor:
                raise ValueError("floor hit")
            v = np.empty(6)
            mj.mj_contactForce(m, d, i, v)
            force += (1 if c.geom2 == self.geom else -1) * (
                v[:3] @ c.frame.reshape(3, 3)
            )
            if v[0] > 0:
                self.remote = max(self.remote, c.dist)
                self.margin = max(self.margin, c.includemargin)
                parts.add(m.body(m.geom_bodyid[other]).name)
            penetration = max(penetration, -c.dist)
        self.force = force
        self.depth = penetration
        self.parts = " ".join(sorted(parts))
        return -force

    def after(self, m, d, h):
        residual = self.mass * (d.qvel[-6:-3] - self.v) - h * (
            self.force + self.mass * m.opt.gravity
        )
        if not np.isfinite(residual).all() or max(abs(residual)) > 1e-8:
            raise ValueError("bar impulse")
        self.history.append(
            {
                "parts": self.parts,
                "fz": self.force[2],
                "remote_mm": self.remote * 1000,
                "margin_mm": self.margin * 1000,
                "depth_mm": self.depth * 1000,
                "bar_mm": (d.qpos[-5] - self.start[2]) * 1000,
                "error_Ns": np.linalg.norm(residual),
            }
        )
