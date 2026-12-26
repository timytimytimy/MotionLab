"""One free shaft, bench and lift-off blocks. Development fixtures in metres."""

import mujoco as mj
import numpy as np
from trc_equipment import Shaft

VARIANTS = ("high_bar", "low_bar", "bench", "conventional", "sumo")
SUPPORT = ("block_r", "block_l")
HEIGHT = 0.225
TOP = 0.43
RADIUS = 0.0145


def horizontal(x, z):
    return np.array([x, 0, z, 2**-0.5, 2**-0.5, 0, 0])


class Station(Shaft):
    def add(self, s):
        super().add(s)
        s.geom("bar_load").conaffinity |= 12
        for i, n in enumerate(("bench", *SUPPORT)):
            b = s.worldbody.add_body(name=n, mocap=True, pos=[4 + i, 0, 1])
            b.add_geom(
                name=n,
                type=mj.mjtGeom.mjGEOM_CAPSULE if i else mj.mjtGeom.mjGEOM_BOX,
                quat=[2**-0.5, 0, 2**-0.5, 0] if i else [1, 0, 0, 0],
                size=[0.61, 0.15, 0.04] if not i else [0.025, 0.08, 0],
                contype=4 if i else 8,
                conaffinity=3,
                rgba=[0.18, 0.34, 0.44, 1],
            )

    def select(self, variant, pose):
        if (
            variant not in VARIANTS
            or np.shape(pose) != (7,)
            or not np.isfinite(pose).all()
            or abs(np.linalg.norm(pose[3:]) - 1) > 1e-10
        ):
            raise ValueError("station reset")
        self.variant = variant
        self.pose = np.array(pose, float)

    def place(self, m, d, q):
        if m.nq != len(q) + 7 or m.joint(self.joint).dofadr[0] != m.nv - 6:
            raise ValueError("shaft layout")
        positions = {n: [4 + i, 0, 1] for i, n in enumerate(("bench", *SUPPORT))}
        if self.variant == "bench":
            positions["bench"] = [-0.30, 0, TOP - 0.04]
        elif self.variant in ("conventional", "sumo"):
            for n, y in zip(SUPPORT, (-0.9, 0.9)):
                positions[n] = [self.pose[0], y, HEIGHT - RADIUS - 0.025]
        for n, p in positions.items():
            j = m.body(n).mocapid[0]
            if j < 0:
                raise ValueError("missing fixture")
            d.mocap_pos[j] = p
            d.mocap_quat[j] = [1, 0, 0, 0]
        self.geom = m.geom("bar_load").id
        self.floor = m.geom("floor").id
        self.bench = m.geom("bench").id
        self.blocks = [m.geom(n).id for n in SUPPORT]
        self.history = []
        self.start = self.pose[:3].copy()
        d.qpos[-7:] = self.pose
        d.qvel[-6:] = 0
        mj.mj_forward(m, d)

    def human_force(self, m, d, h):
        if np.any(d.qfrc_applied[-6:]) or np.any(d.xfrc_applied):
            raise ValueError("external force")
        self.v = d.qvel[-6:-3].copy()
        self.reactions = np.zeros(
            (4, 3)
        )  # on bar from R/L blocks and human, on human from bench
        self.torque = np.zeros(3)
        self.depth = self.margin = self.remote = 0.0
        parts = set()
        for i, c in enumerate(d.contact):
            a, b = c.geom
            if self.geom in c.geom:
                g = b if a == self.geom else a
                if g in (self.floor, self.bench):
                    raise ValueError("unexpected shaft collision")
                channel = self.blocks.index(g) if g in self.blocks else 2
                sign = 1 if b == self.geom else -1
            elif self.bench in c.geom:
                g = b if a == self.bench else a
                if g == self.floor or g in self.blocks:
                    raise ValueError("unexpected bench collision")
                channel = 3
                sign = 1 if a == self.bench else -1
            elif any(g in self.blocks for g in c.geom):
                raise ValueError("unexpected support collision")
            else:
                continue
            if c.efc_address < 0:
                continue
            v = np.empty(6)
            mj.mj_contactForce(m, d, i, v)
            f, t = sign * v.reshape(2, 3) @ c.frame.reshape(3, 3)
            self.reactions[channel] += f
            if channel != 3:
                self.torque += t + np.cross(c.pos - d.xpos[m.body("equipment").id], f)
                self.depth = max(self.depth, -c.dist)
                if v[0] > 0:
                    self.remote = max(self.remote, c.dist)
                    self.margin = max(self.margin, c.includemargin)
                    parts.add(m.body(m.geom_bodyid[g]).name)
        self.parts = " ".join(sorted(parts))
        self.force = self.reactions[:3].sum(axis=0)
        return self.reactions[3] - self.reactions[2]

    def after(self, m, d, h):
        super().after(m, d, h)
        self.history[-1].update(
            zip((*SUPPORT, "human_on_bar", "bench_on_human"), self.reactions[:, 2])
        )


def fixture(mass, h, witness=False):
    s = mj.MjSpec()
    s.worldbody.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.1])
    if witness:
        b = s.worldbody.add_body(name="witness", pos=[-0.30, 0, TOP + 0.05])
        b.add_freejoint()
        b.add_geom(type=mj.mjtGeom.mjGEOM_SPHERE, size=[0.05, 0, 0], mass=10)
    gear = Station(mass, blades=False)
    gear.add(s)
    m = s.compile()
    m.opt.timestep = h
    m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
    d = mj.MjData(m)
    gear.select(
        "bench" if witness else "conventional", horizontal(0, 2 if witness else HEIGHT)
    )
    gear.place(m, d, d.qpos[:-7])
    return gear, m, d


def cycle(mass, h, witness=False):
    gear, m, d = fixture(mass, h, witness)
    residual = 0.0
    air = []
    peak = 0.0
    for i in range(round(0.50 / h)):
        if not witness and i == round(0.15 / h):
            d.qvel[-4] = 0.5  # deliberate launch separating the rod, no human
        gap = d.qpos[-5] - HEIGHT
        v = d.qvel[:3].copy()
        before = d.qvel[-6:-3].copy()
        mj.mj_step(m, d)
        finish = d.qvel.copy()
        # mj_step retains contacts at the start of the step.
        human = gear.human_force(m, d, h)
        gear.v = before
        gear.after(m, d, h)
        if witness:
            residual = max(
                residual,
                np.linalg.norm(
                    10 * (finish[:3] - v) - h * (human + 10 * m.opt.gravity)
                ),
            )
        else:
            np.testing.assert_array_equal(human, 0.0)
            if gap > 1e-5:
                air.append(np.linalg.norm(gear.reactions[:2]))
            peak = max(peak, gap)
        residual = max(residual, gear.history[-1]["error_Ns"])
    final = gear.history[-1]
    if (
        residual > 1e-8
        or (witness and abs(final["bench_on_human"] - 98.1) > 0.05)
        or (
            not witness
            and (
                not air
                or max(air) > 1e-7
                or any(abs(final[n] - mass * 9.81 / 2) > 0.05 for n in SUPPORT)
            )
        )
    ):
        raise ValueError(
            ("station cycle", residual, len(air), max(air, default=None), final)
        )
    return dict(
        mass_kg=mass,
        dt_ms=h * 1000,
        case="10kg_bench_witness" if witness else "block_release",
        peak_mm=1000 * peak,
        air_steps=len(air),
        air_max_N=max(air, default=None),
        max_error_Ns=residual,
        **{n: final[n] for n in (*SUPPORT, "human_on_bar", "bench_on_human")},
    )
