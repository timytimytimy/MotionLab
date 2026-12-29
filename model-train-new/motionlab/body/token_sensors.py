"""Reference measurement adapter for a live or saved MuJoCo state.

The sensor pass uses independent scratch data, never advances the world, and never
reads the control label. Dynamic channels have a time axis, segment descriptors
are computed only once per reset. Distances in m, angles in rad except toe yaw
(deg, as in the existing six-condition archive).
"""

import numpy as np
from .anatomy import FEET, measurements
from .foot_axis import toe_axis
from .physics import mj, project
from .token_layout import BodyLayout, SEGMENTS


class BodySensors:
    def __init__(self, model):
        self.layout = BodyLayout.from_model(model)
        self.m = m = model
        self.d = mj.MjData(m)
        self.ids = np.asarray(self.layout.indices)
        self.floor = m.geom("floor").id
        self.feet = {m.body(name).id: i // 2 for i, name in enumerate(FEET)}
        self.mass = float(m.body_mass.sum())
        self.weight = self.mass * np.linalg.norm(m.opt.gravity)
        self.force_scale = m.actuator_gainprm[:, 2]
        low, high = m.actuator_lengthrange.T
        a, b = m.actuator_gainprm[:, :2].T
        if (
            self.weight <= 0
            or np.any(self.force_scale <= 0)
            or np.any(high <= low)
            or np.any(b <= a)
        ):
            raise ValueError("Expected calibrated muscle ranges, strength and gravity")
        self.length_unit = (high - low) / (b - a)
        self.offset = a - low / self.length_unit
        self.bones = self._bones()

    def _bones(self):
        m, d = self.m, self.d
        project(m, d)

        def dist(a, b):
            return np.linalg.norm(d.body(a).xpos - d.body(b).xpos)

        extent = [
            *(dist("femur_" + s, "tibia_" + s) for s in "rl"),
            *(dist("tibia_" + s, "talus_" + s) for s in "rl"),
            dist("femur_r", "femur_l"),
            dist("sacrum", "torso"),
            *(dist("calcn_" + s, "toes_" + s) for s in "rl"),
        ]
        # Segment spans use model anchors, not outer skin or shoe dimensions.
        return np.concatenate(
            [
                np.r_[
                    length, m.body(k).mass[0] / self.mass, m.body(k).inertia / self.mass
                ]
                for length, k in zip(extent, SEGMENTS, strict=True)
            ]
        )

    def condition(self, initial):
        return np.r_[
            measurements(self.m, initial),
            toe_axis(self.m, initial),
            self.bones,
            self.mass,
        ]

    def _support(self):
        m, d = self.m, self.d
        out = np.zeros((2, 6))
        f = np.empty(6)
        for j, c in enumerate(d.contact):
            a, b = c.geom
            if self.floor not in (a, b):
                continue
            other = b if a == self.floor else a
            if other < 0:
                continue
            foot = self.feet.get(m.geom_bodyid[other])
            if foot is None:
                continue
            mj.mj_contactForce(m, d, j, f)
            z = (1 if a == self.floor else -1) * (f[:3] @ c.frame.reshape(3, 3))[2]
            out[foot, 0] += z
            out[foot, 1:3] += z * c.pos[:2]
        for i, s in enumerate("rl"):
            heel = d.body("calcn_" + s)
            if out[i, 0] > 1.0e-8:
                out[i, 1:3] = out[i, 1:3] / out[i, 0] - heel.xpos[:2]
                out[i, 3] = 1.0
            else:
                out[i, 1:3] = 0.0
            out[i, 0] /= self.weight
            vel = np.empty(6)
            mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, heel.id, vel, 0)
            out[i, 4:] = vel[3:5]
        return out.ravel()

    def observe(self, state):
        """Pack [q, v, act] into selected channels plus measured full-body signals."""
        m, d = self.m, self.d
        x = np.asarray(state)
        if x.shape != (m.nq + m.nv + m.na,) or not np.isfinite(x).all():
            raise ValueError("Expected a finite physical state without time")
        mj.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.act[:] = np.split(x, [m.nq, m.nq + m.nv])
        mj.mj_forward(m, d)
        mj.mj_subtreeVel(m, d)
        com = d.subtree_com[1].copy()
        com[:2] -= 0.5 * (d.body("calcn_r").xpos[:2] + d.body("calcn_l").xpos[:2])
        pelvis = d.body("sacrum").xmat.reshape(3, 3)
        torso = d.body("torso").xmat.reshape(3, 3)
        # Two columns of the relative rotation uniquely determine the third.
        rotation = (pelvis.T @ torso)[:, :2].ravel()
        muscle = np.stack(
            (
                self.offset + d.actuator_length / self.length_unit,
                d.actuator_velocity / self.length_unit,
                -d.actuator_force / self.force_scale,
            ),
            axis=-1,
        )
        packed = np.r_[
            x[self.ids],
            muscle.ravel(),
            com,
            d.subtree_linvel[1],
            rotation,
            self._support(),
        ]
        if not np.isfinite(packed).all() or any(w.number for w in d.warning):
            raise FloatingPointError("Invalid sensory reconstruction")
        return packed


class SensorBatch:
    """Native reference for heterogeneous lanes. Sequential use, one scratch per body."""

    def __init__(self, layout, models):
        cache = {}
        self.lanes = []
        if models is None:
            raise ValueError("Full measurements require one physical model per lane")
        for model in models:
            if id(model) not in cache:
                sensor = BodySensors(model)
                if not layout.matches(sensor.layout):
                    raise ValueError(
                        "Actuator identities, joint bounds or sensor order differ"
                    )
                cache[id(model)] = sensor
            self.lanes.append(cache[id(model)])
        if not self.lanes:
            raise ValueError("No physical models provided")

    def observe(self, states):
        return np.stack([s.observe(x) for s, x in zip(self.lanes, states, strict=True)])

    def condition(self, initial, expected):
        actual = np.stack(
            [s.condition(x) for s, x in zip(self.lanes, initial, strict=True)]
        )
        if expected.shape != actual[:, :6].shape or not np.allclose(
            actual[:, :6], expected, atol=1e-7, rtol=0.0
        ):
            raise ValueError("Body and supplied stance measurements disagree")
        return actual

    def sequence(self, states, conditions):
        # Split by body, preserving the original time-major order. No teacher
        # command enters the mechanical measurements.
        c = self.condition(states[0], conditions)
        x = np.stack([self.observe(row) for row in states])
        return x, c
