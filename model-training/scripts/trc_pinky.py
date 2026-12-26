"""Resolve the free-rod MCP5 equation on the same pre-integration time sample."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from body_rollout import arms
from native_report import save
from trc_combined import Posed
from trc_fixture import surface
from trc_loaded_session import FRAMES, Loaded
from trc_rig import Rig

SIDES = ("l", "r")


def split(axis, anchor, point, basis, local, sign):
    # MuJoCo gives the wrench on geom2 in the contact frame.
    lever = np.cross(axis, point - anchor)
    proj = sign * basis @ lever
    return proj[0] * local[0], proj[1:] @ local[1:3], proj[0]


class Audit(Posed):
    def observe(self, forces):
        self.host = forces

    def prepare(self, probe, f):
        r = probe.r
        self.rig = r
        self.frame = f
        self.rows = []
        m = r.m
        self.axes = [m.joint("mcp5_abduction_" + side) for side in SIDES]
        self.idx = np.array([j.dofadr[0] for j in self.axes])
        self.select = np.eye(m.nv)[:, self.idx]
        self.columns = []
        for i, joint in enumerate(self.axes):
            support = set()
            for b in range(1, m.nbody):
                k = b
                while k and k != m.jnt_bodyid[joint.id]:
                    k = m.body_parentid[k]
                if k:
                    support.add(b)
            self.columns.append(support)
        self.names = probe.names

    def human_force(self, m, d, h):
        value = super().human_force(m, d, h)
        W = arms(m, d, self.select)[self.rig.ids]
        M = np.zeros(m.nv)
        mj.mj_mulM(m, d, M, d.qacc)
        for k, side in enumerate(SIDES):
            j, i = self.axes[k], self.idx[k]
            record = {
                "frame": self.frame,
                "kg": self.mass,
                "side": side,
                "ms": d.time * 1000,
            }
            normal = shear = fn = ft = arm = gap = 0.0
            touching = []
            for a, c in enumerate(d.contact):
                if self.geom not in c.geom or c.efc_address < 0:
                    continue
                g = c.geom1 if c.geom2 == self.geom else c.geom2
                body = m.geom_bodyid[g]
                if body not in self.columns[k]:
                    continue
                v = np.empty(6)
                mj.mj_contactForce(m, d, a, v)
                if v[0] <= 0:
                    continue
                if c.dim != 3:
                    raise ValueError("unexpected contact moment")
                n, t, lever = split(
                    d.xaxis[j.id],
                    d.xanchor[j.id],
                    c.pos,
                    c.frame.reshape(3, 3),
                    v,
                    1 if c.geom2 == g else -1,
                )
                normal += n
                shear += t
                fn += v[0]
                ft += np.linalg.norm(v[1:3])
                arm += lever * v[0]
                gap = min(gap, c.dist)
                touching.append(m.body(body).name)
            w = W[:, k]
            muscle = w @ self.host
            rest = d.qfrc_constraint[i] - normal - shear
            if abs(muscle - d.qfrc_applied[i]) > 1e-8 or abs(rest) > 1e-7:
                raise ValueError(
                    ("unaccounted torque", side, rest, muscle - d.qfrc_applied[i])
                )
            net = muscle + normal + shear + d.qfrc_passive[i] - d.qfrc_bias[i]
            if abs(net - M[i]) > 1e-6:
                raise ValueError("equation")
            record.update(
                q=d.qpos[j.qposadr[0]],
                upper=j.range[1],
                speed=d.qvel[i],
                muscle=muscle,
                normal=normal,
                shear=shear,
                passive=d.qfrc_passive[i],
                bias=d.qfrc_bias[i],
                inertia=M[i],
                reaction_error=abs(rest),
                equation_error=abs(net - M[i]),
                fn=fn,
                ft=ft,
                lever_mm=1000 * arm / fn if fn else 0.0,
                depth_mm=-1000 * gap,
                pad=" ".join(sorted(touching)),
            )
            for col in np.flatnonzero(w):
                name = self.names[col].removesuffix("_left")
                record[name + "_Nm"] = w[col] * self.host[col]
                record[name + "_mm"] = 1000 * w[col]
                record[name + "_N"] = self.host[col]
            self.rows.append(record)
        return value


def run(folder, lib, source, directory, out, kg):
    audit = Audit(kg)
    r = Rig(folder, lib, source, thumb=True, equipment=audit)
    r.observe_host = audit.observe
    surface(r)
    p = Loaded(r, directory / f"private_{kg}")
    rows = []
    for f in FRAMES:
        u = p.reset(f, 25)[-428:].copy()
        audit.prepare(p, f)
        for _ in range(25):
            _, stop, end, info = p.step(u)
            if stop or end:
                break
        if stop == end or len(audit.rows) != 2 * len(audit.history):
            raise ValueError("coverage")
        for k, side in enumerate(SIDES):
            z = [a for a in audit.rows if a["side"] == side]
            for a in z:
                a["end_ms"] = len(z) / 2
                a["reason"] = info["reason"]
                a["end_q"] = r.d.qpos[audit.axes[k].qposadr[0]]
            save(out, f"raw_{kg}_{f}_{side}", z)
            rows.extend(z)
            print(kg, f, side, len(z), z[-1]["end_q"], info["reason"], flush=True)
    return rows


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:6]), int(sys.argv[6]))
