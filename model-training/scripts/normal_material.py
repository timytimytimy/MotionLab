"""Translate a linear, per-contact normal law to MuJoCo direct format."""

import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
from native_report import save


@dataclass(frozen=True)
class Normal:
    stiffness: float
    damping: float
    inertance: float

    def __post_init__(self):
        if (
            not np.isfinite([self.stiffness, self.damping, self.inertance]).all()
            or self.stiffness <= 0
            or self.damping < 0
            or self.inertance <= 0
        ):
            raise ValueError("invalid contact coefficients")

    def encode(self, diag):
        if not np.isfinite(diag) or diag <= 0:
            raise ValueError("invalid reference")
        z = diag * self.inertance
        d = z / (1 + z)
        if not mj.mjMINIMP <= d <= mj.mjMAXIMP or 1 / self.inertance < mj.mjMINVAL:
            raise ValueError("would hit solver clamp")
        ref = -np.array([self.stiffness, self.damping]) * d / self.inertance
        if not np.isfinite(ref).all() or ref[0] >= 0:
            raise ValueError("invalid direct format")
        return ref, np.array([d, d, 0.001, 0.5, 2.0])

    @classmethod
    def read(cls, d, i):
        c = d.contact[i]
        j = c.efc_address
        if (
            j < 0
            or c.dim != 1
            and d.efc_type[j] != mj.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC
        ):
            raise ValueError("normal row required")
        k, b, imp, _ = d.efc_KBIP[j]
        R = d.efc_R[j]
        return cls(k * imp / R, b / R, 1 / R)

    def verify(self, d, i):
        other = Normal.read(d, i)
        np.testing.assert_allclose(
            [other.stiffness, other.damping, other.inertance],
            [self.stiffness, self.damping, self.inertance],
            atol=0,
            rtol=1e-10,
        )


def slider(mass, law=None):
    m = mj.MjModel.from_xml_string(f"""<mujoco><option gravity="0 0 0" cone="elliptic"/>
    <worldbody><geom name="floor" type="plane" size="1 1 .01" condim="1"/>
    <body pos="0 0 .1"><joint type="slide" axis="0 0 1"/>
    <geom name="pad" type="sphere" size=".1" mass="{mass}" condim="1"/></body></worldbody></mujoco>""")
    if law is not None:
        ref, imp = law.encode(m.body_invweight0[1, 0])
        m.geom_solref[:] = ref
        m.geom_solimp[:] = imp
    return m


def audit():
    # Defined synthetic mechanical standard in N/m, N s/m and kg. Not tissue values.
    law = Normal(1000, 4, 0.02)
    for mass in (0.05, 0.5, 5, 50):
        for mode in ("stock", "direct"):
            m = slider(mass, law if mode == "direct" else None)
            d = mj.MjData(m)
            for x, v, a in [
                (0.002, 0, 0),
                (0.002, 0.1, 0),
                (0.002, 0, 5),
                (0.002, 0.1, -5),
                (0.002, -1, -5),
            ]:
                d.qpos[0] = -x
                d.qvel[0] = -v
                d.qacc[0] = -a
                mj.mj_inverse(m, d)
                if d.ncon != 1:
                    raise ValueError("contact")
                observed = Normal.read(d, 0)
                f = np.zeros(6)
                mj.mj_contactForce(m, d, 0, f)
                want = max(0, law.stiffness * x + law.damping * v + law.inertance * a)
                if mode == "direct":
                    law.verify(d, 0)
                    np.testing.assert_allclose(f[0], want, atol=1e-10, rtol=0)
                mj.mj_forward(m, d)
                expected = max(0, law.stiffness * x + law.damping * v) / (
                    mass + law.inertance
                )
                if mode == "direct":
                    np.testing.assert_allclose(d.qacc[0], expected, atol=1e-9, rtol=0)
                yield {
                    "mode": mode,
                    "body_kg": mass,
                    "depth_m": x,
                    "closing_m_s": v,
                    "closing_m_s2": a,
                    "K_N_m": observed.stiffness,
                    "C_Ns_m": observed.damping,
                    "M_kg": observed.inertance,
                    "inverse_N": f[0],
                    "analytic_N": want,
                    "forward_m_s2": d.qacc[0],
                    "analytic_m_s2": expected,
                }


if __name__ == "__main__":
    save(Path(sys.argv[1]), "normal", list(audit()))
