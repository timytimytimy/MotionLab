"""Move distal biceps sites with pronation while preserving native wrap branches."""

import numpy as np
import mujoco as mj
from moving_routes import Routes, BICEPS


def unit(v):
    n = np.linalg.norm(v)
    if n < 1e-10:
        raise ValueError("degenerate tangent")
    return v / n


class RadiusRoutes(Routes):
    def __init__(self, m, path):
        super().__init__(m, path, ["DELT2", *BICEPS])
        self.moves = []
        for i in list(self.routes):
            if not m.actuator(i).name.startswith(tuple(BICEPS)):
                continue
            items, mirror = self.routes.pop(i)
            body, p, c, j = items[-2]
            t = m.actuator_trnid[i, 0]
            site = m.wrap_objid[m.tendon_adr[t] + m.tendon_num[t] - 2]
            if (
                m.site_bodyid[site] != body
                or c.getName() != "pro_sup"
                or m.actuator_gear[i, 0] != 1
            ):
                raise ValueError("route")
            self.moves.append((i, t, site, body, p, c, j, mirror))
        if len(self.moves) != 4:
            raise ValueError("inventory")

    def apply(self, m, d):
        derivatives = []
        for i, t, site, body, p, c, j, mirror in self.moves:
            R = d.xmat[body].reshape(3, 3)
            c.setValue(self.state, float(d.qpos[m.jnt_qposadr[j]]), False)
            d.site_xpos[site] = d.xpos[body] + R @ (
                p.getLocation(self.state).to_numpy() * mirror
            )
            derivatives.append(R @ (p.getdPointdQ(self.state).to_numpy() * mirror))
        mj.mj_tendon(m, d)
        for (i, t, site, body, p, c, j, mirror), v in zip(
            self.moves, derivatives, strict=True
        ):
            end = d.ten_wrapadr[t] + d.ten_wrapnum[t]
            a, b, z = d.wrap_xpos.reshape(-1, 3)[end - 3 : end]
            if max(abs(b - d.site_xpos[site])) > 1e-10:
                raise ValueError("distal site")
            start = m.ten_J_rowadr[t]
            w = slice(start, start + m.ten_J_rownnz[t])
            ids = m.ten_J_colind[w]
            (k,) = np.flatnonzero(ids == m.jnt_dofadr[j])
            d.ten_J[start + k] += (unit(b - a) + unit(b - z)) @ v
            d.ten_velocity[t] = d.ten_J[w] @ d.qvel[ids]
        mj.mj_transmission(m, d)
        for i, t, *_ in self.moves:
            d.actuator_velocity[i] = d.ten_velocity[t]
        super().apply(m, d)
