"""Batched world-frame spatial dynamics of the free-root development model."""

import numpy as np
import torch
from dip_geometry import rotation


def mv(A, x):
    return (A @ x.unsqueeze(-1)).squeeze(-1)


def skew(x):
    a, b, c = x.unbind(-1)
    z = torch.zeros_like(a)
    return torch.stack([z, -c, b, c, z, -a, -b, a, z], -1).reshape(*x.shape, 3)


class Rigid:
    def __init__(self, m, device):
        def put(x):
            return torch.as_tensor(x, device=device, dtype=torch.double)

        anc = np.zeros((m.nbody, m.nv))
        for body in range(1, m.nbody):
            anc[body] = anc[m.body_parentid[body]]
            start = m.body_dofadr[body]
            anc[body, start : start + m.body_dofnum[body]] = 1
        self.anc = put(anc)
        self.before = put(np.tril(anc[m.dof_bodyid], -1))
        self.submass = self.anc.T @ put(m.body_mass)
        self.related = put(np.triu(anc[m.dof_bodyid].T))
        self.mass = put(m.body_mass)
        self.ip = put(m.body_ipos)
        Q = rotation(m.body_iquat)
        self.inertia = put((Q * m.body_inertia[:, None, :]) @ Q.transpose(0, 2, 1))
        self.arm = put(np.diag(m.dof_armature))
        self.gravity = put(m.opt.gravity)
        self.damping = put(m.dof_damping)

    def enable_spatial(self, fn):
        import ctypes as ct

        if not fn or max(self.anc.shape) > 160:
            return
        fn.argtypes = [ct.c_void_p] + [ct.c_int] * 3 + [ct.c_void_p] * 14
        fn.restype = ct.c_int
        self.spatial = fn
        lists = [
            np.flatnonzero(row)
            for matrix in (self.before, self.anc, self.anc.T)
            for row in matrix.cpu().numpy()
        ]
        self.csr = [
            torch.tensor(x, device=self.anc.device, dtype=torch.int32)
            for x in (
                np.r_[0, np.cumsum([len(t) for t in lists])],
                np.concatenate(lists),
            )
        ]

    def fused(self, poses, axis, v):
        batch = len(v)
        nb, n = self.anc.shape
        x = v.new_empty(batch, nb, 3)
        a = v.new_empty(batch, n, 3)
        m = torch.empty_like(a)
        bias = torch.empty_like(v)
        data = [
            *self.csr,
            poses,
            axis,
            v,
            self.mass,
            self.ip,
            self.inertia,
            self.gravity,
            self.submass,
            x,
            a,
            m,
            bias,
        ]
        assert all(t.is_contiguous() for t in data)
        rc = self.spatial(
            torch.cuda.current_stream().cuda_stream,
            batch,
            n,
            nb,
            *(t.data_ptr() for t in data),
        )
        if rc:
            raise RuntimeError(("spatial dynamics", rc))
        return (axis, a, m), bias, x, None

    def enable_points(self, fn):
        import ctypes as ct

        if fn:
            fn.argtypes = [ct.c_void_p] + [ct.c_int] * 3 + [ct.c_void_p] * 4
            fn.restype = ct.c_int
            self.points = fn

    def point(self, axis, pos, mask):
        if hasattr(self, "points") and torch.cuda.is_current_stream_capturing():
            batch, n = axis.shape[:2]
            m = pos.shape[1]
            assert mask.shape == (m, n) and axis.is_contiguous()
            out = axis.new_empty(batch, m, 3, n)
            data = [axis, pos.contiguous(), mask.contiguous(), out]
            rc = self.points(
                torch.cuda.current_stream().cuda_stream,
                batch,
                n,
                m,
                *(x.data_ptr() for x in data),
            )
            if rc:
                raise RuntimeError(("point jacobian", rc))
            return out
        w, u = axis.unbind(2)
        return (u.mT[:, None] - skew(pos) @ w.mT[:, None]) * mask[:, None, :]

    def dynamics(self, poses, axis, v, *, spatial=False):
        if spatial and hasattr(self, "spatial"):
            return self.fused(poses, axis, v)
        rotation = poses[:, :, 1:].mT
        x = poses[:, :, 0] + mv(rotation, self.ip)
        inertia = rotation @ self.inertia @ rotation.mT
        omega, linear = axis.unbind(2)
        # Composite rigid body algorithm in world coordinates. Each column
        # needs the total inertia of its descendants only. Among those bodies
        # the column interacts with itself and its ancestors in the upper half.
        mx = x * self.mass[:, None]
        first = self.anc.T @ mx
        inertia_origin = inertia - skew(x) @ skew(mx)
        subtree = (self.anc.T @ inertia_origin.flatten(2)).reshape(len(v), -1, 3, 3)
        angular = mv(subtree, omega) + torch.linalg.cross(first, linear)
        momentum = self.submass[:, None] * linear - torch.linalg.cross(first, omega)
        if spatial:
            M = (axis, angular, momentum)
        else:
            upper = (omega @ angular.mT + linear @ momentum.mT) * self.related
            M = upper + upper.mT.tril(-1) + self.arm
        # Lie bracket of ancestor and local twists gives Jdot*v at fixed qvel.
        w = omega * v[:, :, None]
        l = linear * v[:, :, None]
        W = self.before @ w
        U = self.before @ l
        dw = torch.linalg.cross(W, w)
        dl = torch.linalg.cross(W, l) + torch.linalg.cross(U, w)
        # Free-root angular coordinates rotate with the root, but w cross w
        # vanishes. Remove their artificial serial-joint coupling.
        dw[:, 3:6] = 0
        dl[:, 3:6] = torch.linalg.cross(U[:, 2:3] + l[:, 2:3], w[:, 3:6])
        wb = self.anc @ w
        vel = self.anc @ l + torch.linalg.cross(wb, x)
        alpha = self.anc @ dw
        acc = (
            self.anc @ dl
            + torch.linalg.cross(alpha, x)
            + torch.linalg.cross(wb, vel)
            - self.gravity
        )
        tau = mv(inertia, alpha) + torch.linalg.cross(wb, mv(inertia, wb))
        force = acc * self.mass[:, None]
        torque = tau + torch.linalg.cross(x, force)
        bias = (omega * (self.anc.T @ torque) + linear * (self.anc.T @ force)).sum(2)
        return M, bias, x, vel


class Constraints:
    """The unloaded model's joint equalities and floor contacts."""

    def __init__(self, m, rig, device, ex):
        from dip_curves import Tangents

        self.tangent = Tangents(m, ex, device)

        def put(x):
            return torch.as_tensor(x, device=device, dtype=torch.double)

        def ids(x):
            return torch.as_tensor(x, device=device, dtype=torch.long)

        i, j = m.eq_obj1id, m.eq_obj2id
        self.a = ids(m.jnt_qposadr[i])
        self.b = ids(m.jnt_qposadr[j])
        eye = np.eye(m.nv)
        self.first = put(eye[m.jnt_dofadr[i]])
        self.second = put(eye[m.jnt_dofadr[j]] * (j >= 0)[:, None])
        self.poly = put(m.eq_data[:, :5])
        self.use = put(j >= 0)
        inv = m.dof_invweight0
        self.eq_inv = put(inv[m.jnt_dofadr[i]] + inv[m.jnt_dofadr[j]] * (j >= 0))
        self.eq_imp = put(m.eq_solimp)
        self.eq_time = put(m.eq_solref[:, 0])
        assert (m.eq_solref[:, 1] == 1).all() and (
            m.eq_solimp[:, 3:] == [0.5, 2.0]
        ).all()
        assert m.opt.impratio == 1 and m.neq == 45 and m.geom("floor").id == 0
        g = np.where(m.geom_contype)[0]
        g = g[g != 0]
        feet = np.array(
            [m.body(k).name.startswith(("calcn_", "toes_")) for k in m.geom_bodyid[g]]
        )
        selected = g[feet & (m.geom_type[g] == 3)]
        self.support = ids(selected)
        # Discard only geometry excluded by the very same collision mask.
        self.local_support = ids(np.searchsorted(g, selected))
        self.ignore = ids(np.flatnonzero(~np.isin(g, selected)))
        self.gbody = ids(m.geom_bodyid[g])
        self.gpos = put(m.geom_pos[g])
        self.rot = put(rotation(m.geom_quat[g]))
        self.z = self.rot[:, :, 2]
        self.size = put(m.geom_size[g])
        self.margin = put(m.geom_margin[g])
        self.kind = ids(m.geom_type[g])
        self.rig = rig
        bodies = m.geom_bodyid[selected]
        self.mask = rig.anc[ids(bodies)].repeat_interleave(2, 0)
        self.inv = put(m.body_invweight0[bodies, 0]).repeat_interleave(2)
        self.imp = put(m.geom_solimp[selected]).repeat_interleave(2, 0)
        self.time = put(m.geom_solref[selected, 0]).repeat_interleave(2)
        self.up = put([0.0, 0.0, 1.0])
        self.sign = put([-1.0, 1.0])
        self.order = ids([2, 0, 1])
        self.range = put(m.jnt_range[1:])
        self.limited = put(m.jnt_limited[1:]).bool()
        assert (
            len(selected) == 8 and (m.geom_solref[selected] == m.geom_solref[0]).all()
        )
        assert (m.geom_solimp[selected] == m.geom_solimp[0]).all() and (
            m.geom_friction[selected, 0] == 1
        ).all()
        assert set(m.geom_type[g]) == {3, 4}

    @staticmethod
    def law(x, params, tau, inv):
        lo, hi, width, _, _ = params.unbind(-1)
        s = (x.abs() / width).clamp(max=1)
        imp = lo + (hi - lo) * torch.where(s < 0.5, 2 * s * s, 1 - 2 * (1 - s) ** 2)
        D = imp / ((1 - imp) * inv)
        return D, -x * imp / (tau * hi) ** 2, 2 / (tau * hi)

    def __call__(self, q, v, poses, axis):
        x = q[:, self.b] * self.use
        a, b, c, d, e = self.poly.unbind(1)
        z = q[:, self.a] - (a + x * (b + x * (c + x * (d + x * e))))
        derivative = b + x * (2 * c + x * (3 * d + 4 * x * e))
        inverse_bad = self.tangent.update(x, z, derivative)
        z[:, self.tangent.rows] += q[:, self.a[self.tangent.rows]]
        J = self.first - self.second * derivative[:, :, None]
        D, spring, damp = self.law(z, self.eq_imp, self.eq_time, self.eq_inv)
        aref = spring - damp * mv(J, v)
        world = poses[:, self.gbody]
        center = world[:, :, 0] + mv(world[:, :, 1:].mT, self.gpos)
        direction = mv(world[:, :, 1:].mT, self.z)
        r, l, _ = self.size.unbind(-1)
        extent = torch.where(
            self.kind == 3,
            r + l * direction[:, :, 2].abs(),
            torch.linalg.vector_norm(
                mv(self.rot.mT, world[:, :, 1:, 2]) * self.size, dim=-1
            ),
        )
        unsupported = inverse_bad | (
            (center[:, :, 2] - extent - self.margin)[:, self.ignore] < 0
        ).any(1)
        unsupported |= (
            self.limited
            & ((q[:, 7:] < self.range[:, 0]) | (q[:, 7:] > self.range[:, 1]))
        ).any(1)
        g = self.local_support
        bottom = (
            center[:, g, None, :]
            + (direction[:, g] * l[g, None])[:, :, None, :] * self.sign[:, None]
        )
        dist = bottom[:, :, :, 2] - r[g, None]
        point = (bottom - self.up * (r[g, None] + dist * 0.5)[:, :, :, None]).flatten(
            1, 2
        )
        gap = (dist - self.margin[g, None]).flatten(1, 2)
        jac = self.rig.point(axis, point, self.mask)[:, :, self.order]
        w, normal, gamma = self.law(gap, self.imp, self.time, self.inv)
        w = w * (gap < 0)
        ref = -gamma[:, None] * mv(jac, v[:, None])
        ref[:, :, 0] += normal
        return (
            torch.cat([J, jac.flatten(1, 2)], 1),
            torch.cat([D, w.repeat_interleave(3, 1)], 1),
            torch.cat([aref, ref.flatten(1, 2)], 1),
            unsupported,
            point,
        )
