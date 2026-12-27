"""Static export at reset. No host path or FK calls in the runtime kernel."""

import ctypes as ct

import numpy as np
import torch
from scipy.spatial.transform import Rotation


def rotation(q):
    return Rotation.from_quat(np.roll(q, -1, axis=-1)).as_matrix()


def moving(record, item, mirror, routes, m):
    _, path, coord, jid = item
    record[5] = m.jnt_qposadr[jid]
    # Breakpoints in the hash-checked MOB7 DELT2 path.
    record[6:8] = [1.507, 2.1]

    def point(x):
        coord.setValue(routes.state, float(x), False)
        return path.getLocation(routes.state).to_numpy() * mirror

    for i, (left, right) in enumerate(
        zip([0, 1.507, 2.1], [1.507, 2.1, 3.14], strict=True)
    ):
        mid = (left + right) * 0.5
        delta = (right - left) * 0.25
        loc = point(mid)
        lo, hi = point(mid - delta), point(mid + delta)
        slope = (hi - lo) / (2 * delta)
        curve = (hi + lo - 2 * loc) / (2 * delta**2)
        record[8 + 8 * i : 16 + 8 * i] = [
            mid,
            loc[0],
            slope[0],
            loc[1],
            slope[1],
            loc[2],
            slope[2],
            curve[2],
        ]
        for t in [-delta * 1.7, delta * 1.7]:
            np.testing.assert_allclose(
                loc + t * slope + t * t * curve, point(mid + t), atol=1e-12, rtol=0
            )


def export(env):
    s = env.body.session
    body = s.cache["reset"][0]
    m = env.body.m
    if (m.nbody, m.njnt, m.nq, m.nv) != (102, 130, 136, 135) or np.any(m.qpos0[7:]):
        raise ValueError("unsupported anatomy")
    poses = np.zeros((102, 16))
    poses[:, :3] = m.body_pos
    poses[:, 3:12] = rotation(m.body_quat).transpose(0, 2, 1).reshape(102, -1)
    poses[:, 12] = m.body_parentid
    poses[:, 13] = m.body_jntadr
    poses[:, 14] = m.body_jntadr + m.body_jntnum
    joints = np.column_stack((m.jnt_axis, m.jnt_pos, m.jnt_qposadr, m.jnt_type))
    meta = []
    rows = []
    tendon = [*m.actuator_trnid[body.ids, 0], *s.live.joint.ids]
    for i, tid in enumerate(tendon):
        start = len(rows)
        if i < 416 and body.ids[i] in body.routes.routes:
            items, mirror = body.routes.routes[body.ids[i]]
            for item in items:
                row = np.zeros(32)
                row[0], row[1], row[5] = item[0], 3, -1
                if item[2] is None:
                    row[2:5] = item[1] * mirror
                else:
                    moving(row, item, mirror, body.routes, m)
                rows.append(row)
        else:
            for j in range(m.tendon_adr[tid], m.tendon_adr[tid] + m.tendon_num[tid]):
                row = np.zeros(32)
                k = m.wrap_objid[j]
                typ = m.wrap_type[j]
                row[1] = typ
                if typ == 3:
                    row[0], row[2:5], row[5] = m.site_bodyid[k], m.site_pos[k], -1
                elif typ in (4, 5):
                    row[0], row[2:5] = m.geom_bodyid[k], m.geom_pos[k]
                    row[5:8] = rotation(m.geom_quat[k])[:, 2]
                    row[8] = m.geom_size[k, 0]
                    side = int(m.wrap_prm[j])
                    row[9] = -1
                    if side >= 0:
                        row[9] = m.site_bodyid[side]
                        row[10:13] = m.site_pos[side]
                else:
                    raise ValueError("unsupported wrapping")
                rows.append(row)
        meta.append((start, len(rows)))
    if len(meta) != 438:
        raise ValueError("wrong muscle count")
    return np.r_[poses.ravel(), joints.ravel()], np.r_[np.ravel(meta), np.ravel(rows)]


def library(path, device):
    lib = ct.CDLL(str(path))
    if device not in ("cpu", "cuda") or hasattr(lib, "solve_lu") != (device == "cuda"):
        raise ValueError("geometry library and physics device disagree")
    return lib


class Geometry:
    def __init__(self, env, lib, device):
        from dip_lifters import Excursions

        body = env.body.session.cache["reset"][0]
        self.excursions = (
            Excursions(body, device)
            if getattr(body.routes, "knee", None) is not None
            else None
        )
        self.m, self.r = [torch.tensor(x, device=device) for x in export(env)]
        self.fn = library(lib, device).evaluate_paths
        self.fn.argtypes = [ct.c_void_p, ct.c_int] + [ct.c_void_p] * 6
        self.fn.restype = ct.c_int

    def __call__(self, q, only_pose=False):
        if (
            q.dtype != torch.double
            or q.device != self.m.device
            or q.ndim != 2
            or q.size(1) != 136
        ):
            raise ValueError("pose")
        q = q.contiguous()
        n = len(q)
        poses = q.new_empty(n, 102, 4, 3)
        axes = q.new_empty(n, 135, 2, 3)
        out = q.new_empty(1) if only_pose else q.new_zeros(n, 438, 136)
        stream = torch.cuda.current_stream().cuda_stream if q.is_cuda else None
        rc = self.fn(
            stream,
            n,
            self.m.data_ptr(),
            None if only_pose else self.r.data_ptr(),
            q.data_ptr(),
            poses.data_ptr(),
            axes.data_ptr(),
            out.data_ptr(),
        )
        if rc:
            raise RuntimeError(rc)
        if only_pose:
            return poses
        if self.excursions is not None:
            self.excursions.apply(q, out[:, :, 135], out[:, :, :135])
        return poses, axes, out[:, :, 135], out[:, :, :135]


def mesh(m, name):
    geom = m.geom(name)
    i = geom.dataid[0]
    a, b = m.mesh_vertadr[i], m.mesh_faceadr[i]
    points = m.mesh_vert[a : a + m.mesh_vertnum[i]] @ rotation(geom.quat).T + geom.pos
    return int(geom.bodyid[0]), points, m.mesh_face[b : b + m.mesh_facenum[i]]


def build_tree(m, d):
    from scipy.spatial import cKDTree

    rib, vertices, faces = mesh(m, "torso_geom_13")
    triangles = vertices[faces]
    centroid = triangles.mean(1)
    lo, hi = triangles.min(1), triangles.max(1)
    nodes = np.zeros((2 * len(faces) - 1, 17))

    def build(ids, i):
        row = nodes[i]
        row[:3] = lo[ids].min(0)
        row[3:6] = hi[ids].max(0)
        if len(ids) == 1:
            row[7] = 1
            row[8:] = triangles[ids[0]].ravel()
            end = i + 1
        else:
            mid = len(ids) // 2
            axis = np.argmax(row[3:6] - row[:3])
            ids = ids[np.argpartition(centroid[ids, axis], mid)]
            end = build(ids[mid:], build(ids[:mid], i + 1))
        row[6] = end
        return end

    assert build(np.arange(len(faces)), 0) == len(nodes)
    blades = []
    header = []
    tree = cKDTree(vertices)
    for name in ["scapula_l", "scapula_r"]:
        owner, v, f = mesh(m, name)
        if f.shape != (1550, 3):
            raise ValueError("unsupported blade")
        x = (v @ d.xmat[owner].reshape(3, 3).T + d.xpos[owner] - d.xpos[rib]) @ d.xmat[
            rib
        ].reshape(3, 3)
        dist, ids = tree.query(x)
        k = dist.argmin()
        header.extend([rib, owner, *vertices[ids[k]], *v[k]])
        blades.append(v[f])
    return np.r_[header, len(nodes), nodes.ravel()], np.stack(blades)


class Blades:
    def __init__(self, env, lib, device):
        live = env.body.session.live
        self.tree, self.faces = [
            torch.tensor(x, device=device)
            for x in build_tree(env.body.m, live.boundary[1])
        ]
        module = library(lib, device)
        self.screen = getattr(module, "blade_screen", None)
        if self.screen:
            self.screen.argtypes = [ct.c_void_p, ct.c_int] + [ct.c_void_p] * 11
            self.screen.restype = ct.c_int
            corners = torch.tensor(
                np.indices((2, 2, 2)).reshape(3, -1).T, device=device, dtype=torch.bool
            )
            self.box = torch.where(
                corners,
                self.faces.amax((1, 2))[:, None],
                self.faces.amin((1, 2))[:, None],
            ).contiguous()
        self.fn = module.blade_contact
        self.refresh = getattr(module, "blade_refresh", None)
        self.fn.argtypes = [ct.c_void_p, ct.c_int] + [ct.c_void_p] * 7
        self.fn.restype = ct.c_int

        if self.refresh:
            self.refresh.argtypes = self.fn.argtypes
            self.refresh.restype = ct.c_int

    def __call__(self, poses, reference=None, save=False):
        if (
            poses.shape[1:] != (102, 4, 3)
            or poses.dtype != torch.double
            or poses.device != self.tree.device
            or not poses.is_contiguous()
        ):
            raise ValueError("poses")
        hits = poses.new_empty(len(poses), 2, 1550, 7)
        stream = torch.cuda.current_stream().cuda_stream if poses.is_cuda else None
        ref = [t.data_ptr() for t in reference] if reference else [None] * 3
        fn = self.refresh if save and self.refresh else self.fn
        extra = []
        if self.screen:
            fn = self.screen
            key = poses.new_empty(2, 1550, len(poses))
            bounds = torch.empty_like(key)
            limits = poses.new_empty(len(poses), 2, 2)
            extra = [self.box, limits, key, bounds]
        rc = fn(
            stream,
            len(poses),
            *(x.data_ptr() for x in (self.tree, self.faces, poses, hits)),
            *ref,
            *(t.data_ptr() for t in extra),
        )
        if rc:
            raise RuntimeError(rc)
        i = (key.permute(2, 0, 1) if self.screen else hits[:, :, :, 0]).argmin(2)
        best = hits.gather(2, i[:, :, None, None].expand(-1, -1, 1, 7)).squeeze(2)
        result = best[:, :, 0].sqrt(), best[:, :, 1:4], best[:, :, 4:]
        return (
            (*result, (poses, best, bounds if self.screen else hits))
            if save
            else result
        )
