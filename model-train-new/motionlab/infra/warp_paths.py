"""Opt-in spatial tendon Jacobians for the pinned MuJoCo Warp 3.16 backend.

Each world computes its own exact wrap geometry. Scatter work is statically
scheduled per contribution instead of looking up dof chains on every substep.
"""

import warp as wp
from mujoco_warp._src import math, util_misc
from mujoco_warp._src.types import MJ_MAXVAL, MJ_MINVAL

from motionlab.infra.tendon_schedule import paths


@wp.func
def _write(
    w: int,
    seg: int,
    a: wp.vec3,
    b: wp.vec3,
    root_a: int,
    root_b: int,
    com: wp.array2d[wp.vec3],
    axis: wp.array2d[wp.vec3],
    offsets: wp.array2d[wp.spatial_vector],
):
    direction, length = math.normalize_with_norm(b - a)
    if length < MJ_MINVAL:
        direction = wp.vec3(1.0, 0.0, 0.0)
    axis[w, seg] = direction
    offsets[w, seg] = wp.spatial_vector(a - com[w, root_a], b - com[w, root_b])
    return length


@wp.kernel(enable_backward=False)
def _straight(
    adr: wp.array[int],
    tendon: wp.array[int],
    obj: wp.array[int],
    scale: wp.array[float],
    root: wp.array[int],
    body: wp.array[int],
    site: wp.array2d[wp.vec3],
    com: wp.array2d[wp.vec3],
    axis: wp.array2d[wp.vec3],
    offsets: wp.array2d[wp.spatial_vector],
    lengths: wp.array2d[float],
):
    w, j = wp.tid()
    k = adr[j]
    a = obj[k]
    b = obj[k + 1]
    length = _write(
        w, j, site[w, a], site[w, b], root[body[a]], root[body[b]], com, axis, offsets
    )
    wp.atomic_add(lengths[w], tendon[j], length * scale[k])


@wp.kernel(enable_backward=False)
def _curves(
    start: int,
    adr: wp.array[int],
    tendon: wp.array[int],
    obj: wp.array[int],
    scale: wp.array[float],
    root: wp.array[int],
    body: wp.array[int],
    site: wp.array2d[wp.vec3],
    com: wp.array2d[wp.vec3],
    geo: wp.array[int],
    kind: wp.array[int],
    param: wp.array[float],
    size: wp.array2d[wp.vec3],
    xyz: wp.array2d[wp.vec3],
    rot: wp.array2d[wp.mat33],
    axis: wp.array2d[wp.vec3],
    offsets: wp.array2d[wp.spatial_vector],
    lengths: wp.array2d[float],
):
    w, j = wp.tid()
    k = adr[j]
    a = obj[k - 1]
    g = obj[k]
    b = obj[k + 1]
    left = site[w, a]
    right = site[w, b]
    sideid = int(wp.round(param[k]))
    side = wp.vec3(MJ_MAXVAL)
    if sideid >= 0:
        side = site[w, sideid]
    arc, p, q = util_misc.wrap(
        left, right, xyz[w, g], rot[w, g], size[w % size.shape[0], g][0], kind[k], side
    )
    chord = start + j
    first = chord + adr.shape[0]
    last = first + adr.shape[0]
    r0 = root[body[a]]
    r1 = root[body[b]]
    rg = root[geo[g]]
    length = 0.0
    if arc < 0.0:
        axis[w, first] = wp.vec3(0.0)
        axis[w, last] = wp.vec3(0.0)
        length = _write(w, chord, left, right, r0, r1, com, axis, offsets)
    else:
        axis[w, chord] = wp.vec3(0.0)
        inward = _write(w, first, left, p, r0, rg, com, axis, offsets)
        outward = _write(w, last, q, right, rg, r1, com, axis, offsets)
        length = inward + arc + outward
    if length != 0.0:
        wp.atomic_add(lengths[w], tendon[j], length * scale[k])


@wp.kernel(enable_backward=False)
def _scatter(
    work: wp.array[wp.vec4i],
    address: wp.array[int],
    scale: wp.array[float],
    axis: wp.array2d[wp.vec3],
    offsets: wp.array2d[wp.spatial_vector],
    cdof: wp.array2d[wp.spatial_vector],
    jac: wp.array2d[float],
):
    w, i = wp.tid()
    job = work[i]
    seg = job[0]
    direction = axis[w, seg]
    # A zero vector is a disabled segment. A zero-length physical segment
    # already got the upstream x-axis fallback in _write.
    if wp.dot(direction, direction) == 0.0:
        return
    ends = offsets[w, seg]
    weight = scale[address[seg]]
    offset = wp.spatial_bottom(ends)
    if job[1] == 0:
        offset = wp.spatial_top(ends)
        weight = -weight
    twist = cdof[w, job[2]]
    velocity = wp.spatial_bottom(twist) + wp.cross(wp.spatial_top(twist), offset)
    value = wp.dot(velocity, direction) * weight
    if value != 0.0:
        wp.atomic_add(jac[w], job[3], value)


class SpatialPaths:
    def __init__(self, m, d):
        jobs, addresses = paths(m)
        self.m, self.d = m, d
        device = d.ten_J.device
        self.jobs = wp.array(jobs, dtype=wp.vec4i, device=device)
        self.address = wp.array(addresses, dtype=wp.int32, device=device)
        shape = (d.nworld, len(addresses))
        self.axis = wp.empty(shape, dtype=wp.vec3, device=device)
        self.offsets = wp.empty(shape, dtype=wp.spatial_vector, device=device)

    def evaluate(self):
        m, d = self.m, self.d
        d.ten_length.zero_()
        d.ten_J.zero_()
        inputs = [
            m.wrap_objid,
            m.wrap_pulley_scale,
            m.body_rootid,
            m.site_bodyid,
            d.site_xpos,
            d.subtree_com,
        ]
        outputs = [self.axis, self.offsets, d.ten_length]
        count = m.wrap_site_pair_adr.size
        wp.launch(
            _straight,
            dim=(d.nworld, count),
            inputs=[m.wrap_site_pair_adr, m.tendon_site_pair_adr, *inputs],
            outputs=outputs,
        )
        wp.launch(
            _curves,
            dim=(d.nworld, m.wrap_geom_adr.size),
            inputs=[
                count,
                m.wrap_geom_adr,
                m.tendon_geom_adr,
                *inputs,
                m.geom_bodyid,
                m.wrap_type,
                m.wrap_prm,
                m.geom_size,
                d.geom_xpos,
                d.geom_xmat,
            ],
            outputs=outputs,
        )
        wp.launch(
            _scatter,
            dim=(d.nworld, self.jobs.size),
            inputs=[
                self.jobs,
                self.address,
                m.wrap_pulley_scale,
                self.axis,
                self.offsets,
                d.cdof,
            ],
            outputs=[d.ten_J],
        )
