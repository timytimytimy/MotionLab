"""Fuse world-coordinate force extraction and grouping on the live contact list."""

import warp as wp
from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import vec5


@wp.kernel(enable_backward=False)
def _vertical(
    floor: int,
    groups: wp.array[int],
    cone: int,
    geom: wp.array[wp.vec2i],
    frame: wp.array[wp.mat33],
    friction: wp.array[vec5],
    dim: wp.array[int],
    address: wp.array2d[int],
    worlds: wp.array[int],
    adhesion: wp.array[float],
    force: wp.array2d[float],
    capacity: int,
    count: wp.array[int],
    out: wp.array2d[float],
):
    i = wp.tid()
    if i >= count[0]:
        return
    pair = geom[i]
    if pair[0] != floor and pair[1] != floor:
        return
    w = worlds[i]
    f = contact_force_fn(
        cone,
        frame,
        friction,
        dim,
        address,
        adhesion,
        force,
        capacity,
        count,
        w,
        i,
        True,
    )
    other = pair[1] if pair[0] == floor else pair[0]
    value = f[2] if pair[0] == floor else -f[2]
    group = int(2)
    if other >= 0:
        group = groups[wp.min(other, groups.shape[0] - 1)]
    wp.atomic_add(out, w, group, value)


class ContactLoads:
    """Same collision records, force law and signs, no padding scatter."""

    def __init__(self, world):
        d, c = world.data, world.data.contact
        self.groups = wp.from_torch(world.groups[world.bodies].int().contiguous())
        self.count = d.naconmax
        self.inputs = [
            world.floor,
            self.groups,
            world.model.opt.cone,
            c.geom,
            c.frame,
            c.friction,
            c.dim,
            c.efc_address,
            c.worldid,
            c.adhesion,
            d.efc.force,
            d.njmax,
            d.nacon,
        ]
        # Keep every substep alive for the per-tick reductions.
        self.buffers = [
            wp.empty((d.nworld, 3), dtype=float, device=c.geom.device) for _ in range(5)
        ]
        self.views = [wp.to_torch(x) for x in self.buffers]

    def read(self, slot):
        dest = self.buffers[slot]
        dest.zero_()
        wp.launch(_vertical, dim=self.count, inputs=self.inputs, outputs=[dest])
        return self.views[slot]
