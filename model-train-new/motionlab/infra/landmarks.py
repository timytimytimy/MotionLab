"""Read post-integrator body landmarks and velocities on the world's device."""

from typing import NamedTuple
import numpy as np
import torch
from motionlab.body.physics import mj


class Kinematics(NamedTuple):
    points: torch.Tensor
    velocity: torch.Tensor
    com: torch.Tensor
    relative: torch.Tensor
    drift: torch.Tensor
    loads: torch.Tensor


class Landmarks:
    """Positions are body origins. cvel's linear part is at the tree COM."""

    def __init__(self, world, markers, relative):
        self.world = world
        m = world.m
        self.ids = [m.body(name).id for name in markers]
        self.axes = [m.body(name).id for name in relative]
        if len(self.axes) != 2 or any(m.body_rootid[i] != 1 for i in self.ids):
            raise ValueError("Expected markers on a single free body tree")
        self.native = world.engine == "native"

    def reset(self, initial, com, foot):
        """Anchor every phase to its *standing* COM and feet, never the phase COM."""
        w = self.world
        state = w.start(initial)
        if com.shape != w.c0.shape or foot.shape != w.f0.shape:
            raise ValueError("Incorrect standing anchors")
        if self.native:
            w.c0[:] = com.numpy()
            w.f0[:] = foot.numpy()
        else:
            w.c0.copy_(com)
            w.f0.copy_(foot)
        return state

    def observe(self, *, first=False):
        w = self.world
        if self.native:
            for m, d in zip(w.models, w.ds, strict=True):
                mj.mj_comVel(m, d)

            def collect(key, idx):
                return torch.from_numpy(np.stack([getattr(d, key)[idx] for d in w.ds]))

            origin = collect("subtree_com", 1)
            x = collect("xpos", self.ids)
            cvel = collect("cvel", self.ids)
            rot = collect("xmat", self.axes)
            feet = collect("xpos", w.feet)[..., :2] - torch.from_numpy(w.f0)
        else:
            import warp as wp
            import mujoco_warp as mw

            mw.com_vel(w.model, w.data)
            origin = w.com.clone()
            x = w.xyz[:, self.ids]
            cvel = wp.to_torch(w.data.cvel)[:, self.ids]
            rot = wp.to_torch(w.data.xmat)[:, self.axes]
            feet = w.xyz[:, w.feet, :2] - w.f0
        velocity = cvel[..., 3:] + torch.linalg.cross(
            cvel[..., :3], x - origin[:, None]
        )
        left, right = rot.reshape(w.lanes, 2, 3, 3).unbind(1)
        relative = left.transpose(-1, -2) @ right
        # Before the first control there is no executed substep, even after reset.
        loads = (
            x.new_zeros((w.lanes, 2))
            if first
            else torch.as_tensor(w.loads)[:, -1, :2].clone()
        )
        return Kinematics(x, velocity, origin, relative, feet, loads)
