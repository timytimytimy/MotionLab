"""Transient continuation of an Euler world, including the solver's warm start.

Use a dedicated scratch world for external seeds. No data are ever injected
into a running evaluation. A fork advances only through MuJoCo Warp step().
"""

import torch


class Forks:
    def __init__(self, world):
        import warp as wp

        m = world.m
        if (
            m.opt.integrator
            or m.nplugin
            or m.nmocap
            or m.nuserdata
            or m.nflex
            or m.opt.enableflags
            or m.opt.disableflags
            or m.nhistory
        ):
            raise ValueError("Unsupported integration history")
        self.world = world
        self.fields = (
            world.q,
            world.v,
            world.a,
            world.time,
            wp.to_torch(world.data.qacc),
            wp.to_torch(world.data.qacc_warmstart),
        )
        self.buffer = tuple(torch.empty_like(x) for x in self.fields)
        self.primed = False

    def checkpoint(self):
        for target, live in zip(self.buffer, self.fields, strict=True):
            target.copy_(live)
        self.primed = True

    def restore(self):
        if not self.primed:
            raise RuntimeError("No branch origin")
        for live, src in zip(self.fields, self.buffer, strict=True):
            live.copy_(src)

    def seed(self, packed):
        """Snapshot from another integrator with identical model order and layout."""
        sizes = [t[0].numel() for t in self.fields]
        if packed.shape != (self.world.lanes, sum(sizes)):
            raise ValueError("Missing state or warm start fields")
        for target, src in zip(self.buffer, packed.split(sizes, dim=1), strict=True):
            target.copy_(src.view_as(target))
        self.primed = True

    def evaluate(self, commands, ticks, readout):
        """Collect all decisions in one device batch, without host barriers."""
        if len(ticks) != len(commands) or not len(ticks) or min(ticks) < 1:
            raise ValueError("Incomplete decision schedule")
        if commands.shape[1:] != self.world.ctrl.shape:
            raise ValueError("One excitation vector per candidate and lane required")
        self.restore()
        observations = []
        sensors = []
        for command, duration in zip(commands, ticks, strict=True):
            for _ in range(int(duration)):
                _, metrics = self.world.step(command)
                sensors.append(metrics)
            observations.append(readout(self.world))
        return torch.stack(observations, 1), torch.stack(sensors, 1)

    def from_native(self, lanes):
        import numpy as np

        # Same order as the Euler continuation in compact._WarpBuckets.
        x = np.column_stack(
            [
                np.stack([getattr(d, k) for d in lanes])
                for k in ("qpos", "qvel", "act", "time", "qacc", "qacc_warmstart")
            ]
        )
        self.seed(
            torch.as_tensor(x, device=self.world.device, dtype=self.world.q.dtype)
        )


class Kinematics:
    """Post-step kinematics snapshot. Graph depends on sensor indices, never on a policy."""

    def __init__(self, world, qi, vi, *, capture=True):
        import warp as wp

        self.qi, self.vi = [
            torch.as_tensor(t, device=world.device, dtype=torch.long) for t in (qi, vi)
        ]
        self.linvel = wp.to_torch(world.data.subtree_linvel)
        self.graph = None
        self.w = world
        if capture and world.device.type == "cuda":
            self._read()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                self.graph,
                stream=torch.cuda.current_stream(world.device),
                capture_error_mode="thread_local",
            ):
                wp.capture_begin(force_module_load=False, external=True)
                try:
                    self.values = self._read()
                finally:
                    wp.capture_end()

    def _read(self):
        import mujoco_warp as mw

        w = self.w
        mw.com_vel(w.model, w.data)
        mw.subtree_vel(w.model, w.data)
        return torch.cat(
            (
                w.q[:, self.qi],
                w.v[:, self.vi],
                w.com,
                self.linvel[:, 1],
                w.xyz[:, w.feet].flatten(1),
                w.xyz[:, w.hips, 2] - w.xyz[:, w.shins, 2],
            ),
            1,
        )

    def __call__(self, w):
        if w is not self.w:
            raise ValueError("Cannot share captured observation buffers across worlds")
        if self.graph is None:
            return self._read()
        self.graph.replay()
        return self.values.clone()


def cuda_world(
    models, initial, device, *, optimized=True, terminal=None, concurrent=False
):
    """Pack distinct bodies once. No rescaling, solver changes or contact overrides."""
    from motionlab.infra.warp import WarpWorld
    from motionlab.infra.acceleration import Acceleration

    unique = list({id(m): m for m in models}.values())
    idmap = {id(m): i for i, m in enumerate(unique)}
    subjects = None if len(unique) == 1 else (unique, [idmap[id(m)] for m in models])
    w = WarpWorld(
        models[0],
        len(models),
        device,
        subjects=subjects,
        dynamics_only=optimized,
        fused_mass=optimized,
        parallel_paths=optimized,
    )
    if terminal is not None:
        from motionlab.infra.compact import CompactWorld

        w = CompactWorld(w, terminal=terminal)
    if optimized:
        accel = Acceleration(
            fused_tree=True,
            specialize_factor=True,
            fused_loads=True,
            graph_pack=terminal is not None,
            concurrent=concurrent,
        )
        if terminal is None:
            accel.attach(w)
        else:
            accel.install(w)
    w.start(torch.as_tensor(initial, device=device, dtype=w.dtype))
    return w
