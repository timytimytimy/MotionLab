"""Resident MuJoCo Warp worlds with the native physical measurement interface.

Use warp_scope before allocating the model and all Torch tensors. On CUDA the
dynamics run on the same stream as inference. A captured tick covers all five
2 ms substeps, their contact forces and joint margins. No host state transfer
is needed during the episode. Run conformance before using a new GPU build.
"""

import time
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from functools import partial

import mujoco_warp as mw
import numpy as np
import torch
import warp as wp

from motionlab.body.anatomy import Anatomy
from motionlab.body.physics import mj


@contextmanager
def warp_scope(device):
    device = torch.device(device)
    if device.type not in {"cpu", "cuda"} or (
        device.type == "cuda" and not torch.cuda.is_available()
    ):
        raise RuntimeError("Requested a Warp device that is unavailable")
    if mj.__version__ != mw.__version__:
        raise RuntimeError("MuJoCo and MuJoCo Warp versions must agree")
    wp.config.quiet = True
    wp.init()
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        try:
            with (
                torch.cuda.device(device),
                torch.cuda.stream(stream),
                wp.ScopedDevice(str(device)),
                wp.ScopedStream(wp.stream_from_torch(stream)),
            ):
                yield
        finally:
            stream.synchronize()
    else:
        with wp.ScopedDevice("cpu"):
            yield


def warp_model(m):
    """Keep the native solver budget, including sub-1e-6 stopping thresholds."""
    model = mw.put_model(m)
    # MuJoCo Warp 3.16 clamps the stopping tolerance to >=1e-6 on import.
    # Use the native input rounded to the device precision, without that clamp.
    model.opt.tolerance.fill_(float(m.opt.tolerance))
    if (
        model.opt.iterations != m.opt.iterations
        or model.opt.ls_iterations != m.opt.ls_iterations
        or not np.all(model.opt.tolerance.numpy() == np.float32(m.opt.tolerance))
        or not np.all(model.opt.ls_tolerance.numpy() == np.float32(m.opt.ls_tolerance))
        or not np.all(model.opt.timestep.numpy() == np.float32(m.opt.timestep))
    ):
        raise ValueError("Solver settings changed in MuJoCo Warp conversion")
    return model


def joint_model(models, lane_ids):
    """Batch compatible models without replacing any physical field by an average.

    The model is for dynamics only. Inactive render meshes may differ, but
    sharing an unbatchable collision mesh or sleep metric is not permitted.
    """
    ids = np.asarray(lane_ids, dtype=int)
    if ids.ndim != 1 or set(ids) != set(range(len(models))) or not len(models):
        raise ValueError("Expected one valid model id per lane")
    for m in models:
        mesh = np.flatnonzero(m.geom_type == mj.mjtGeom.mjGEOM_MESH)
        if (
            m.opt.enableflags & int(mj.mjtEnableBit.mjENBL_SLEEP)
            or m.nflex
            or np.any(m.sensor_type != mj.mjtSensor.mjSENS_TOUCH)
            or np.any(m.geom_contype[mesh])
            or np.any(m.geom_conaffinity[mesh])
            or np.intersect1d(mesh, np.r_[m.pair_geom1, m.pair_geom2]).size
        ):
            raise ValueError(
                "Mesh contacts, sleep or unsupported sensors require separate worlds"
            )
    # The leading axis may repeat only if the complete subject sequence repeats.
    for size in range(1, len(ids) + 1):
        if len(ids) % size == 0 and np.all(ids.reshape(-1, size) == ids[:size]):
            ids = ids[:size]
            break
    converted = [warp_model(m) for m in models]
    changed = []
    inactive = {"dof_length", "mesh_vert", "mesh_normal", "mesh_pos", "mesh_quat"}

    def combine(objects, prefix=""):
        for f in fields(objects[0]):
            name = prefix + f.name
            src = [getattr(obj, f.name) for obj in objects]
            item = src[0]
            if isinstance(item, wp.array):
                if not all(
                    isinstance(a, wp.array)
                    and a.shape == item.shape
                    and a.dtype == item.dtype
                    for a in src
                ):
                    raise ValueError(f"Incompatible array {name}")
                if name in inactive:
                    continue
                values = [a.numpy() for a in src]
                if all(
                    np.array_equal(values[0], v, equal_nan=True) for v in values[1:]
                ):
                    continue
                shape = getattr(f.type, "shape", ())
                if not shape or shape[0] != "*" or item.shape[0] != 1:
                    raise ValueError(f"Cannot pack differences in {name}")
                packed = wp.array(
                    np.concatenate(values, axis=0)[ids],
                    dtype=item.dtype,
                    device=item.device,
                    copy=True,
                )
                setattr(objects[0], f.name, packed)
                changed.append(name)
            elif is_dataclass(item):
                combine(src, name + ".")
            elif isinstance(item, (int, float, str, bool, np.number)):
                if any(v != item for v in src[1:]):
                    raise ValueError(f"Incompatible model property {name}")
            elif isinstance(item, (tuple, list)) and all(
                isinstance(v, wp.array) for v in item
            ):
                for other in src[1:]:
                    if len(other) != len(item) or any(
                        not np.array_equal(a.numpy(), b.numpy())
                        for a, b in zip(item, other, strict=True)
                    ):
                        raise ValueError(f"Incompatible solver topology {name}")

    combine(converted)
    return converted[0], changed


class WarpWorld(Anatomy):
    dtype = torch.float32
    engine = "warp"
    timing = None
    tree = None
    load_plan = None

    def __init__(
        self,
        m,
        lanes,
        device,
        *,
        capture=True,
        subjects=None,
        trace_solver=False,
        trace_limits=False,
        dynamics_only=False,
        packed_model=None,
        fused_mass=False,
        parallel_paths=False,
    ):
        super().__init__(m)
        if lanes < 1:
            raise ValueError("No lanes")
        self.lanes = lanes
        self.device = torch.device(device)
        if packed_model is not None:
            if subjects is not None:
                raise ValueError("Specify only one model source")
            self.model, self.changed_fields = packed_model
        elif subjects is None:
            self.model = warp_model(m)
            self.changed_fields = []
        else:
            models, ids = subjects
            if models[0] is not m or len(ids) != lanes:
                raise ValueError("Mismatched models and lanes")
            self.model, self.changed_fields = joint_model(models, ids)
        d = self.data = mw.make_data(m, nworld=lanes, nconmax=32, njmax=384)
        self.dynamics_only = dynamics_only
        self.fused_mass = fused_mass
        self.parallel_paths = parallel_paths
        if (fused_mass or parallel_paths) and not dynamics_only:
            raise ValueError("Optimized kernels require the checked dynamics path")
        if dynamics_only:
            from motionlab.infra import warp_dynamics

            warp_dynamics.check_supported(m, self.model)
            self.points = wp.empty((d.nworld, m.nwrap), dtype=wp.spatial_vector)
            kernels = {}
            if fused_mass:
                from motionlab.infra.warp_factor import SparseFactor

                kernels["factor"] = SparseFactor(self.model, d)
            if parallel_paths:
                from motionlab.infra.warp_paths import SpatialPaths
                from motionlab.infra.warp_transmission import plan

                kernels["paths"] = SpatialPaths(self.model, d)
                kernels["transmission"] = plan(self.model, d, self.changed_fields)
            self.integrate = partial(
                warp_dynamics.step, self.model, d, self.points, **kernels
            )
        else:
            self.integrate = partial(mw.step, self.model, d)
        self.solver_trace = [] if trace_solver else None
        if trace_solver:
            self.stats = torch.empty((5, 2, lanes), dtype=torch.int32, device=device)
            self.niter = wp.to_torch(d.solver_niter)
            self.nefc = wp.to_torch(d.nefc)
        if d.ctol.shape[0]:
            raise ValueError("Compact solver uses an independent stopping tolerance")
        self.q, self.v, self.a, self.ctrl = [
            wp.to_torch(t) for t in (d.qpos, d.qvel, d.act, d.ctrl)
        ]
        self.overflow = wp.to_torch(d.overflow)
        self.xyz = wp.to_torch(d.xpos)
        self.com = wp.to_torch(d.subtree_com)[:, 1]
        self.time = wp.to_torch(d.time)
        self.c0 = torch.empty_like(self.com)
        self.f0 = torch.empty_like(self.xyz[:, self.feet, :2])
        self.groups = torch.full((m.nbody,), 2, device=device, dtype=torch.long)
        self.groups[self.feet] = torch.arange(4, device=device) // 2
        self.bodies = torch.as_tensor(m.geom_bodyid, device=device, dtype=torch.long)
        self.floor = m.geom("floor").id
        self.live = wp.to_torch(d.nacon)
        self.world_ids = wp.to_torch(d.contact.worldid)
        self.geoms = wp.to_torch(d.contact.geom)
        self.contact_ids = wp.array(
            np.arange(d.naconmax, dtype=np.int32), dtype=wp.int32
        )
        self.id_view = wp.to_torch(self.contact_ids)
        self.forces = wp.zeros(d.naconmax, dtype=wp.spatial_vector)
        self.vertical = wp.to_torch(self.forces)[:, 2]
        self.qidx = torch.as_tensor(
            m.jnt_qposadr[self.idx], dtype=torch.long, device=device
        )
        self.lo, self.hi = torch.tensor(
            m.jnt_range[self.idx].T, dtype=self.dtype, device=device
        )
        self.joint_trace = (
            torch.empty((lanes, 5, len(self.idx)), device=device, dtype=self.dtype)
            if trace_limits
            else None
        )
        # No list->CUDA tensor conversions are allowed inside graph capture.
        for name in ("feet", "knees", "hips", "shins"):
            setattr(
                self,
                name,
                torch.tensor(getattr(self, name), device=device, dtype=torch.long),
            )
        self.graph = None
        self.capture = capture and self.device.type == "cuda"
        self.warmup_steps = 0
        self.warmup_seconds = 0.0

    def _init(self, start):
        mw.reset_data(self.model, self.data)
        self.q.copy_(start[:, : self.m.nq])
        self.v.copy_(start[:, self.m.nq : self.m.nq + self.m.nv])
        self.a.copy_(start[:, -self.m.na :])
        self.ctrl.zero_()
        mw.forward(self.model, self.data)
        self.c0.copy_(self.com)
        self.f0.copy_(self.xyz[:, self.feet, :2])
        if self.overflow.any().item():
            raise FloatingPointError("Warp capacity exceeded at reset")

    def start(self, initial):
        if self.solver_trace is not None:
            self.solver_trace.clear()
        if tuple(initial.shape) != (self.lanes, self.m.nq + self.m.nv + self.m.na):
            raise ValueError("Expected one state per world")
        self._init(initial)
        if self.capture and self.graph is None:
            t = time.monotonic()
            self.ctrl.copy_(self.a)
            self._step()
            self.warmup_steps += self.lanes
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                self.graph,
                stream=torch.cuda.current_stream(self.device),
                capture_error_mode="thread_local",
            ):
                # Warp needs the enclosing graph to track solver scratch buffers
                # and conditional nodes even when Torch owns the capture.
                wp.capture_begin(force_module_load=False, external=True)
                try:
                    self.output = self._step()
                finally:
                    wp.capture_end()
            self._init(initial)
            self.warmup_seconds = time.monotonic() - t
        return torch.cat((self.q, self.v, self.a), dim=1)

    def _contact(self, slot=0):
        if self.load_plan is not None:
            return self.load_plan.read(slot)
        mw.contact_force(self.model, self.data, self.contact_ids, True, self.forces)
        g0, g1 = self.geoms.unbind(1)
        live = (self.id_view < self.live[0]) & ((g0 == self.floor) | (g1 == self.floor))
        g = torch.where(g0 == self.floor, g1, g0)
        body = self.bodies[g.long().clamp(0, self.m.ngeom - 1)]
        group = torch.where(g >= 0, self.groups[body], 2)
        ids = torch.where(live, self.world_ids, 0).long() * 3 + group
        load = torch.where(g0 == self.floor, self.vertical, -self.vertical)
        fz = load.new_zeros(self.lanes * 3)
        fz.scatter_add_(0, ids, torch.where(live, load, 0.0))
        return fz.reshape(-1, 3)

    def _step(self):
        if self.timing is not None:
            self.timing.mark("input")
        failed = self.overflow.clone()
        t0 = self.time.clone()
        loads = []
        margins = []
        for i in range(5):
            self.integrate()
            if self.solver_trace is not None:
                self.stats[i, 0].copy_(self.niter)
                self.stats[i, 1].copy_(self.nefc)
            failed.bitwise_or_(self.overflow)
            if self.timing is not None:
                self.timing.mark("loads")
            loads.append(self._contact(i))
            q = self.q[:, self.qidx]
            if self.joint_trace is not None:
                self.joint_trace[:, i].copy_(q)
            margins.append(torch.minimum(q - self.lo, self.hi - q).amin(1))
        if self.timing is not None:
            self.timing.mark("post_kinematics")
        if self.dynamics_only:
            # The post-integration measurement reads only body poses and COM.
            # Tendons are evaluated at the start of every physical substep.
            mw.kinematics(self.model, self.data)
            if self.tree is None:
                mw.com_pos(self.model, self.data)
            else:
                self.tree.com(position_only=True)
        else:
            mw.fwd_kinematics(self.model, self.data)
        if self.timing is not None:
            self.timing.mark("output")
        drift = torch.linalg.vector_norm(
            self.xyz[:, self.feet, :2] - self.f0, dim=2
        ).amax(1)
        gap = self.xyz[:, self.hips, 2] - self.xyz[:, self.shins, 2]
        support = torch.stack(loads)
        # Same [lane, substep, right/left/other] device view as NativeWorld.
        # Graph replay refreshes this view. Consumers retaining it must clone.
        self.loads = support.transpose(0, 1)
        scalars = torch.stack(
            (
                torch.rad2deg(torch.stack(margins).amin(0)),
                self.xyz[:, self.head, 2],
                support[:, :, :2].amin((0, 2)),
                support[:, :, 2].amax(0),
            ),
            1,
        )
        values = torch.cat(
            (
                (self.c0 - self.com) * 1000.0,
                drift[:, None] * 1000.0,
                torch.rad2deg(self.q[:, self.knees]),
                gap * 1000.0,
                scalars,
            ),
            1,
        )
        state = torch.cat([self.q, self.v, self.a], 1)
        invalid = (
            (failed != 0)
            | ((self.time - t0 - 0.01).abs() > 1e-5)
            | ~torch.isfinite(state).all(1)
        )
        result = values.masked_fill(invalid[:, None], torch.nan)
        if self.timing is not None:
            self.timing.mark("end")
        return state, result

    def step(self, u):
        self.ctrl.copy_(u)
        if self.graph is None:
            state, metrics = self._step()
        else:
            self.graph.replay()
            state, metrics = self.output
            # Metrics are consumed after the rollout. State is consumed before the next call.
            metrics = metrics.clone()
        if self.solver_trace is not None:
            self.solver_trace.append(self.stats.clone())
        return state, metrics

    def close(self):
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        self.graph = None
