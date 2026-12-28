"""Resident MuJoCo Warp worlds with the native single-action score interface.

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

from muscle_batch import Anatomy
from physics import mj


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
            import warp_dynamics

            warp_dynamics.check_supported(m, self.model)
            self.points = wp.empty((d.nworld, m.nwrap), dtype=wp.spatial_vector)
            kernels = {}
            if fused_mass:
                from warp_factor import SparseFactor

                kernels["factor"] = SparseFactor(self.model, d)
            if parallel_paths:
                from warp_paths import SpatialPaths
                from warp_transmission import plan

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

    def _contact(self):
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
            loads.append(self._contact())
            q = self.q[:, self.qidx]
            if self.joint_trace is not None:
                self.joint_trace[:, i].copy_(q)
            margins.append(torch.minimum(q - self.lo, self.hi - q).amin(1))
        if self.dynamics_only:
            # The post-integration measurement reads only body poses and COM.
            # Tendons are evaluated at the start of every physical substep.
            mw.kinematics(self.model, self.data)
            mw.com_pos(self.model, self.data)
        else:
            mw.fwd_kinematics(self.model, self.data)
        drift = torch.linalg.vector_norm(
            self.xyz[:, self.feet, :2] - self.f0, dim=2
        ).amax(1)
        gap = self.xyz[:, self.hips, 2] - self.xyz[:, self.shins, 2]
        support = torch.stack(loads)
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
        return state, values.masked_fill(invalid[:, None], torch.nan)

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


@torch.no_grad()
def compare(
    weights,
    web,
    out,
    widths,
    device,
    *,
    ticks=None,
    threads=3,
    all_subjects=False,
    start_cache=None,
    dynamics_only=False,
    cohort_size=None,
):
    from deep_audit import write_csv
    from family_ppo import load_starts, subject_groups
    from family_study import key, load_policy, store
    from muscle_batch import NativeWorld, credit
    from subjects import Shape, build

    meta = load_policy(weights)[1]
    if cohort_size is not None:
        from family_cohort import training

        if widths or all_subjects:
            raise ValueError("Choose one comparison plan")
        plan = [(s, ww, len(ww)) for s, ww in training(meta["conditions"], cohort_size)]
    else:
        plan = subject_groups(
            meta["conditions"],
            widths,
            Shape().values(),
            len(meta["conditions"]),
            all_subjects,
        )
    models = [build(s) for s, _, _ in plan]
    ids = [i for i, (_, ww, _) in enumerate(plan) for _ in ww]
    labels = [key(w, s) for s, ww, _ in plan for w in ww]
    widths = [w for _, ww, _ in plan for w in ww]
    starts = [
        load_starts(m, web, ww, s, "cpu", torch.float64, start_cache)
        for m, (s, ww, _) in zip(models, plan, strict=True)
    ]
    m = models[0]
    period = meta["period"]
    n = ticks or period
    if not 1 <= n <= period:
        raise ValueError("Invalid rollout duration")
    out.mkdir(exist_ok=True, parents=True)

    def episode(world, x, c):
        net, cfg = load_policy(weights)
        net = net.to(world.device).eval().requires_grad_(False)
        is_ppo = hasattr(net, "student")
        z = world.start(x.to(device=world.device, dtype=world.dtype))
        if hasattr(net, "motor"):
            context = net.context(c, z)
        else:
            context = net.context(c) if is_ppo else net.encode(c)
        states, controls, records = [], [], []
        block = cfg["block"]
        memory = None
        if world.device.type == "cuda":
            torch.cuda.synchronize()
        tic = time.monotonic()
        try:
            for i in range(n):
                if i % block == 0:
                    if is_ppo:
                        signal = net.sense(z, context, memory)
                        memory = signal[-1]
                        if (i // block) % net.interval == 0:
                            action = net.policy(signal[0])
                        u = net.decode(signal, action)
                    else:
                        u, memory = net(z, context, memory)
                    controls.append(u)
                z, v = world.step(u.to(world.dtype))
                records.append(v)
                if i % block == block - 1 or i + 1 == n:
                    states.append(z.clone())
            results = [torch.stack(a).cpu() for a in (records, states, controls)]
            elapsed = time.monotonic() - tic
            if not all(torch.isfinite(a).all() for a in results):
                raise ValueError("The rollout contains overflow or nonfinite outputs")
            return results, elapsed
        finally:
            world.close()

    runs = [
        episode(NativeWorld(body, len(x), threads), x, c)
        for body, (x, c) in zip(models, starts, strict=True)
    ]
    ref = tuple(
        torch.cat(items, dim=1) for items in zip(*(res for res, _ in runs), strict=True)
    )
    native_sec = sum(t for _, t in runs)
    x, c = (torch.cat(items) for items in zip(*starts, strict=True))
    with warp_scope(device):
        target = WarpWorld(
            m,
            len(widths),
            device,
            subjects=(models, ids) if len(models) > 1 else None,
            dynamics_only=dynamics_only,
        )
        cand, warp_sec = episode(target, x, c)
        timing = {
            "device": device,
            "engine": mw.__version__,
            "warp": wp.__version__,
            "ticks": n,
            "lanes": len(widths),
            "native_sec": native_sec,
            "warp_sec": warp_sec,
            "graph": target.capture,
            "dynamics_only": dynamics_only,
            "setup_ticks": target.warmup_steps,
            "warmup_sec": target.warmup_seconds,
            "changed_fields": target.changed_fields,
            "native_tolerance": m.opt.tolerance,
            "device_tolerance": float(target.model.opt.tolerance.numpy()[0]),
            "iterations": int(target.model.opt.iterations),
            "ls_iterations": int(target.model.opt.ls_iterations),
        }
        print(timing, flush=True)
    rows = []
    if n == period:
        cpu, other = [credit(r[0], meta["goal"]) for r in (ref, cand)]
    for i, w in enumerate(widths):
        delta, pos, ctrl = [
            (a[:, i] - b[:, i]).abs() for a, b in zip(ref, cand, strict=True)
        ]
        t = int(delta[:, 10].argmax())
        row = {
            "case": labels[i],
            "width": w,
            "ticks": n,
            "device": device,
            "peak_native_mm": ref[0][:, i, 2].max().item(),
            "peak_warp_mm": cand[0][:, i, 2].max().item(),
            "com_abs_mm": delta[:, :3].max().item(),
            "foot_abs_mm": delta[:, 3].max().item(),
            "knee_abs_deg": delta[:, 4:6].max().item(),
            "support_abs_N": delta[:, 10].max().item(),
            "support_peak_tick": t + 1,
            "native_support_at_peak_N": ref[0][t, i, 10].item(),
            "warp_support_at_peak_N": cand[0][t, i, 10].item(),
            "support_rms_N": delta[:, 10].square().mean().sqrt().item(),
            "support_dt_above_1N": int((delta[:, 10] > 1).sum()),
            "native_min_N": ref[0][:, i, 10].min().item(),
            "warp_min_N": cand[0][:, i, 10].min().item(),
            "other_abs_N": delta[:, 11].max().item(),
            "joint_margin_abs_deg": delta[:, 8].max().item(),
            "q_abs": pos[:, : m.nq].max().item(),
            "activation_abs": pos[:, -m.na :].max().item(),
            "excitation_abs": ctrl.max().item(),
        }
        if n == period:
            prefix = min(int(cpu["valid"][i]), int(other["valid"][i]))
            row.update(
                native_pass=int(cpu["hit"][i]),
                warp_pass=int(other["hit"][i]),
                valid_native=int(cpu["valid"][i]),
                valid_warp=int(other["valid"][i]),
                shared_ticks=prefix,
                prefix_com_abs_mm=delta[:prefix, :3].max().item() if prefix else "",
                prefix_knee_abs_deg=delta[:prefix, 4:6].max().item() if prefix else "",
                prefix_margin_abs_deg=delta[:prefix, 8].max().item() if prefix else "",
                prefix_support_rms_N=delta[:prefix, 10].square().mean().sqrt().item()
                if prefix
                else "",
            )
        rows.append(row)
        print(row, flush=True)
    store(out / "timing.json", timing)
    write_csv(out / "comparison.csv", rows)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "web", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--widths", type=int, nargs="+")
    parser.add_argument("--all-subjects", action="store_true")
    parser.add_argument("--cohort-size", type=int)
    parser.add_argument("--start-cache", type=Path)
    parser.add_argument("--dynamics-only", action="store_true")
    parser.add_argument("--ticks", type=int)
    parser.add_argument("--threads", type=int, default=3)
    compare(**vars(parser.parse_args()))
