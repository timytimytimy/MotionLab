"""Resident MuJoCo Warp worlds with the native single-action score interface.

Use warp_scope before allocating the model and all Torch tensors. On CUDA the
dynamics run on the same stream as inference. A captured tick covers all five
2 ms substeps, their contact forces and joint margins. No host state transfer
is needed during the episode. Run conformance before using a new GPU build.
"""

import time
from contextlib import contextmanager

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


class WarpWorld(Anatomy):
    dtype = torch.float32
    engine = "warp"

    def __init__(self, m, lanes, device, *, capture=True):
        super().__init__(m)
        if lanes < 1:
            raise ValueError("No lanes")
        self.lanes = lanes
        self.device = torch.device(device)
        self.model = mw.put_model(m)
        d = self.data = mw.make_data(m, nworld=lanes, nconmax=32, njmax=192)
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
                self.graph, stream=torch.cuda.current_stream(self.device)
            ):
                self.output = self._step()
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
        for _ in range(5):
            mw.step(self.model, self.data)
            failed.bitwise_or_(self.overflow)
            loads.append(self._contact())
            q = self.q[:, self.qidx]
            margins.append(torch.minimum(q - self.lo, self.hi - q).amin(1))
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
            return self._step()
        self.graph.replay()
        state, metrics = self.output
        # Metrics are consumed after the rollout. State is consumed before the next call.
        return state, metrics.clone()

    def close(self):
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        self.graph = None


@torch.no_grad()
def compare(weights, web, out, widths, device, *, ticks=None, threads=3):
    from deep_audit import write_csv
    from family_ppo import load_starts
    from family_study import load_policy, store
    from muscle_batch import NativeWorld, credit
    from subjects import Shape, build

    m = build()
    s = Shape()
    x, c = load_starts(m, web, widths, s, "cpu", torch.float64)
    meta = load_policy(weights)[1]
    period = meta["period"]
    n = ticks or period
    if not 1 <= n <= period:
        raise ValueError("Invalid rollout duration")
    out.mkdir(exist_ok=True, parents=True)

    def episode(world):
        net, cfg = load_policy(weights)
        net = net.to(world.device).eval().requires_grad_(False)
        is_ppo = hasattr(net, "student")
        context = net.context(c) if is_ppo else net.encode(c)
        z = world.start(x.to(device=world.device, dtype=world.dtype))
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

    ref, native_sec = episode(NativeWorld(m, len(widths), threads))
    with warp_scope(device):
        target = WarpWorld(m, len(widths), device)
        cand, warp_sec = episode(target)
        timing = {
            "device": device,
            "engine": mw.__version__,
            "warp": wp.__version__,
            "ticks": n,
            "lanes": len(widths),
            "native_sec": native_sec,
            "warp_sec": warp_sec,
            "graph": target.capture,
            "setup_ticks": target.warmup_steps,
            "warmup_sec": target.warmup_seconds,
        }
        print(timing, flush=True)
    rows = []
    if n == period:
        cpu, other = [credit(r[0], meta["goal"]) for r in (ref, cand)]
    for i, w in enumerate(widths):
        delta, pos, ctrl = [
            (a[:, i] - b[:, i]).abs() for a, b in zip(ref, cand, strict=True)
        ]
        row = {
            "width": w,
            "ticks": n,
            "device": device,
            "peak_native_mm": ref[0][:, i, 2].max().item(),
            "peak_warp_mm": cand[0][:, i, 2].max().item(),
            "com_abs_mm": delta[:, :3].max().item(),
            "foot_abs_mm": delta[:, 3].max().item(),
            "knee_abs_deg": delta[:, 4:6].max().item(),
            "support_abs_N": delta[:, 10].max().item(),
            "other_abs_N": delta[:, 11].max().item(),
            "joint_margin_abs_deg": delta[:, 8].max().item(),
            "q_abs": pos[:, : m.nq].max().item(),
            "activation_abs": pos[:, -m.na :].max().item(),
            "excitation_abs": ctrl.max().item(),
        }
        if n == period:
            row.update(
                native_pass=int(cpu["hit"][i]),
                warp_pass=int(other["hit"][i]),
                valid_native=int(cpu["valid"][i]),
                valid_warp=int(other["valid"][i]),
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
    parser.add_argument("--widths", type=int, nargs="+", required=True)
    parser.add_argument("--ticks", type=int)
    parser.add_argument("--threads", type=int, default=3)
    compare(**vars(parser.parse_args()))
