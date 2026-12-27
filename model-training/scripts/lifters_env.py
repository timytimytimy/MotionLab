"""Batched, reference-free lifters policy input and repeated squat task."""

from types import SimpleNamespace

import torch
from command_probe import Feedback
from dip_batch import Batch
from dip_batch_task import Support
from live_feedback import (
    BODIES,
    TERMS,
    MuscleGeometry,
    SkeletonKinematics,
    StepCtx,
    TrackingHeads,
    fixture,
    quat_to_mat,
)
from web_ppo import AXES, body_context


class Feet(Support):
    width = 10

    def __init__(self, b, env):
        super().__init__(b, env)
        model = env.body.m
        self.map = b.put(
            [
                [
                    int(model.geom_bodyid[i] == k)
                    for i in b.constraints.support.tolist()
                    for _ in range(2)
                ]
                for k in self.feet.tolist()
            ]
        )

    def measure(self, b, p, axis, points, jar, D):
        base = super().measure(b, p, axis, points, jar, D)
        cone = jar[:, 45:].reshape(b.n, 16, 3)
        z = cone[:, :, 0]
        load = (
            torch.maximum(-z, (cone[:, :, 1:].norm(dim=2) - z) * 0.5).relu()
            * D[:, 45::3]
        )
        unloaded = ((load @ self.side.T) <= 0).any(1, keepdim=True)
        return torch.cat([base, unloaded, load @ self.map.T], 1)


class Worlds:
    def __init__(
        self,
        t,
        goal,
        worlds,
        device,
        geometry,
        muscle=None,
        graph=False,
        *,
        web_demo=None,
    ):
        e = t.env
        b = self.b = Batch(
            SimpleNamespace(body=e),
            worlds,
            geometry,
            muscle,
            device,
            support_factory=Feet,
            lifters=True,
            web_demo=web_demo,
        )
        self.graph = graph
        self.goal = goal * 0.001
        self.cond = body_context(e, goal).to(device).expand(worlds, -1)
        self.g = t.goals[:1].to(device).expand(worlds, -1)
        self.initial = b.put(e.last)
        from w0_native import Native

        self.initial_touch = b.put(Native.forces(t.br, e.session.live.boundary[1]))
        self.z0 = e.z0
        old = fixture(False).compile()
        self.obs = Feedback(
            SkeletonKinematics(BODIES, device, old),
            MuscleGeometry(old, device, dtype=torch.float64),
        )

        def ids(x):
            return torch.as_tensor(x, device=device, dtype=torch.long)

        self.touch_ids = ids([6, 8, 7, 9])
        self.ind = [ids(x) for x in t.br.ind]
        self.cols = [ids(x) for x in t.br.cols]
        self.local = [(ids(q), ids(v)) for q, v in t.br.local]
        self.fem, self.tib = [
            ids([e.m.body(name + "_" + s).id for s in "rl"])
            for name in ("femur", "tibia")
        ]
        self.axes = ids(
            [[e.m.joint(j + "_" + s).qposadr[0] for s in "rl"] for j in AXES]
        )
        self.limits = b.put([1.0, 1e-9, 1e-9, 1e-12, 1e-9, 1e-6])
        if graph:
            b.capture(self.initial.repeat(worlds, 1))
        self.reset()

    def reset(self):
        b = self.b
        b.reset()
        b.window[:, [6, 8, 7, 9]] = self.initial_touch
        self.prev = self.initial.repeat(b.n, 1)
        self.bottom = b.q.new_zeros(b.n, dtype=torch.bool)
        self.lock = b.q.new_zeros(b.n, dtype=torch.long)
        self.count = torch.zeros_like(self.lock)
        self.done = torch.zeros_like(self.bottom)

    def reset_lanes(self, mask):
        """Keep graph storage fixed. No changes to continuing trajectories."""
        b = self.b
        for key, initial in zip(b.state[:6], b.init, strict=True):
            z = getattr(b, key)
            z.copy_(torch.where(mask[:, None], initial, z))
        for z in (b.errors, b.window):
            z.masked_fill_(mask[:, None], 0)
        b.window[:, [6, 8, 7, 9]] = torch.where(
            mask[:, None], self.initial_touch, b.window[:, [6, 8, 7, 9]]
        )
        self.prev = torch.where(mask[:, None], self.initial, self.prev)
        b.push.masked_fill_(mask.reshape(-1, *([1] * (b.push.ndim - 1))), 0)
        for z in (b.range_first, self.lock, self.count, self.bottom, self.done):
            z.masked_fill_(mask, 0)

    def accelerate(self, contact_graph=False):
        """Capture observation and physics together so step() uses the graph."""
        if contact_graph:
            self.b.capture_direct(self.prev)
            self.b.capture_recovery(min(96, self.b.n))
            self.graph = True
            self.capture_observation()
            return
        if not self.graph:
            raise ValueError("requires CUDA physics")
        self.capture_observation()
        self.b.enable_fast(self.prev)

    @torch.no_grad()
    def capture_observation(self):
        # prev is replaced at step/reset, whereas batch storage stays in place.
        self._last = self.prev.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._observe(self._last)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self._observed = self._observe(self._last)
        self._obs_graph = graph

    def observe(self):
        if hasattr(self, "_obs_graph"):
            self._last.copy_(self.prev)
            self._obs_graph.replay()
            return self._observed.clone()
        return self._observe(self.prev)

    def _observe(self, command):
        b = self.b
        q, v, a, prev = [x.float() for x in (b.q, b.v, b.act, command)]
        R = quat_to_mat(q[:, 3:7])
        i, j = self.ind
        state = (
            q[:, :3],
            R @ self.obs.kin.R_off,
            v[:, :3],
            (R @ v[:, 3:6, None]).squeeze(-1),
            q[:, i],
            v[:, j],
            a[:, self.cols[0]],
            b.window[:, self.touch_ids].float(),
        )
        ctx = StepCtx(state, None, prev[:, self.cols[0]])
        # Use FP64 for path topology and round only at the pretrained interface.
        L, V = self.obs.geo.length_velocity(state[4].double(), state[5].double())
        ctx.cache["muscles"] = (
            L.float(),
            V.float(),
            self.obs.geo.force(L, V, state[6].double()).float(),
        )
        projected = [getattr(TrackingHeads, k)(self.obs, ctx) for k in TERMS]
        small = [
            torch.cat([q[:, i], v[:, j], a[:, c], prev[:, c]], 1)
            for (i, j), c in zip(self.local, self.cols[1:], strict=True)
        ]
        return torch.cat([*projected, self.g, *small, self.cond], 1)

    def step(self, u, repetitions=1):
        b = self.b
        self.prev = u.clamp(0, 1).contiguous()
        b.window.zero_()
        if getattr(self, "queue", None) is not None:
            self.queue.advance(b, self.prev, self.limits, self.graph)
        else:
            for _ in range(20):
                if self.graph:
                    b.replay(self.prev)
                else:
                    b.tick(self.prev)
                if not self.graph and (b.errors >= self.limits).any(1).all():
                    break
        valid = (b.errors < self.limits).all(1)
        com, vel, feet, head = b.support.features(b)
        p = b.geo(b.q, True)
        torso = p[:, b.support.torso, 0, 2]
        gap = (p[:, self.fem, 0, 2] - p[:, self.tib, 0, 2]).amax(1)
        drift = (com[:, :2] - feet[:, :2]).norm(dim=1)
        depth = self.z0 - com[:, 2]
        rear, slip, speed, hip, knee, unloaded = b.window[:, :6].unbind(1)
        support = (rear == 0) & (unloaded == 0) & (slip < 0.03)
        low = (com[:, 2] < 0.45) & ~(
            (gap < 0) & (torso > 0) & (head > torso) & (unloaded == 0)
        )
        fall = (head < 0.55) | low | (drift > 0.4)
        self.bottom |= (
            support & (depth >= self.goal) & (b.q[:, b.support.knee].amin(1) > 0.35)
        )
        stable = (
            self.bottom
            & support
            & (depth.abs() < 0.025)
            & (speed < 0.5)
            & (drift < 0.1)
            & (knee < 0.30)
            & (hip < 0.35)
        )
        self.lock = torch.where(stable, self.lock + 1, 0)
        passed = (self.lock >= 50) & ~fall & valid & ~self.done
        self.count += passed.long()
        done = fall | (self.count >= repetitions) | ~valid
        angles = b.q[:, self.axes]
        asym = (angles[:, :, 0] - angles[:, :, 1]).abs().mean(1)
        report = torch.stack(
            [
                1000 * depth,
                vel[:, 2],
                support,
                1000 * gap,
                asym,
                self.lock,
                1000 * slip,
                fall,
                passed,
                valid,
            ],
            1,
        )
        # Only the task phase resets after a successful repetition.
        self.bottom &= ~passed
        self.lock.masked_fill_(passed, 0)
        self.done |= done
        return report
