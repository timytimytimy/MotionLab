"""Backend selection shared by standalone Gym use, evaluation and training."""

from pathlib import Path

import numpy as np
from dip_policy import Dip

GPU_MODES = ("cuda", "cones", "hybrid")
CPU_MODES = ("reference", "direct", "newton")


def require_legacy_body(body=None):
    """The original tensor solver lacks high-flexion tissue and end stops."""
    from high_knee import model_id

    if model_id() != "legacy" or getattr(body, "high_flexion", False):
        raise ValueError(
            "legacy tensor physics cannot simulate high-flexion bodies; use web_ppo.py with CPU physics and --device cuda for PPO updates"
        )


def resolve(backend, physics=None):
    if backend not in (None, "cpu", "cuda"):
        raise ValueError("backend must be cpu or cuda")
    if physics is None:
        physics = {None: "reference", "cpu": "newton", "cuda": "cones"}[backend]
    if physics not in CPU_MODES + GPU_MODES:
        raise ValueError("unknown physics mode")
    if backend and (backend == "cuda") != (physics in GPU_MODES):
        raise ValueError("backend and physics mode disagree")
    return physics


class LocalCUDA:
    """One simulation in the caller's context, without a multiprocessing server."""

    def __init__(self, physics, library, h):
        import torch
        from dip_dynamics import HEIGHT, WIDTH, GraphSolve

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        self.selective = physics == "hybrid"
        self.cones = physics != "cuda"
        self.graph = GraphSolve(1, self.cones)
        self.slots = np.zeros((1, HEIGHT, WIDTH))
        self.fibers = None
        if library:
            from dip_resident import OnlineFibers

            self.runner = OnlineFibers(Path(library), h, 1)
            self.h = h
            self.fibers = self.step_fiber

    def __call__(self, *args):
        from dip_dynamics import N, pack, supported_contacts

        if self.cones and not supported_contacts(args[4]):
            return None
        if not pack(self.slots[0], *args):
            return None
        self.graph.run(self.slots, [0])
        return self.slots[0, -1, :N].copy()

    def step_fiber(self, length, prev, activation, dt):
        if dt != self.h or np.shape(activation) != (416,):
            raise ValueError("fiber clock or channels")
        buf = self.slots.reshape(-1)[:1248].reshape(3, 416)
        buf[:] = length, prev, activation
        if not np.isfinite(buf).all() or np.any((buf[2] < 0) | (buf[2] > 1)):
            raise ValueError("fiber input")
        self.runner.run(self.slots, [0])
        if not np.isfinite(buf).all():
            raise ValueError("fiber output")
        return buf.copy()


class Simulation(Dip):
    def __init__(
        self,
        prior,
        ms=0.5,
        *,
        backend=None,
        physics=None,
        channels=None,
        fiber_cuda=None,
        **kwargs,
    ):
        self.physics = resolve(backend, physics)
        self.backend = "cuda" if self.physics in GPU_MODES else "cpu"
        if fiber_cuda and self.backend != "cuda":
            raise ValueError("CUDA fibers require the CUDA backend")
        self.fiber_step = None
        self.solver = None
        if self.backend == "cuda":
            require_legacy_body()
            if channels is None:
                self.solver = LocalCUDA(self.physics, fiber_cuda, ms * 0.001)
                self.fiber_step = self.solver.fibers
            else:
                self.solver = channels.attach()
                self.solver.selective = self.physics == "hybrid"
                if getattr(channels, "h", None):
                    self.fiber_step = self.solver.fibers
        elif self.physics != "reference":
            from dip_dynamics import direct

            self.solver = direct
        super().__init__(prior, ms, **kwargs)

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        live = self.body.session.live
        live.knee.native_newton = self.physics == "newton"
        live.knee.acceleration_solver = self.solver
        live.drive.base.vectorized = self.solver is not None
        live.fiber_step = self.fiber_step
        return obs, {**info, "backend": self.backend, "physics": self.physics}

    def step(self, action):
        knee = self.body.session.live.knee
        before = getattr(knee, "solver_fallbacks", 0)
        obs, reward, end, cut, info = super().step(action)
        info.update(
            backend=self.backend,
            physics=self.physics,
            solver_fallbacks=getattr(knee, "solver_fallbacks", 0) - before,
        )
        return obs, reward, end, cut, info


def make_env(decoder, **kwargs):
    with np.load(decoder) as prior:
        return Simulation(dict(prior), **kwargs)
