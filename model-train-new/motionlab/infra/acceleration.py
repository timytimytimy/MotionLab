"""Optional physical dispatch plans, attached before graph capture.

Plans only own CUDA workspaces and topology. They do not store trajectories,
actions or observations. A resize always uses the original migration path.
"""

import torch

from .compact import _field


class _Remap:
    """One gather graph per fixed capacity. The source tables are immutable."""

    def __init__(self, world, tables, gather, logical):
        import warp as wp

        self.rows = torch.empty_like(gather)
        self.ids = torch.empty_like(logical)
        self.graph = torch.cuda.CUDAGraph()
        fields = [
            (v, wp.to_torch(_field(world.model, k))) for k, (_, v) in tables.items()
        ]
        state = [world.q, world.v, world.a, world.time, world.c0, world.f0]
        state.extend(
            wp.to_torch(getattr(world.data, k)) for k in ("qacc_warmstart", "qacc")
        )
        with torch.cuda.graph(
            self.graph,
            stream=torch.cuda.current_stream(world.device),
            capture_error_mode="thread_local",
        ):
            self.copy(fields, state, self.rows, self.ids)

    @staticmethod
    def copy(fields, state, rows, ids):
        lookup = {}
        for source, target in fields:
            if len(source) not in lookup:
                lookup[len(source)] = ids % len(source)
            # Distinct persistent storage allocated by _WarpBuckets.
            torch.index_select(source, 0, lookup[len(source)], out=target)
        for field in state:
            # In-place permutation must gather the old values before writing.
            field.copy_(field.index_select(0, rows))

    def run(self, gather, logical):
        self.rows.copy_(gather)
        self.ids.copy_(logical)
        self.graph.replay()


class Acceleration:
    def __init__(
        self,
        *,
        graph_pack=False,
        fused_tree=False,
        fused_loads=False,
        specialize_factor=False,
        concurrent=False,
    ):
        self.graph_pack = graph_pack
        self.fused_tree = fused_tree
        self.fused_loads = fused_loads
        self.specialize_factor = specialize_factor
        self.concurrent = concurrent
        self.plans = {}

    def install(self, env):
        b = getattr(env, "warp", None)
        if not b or b.root.device.type != "cuda" or not b.root.capture:
            raise ValueError("Expected compact CUDA worlds with capture enabled")
        if (
            b.acceleration is not None
            or len(b.buckets) != 1
            or b.root.graph is not None
        ):
            raise ValueError("Install once before warmup")
        self.tables = b.tables
        self.attach(b.root)
        b.acceleration = self

    def attach(self, world):
        if not world.dynamics_only:
            raise ValueError("Expected checked dynamics")
        if self.concurrent:
            import numpy as np
            import warp as wp
            from motionlab.body.physics import mj

            if (
                world.parallel_paths
                and world.integrate.keywords.get("transmission") is None
            ):
                from motionlab.infra.warp_transmission import plan

                world.integrate.keywords["transmission"] = plan(
                    world.model, world.data, world.changed_fields, full_passive=True
                )
            if (
                world.integrate.keywords.get("transmission") is None
                or np.any(world.m.eq_type != mj.mjtEq.mjEQ_JOINT)
                or world.timing is not None
            ):
                raise ValueError(
                    "Independent contact work requires the checked passive transmission path and joint equalities only"
                )
            world.integrate.keywords["side"] = wp.Stream(world.data.M.device)
        if self.specialize_factor:
            factor = world.integrate.keywords.get("factor")
            if factor is None or not factor.specialize():
                raise ValueError("Topology does not support bounded factor loops")
        if self.fused_tree:
            from .tree import TreeReduction

            if "body_parentid" in world.changed_fields:
                raise ValueError("Need a shared tree topology")
            world.tree = TreeReduction(world.model, world.data)
            world.integrate.keywords["tree"] = world.tree
        if self.fused_loads:
            from .loads import ContactLoads

            world.load_plan = ContactLoads(world)

    def repack(self, world, gather, logical):
        if not self.graph_pack:
            return False
        if world.lanes not in self.plans:
            self.plans[world.lanes] = _Remap(world, self.tables, gather, logical)
        self.plans[world.lanes].run(gather, logical)
        return True

    def clear(self):
        self.plans.clear()
