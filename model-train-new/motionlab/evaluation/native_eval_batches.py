"""Opt-in CPU inference scheduling; never modifies a network or its parameters.

Keep a singleton row for each matrix-vector product. A normal GEMM can reorder
the reduction along its inner dimension. Splitting *output columns only* keeps
that dimension intact and lets several lanes reuse the same cache lines.
Numerical identity depends on the installed BLAS. Qualify against the full
scalar panel before using a new build. The default native evaluator is scalar.
"""

import platform
from contextlib import nullcontext
from time import perf_counter

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from motionlab.infra.native_eval_engine import Lane, LaneGroup


class InferenceMismatch(ArithmeticError):
    """A numerical mismatch specific to inference, never a physical failure."""


def _panel_width(rows, item_size):
    """Pack complete output columns so adjacent lanes reuse the same tile.

    Budget up to 2 MiB of weights; round down for cache and BLAS alignment.
    The dot-product dimension and its summation order remain intact.
    """
    if rows < 1 or item_size < 1:
        raise ValueError("Expected nonempty matrix storage")
    columns = max(1, (2 << 20) // (rows * item_size))
    return max(16, min(2048, 1 << (columns.bit_length() - 1)))


def _row_product(x, matrix, blocks=None):
    rows = x[:, None, :]

    def product(block):
        return torch.bmm(rows, block.expand(x.size(0), -1, -1)).squeeze(1)

    if matrix.numel() < 8_000_000:
        return product(matrix)
    if blocks is None:
        blocks = matrix.split(2048, dim=1)
    return torch.cat([product(b) for b in blocks], dim=1)


class RowProducts(TorchDispatchMode):
    """Scoped to one inference call on one thread. No global patching."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if (
            func in (torch.ops.aten.matmul.default, torch.ops.aten.mm.default)
            and not kwargs
            and args[0].ndim == args[1].ndim == 2
            and args[0].device.type == "cpu"
        ):
            return _row_product(*args)
        return func(*args, **(kwargs or {}))


class _TraceRows(torch.overrides.TorchFunctionMode):
    # During trace, lower before dispatch so the graph records bmm itself.
    def __init__(self, call):
        super().__init__()
        self.call = call

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if (
            func in (torch.matmul, torch.Tensor.matmul, torch.mm, torch.Tensor.mm)
            and not kwargs
            and args[0].ndim == args[1].ndim == 2
        ):
            names = self.call.packed.get(id(args[1]))
            blocks = [getattr(self.call, name) for name in names] if names else None
            return _row_product(*args, blocks=blocks)
        return func(*args, **(kwargs or {}))


class _Call(torch.nn.Module):
    """Flatten the optional context for the tracing API; keep original forward."""

    def __init__(self, policy, pack):
        super().__init__()
        self.policy = policy
        self.packed = {}
        if pack:
            for i, matrix in enumerate(policy.parameters()):
                if matrix.ndim != 2 or matrix.numel() < 8_000_000:
                    continue
                names = []
                # CPU BLAS libraries can change their reduction order for
                # short output panels. Preserve the established layout on
                # other platforms, including Apple Silicon. Still check exact
                # decisions and recurrent memory before serving any call.
                width = 2048
                if platform.system() == "Linux" and platform.machine() == "x86_64":
                    width = _panel_width(matrix.size(0), matrix.element_size())
                for j, part in enumerate(matrix.split(width, dim=1)):
                    name = f"panel_{i}_{j}"
                    self.register_buffer(name, part.contiguous())
                    names.append(name)
                self.packed[id(matrix)] = names

    def forward(self, state, code, memory, *offset):
        return self.policy(state, (code, offset[0] if offset else None), memory)


def _inputs(state, context, memory):
    code, offset = context
    return (state, code, memory) if offset is None else (state, code, memory, offset)


class CompiledRows:
    """Compile just the recurring forward call. Original controller owns all state.

    One read-only graph per checkpoint, shared across CPU workers. Every
    controller still computes its own initial context and first decision.
    """

    @torch.inference_mode()
    def __init__(self, net, sample, *, pack=False):
        import warnings

        from motionlab.models import MusclePolicy

        if type(net) is not MusclePolicy:
            raise ValueError("This compiled adapter requires a muscle-ppo-v1 policy")
        self.model = net
        states = torch.from_numpy(np.stack([c.initial for c in sample]))
        cond = torch.from_numpy(np.stack([c.condition for c in sample]))
        with RowProducts():
            ctx = net.context(cond, states)
            first, memory = net(states, ctx)
        # Compare with the unbatched controller's operations too. A trace and
        # its batched reference can share the same BLAS reduction error.
        for i, (state, condition) in enumerate(zip(states, cond, strict=True)):
            original = net.context(condition, state)
            action, hidden = net(state, original)
            if not torch.equal(first[i], action) or not torch.equal(memory[i], hidden):
                raise InferenceMismatch(
                    "CPU row products changed the scalar decision or memory. "
                    "Use the scalar panel on this host."
                )
        call = _Call(net, pack)
        with warnings.catch_warnings(), _TraceRows(call):
            warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
            self.graph = torch.jit.trace(
                call, _inputs(states, ctx, memory), check_trace=False
            )
        self.packed = "panel_" in str(self.graph.inlined_graph)
        if "aten::bmm" not in str(self.graph.inlined_graph):
            raise RuntimeError("Missing row products in the compiled graph")
        for _ in range(3):
            with RowProducts():
                expected = net(states, ctx, memory)
            current = self.graph(*_inputs(states, ctx, memory))
            if not all(
                torch.equal(x, y) for x, y in zip(expected, current, strict=True)
            ):
                raise InferenceMismatch(
                    "CPU inference graph changed a decision or memory"
                )
            memory = expected[1]

    def context(self, *args):
        with RowProducts():
            return self.model.context(*args)

    def __call__(self, state, context, memory):
        if memory is None:
            with RowProducts():
                return self.model(state, context, memory)
        return self.graph(*_inputs(state, context, memory))

    def controller(self, condition, *, feedback):
        # Bind the same stateful callable to this execution adapter. Never set
        # hooks, assign to the source model or modify its parameters.
        return type(self.model).controller(self, condition, feedback=feedback)


@torch.inference_mode()
def tile(group, model, meta, full_forward, *, native_group=False):
    """Independent memory per row; a stopped lane never receives another step."""
    period, block = meta["period"], meta["block"]
    start = perf_counter()
    lanes = [Lane(case.body, case.initial, period, full_forward) for case in group]
    # Controllers store their recurrent state internally. Keep rows stable for
    # the entire calls; padding receives no commands or simulation credit.
    mode = nullcontext if isinstance(model, CompiledRows) else RowProducts
    with mode():
        controller = model.controller(
            np.stack([c.condition for c in group]), feedback=True
        )
    packed = LaneGroup(lanes, block) if native_group else None
    active = list(range(len(lanes)))
    elapsed = [0.0] * len(lanes)
    physics = inference = 0.0
    if packed:
        states = torch.from_numpy(packed.observations)
        while True:
            t = perf_counter()
            with mode():
                actions = controller(states).double().numpy()
            mid = perf_counter()
            alive = packed.advance(actions)
            now = perf_counter()
            if alive != len(active):
                for i in active:
                    if packed.ended[i]:
                        elapsed[i] = now - start
                active = [i for i in active if not packed.ended[i]]
            inference += mid - t
            physics += now - mid
            if not alive:
                break
    while active:
        t = perf_counter()
        states = torch.from_numpy(np.stack([lane.state for lane in lanes]))
        with mode():
            actions = controller(states).double().numpy()
        if actions.shape != (len(lanes), lanes[0].m.nu):
            raise ValueError("Controller does not support independent batch rows")
        mid = perf_counter()
        for i in active:
            lane = lanes[i]
            lane.advance(actions[i], block)
            if lane.done:
                elapsed[i] = perf_counter() - start
        inference += mid - t
        physics += perf_counter() - mid
        active = [i for i in active if not lanes[i].done]
    return (
        [
            (case, lane.trial(), sec)
            for case, lane, sec in zip(group, lanes, elapsed, strict=True)
        ],
        inference,
        physics,
    )
