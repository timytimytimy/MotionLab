"""Device-resident Millard fibers and excitation. Prescribed geometry parity test."""

import argparse
import ctypes as ct
import json
import time
from pathlib import Path

import numpy as np
import torch
from dip_dynamics import direct
from dip_policy import Dip

FIELDS = [
    "fmax",
    "lopt",
    "lslack",
    "vmax",
    "beta",
    "rigid",
    "mset",
    "pen_h",
    "lce_min",
    "pfl_a",
    "pfl_b",
    "pfl_curve",
    "mc_i",
    "mc_f",
    "mc_knot",
    "mc_sinmax",
]


def capture(folder):
    with np.load(folder / "decoder.npz") as z:
        env = Dip(dict(z))
    with np.load(folder / "r00-0.npz") as z:
        actions = z["actions"]
    try:
        env.reset(seed=7)
        session = env.body.session
        live = session.live
        live.knee.acceleration_solver = direct
        drive = live.drive
        if (
            live.method != "euler"
            or np.any(drive.base.params[:, 2])
            or drive.indices != list(range(416, 438))
            or list(drive.base_indices) != list(range(416))
            or list(drive.base.indices) != list(range(416))
        ):
            raise ValueError("unexpected dynamics or channel order")
        params = np.vstack(
            [
                drive.base.params,
                [
                    [
                        a.getActivationTimeConstant(),
                        a.getDeactivationTimeConstant(),
                        a.getMinimumActivation(),
                    ]
                    for a, _ in drive.parts
                ],
            ]
        )
        case = session.cache["reset"][0].case
        step = case.step
        records = []

        def record(length, prev, act, dt):
            result = step(length, prev, act, dt)
            records.append((length.copy(), prev.copy(), live.u.copy(), *result))
            return result

        case.step = record
        try:
            for action in actions:
                _, _, end, cut, info = env.step(action.clip(-1, 1))
                if end or cut:
                    break
        finally:
            case.step = step
        if not info["success"] or len(records) + 1 != len(drive.history):
            raise ValueError("incomplete capture")
        return dict(
            params=params,
            h=drive.base.h,
            activations=np.stack(drive.history),
            **dict(
                zip(
                    ["length", "prev", "drive", "fiber", "force", "error"],
                    map(np.stack, zip(*records)),
                    strict=True,
                )
            ),
            **{k: case.t[k] for k in FIELDS},
        )
    finally:
        env.close()


class MuscleBatch:
    def __init__(self, library, data):
        self.fn = ct.CDLL(str(library.resolve())).launch
        self.fn.argtypes = [ct.c_void_p] * 9 + [ct.c_double, ct.c_int]
        self.fn.restype = ct.c_int
        self.tables = [torch.tensor(data[k], device="cuda") for k in FIELDS]
        self.ptr = torch.tensor(
            [x.data_ptr() for x in self.tables], device="cuda", dtype=torch.int64
        )
        self.params = torch.tensor(data["params"], device="cuda", dtype=torch.float64)
        self.h = float(data["h"])

    def advance(self, drive, length, activation, fiber, force, error):
        n = drive.shape[0]
        args = (drive, length, activation, fiber, force, error)
        for t, width in zip(args, [438, 416, 438, 416, 416, 416], strict=True):
            if (
                t.shape != (n, width)
                or t.device != self.ptr.device
                or not t.is_contiguous()
                or t.dtype != torch.float64
            ):
                raise ValueError("CUDA buffer")
        status = self.fn(
            torch.cuda.current_stream().cuda_stream,
            self.ptr.data_ptr(),
            self.params.data_ptr(),
            *(x.data_ptr() for x in args),
            self.h,
            n,
        )
        if status:
            raise RuntimeError(status)


def bench(data, lib, n, ticks=20):
    device = "cuda"
    batch = MuscleBatch(lib, data)
    starts = np.linspace(0, len(data["length"]) - ticks, n, dtype=int)
    indices = starts[None, :] + np.arange(ticks)[:, None]

    def tensor(key, idx):
        return torch.tensor(data[key][idx], device=device)

    act = tensor("activations", starts)
    fiber = tensor("prev", starts)
    forces = torch.empty((ticks, n, 416), dtype=torch.double, device=device)
    errors = torch.empty_like(forces)
    commands = tensor("drive", indices)
    lengths = tensor("length", indices)
    a0 = act.clone()
    f0 = fiber.clone()

    def cycle():
        act.copy_(a0)
        fiber.copy_(f0)
        for k in range(ticks):
            batch.advance(commands[k], lengths[k], act, fiber, forces[k], errors[k])

    cycle()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cycle()
    graph.replay()
    torch.cuda.synchronize()
    result = {}
    for key, x, idx in [
        ("activations", act, starts + ticks),
        ("fiber", fiber, starts + ticks - 1),
        ("force", forces, indices),
        ("error", errors, indices),
    ]:
        delta = abs(x.cpu().numpy() - data[key][idx])
        result[key] = float(delta.max())
    torch.cuda.synchronize()
    start = time.perf_counter()
    runs = 0
    while time.perf_counter() - start < 3:
        for _ in range(10):
            graph.replay()
        torch.cuda.synchronize()
        runs += 10
    print(
        json.dumps(
            {
                "worlds": n,
                "substeps_s": n * ticks * runs / (time.perf_counter() - start),
                "max_abs": result,
            }
        ),
        flush=True,
    )
    if not all(
        result[k] < limit
        for k, limit in zip(
            ["activations", "fiber", "force", "error"],
            [1e-12, 1e-10, 1e-6, 1e-6],
            strict=True,
        )
    ):
        raise RuntimeError("muscle mismatch")


class OnlineFibers:
    """Single context for the workers. Activation advances on the host here."""

    def __init__(self, library, h, n):
        import os

        from dn_case import load

        _, tables = load(Path(os.environ["TSM_DIR"]))
        self.batch = MuscleBatch(library, {**tables, "params": [], "h": h})
        self.host = torch.empty((3, n, 416), dtype=torch.double, pin_memory=True)
        self.gpu = torch.empty((5, n, 416), dtype=torch.double, device="cuda")

    def run(self, slots, idx):
        count = len(idx)
        view = slots.reshape(len(slots), -1)[:, : 3 * 416].reshape(-1, 3, 416)
        host = self.host[:, :count]
        host.numpy()[:] = view[idx].transpose(1, 0, 2)
        self.gpu[:3, :count].copy_(host, non_blocking=True)
        length, prev, act, force, err = self.gpu
        batch = self.batch
        status = batch.fn(
            torch.cuda.current_stream().cuda_stream,
            batch.ptr.data_ptr(),
            None,
            None,
            length.data_ptr(),
            act.data_ptr(),
            prev.data_ptr(),
            force.data_ptr(),
            err.data_ptr(),
            batch.h,
            count,
        )
        if status:
            raise RuntimeError(status)
        self.gpu[2, :count].copy_(prev[:count])
        host.copy_(self.gpu[2:, :count])
        view[idx] = host.numpy().transpose(1, 0, 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not args.cache.exists():
        np.savez(args.cache, **capture(args.folder))
    with np.load(args.cache) as source:
        data = dict(source)
    # Device code dereferences table pointers. Check the cache against the
    # verified donor before handing memory to the kernel.
    import os

    from dn_case import load

    _, source_tables = load(Path(os.environ["TSM_DIR"]))
    for field in FIELDS:
        np.testing.assert_array_equal(data[field], source_tables[field], strict=True)
    if data["params"].shape != (438, 3):
        raise ValueError("activation parameters")
    for count in (256, 1024, 2048):
        bench(data, args.library, count)
