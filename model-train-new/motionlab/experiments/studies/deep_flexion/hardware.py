"""Paired 2 ms branch qualification before admitting a backend for learning."""

import argparse
from pathlib import Path
import time
import numpy as np
import torch

from motionlab.data.branch_response import Output
from motionlab.data.search import initial
from motionlab.experiments.workspace import workdir
from motionlab.infra.native_batch import NativeBatch
from .anatomy import assemble, source
from .lesson import allowed
from motionlab.training.trajectory_batch import Bundle


def probe(args, run):
    from motionlab.infra.forks import cuda_world, Forks, Kinematics
    from motionlab.infra.warp import warp_scope
    from motionlab.body.physics import mj

    begin = time.monotonic()
    m = assemble(source(args.archive))
    with np.load(args.measurement, allow_pickle=False) as f:
        r = dict(f)
    with np.load(args.response, allow_pickle=False) as f:
        ref = dict(f)
    # Equal number of genuinely reached states from descent, compression, ascent and hold.
    idx = np.arange(args.lanes) % 16
    at = np.array(
        [0, 20, 40, 80, 120, 150, 175, 190, 194, 199, 200, 220, 250, 320, 400, 440]
    )[idx]
    starts = r["states"][at]
    u = np.stack([r["u"][at + i] for i in range(16)])
    ds = [initial(m, x) for x in starts]
    pilot = NativeBatch(
        m, [mj.MjData(m) for _ in ds], args.workers, clearance_ids=Output(m).a.idx
    )
    task = Bundle(m, ref, 4, goal=480.0)
    window = task.out.window(pilot)
    reference = task.out([initial(m, r["states"][0])])[0]
    times = []
    try:
        for _ in range(2):
            t = time.monotonic()
            trace = window.collect(u, np.ones(16, int), sources=ds)
            times.append(time.monotonic() - t)
    finally:
        pilot.close()
    n, l, w = trace.shape
    y, head, margin, loads = task.out.sampled(trace.reshape(n * l, w))
    valid, _ = allowed(
        task, y, head, margin, loads, np.broadcast_to(reference, y.shape)
    )
    native = y.reshape(n, l, -1)
    valid = valid.reshape(n, l)
    report = dict(
        lanes=n,
        steps=n * l * 5,
        native_times=times,
        device=args.device,
        versions=dict(torch=torch.__version__, mujoco=mj.__version__),
    )
    print("native", report, flush=True)
    with warp_scope(args.device):
        captures = {}
        for name in (
            ["fast", "overlap", "reference"] if args.overlap else ["fast", "reference"]
        ):
            optimized = name != "reference"
            started = time.monotonic()
            world = cuda_world(
                [m] * n,
                torch.as_tensor(r["states"][0]).expand(n, -1),
                args.device,
                optimized=optimized,
                concurrent=name == "overlap",
            )
            try:
                fork = Forks(world)
                output = Kinematics(world, task.out.qi, task.out.vi)
                inp = torch.as_tensor(u[::4], device=args.device, dtype=world.dtype)
                # Test exact tape including changes inside a 40 ms interval.
                full = torch.as_tensor(u, device=args.device, dtype=world.dtype)
                fork.from_native(ds)
                y, metrics = fork.evaluate(full, [1] * 16, output)
                again, _ = fork.evaluate(full, [1] * 16, output)
                repeated = (y - again).abs().max().item()
                torch.cuda.synchronize()
                setup = time.monotonic() - started
                before = time.monotonic()
                for _ in range(args.repeats):
                    fork.evaluate(inp, [4] * 4, output)
                torch.cuda.synchronize()
                sec = (time.monotonic() - before) / args.repeats
                a = y.double().cpu().numpy()
                v = metrics.cpu().numpy()
                good = (
                    np.isfinite(v).all(-1)
                    & (v[:, :, 8] >= 0)
                    & (v[:, :, 9] >= 0.70)
                    & (v[:, :, 10] > 0)
                    & (v[:, :, 11] < 1)
                    & (v[:, :, 3] < 30)
                    & (abs(v[:, :, :2]).max(-1) < 30)
                )
                diff = abs(a - native)
                out = dict(
                    setup_s=setup,
                    hot_s=sec,
                    steps_s=n * 80 / sec,
                    repeat_max=repeated,
                    all_finite=bool(np.isfinite(a).all() and np.isfinite(v).all()),
                    valid_changes=int((good != valid).sum()),
                    max_joint_or_root=float(
                        diff[:, :, : task.out.com - len(task.out.vi)].max()
                    ),
                    max_speed=float(diff[:, :, len(task.out.qi) : task.out.com].max()),
                    max_com_mm=float(
                        1000 * diff[:, :, task.out.com : task.out.com + 3].max()
                    ),
                    peak_vram=torch.cuda.max_memory_allocated(),
                    start=time.monotonic() - begin,
                )
                if captures:
                    out["fast_vs_reference_max"] = float(
                        np.abs(captures["fast"] - a).max()
                    )
                captures[name] = a
                print(name, out, flush=True)
                report[name] = out
            finally:
                world.close()
    run.json("qualification.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in ("archive", "measurement", "response", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--lanes", type=int, default=64)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--overlap", action="store_true")
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--repeats", type=int, default=16)
    args = p.parse_args()
    with workdir(args.out) as run:
        probe(args, run)
