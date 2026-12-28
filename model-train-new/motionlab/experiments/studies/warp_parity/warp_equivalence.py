"""Local error at common physical inputs, separate from closed-loop divergence.

The source rollout always advances with the original MuJoCo Warp integrator.
Disposable, independent 2-ms branches compare exactly one transition at a time.
No branch writes to the live world or supplies training data. Optional
closed-loop passes compare task outcomes without updating the policy.
"""

import argparse
import hashlib
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import warp as wp

from motionlab.data.artifacts import sha, store
from motionlab.data.cohort import labels, training
from motionlab.experiments.benchmark import collect
from motionlab.experiments.runtime import geometric_exclusions, worlds
from motionlab.infra.warp import WarpWorld
from motionlab.models import MusclePolicy
from motionlab.models.policies import load_policy
from motionlab.tasks.squat import strict_terminal


def snapshot(world):
    data = world.data
    if world.overflow.any():
        raise FloatingPointError("Overflow during one-step parity")
    fields = {
        k: wp.to_torch(getattr(data, k))
        for k in (
            "ten_length",
            "ten_J",
            "qpos",
            "qvel",
            "act",
            "qacc_smooth",
            "qfrc_smooth",
            "qfrc_passive",
            "actuator_length",
            "actuator_velocity",
            "actuator_force",
            "qfrc_actuator",
            "qfrc_constraint",
        )
    }
    fields["loads"] = world._contact()
    fields["matrix"] = wp.to_torch(data.M)
    return {k: x.flatten(1).clone() for k, x in fields.items()}


def mass_errors(snapshot, nv, rows, cols, *, exact=False):
    """Backward error for the *actual* unconstrained force, in float64.

    Reconstruct the symmetric matrix independently of both implementations.
    Profiling also computes a separate dense float64 solution as a reference.
    """
    a = snapshot["qacc_smooth"].double()
    b = snapshot["qfrc_smooth"].double()
    mat = a.new_zeros((len(a), nv, nv))
    mat[:, rows, cols] = snapshot["matrix"].double()
    mat[:, cols, rows] = snapshot["matrix"].double()
    diff = torch.bmm(mat, a.unsqueeze(-1)).squeeze(-1) - b
    norm = mat.norm(dim=(1, 2)) * a.norm(dim=1) + b.norm(dim=1)
    tiny = torch.finfo(a.dtype).tiny
    result = {"equation": diff.norm(dim=1) / norm.clamp_min(tiny)}
    if exact:
        # Same M and force for each reference. Do not compare a CUDA result
        # with a double solve of another lane's slightly different forces.
        true, info = torch.linalg.solve_ex(mat, b)
        if info.any():
            raise FloatingPointError("Ill-posed mass matrix")
        result["solution"] = (a - true).norm(dim=1) / true.norm(dim=1).clamp_min(tiny)
    return result


def timed(fn, device):
    """Steady-state single-operator CUDA time, including reads/writes."""
    stream = torch.cuda.current_stream(device)
    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(8):
            fn()
    graph.replay()
    times = []
    for _ in range(5):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record(stream)
        for _ in range(10):
            graph.replay()
        end.record(stream)
        end.synchronize()
        times.append(start.elapsed_time(end) / 80)
    return float(np.median(times))


def operators(worlds):
    """Benchmark on disposable copies. Never overwrite the source rollout."""
    from mujoco_warp._src import smooth

    from motionlab.infra.warp_dynamics import path_geometry

    base = worlds["dynamics"]
    result = {}
    if "paths" in worlds:
        ref = worlds["paths"]
        kernel = ref.integrate.keywords["paths"]
        result["upstream_paths"] = timed(
            lambda: path_geometry(ref.model, ref.data, ref.points), base.device
        )
        result["planned_paths"] = timed(kernel.evaluate, base.device)
    if "fused" in worlds:
        ref = worlds["fused"]
        kernel = ref.integrate.keywords["factor"]
        m, d = ref.model, ref.data
        result["upstream_factor"] = timed(
            lambda: smooth.factor_solve_i(
                m, d, d.M, d.qLD, d.qLDiagInv, d.qacc_smooth, d.qfrc_smooth
            ),
            base.device,
        )
        result["fused_factor"] = timed(
            lambda: kernel.solve(d.M, d.qfrc_smooth, d.qLD, d.qLDiagInv, d.qacc_smooth),
            base.device,
        )
    return result


def branch(target, live, commands):
    for key in ("qpos", "qvel", "act", "time", "qacc", "qacc_warmstart"):
        wp.copy(getattr(target.data, key), getattr(live.data, key))
    target.ctrl.copy_(commands)
    target.integrate()
    return snapshot(target)


def summarize(errors):
    results = {}
    for key in errors[0]:
        samples = torch.cat([row[key] for row in errors])
        if not torch.isfinite(samples).all():
            raise FloatingPointError(key)
        results[key] = {
            "count": len(samples),
            "mean": float(samples.mean()),
            "p99": float(torch.quantile(samples, 0.99)),
            "max": float(samples.max()),
            "different": int((samples != 0).sum()),
        }
    return results


@torch.no_grad()
def rollouts(worlds_by_key, actor, meta, starts, conditions, order):
    """Run the unchanged controller through full physics without an optimizer.

    A second standard pass quantifies variability on this actual device.
    Store case-level stop times and decisions, including every disagreement.
    """
    device = starts.device
    rng = torch.Generator(device=device).manual_seed(104)
    output = []
    for cohort, idx in enumerate(order):
        seed = rng.get_state()
        initial, context = starts[idx], conditions[idx]
        reference = None
        for name, env in worlds_by_key.items():
            rng.set_state(seed)
            # Compile CUDA graphs before timing, on disposable initial states.
            env.start(initial)
            torch.cuda.synchronize(device)
            start = perf_counter()
            batch = collect(
                env, actor, meta, initial, context, 0.0006, rng, keep_metrics=True
            )
            torch.cuda.synchronize(device)
            seconds = perf_counter() - start
            values = batch.outcome
            hit, valid = values["hit"], values["valid"]
            noise_hash = hashlib.sha256(batch.noise.cpu().numpy().tobytes()).hexdigest()
            if reference is None:
                reference = (hit, valid, noise_hash)
            if noise_hash != reference[2]:
                raise ValueError("Mismatched exploration during comparison")
            stats = {
                "cohort": cohort,
                "name": name,
                "seconds": seconds,
                "hits": int(hit.sum()),
                "changed_hits": int((hit != reference[0]).sum()),
                "changed_prefixes": int((valid != reference[1]).sum()),
                "valid_steps": int(valid.sum()),
            }
            print("rollout", stats, flush=True)
            measures = values["measures"]
            height = measures[:, :, 2]
            knee = measures[:, :, 4:6]
            peak = height.argmax(0)
            bottom = measures[peak, torch.arange(len(hit), device=device)]
            # Raw measurements only. The task remains the single authority
            # for pass/fail, and a truncated suffix is never a return trace.
            detail = {
                "tail_mm": height[-50:].abs().amax(0),
                "speed_mm_s": torch.diff(height[-51:], dim=0).abs().amax(0) * 100,
                "knee_deg": (knee[-50:] - knee[0]).abs().amax((0, 2)),
                "hip_gap_mm": bottom[:, 6:8].amax(1),
                "knee_flex_deg": (bottom[:, 4:6] - knee[0]).amin(1),
                "margin_deg": values["margin"],
            }
            returned = {
                key: [
                    v if full else None
                    for v, full in zip(
                        series.tolist(), (valid == meta["period"]).tolist(), strict=True
                    )
                ]
                for key, series in detail.items()
            }
            output.append(
                {
                    **stats,
                    "noise": noise_hash,
                    "indices": idx.tolist(),
                    "hit": hit.tolist(),
                    "valid": valid.tolist(),
                    "depth": values["depth"].tolist(),
                    "return_diagnostics": returned,
                }
            )
            del batch
    return output


@torch.no_grad()
def check(args):
    torch.set_num_threads(1)
    if args.out.exists():
        raise FileExistsError(args.out)
    net, meta = load_policy(args.student)
    cases = training(
        meta["conditions"], 512, excluded=geometric_exclusions(args.geometry, 512)
    )
    specs = {"repeat": {}, "dynamics": {"dynamics_only": True}}
    if args.fused_mass:
        specs["fused"] = {"dynamics_only": True, "fused_mass": True}
    if args.parallel_paths:
        specs["paths"] = {"dynamics_only": True, "parallel_paths": True}
        if args.fused_mass:
            specs["combined"] = dict(specs["paths"], fused_mass=True)
    flags = {
        k: getattr(args, k, False)
        for k in ("fused_tree", "fused_loads", "specialize_factor", "concurrent")
    }
    if any(flags.values()):
        if "combined" not in specs:
            raise ValueError("Need the combined control for tree qualification")
        specs["optimized"] = specs["combined"]
    errors = {k: [] for k in specs}
    residuals = {k: [] for k in ("standard", *specs)}
    ticks = []
    profile = []
    with ExitStack() as stack:
        live, starts, conditions, ids = stack.enter_context(
            worlds(cases, args.web, args.cache, args.device, 1, 256)
        )
        actor = MusclePolicy(net).to(live.device).eval()
        nv = live.m.nv
        row = torch.as_tensor(
            np.repeat(np.arange(nv), live.m.M_rownnz), device=live.device
        )
        col = torch.as_tensor(
            live.m.M_colind.copy(), device=live.device, dtype=torch.long
        )
        worlds_by_key = {}
        for name, spec in {"standard": {}, **specs}.items():
            other = WarpWorld(
                live.m,
                live.lanes,
                live.device,
                capture=args.rollouts,
                packed_model=(live.model, live.changed_fields),
                **spec,
            )
            stack.callback(other.close)
            if name == "optimized":
                from motionlab.infra.acceleration import Acceleration

                Acceleration(**flags).attach(other)
            worlds_by_key[name] = other
        rng = torch.Generator(device=live.device).manual_seed(104)

        def record(n, branch_data, mask):
            entry = mass_errors(branch_data, nv, row, col, exact=args.profile)
            residuals[n].append({k: x[mask] for k, x in entry.items()})

        for scheduled in ids[: args.cohorts]:
            x = live.start(starts[scheduled])
            context = actor.context(conditions[scheduled], x)
            memory = None
            active = torch.ones(live.lanes, dtype=torch.bool, device=live.device)
            for other in worlds_by_key.values():
                other.start(starts[scheduled])
            for t in range(meta["period"]):
                if t % meta["block"] == 0:
                    mean, memory = actor(x, context, memory)
                    draw = torch.randn(
                        (len(mean) // 2, mean.shape[1]),
                        generator=rng,
                        device=mean.device,
                    )
                    u = (mean + 0.0006 * torch.cat([draw, -draw])).clamp(0, 1)
                if t % args.interval == 0 or t == meta["period"] - 1:
                    base = branch(worlds_by_key["standard"], live, u)
                    measure = args.profile and t in (0, 200, 400)

                    record("standard", base, active)
                    for key in specs:
                        other = branch(worlds_by_key[key], live, u)
                        record(key, other, active)
                        errors[key].append(
                            {
                                k: (other[k] - b).abs().amax(1)[active]
                                for k, b in base.items()
                            }
                        )
                    ticks.append([t, int(active.sum())])
                    if measure:
                        profile.append({"tick": t, **operators(worlds_by_key)})
                        print("ms", profile[-1], flush=True)
                x, score = live.step(u)
                if not torch.isfinite(score).all():
                    raise FloatingPointError("Invalid source rollout")
                active &= ~strict_terminal(score)
        closed = (
            rollouts(
                worlds_by_key, actor, meta, starts, conditions, ids[: args.cohorts]
            )
            if args.rollouts
            else []
        )
        trace = None
        if args.trace:
            from motionlab.experiments.studies._shared.timing import trace_stages

            idx = ids[0]
            trace = trace_stages(
                worlds_by_key["combined"],
                starts[idx],
                actor,
                meta,
                conditions[idx],
                [torch.Generator(device=live.device).manual_seed(104)],
                0.0006,
            )

    report = {
        "acceleration": flags,
        "uses_transmission_view": bool(
            args.parallel_paths
            and worlds_by_key["paths"].integrate.keywords.get("transmission")
        ),
        "student": sha(args.student),
        "cases": len(labels(cases)),
        "ticks": ticks,
        "dt": 0.002,
        "errors": {k: summarize(v) for k, v in errors.items()},
        "residual": {k: summarize(v)["equation"] for k, v in residuals.items()},
        "operators_ms": profile,
        "rollouts": closed,
        "trace": trace,
        "mass_audit": {k: summarize(v) for k, v in residuals.items()},
    }
    store(args.out, report)
    for name, item in report["errors"].items():
        print(
            name,
            item["qpos"]["count"],
            {k: round(v["p99"], 9) for k, v in item.items()},
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    for name, default in (
        ("student", "student.pt"),
        ("geometry", "geometric-only.csv"),
        ("cache", "reset"),
        ("web", "web"),
    ):
        cli.add_argument("--" + name, type=Path, default=Path(default))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--interval", type=int, default=20)
    cli.add_argument("--cohorts", type=int, choices=[1, 2], default=2)
    cli.add_argument("--fused-mass", action="store_true")
    cli.add_argument("--fused-tree", action="store_true")
    cli.add_argument("--fused-loads", action="store_true")
    cli.add_argument("--specialize-factor", action="store_true")
    cli.add_argument("--concurrent", action="store_true")
    cli.add_argument("--parallel-paths", action="store_true")
    cli.add_argument("--profile", action="store_true")
    cli.add_argument("--rollouts", action="store_true")
    cli.add_argument("--trace", action="store_true")
    check(cli.parse_args())
