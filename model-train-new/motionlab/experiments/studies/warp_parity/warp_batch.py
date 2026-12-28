"""Warp equivalence CLI and compatibility imports for the original backend."""

import time

import mujoco_warp as mw
import torch
import warp as wp

from motionlab.infra.warp import WarpWorld, joint_model, warp_model, warp_scope

__all__ = ["WarpWorld", "compare", "joint_model", "warp_model", "warp_scope"]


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
    from motionlab.body.anatomy import key
    from motionlab.body.resets import load_starts
    from motionlab.body.subjects import Shape, build
    from motionlab.data.artifacts import store, write_csv
    from motionlab.experiments.studies._shared.family import subject_groups
    from motionlab.infra.native import NativeWorld
    from motionlab.models.policies import load_policy
    from motionlab.tasks.squat import credit

    meta = load_policy(weights)[1]
    if cohort_size is not None:
        from motionlab.data.cohort import training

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
