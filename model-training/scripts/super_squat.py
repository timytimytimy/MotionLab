"""Fine-tune the pinned upstream Muscle-SuperMimic runner on Web squat clips."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from super_squat_phases import ROLES, PhaseSampler

TASK = "Mjlab-SuperMimic-Flat-MyoFullBody"
KIT = "b231d9bc15d4ca047465a8b66ac30755b9e6a2715652cd4c9ef2c9dcb5922c02"


def build(a):
    import mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    cfg = load_env_cfg(TASK)
    if a.reward == "task":
        from super_squat_reward import configure

        configure(cfg)
    cfg.scene.num_envs = a.envs
    cmd = cfg.commands["motion"]
    cmd.motion_file = str(a.clips.resolve())
    cmd.sampling_mode = "return"
    cfg.seed = a.seed
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=a.device))
    rl = asdict(load_rl_cfg(TASK))
    rl.update(
        horizon=a.horizon,
        warmup_steps=getattr(a, "prefill", 64),
        wm_only_iters=a.warmup,
        wm_batch=a.batch,
        wm_batches=a.wm_batches,
        pi_batch=a.batch,
        lr=a.lr,
        log_interval=a.log_every,
        save_interval=a.save_every,
        run_name="web-squat",
        pi_lr_mult=a.pi_scale,
        seed=a.seed,
    )
    if a.device == "cpu":
        rl.update(amp="none", compile=False, remat_imagination=False)
    r = load_runner_cls(TASK)(env, rl, device=a.device, log_dir=str(a.out))
    if (
        r.nm != 354
        or r.nq != 31
        or r.cfg.horizon != a.horizon
        or r.cfg.wm_window != 8
        or env.unwrapped.step_dt != 0.01
    ):
        raise ValueError("unexpected upstream task")
    with a.weights.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != KIT:
            raise ValueError("KIT identity mismatch")
    ck = torch.load(a.weights, map_location="cpu", weights_only=True)
    for key in ("mean", "var", "count"):
        ck["wm"].setdefault("inc_norm." + key, ck["wm"]["out_norm." + key])
    for name in ("wm", "pi", "critic"):
        getattr(r, name).load_state_dict(ck[name], strict=True)
    return r


@torch.no_grad()
def probe_data(r):
    # Keep a separate physical validation trajectory, never added to replay.
    cmd = r.cmd
    dev = r.device
    frames = torch.arange(r.uenv.num_envs, device=dev)
    n = len(r.motion.names)
    cmd.cfg.sampling_mode = "fixed"
    cmd.fixed_frames = (
        r.motion.clip_start[frames % n]
        + torch.tensor([92, 49, 145, 0], device=dev)[(frames // n) % 4]
    )
    obs = r.env.reset()[0]
    if not torch.equal(cmd.f, cmd.fixed_frames):
        raise ValueError("probe reset")
    actions = []
    actual = []
    start = tuple(x.clone() for x in cmd.read_state())
    for _ in range(r.cfg.wm_window):
        u = r.pi(obs["policy"], obs["goal"])
        obs, _, done, _ = r.env.step(u)
        if done.any():
            raise ValueError("invalid validation window")
        actions.append(u.clone())
        actual.append(tuple(x.clone() for x in cmd.read_state()))
    cmd.cfg.sampling_mode = "return"
    cmd.fixed_frames = None
    r.env.reset()
    return start, actions, actual


@torch.no_grad()
def errors(r, probe):
    start, actions, actual = probe
    pred = start[:6]
    act = start[6]
    for u, target in zip(actions, actual, strict=True):
        nxt, _ = r.muscle.step(act, u)
        pred, touch = r.wm.step(pred, act, nxt)
        act = nxt
    kin = r.cmd.kin
    position = (kin.forward(*pred)[0] - kin.forward(*target[:6])[0]).norm(dim=-1).mean(
        -1
    ) * 1000
    contact = (r.wm.touch(touch) - target[7]).abs().mean(-1)
    if not (torch.isfinite(position).all() and torch.isfinite(contact).all()):
        raise ValueError("nonfinite model")
    return {
        "site_mm": position.mean().item(),
        "contact_mae_N": contact.mean().item(),
        "site_each_mm": position.tolist(),
        "contact_each_N": contact.tolist(),
    }


def mix_starts(frames, bins, motion, share):
    """Stratify a subset of resets across exact clip starts, keep adaptive phase resets."""
    if not share:
        return frames, bins
    device = frames.device
    mask = torch.rand(frames.shape, device=device) < share
    starts = motion.clip_start[
        torch.randint(len(motion.names), frames.shape, device=device)
    ]
    return torch.where(mask, starts, frames), torch.where(
        mask, motion.frame_bin[starts], bins
    )


def main(a):
    if (
        not 0 <= a.start_share < 1
        or not 0 <= a.warmup < a.iters
        or a.iters % a.save_every
    ):
        raise ValueError("need adaptive resets, policy training and a final checkpoint")
    if a.phases and (a.start_share or a.envs % 20):
        raise ValueError("use a multiple of 20, without start-share")
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    a.out.mkdir(exist_ok=False)
    r = build(a)
    try:
        probe = probe_data(r)
        report = {
            "config": vars(a),
            "names": r.motion.names,
            "before": errors(r, probe),
        }
        print("before", report["before"], flush=True)

        def record():
            (a.out / "transfer.json").write_text(
                json.dumps(report, default=str, indent=2)
            )

        report["probe_frames"] = [92, 49, 145, 0]
        report["probes"] = {}
        # Record actual reset events. Do not count the validation probe.
        events = []
        sample = r.cmd.sample_frames

        def sampled(n):
            frames, bins = sample(n)
            frames, bins = mix_starts(frames, bins, r.motion, a.start_share)
            events.append(frames.detach().clone())
            return frames, bins

        sampler = None
        if a.phases:
            if a.start_share or r.cfg.collect_graph:
                raise ValueError("use one eager reset scheme")
            sampler = PhaseSampler(r.cmd, r.uenv.num_envs)
            r.cmd._resample_command = sampler.reset
            report["roles"] = list(ROLES)
            report["world_roles"] = sampler.roles.tolist()
        else:
            r.cmd.sample_frames = sampled
        iterate = r.iterate

        def monitored(it, *args, **kwargs):
            result = iterate(it, *args, **kwargs)
            if it + 1 == a.warmup or (it + 1) % a.save_every == 0 or it + 1 == a.iters:
                report["probes"][str(it + 1)] = errors(r, probe)
                frames = (
                    torch.cat(events)
                    if events
                    else torch.empty(0, dtype=torch.long, device=r.device)
                )
                if sampler is not None:
                    resets = torch.cat(sampler.events)
                    frames = resets[:, 2]
                    report["reset_world_role"] = resets[:, :2].tolist()
                clips = r.motion.clip_id[frames]
                report["starts"] = [
                    [int(c), int(t)]
                    for c, t in zip(
                        clips.tolist(),
                        (frames - r.motion.clip_start[clips]).tolist(),
                        strict=True,
                    )
                ]
                record()
            return result

        r.iterate = monitored
        # Reset only at episode boundaries. No state writes during a rollout.
        r.env.reset()
        record()
        r.learn(num_learning_iterations=a.iters)
        report["after"] = errors(r, probe)
        report["steps"] = r.sim_steps
        report["nonfinite"] = int(r.nonfinite)
        print("after", report["after"], flush=True)
        record()
    finally:
        r.env.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("clips", "weights", "out"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--horizon", type=int, choices=(8, 16, 32), default=32)
    cli.add_argument("--reward", choices=("mimic", "task"), default="mimic")
    for k, v in [
        ("envs", 20),
        ("iters", 32),
        ("warmup", 8),
        ("prefill", 64),
        ("batch", 16),
        ("wm-batches", 2),
        ("seed", 7),
        ("save-every", 32),
        ("log-every", 4),
    ]:
        cli.add_argument("--" + k, type=int, default=v)
    cli.add_argument("--lr", type=float, default=2e-5)
    cli.add_argument("--pi-scale", type=float, default=0.25)
    cli.add_argument("--start-share", type=float, default=0.0)
    cli.add_argument("--phases", action=argparse.BooleanOptionalAction, default=True)
    main(cli.parse_args())
