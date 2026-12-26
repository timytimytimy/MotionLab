"""On-policy perturbation training. Complete parallel episodes, SB3 PPO updates."""

import argparse
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from dip_backend import GPU_MODES, make_env, resolve
from dip_evaluate import TorsoPulse
from dip_policy import Dip, initial
from dip_transfer import recorded_theta

# Reserve both onset times for paired evaluation. The old +/-20 N test stays frozen.
TEST = [(0, 200), (20, 200), (-20, 200), (10, 310), (-10, 310), (15, 310), (-15, 310)]


def conditions(rng, index):
    strength = min(16, 6 + 2 * index)
    return [
        (sign * size, int(rng.choice([140, 260, 340, 450])))
        for size in (0, strength // 2, strength)
        for sign in (-1, 1)
    ]


def paired_onsets(jobs, seed, index):
    """Balance direction at fixed strength. Keep the original RNG stream for noise."""
    block, position = divmod(index, 4)
    rng = np.random.default_rng([seed, block, 153])
    order = rng.permutation([140, 260, 340, 450])
    weak, strong = int(order[position]), int(order[(position + 2) % 4])
    return jobs[:2] + [
        (f, t) for (f, _), t in zip(jobs[2:], (weak, weak, strong, strong), strict=True)
    ]


def timeout_actor(prior):
    """First valid timeout in the original search, before the successful warm start."""
    book = Path(__file__).resolve().parents[1] / "handbook/dip-policy.json"
    records = json.loads(book.read_text())["search"]
    index = next(
        i for i, r in enumerate(records) if r["valid"] and r["reason"] == "timeout"
    )
    return initial(recorded_theta(records, index=index), prior).astype(np.float32)


def setup(path, ms, reward="A", physics="reference", channels=None, fiber_cuda=None):
    global env
    env = make_env(
        path,
        ms=ms,
        reward_mode=reward,
        physics=physics,
        channels=channels,
        fiber_cuda=fiber_cuda,
    )


def actor_weights(model):
    net = model.policy.action_net
    return tuple(
        p.detach().cpu().numpy().copy()
        for p in (net.weight, net.bias, model.policy.log_std.exp())
    )


def request(weights, obs, rng=None):
    w, b, sigma = weights
    mean = w @ obs + b
    if rng is None:
        return mean
    return mean + sigma * rng.standard_normal(len(b), dtype=np.float32)


def collect(args, *, pulse_factory=TorsoPulse):
    condition, seed, weights, path, stochastic = args
    rng = np.random.default_rng(seed) if stochastic else None
    obs, _ = env.reset(seed=seed)
    push = pulse_factory(*condition)
    knee = env.body.session.live.knee
    knee.test_push = push
    states, actions, rewards, metrics = [obs], [], [], []
    raw = [env.raw]
    while True:
        action = request(weights, obs, rng)
        obs, r, end, cut, info = env.step(np.clip(action, -1, 1))
        actions.append(action)
        rewards.append(r)
        states.append(obs)
        raw.append(env.raw)
        metrics.append(
            [env.drop * 1000, env.dx * 1000, env.body.vcom[0] * 1000, env.body.lock]
        )
        if end or cut:
            break
    valid = bool(info["valid_transition"])
    if valid and not np.isclose(push.impulse, push.force * 0.05):
        raise RuntimeError("incomplete pulse")
    m = np.asarray(metrics)
    row = dict(
        solver_fallbacks=getattr(knee, "solver_fallbacks", 0),
        solver_calls=getattr(knee, "solver_calls", 0),
        seed=seed,
        start_ms=push.start_ms,
        valid=valid,
        reason=info["reason"],
        steps=len(actions),
        success=bool(info["success"]),
        cut=bool(cut),
        peak_mm=float(m[: len(m) if valid else -1, 0].max(initial=0)),
        lock=int(m[:, 3].max()),
        reward=float(sum(rewards)) if valid else None,
        **push.report(knee),
    )
    if "failure" in info:
        row["failure"] = info["failure"]
        row["observation_at_ms"] = info["observation_at_ms"]
    data = {
        "states": np.asarray(states),
        "actions": np.asarray(actions),
        "rewards": np.asarray(rewards),
    }
    np.savez_compressed(path, **data, metrics=m, obs=raw, reason=info["reason"])
    path.with_suffix(".json").write_text(json.dumps(row, allow_nan=False) + "\n")
    return row, data


def finish_episodes(buf, lengths):
    """Vectorize GAE across episodes while keeping SB3's time order per episode."""
    starts = np.cumsum(lengths) - lengths
    last = np.zeros(len(starts), dtype=np.float32)
    terminal = starts + lengths - 1
    for t in range(max(lengths)):
        active = lengths > t
        ix = terminal[active] - t
        target = buf.rewards[ix, 0]
        if t:
            target = target + buf.gamma * buf.values[ix + 1, 0]
        delta = target - buf.values[ix, 0]
        last[active] = delta + (buf.gamma * buf.gae_lambda) * last[active]
        buf.advantages[ix, 0] = last[active]
    buf.returns = buf.advantages + buf.values
    buf.full = True


def build_buffer(model, episodes, *, bulk=False):
    """Assemble complete valid trajectories without taking an optimization step."""
    import torch
    from stable_baselines3.common.buffers import RolloutBuffer

    keep = [(row, d) for row, d in episodes if row["valid"]]
    n = sum(row["steps"] for row, d in keep)
    if len(keep) < 2:
        raise RuntimeError("too few valid episodes for an update")
    device = getattr(model, "device", "cpu")
    buf = RolloutBuffer(
        n,
        model.observation_space,
        model.action_space,
        device=device,
        gamma=model.gamma,
        gae_lambda=model.gae_lambda,
    )
    with torch.no_grad():
        for row, data in keep:
            obs = torch.as_tensor(data["states"], device=device)
            actions = torch.as_tensor(data["actions"], device=device)
            values, logs, _ = model.policy.evaluate_actions(obs[:-1], actions)
            values, logs = values.cpu(), logs.cpu()
            rewards = data["rewards"].copy()
            if row["cut"]:
                rewards[-1] += (
                    model.gamma * model.policy.predict_values(obs[-1:]).item()
                )
            if bulk:
                # Preserve policy evaluation shape, episode boundaries and the
                # order seen by the SB3 minibatch permutation.
                start = buf.pos
                buf.pos += len(rewards)
                ids = slice(start, buf.pos)
                buf.observations[ids, 0] = data["states"][:-1]
                buf.actions[ids, 0] = data["actions"]
                buf.episode_starts[start, 0] = 1.0
                buf.rewards[ids, 0] = rewards
                buf.values[ids, 0] = values.numpy().ravel()
                buf.log_probs[ids, 0] = logs.numpy().ravel()
                continue
            for i, reward in enumerate(rewards):
                buf.add(
                    data["states"][i],
                    data["actions"][i],
                    np.array([reward]),
                    np.array([i == 0]),
                    values[i],
                    logs[i : i + 1],
                )
    # Each timeout already includes gamma * V(final). Reset GAE at every boundary.
    if bulk:
        if buf.pos != n:
            raise ValueError("episode lengths disagree with buffer size")
        finish_episodes(buf, np.array([r["steps"] for r, _ in keep]))
    else:
        buf.compute_returns_and_advantage(torch.zeros(1), np.ones(1))
    return buf


def update(model, episodes, *, bulk=False):
    import torch

    buf = build_buffer(model, episodes, bulk=bulk)
    n = buf.buffer_size
    model.rollout_buffer = buf
    model.num_timesteps += n
    model.train()
    if not all(torch.isfinite(p).all() for p in model.policy.parameters()):
        raise RuntimeError("nonfinite weights")
    return n


def frozen(a):
    """Reload a linear policy and reproduce each deterministic inference with SB3."""
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    model = PPO.load(a.source, device="cpu")
    weights = actor_weights(model)
    a.folder.mkdir(exist_ok=False, parents=True)
    jobs = [
        (j, a.seed, weights, a.folder / f"test-{i}.npz", False)
        for i, j in enumerate(TEST[:1] if a.clean_only else TEST)
    ]
    with ProcessPoolExecutor(
        a.workers,
        initializer=setup,
        initargs=(
            a.source.parent / "decoder.npz",
            a.ms,
            "A",
            a.physics,
            None,
            a.fiber_cuda,
        ),
        mp_context=__import__("multiprocessing").get_context("spawn")
        if a.physics in GPU_MODES
        else None,
    ) as pool:
        rows = []
        for row, data in pool.map(collect, jobs):
            ref = model.predict(data["states"][:-1], deterministic=True)[0]
            np.testing.assert_allclose(
                ref, np.clip(data["actions"], -1, 1), rtol=0, atol=2e-7
            )
            rows.append(row)
            print(
                row["force_N"],
                row["start_ms"],
                row["reason"],
                row["lock"],
                row["peak_mm"],
                flush=True,
            )
    (a.folder / "summary.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )


def verify_vector_requests(weights, batch, backend):
    """Match the sampled device, batch shape and FP32 operation order exactly."""
    import torch

    steps = max(row["steps"] for row, _ in batch)
    states = np.zeros((steps, len(batch), weights[0].shape[1]), dtype=np.float32)
    noise = np.empty((steps, len(batch), len(weights[1])), dtype=np.float32)
    for i, (row, data) in enumerate(batch):
        states[: row["steps"], i] = data["states"][:-1]
        noise[:, i] = np.random.default_rng(row["seed"]).standard_normal(
            (steps, len(weights[1])), dtype=np.float32
        )
    w, b, sigma = [torch.tensor(t, device=backend) for t in weights]
    obs = torch.tensor(states, device=backend)
    random = torch.tensor(noise, device=backend)
    actions = (
        torch.stack([obs[t] @ w.T + b + sigma * random[t] for t in range(steps)])
        .cpu()
        .numpy()
    )
    for i, (row, data) in enumerate(batch):
        np.testing.assert_array_equal(actions[: row["steps"], i], data["actions"])


def verify(folder):
    """Recompute requests and SB3 updates from local trajectories, without simulation."""
    from zipfile import ZipFile

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.logger import configure

    torch.set_num_threads(1)
    logs = (folder / "updates.jsonl").read_text().splitlines()
    if not logs:
        raise ValueError("no updates")
    device = json.loads(logs[0]).get("device", "cpu")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("replay CUDA updates on the original GPU environment")
    model = PPO.load(folder / "initial.zip", device=device)
    model.set_logger(configure(folder=str(folder), format_strings=[]))
    seed = json.loads(logs[0]).get("optimizer_seed")
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)
    for index, line in enumerate(logs):
        log = json.loads(line)
        weights = actor_weights(model)
        batch = []
        for i, expected in enumerate(log["results"]):
            path = folder / f"r{index:02}-{i}.json"
            row = json.loads(path.read_text())
            if expected != [row[k] for k in ("force_N", "start_ms", "reason", "lock")]:
                raise ValueError("episode log mismatch")
            with np.load(path.with_suffix(".npz")) as z:
                data = {k: z[k] for k in ("states", "actions", "rewards")}
            if "worlds" not in log:
                rng = np.random.default_rng(row["seed"])
                actions = [request(weights, x, rng) for x in data["states"][:-1]]
                np.testing.assert_allclose(actions, data["actions"], atol=1e-7, rtol=0)
            batch.append((row, data))
        if "worlds" in log:
            verify_vector_requests(weights, batch, log["backend"])
        n = update(model, batch[: log.get("used_prefix", len(batch))])
        if n != log["accepted"] or model.num_timesteps != log["trained"]:
            raise ValueError("step count mismatch")
        with ZipFile(folder / f"policy-{index + 1}.zip") as z:
            saved = torch.load(
                z.open("policy.pth"), map_location="cpu", weights_only=True
            )
            for name, value in model.policy.state_dict().items():
                torch.testing.assert_close(value.cpu(), saved[name], atol=0, rtol=0)
    print(len(logs), "updates matched,", model.num_timesteps, "steps")


def run(a):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.logger import configure

    torch.set_num_threads(1)
    if (a.device == "cuda" or a.physics in GPU_MODES) and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    out = a.folder
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy(a.source / "decoder.npz", out / "decoder.npz")
    rng = np.random.default_rng(a.seed)
    with np.load(out / "decoder.npz") as prior:
        body = Dip(dict(prior))
    model = PPO(
        "MlpPolicy",
        body,
        device=a.device,
        seed=a.seed,
        n_steps=768,
        batch_size=128,
        gamma=0.995,
        gae_lambda=0.97,
        learning_rate=0.00015,
        n_epochs=4,
        target_kl=0.012,
        policy_kwargs={"net_arch": {"pi": [], "vf": [32]}, "log_std_init": -5.0},
    )
    model.set_logger(configure(folder=str(out), format_strings=[]))
    head = model.policy.action_net
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
        matrix = (
            timeout_actor(body.prior)
            if a.from_timeout
            else np.load(a.source / "actor.npy")
        )
        head.weight[:, :2].copy_(torch.tensor(matrix))
    import multiprocessing as mp

    from dip_dynamics import Channels

    ctx = (
        mp.get_context("spawn")
        if a.device == "cuda" or a.physics in GPU_MODES
        else mp.get_context()
    )
    channels = (
        Channels(ctx, a.workers, cones=a.physics in ("cones", "hybrid"))
        if a.physics in GPU_MODES
        else None
    )
    start = time.monotonic()
    total = 0
    fibers = None
    if a.fiber_cuda:
        from dip_resident import OnlineFibers

        channels.h = a.ms * 0.001
        fibers = OnlineFibers(a.fiber_cuda, channels.h, a.workers)
    model.save(out / "initial")
    with ProcessPoolExecutor(
        a.workers,
        mp_context=ctx,
        initializer=setup,
        initargs=(out / "decoder.npz", a.ms, a.reward, a.physics, channels),
    ) as pool:
        for index in range(a.rounds):
            jobs = [(0, 200)] * 2 if a.from_timeout else conditions(rng, index)
            if a.paired_onsets:
                jobs = paired_onsets(jobs, a.seed, index)
            jobs *= a.replicas
            weights = actor_weights(model)
            args = [
                (
                    j,
                    int(rng.integers(2**31)),
                    weights,
                    out / f"r{index:02}-{i}.npz",
                    True,
                )
                for i, j in enumerate(jobs)
            ]
            t0 = time.monotonic()
            calls = lanes = 0
            if channels is None:
                batch = list(pool.map(collect, args))
            else:
                futures = [pool.submit(collect, arg) for arg in args]
                calls, lanes = channels.serve(futures, fibers=fibers)
                batch = [f.result() for f in futures]
            t1 = time.monotonic()
            n = update(model, batch)
            if model.device.type == "cuda":
                torch.cuda.synchronize()
            t2 = time.monotonic()
            model.save(out / f"policy-{index + 1}")
            elapsed = time.monotonic() - start
            rows = [r for r, _ in batch]
            total += sum(r["steps"] for r in rows)
            log = {
                "round": index + 1,
                "device": str(model.device),
                "workers": a.workers,
                "backend": "cuda" if a.physics in GPU_MODES else "cpu",
                "physics": a.physics,
                "solve_requests": sum(r["solver_calls"] for r in rows),
                "fallbacks": sum(r["solver_fallbacks"] for r in rows),
                "gpu_fiber_steps": getattr(channels, "fiber_calls", 0),
                "gpu_batches": calls,
                "gpu_systems": lanes,
                "replicas": a.replicas,
                "collect_s": t1 - t0,
                "update_s": t2 - t1,
                "reward_mode": a.reward,
                "paired_onsets": a.paired_onsets,
                "accepted": n,
                "trained": model.num_timesteps,
                "sampled": total,
                "seconds": round(elapsed, 2),
                "fps": round(total / elapsed, 2),
                "epochs": model._n_updates,
                "kl": float(model.logger.name_to_value["train/approx_kl"]),
                "results": [
                    (r["force_N"], r["start_ms"], r["reason"], r["lock"]) for r in rows
                ],
            }
            print(json.dumps(log, allow_nan=False), flush=True)
            with (out / "updates.jsonl").open("a") as f:
                f.write(json.dumps(log, allow_nan=False) + "\n")
    body.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument(
        "--verify", action="store_true", help="recompute updates in source directory"
    )
    p.add_argument(
        "--reward",
        choices=("A", "B", "C"),
        default="A",
        help="training only. frozen evaluation always scores with A",
    )
    p.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="PPO optimization only. Choose the physics solver separately.",
    )
    p.add_argument(
        "--physics",
        choices=["reference", "direct", "newton", "cuda", "cones", "hybrid"],
        default=None,
        help="reduced dynamics, independently of PPO device",
    )
    p.add_argument("--seed", type=int, default=7)
    p.add_argument(
        "--replicas",
        type=int,
        default=1,
        help="independent samples per condition in the same PPO batch",
    )
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--ms", type=float, default=0.5, choices=[0.25, 0.5])
    p.add_argument(
        "--evaluate", action="store_true", help="source is a saved policy zip"
    )
    p.add_argument(
        "--from-timeout",
        action="store_true",
        help="independent clean learning control, two unforced episodes per batch",
    )
    p.add_argument(
        "--clean-only", action="store_true", help="evaluate the unforced task only"
    )
    p.add_argument(
        "--paired-onsets",
        action="store_true",
        help="match pulse times in each +/- pair with independent episode noise",
    )
    p.add_argument("--fiber-cuda", type=Path, help="compiled dip_muscle CUDA library")
    p.add_argument(
        "--backend",
        choices=["cpu", "cuda"],
        help="physics backend for training or frozen simulation",
    )
    args = p.parse_args()
    try:
        args.physics = resolve(args.backend, args.physics)
    except ValueError as exc:
        p.error(str(exc))
    if args.fiber_cuda and args.physics not in GPU_MODES:
        p.error("fiber CUDA requires a GPU physics worker")
    if args.replicas < 1 or (args.replicas != 1 and (args.evaluate or args.verify)):
        p.error("positive replicas apply only to training")
    if (args.device != "cpu" and (args.evaluate or args.verify)) or (
        args.physics != "reference" and args.verify
    ):
        p.error("device selection is for training only")
    if args.reward != "A" and (args.verify or args.evaluate):
        p.error("reward selection is for training only")
    if args.paired_onsets and (args.evaluate or args.verify or args.from_timeout):
        p.error("--paired-onsets is only for perturbation training")
    if args.verify and (
        args.folder or args.evaluate or args.clean_only or args.from_timeout
    ):
        p.error("--verify only takes a training directory")
    if not args.verify and not args.folder:
        p.error("provide a new output directory")
    if args.from_timeout and args.evaluate or args.clean_only and not args.evaluate:
        p.error("training and evaluation flags cannot be mixed")
    if args.rounds < 1 or args.workers < 1:
        p.error("positive rounds and workers required")
    if args.verify:
        verify(args.source)
    elif args.evaluate:
        frozen(args)
    else:
        run(args)
