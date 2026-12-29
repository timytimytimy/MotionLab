"""Strict on-policy muscle rollouts, using the exact same actor as imitation."""

import argparse
from pathlib import Path
from time import perf_counter as now

import torch

from motionlab.data.artifacts import sha
from motionlab.experiments.workspace import workdir, MIB
from motionlab.infra.episodes import batch_rollout, mask_prefix
from motionlab.tasks.squat import credit
from motionlab.training.recurrent_ppo import RecurrentPPO
from .direct import (
    GOAL,
    PERIOD,
    BLOCK,
    Demonstrations,
    full_sensors,
    read_actor,
    publish,
    assess,
    summarize,
)
from .direct_fit import curve_file
from .policy_step import explore, rewards, synchronize
from .population import Population
from .rollout import simulator, tile
from .sequence_cases import evaluation, digest

CFG = dict(block=BLOCK, period=PERIOD, goal=GOAL)


def prior_metrics(measures, n):
    """Critic-only columns, all sampled before the candidate command."""
    end = measures[BLOCK - 1 :: BLOCK][: n - 1].float()
    scale = end.new_tensor([30, 30, GOAL, 30, 150, 150, 400, 400, 5, 1.8, 500, 1])
    observed = end / scale
    peak = measures[..., 2].cummax(0).values[BLOCK - 1 :: BLOCK][: n - 1].float() / GOAL
    entries = torch.cat(
        [observed, peak.unsqueeze(-1), torch.ones_like(peak[..., None])], -1
    )
    padded = torch.nn.functional.pad(entries, (0, 0, 0, 0, 1, 0))
    elapsed = torch.arange(n, device=end.device, dtype=end.dtype) * (BLOCK / PERIOD)
    return torch.cat(
        [padded, (1.0 - elapsed[:, None, None]).expand(n, end.size(1), 1)], -1
    )


@torch.no_grad()
def episode(actor, env, initial, condition, noise, *, sensors=None):
    state = []
    means = []
    history = []
    controls = []
    memory = None

    def observe(x):
        if sensors is not None:
            # Reference adapter for the full profile. State is read only.
            x = torch.as_tensor(
                sensors.observe(x.detach().cpu().numpy()), device=x.device
            )
        return actor.select(x)

    context = actor.context(condition, observe(initial))

    def act(x, k):
        nonlocal memory
        observed = observe(x)
        if hasattr(actor, "replay_window"):
            mu, action, memory, h = actor.advance(observed, context, memory, noise[k])
        else:
            mu, memory = actor(observed, context, memory)
            h = memory
            action = (mu + noise[k]).clamp(0.0, 1.0)
        means.append(mu)
        history.append(h)
        state.append(observed)
        controls.append(action)
        return action

    measures, stats = batch_rollout(env, initial, act, BLOCK, PERIOD)
    out = credit(measures, GOAL)
    dt, term = mask_prefix(out["valid"], PERIOD, BLOCK)
    if int((dt * BLOCK).sum()) != stats["active_ticks"]:
        raise ArithmeticError("Invalid decision prefix")
    reward = rewards(measures, out, term, CFG)
    x = torch.stack(state)
    cmd = torch.stack(controls)
    m = torch.stack(means)
    # Retain the same critic input contract when the actor has richer sensors.
    body = (
        condition[:, : len(actor.body_center)] - actor.body_center
    ) / actor.body_scale
    features = torch.cat(
        (
            (x[..., : len(actor.center)] - actor.center) / actor.scale,
            body.expand(len(x), -1, -1),
            torch.stack(history),
            prior_metrics(measures, len(x)),
        ),
        -1,
    )
    return x, features, m, cmd, dt, term, reward, out, stats


def train(a, run, data, pop, standing, env):
    start = synchronize()
    models, states, keys, conditions = standing
    actor = read_actor(a.policy, data, a.device).train()
    sensors = None
    if full_sensors(actor):
        from motionlab.body.token_sensors import SensorBatch

        sensors = SensorBatch(actor.layout, models)
        conditions = sensors.condition(states, conditions)
        print("Full sensors use native CPU reconstruction per decision", flush=True)
    init = torch.as_tensor(states, device=a.device, dtype=torch.float32)
    cond = torch.as_tensor(conditions, device=a.device, dtype=torch.float32)
    width = len(actor.center) + len(actor.body_center) + actor.memory_size + 15
    learner = RecurrentPPO(
        actor, width, lr=a.rate, seed=a.seed, horizon=16, epochs=2, kl=0.025
    )
    params = dict(
        policy=sha(a.policy),
        architecture=actor.architecture,
        source=data.meta,
        seed=a.seed,
        noise="iid-pre-clamp",
        sigma=a.sigma,
        initial=digest(states),
        condition=digest(conditions),
        trainable={
            k: p.numel() for k, p in actor.named_parameters() if p.requires_grad
        },
        decision=BLOCK,
        period=PERIOD,
        goal=GOAL,
        step_s=models[0].opt.timestep,
        bodies=keys[: len(keys) // a.replicas],
        replicas=a.replicas,
        rate=a.rate,
        kl=0.025,
        epochs=2,
        gamma=0.995,
        gae=0.95,
        horizon=16,
        critic_dim=width,
    )

    def check(record):
        if (
            record["config"] != params
            or len(record["curve"]) != record["round"]
            or not all(torch.isfinite(v).all() for v in record["actor"].values())
        ):
            raise ValueError("Invalid training snapshot")

    curve = []
    if a.resume:
        state = torch.load(run.latest(), map_location="cpu", weights_only=True)
        check(state)
        actor.load_state_dict(state["actor"])
        learner.restore(state["optimizer"])
        curve = state["curve"]
    else:
        run.json("config.json", params)
    torch.cuda.reset_peak_memory_stats()
    print("ready", len(keys), sum(params["trainable"].values()), flush=True)
    for k in range(len(curve) + 1, a.steps + 1):
        t0 = synchronize()
        white = explore(CFG, len(keys), a.device, a.seed + 1009 * k, models[0].nu)
        x, features, m, cmd, dt, done, reward, out, stats = episode(
            actor, env, init, cond, white * a.sigma, sensors=sensors
        )
        t1 = synchronize()
        result = learner.update(
            x, cond, features, m, white, a.sigma, dt, done, reward, executed=cmd
        )
        t2 = synchronize()
        change = (cmd - m)[dt[: len(x)] > 0]
        result.update(
            round=k,
            attempts=len(keys),
            hits=int(out["hit"].sum()),
            depth=int((out["depth"] >= GOAL).sum()),
            returned=int(out["returned"].sum()),
            median_mm=float(out["depth"].median()),
            reward=float(reward.sum(0).mean()),
            live_steps=5 * stats["active_ticks"],
            computed_steps=5 * stats["computed_ticks"],
            rms=float(change.square().mean().sqrt()),
            sample_s=t1 - t0,
            update_s=t2 - t1,
            peak_bytes=torch.cuda.max_memory_allocated(),
        )
        curve.append(result)
        curve_file(run, curve)
        print(
            k,
            "hits",
            result["hits"],
            "median",
            round(result["median_mm"], 2),
            "epochs",
            result["epochs_accepted"],
            "KL",
            round(result["kl"], 6),
            "sample/update",
            round(t1 - t0, 2),
            round(t2 - t1, 2),
            flush=True,
        )
        del x, features, m, cmd, dt, done, reward, out, white
        if k % 4 == 0 or k == a.steps:
            run.snapshot(
                k,
                dict(
                    config=params,
                    curve=curve,
                    round=k,
                    actor=actor.state_dict(),
                    optimizer=learner.state(),
                ),
                bound=96 * MIB,
                validate=check,
            )
    summary = {
        k: sum(t[k] for t in curve)
        for k in (
            "attempts",
            "hits",
            "depth",
            "returned",
            "epochs_accepted",
            "sample_s",
            "update_s",
            "live_steps",
            "computed_steps",
            "decisions",
        )
    }
    summary.update(
        peak_mib=max(r["peak_bytes"] for r in curve) / MIB,
        policy=publish(run, actor, data, "policy.pt"),
        seed=a.seed,
        steps=a.steps,
        train_s=synchronize() - start,
        retired=run.index["removed"],
    )
    restored = read_actor(run.root / "policy.pt", data, "cpu")
    records = []
    for label in ("saved", "dev", "ppo"):
        body = evaluation(pop, label, data.keys, data.x)
        rows, timing = assess(restored, body, name="ppo", workers=a.workers)
        summary[label] = dict(**summarize(rows), timing=timing)
        records.extend(rows)
    run.csv("evaluation.csv", records)
    print(summary, flush=True)
    return summary


def main(a, run):
    from motionlab.infra.warp import warp_scope

    start = now()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    data = Demonstrations(a.data)
    pop = Population(a.archive, a.web, a.cache)
    b = evaluation(pop, "ppo", data.keys, data.x)
    if len(b.keys) != 72 or set(b.keys) & set(data.keys):
        raise ValueError("Wrong PPO roster")
    standing = tile((b.models, b.initial, b.keys, b.condition), a.replicas)
    with warp_scope(a.device):
        env = simulator(standing, a.device, "overlap")
        try:
            prep = synchronize() - start
            print("prepared", round(prep, 2), flush=True)
            summary = train(a, run, data, pop, standing, env)
            summary.update(elapsed_s=synchronize() - start, setup_s=prep)
            run.json("summary.json", summary)
        finally:
            env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("web", "archive", "data", "cache", "policy", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--replicas", type=int, default=4)
    p.add_argument("--rate", type=float, default=2e-7)
    p.add_argument("--sigma", type=float, default=0.0005)
    p.add_argument("--seed", type=int, default=7101)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if min(a.rate, a.steps, a.sigma, a.replicas) <= 0:
        p.error("Invalid training budget")
    with workdir(a.out, peak=340 * MIB, resume=a.resume) as run:
        main(a, run)
