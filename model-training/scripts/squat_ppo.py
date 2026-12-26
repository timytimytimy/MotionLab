"""Bounded local development experiment. No teacher, posture target or motion input."""

import argparse
import json
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
from squat_env import SquatEnv


def require(condition, name):
    if not condition:
        raise RuntimeError(name)


def pulse(env, mode):
    a = np.zeros(438, np.float32)
    for j, n in enumerate(env.session.names):
        if mode != "hold":
            if n.startswith(("vas", "glmax", "soleus")):
                a[j] = (0.5 if mode == "up" else 0) - env.bias[j]
            if n.startswith(("bfsh", "psoas", "tibant")):
                a[j] = (0.35 if mode == "down" else 0) - env.bias[j]
    return a


def local_check(start, ms, posture="source", action_map="linear"):
    import mujoco as mj
    from body_rollout import arms

    env = SquatEnv(
        start=start, horizon=6, ms=ms, posture=posture, action_map=action_map
    )
    rows = {}
    try:
        for mode in ["hold", "down", "up"] if start == "shallow" else ["hold"]:
            o, _ = env.reset(seed=7)
            m = env.m
            require(np.allclose(m.opt.gravity, [0, 0, -9.81]), "gravity")
            # Read the exact tangent at reset. Never write to live integration data.
            b, ex, d, *_ = env.session.cache["reset"]
            q = {n: d.joint(n).qpos[0] for n in ex.names}
            z = mj.MjData(m)
            z.qpos[:7] = d.qpos[:7]
            P = ex.forward(z, q)
            R = arms(m, z, P)[b.ids]
            zero = b.equilibrate(z.actuator_length[b.ids], np.zeros(416))[1]
            one = b.equilibrate(z.actuator_length[b.ids], np.ones(416))[1]
            require(
                np.isfinite([zero, one]).all()
                and min(zero) >= -1e-8
                and min(one - zero) >= -1e-6,
                "active and passive force",
            )
            for n in ["flex_extension"] + [
                k + "_" + s
                for s in "lr"
                for k in ["hip_flexion", "knee_angle", "ankle_angle"]
            ]:
                col = R[:, ex.names.index(n)] * (one - zero)
                require(col.min() < 0 < col.max(), n)
            a = pulse(env, mode)
            if action_map == "quadratic":
                a = np.sign(a) * np.sqrt(abs(a))
            first = env.com.copy()
            errors = []
            for i in range(5):
                o, r, t, l, info = env.step(a)
                require(
                    not (t or l)
                    and np.isfinite(o).all()
                    and info["support_N"] > 0
                    and info["slip_m"] < 0.01,
                    f"local support {start} {mode} {i} {info}",
                )
                errors.append(info["momentum_error_Ns"])
                if i == 1:
                    saved = json.loads(json.dumps(env.checkpoint()))
            rows[mode] = {
                "delta_mm": 1000 * (env.com[2] - first[2]),
                "knee_deg": np.degrees(info["knee"]),
                "slip_mm": info["slip_m"] * 1000,
                "peak_impulse_error_Ns": max(map(abs, errors)),
                "support_N": info["support_N"],
            }
            env.reset(options={"checkpoint": saved})
            for _ in range(3):
                again = env.step(a)
            np.testing.assert_array_equal(o, again[0])
            require(again[1:] == (r, t, l, info), "resume")
        if start == "shallow":
            require(
                rows["down"]["delta_mm"] < 0 < rows["up"]["delta_mm"]
                and rows["up"]["knee_deg"] < 25 < rows["down"]["knee_deg"],
                "opposing control",
            )
        return rows
    finally:
        env.close()


def episode(env, model, path):
    o, _ = env.reset(seed=7)
    signals = [o]
    loads = []
    gaps = []
    excitations = []
    actions = []
    rewards = []
    ends = []
    stable = 0
    longest = 0
    chain = 0
    while True:
        if isinstance(model, str):
            a = (
                np.zeros(438, np.float32)
                if model == "hold"
                else env.action_space.sample()
            )
        else:
            a = model.predict(o, deterministic=True)[0]
        o, r, t, l, info = env.step(a)
        signals.append(o)
        excitations.append(env.last.copy())
        gaps.append(env.session.clock.gaps)
        if info["valid_transition"]:
            loads.append([info["support_N"], info["slip_m"], info["momentum_error_Ns"]])
        actions.append(a)
        rewards.append(r)
        ends.append([t, l])
        stable += int(info.get("stable", False))
        chain = chain + 1 if info.get("stable", False) else 0
        longest = max(longest, chain)
        if t or l:
            break
    np.savez_compressed(
        path,
        obs=signals,
        config=json.dumps(env.config),
        reason=info["reason"],
        substep=env.session.clock.steps,
        excitation=excitations,
        gap_mm=gaps,
        valid_support_slip_impulse=loads,
        actions=actions,
        rewards=rewards,
        ends=ends,
        names=env.session.names,
    )
    return {
        "steps": len(actions),
        "stable": stable,
        "longest": longest,
        "reason": info["reason"],
        "valid_episode": info.get("valid_transition", False),
        "last_substep": info.get("substep", env.session.clock.steps),
        "reward": sum(rewards),
    }


def replay(env, path):
    rec = np.load(path)
    o, _ = env.reset(seed=7)
    require(json.loads(str(rec["config"])) == list(env.config), "replay configuration")
    np.testing.assert_array_equal(rec["names"], env.session.names)
    np.testing.assert_array_equal(rec["obs"][0], o)
    for i, a in enumerate(rec["actions"]):
        o, r, t, l, info = env.step(a)
        np.testing.assert_array_equal(env.last, rec["excitation"][i])
        np.testing.assert_array_equal(env.session.clock.gaps, rec["gap_mm"][i])
        if info["valid_transition"]:
            np.testing.assert_array_equal(
                [info["support_N"], info["slip_m"], info["momentum_error_Ns"]],
                rec["valid_support_slip_impulse"][i],
            )
        np.testing.assert_array_equal(rec["obs"][i + 1], o)
        np.testing.assert_array_equal(rec["ends"][i], [t, l])
        require(r == rec["rewards"][i], "reward replay")
    require(t or l, "incomplete episode")
    require(
        info["reason"] == rec["reason"] and env.session.clock.steps == rec["substep"],
        "terminal replay",
    )


def sample(model, path, posture, action_map="linear"):
    # Exercise SB3's rollout buffer, GAE and TimeLimit bootstrapping without train().
    import torch
    from stable_baselines3.common.callbacks import BaseCallback

    class Inspect(BaseCallback):
        stops = 0

        def __init__(self):
            super().__init__()
            self.expected = []
            self.commands = []

        def _on_step(self):
            self.commands.append(self.locals["clipped_actions"].copy())
            for i, done in enumerate(self.locals["dones"]):
                item = self.locals["infos"][i]
                if not item.get("valid_transition", False):
                    reason = item.get("reason", "invalid transition")
                    substep = item.get("substep", -1)
                    np.savez_compressed(
                        path.with_suffix(".rejected.npz"),
                        commands=np.stack(self.commands),
                        posture=posture,
                        action_map=action_map,
                        reason=reason,
                        substep=substep,
                    )
                    raise RuntimeError(
                        f"step {len(self.commands)} substep {substep} {reason}"
                    )
                if done:
                    info = self.locals["infos"][i]
                    require(
                        info["TimeLimit.truncated"] and "terminal_observation" in info,
                        "timeout mask",
                    )
                    terminal = self.model.policy.obs_to_tensor(
                        info["terminal_observation"]
                    )[0]
                    with torch.no_grad():
                        value = self.model.policy.predict_values(terminal).item()
                    self.expected.append(
                        (
                            self.locals["n_steps"],
                            float(self.locals["rewards"][i]) + self.model.gamma * value,
                        )
                    )
                    self.stops += 1
            return True

    before = [p.detach().clone() for p in model.policy.parameters()]
    _, cb = model._setup_learn(model.n_steps, callback=Inspect())
    cb.on_training_start({}, {})
    clock = perf_counter()
    require(
        model.collect_rollouts(model.env, cb, model.rollout_buffer, model.n_steps),
        "rollout",
    )
    seconds = perf_counter() - clock
    cb.on_training_end()
    require(
        cb.stops >= 1
        and all(torch.equal(p, q) for p, q in zip(before, model.policy.parameters())),
        "no update",
    )
    b = model.rollout_buffer
    for index, target in cb.expected:
        np.testing.assert_allclose(b.rewards[index, 0], target, rtol=1e-5, atol=1e-6)
    require(
        np.isfinite(b.returns).all() and np.isfinite(b.advantages).all(),
        "invalid batch",
    )
    np.savez_compressed(
        path,
        starts=b.episode_starts,
        advantages=b.advantages,
        returns=b.returns,
        commands=np.stack(cb.commands),
        observations=b.observations,
        action_map=action_map,
        posture=posture,
    )
    return {
        "steps": model.n_steps,
        "timeouts": cb.stops,
        "steps_s": model.n_steps / seconds,
    }


def run(out, steps, task, posture="source", action_map="linear"):
    if posture != "source" or action_map != "linear":
        smoke = (task, posture, action_map, steps) == (
            "stand",
            "girdle",
            "quadratic",
            16,
        )
        if task != "stand" or (steps and not smoke):
            raise ValueError("only frozen standing or one inspected standing batch")
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_checker import check_env
    from stable_baselines3.common.vec_env import SubprocVecEnv

    torch.set_num_threads(1)
    out.mkdir(exist_ok=True, parents=True)
    report = {}

    def record(key, value):
        report[key] = value
        print(key, value, flush=True)
        (out / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False))

    for start in ["stand", "shallow"]:
        a = local_check(start, 0.5, posture, action_map)
        b = local_check(start, 0.25, posture, action_map)
        record(start, [a, b])
        for mode in a:
            require(
                abs(a[mode]["delta_mm"] - b[mode]["delta_mm"]) < 1
                and max(
                    a[mode]["peak_impulse_error_Ns"], b[mode]["peak_impulse_error_Ns"]
                )
                < 0.05,
                "step convergence",
            )
    record("posture", posture)
    record("action_map", action_map)
    env = SquatEnv(horizon=8, task=task, posture=posture, action_map=action_map)
    check_env(env)
    model = PPO(
        "MlpPolicy",
        env,
        n_steps=16,
        batch_size=16,
        n_epochs=1,
        device="cpu",
        seed=7,
        policy_kwargs={"net_arch": [64, 64], "log_std_init": -3},
    )
    record("sample", sample(model, out / "batch.npz", posture, action_map))
    # Replay the *sampled* commands, including both timeouts, before any update.
    with np.load(out / "batch.npz") as data:
        for t, row in enumerate(data["commands"]):
            if t % env.horizon == 0:
                obs = env.reset(seed=7)[0]
            np.testing.assert_array_equal(obs, data["observations"][t, 0])
            obs, _, done, limit, info = env.step(row[0])
            require(
                info["valid_transition"]
                and not done
                and limit == ((t + 1) % env.horizon == 0),
                "sample replay",
            )
    record("sample_replay", True)
    record("episode", episode(env, model, out / "episode.npz"))
    require(report["episode"]["valid_episode"], "episode domain")
    replay(env, out / "episode.npz")
    model.save(out / "initial")
    reload = PPO.load(out / "initial", device="cpu")
    o = np.load(out / "episode.npz")["obs"]
    np.testing.assert_array_equal(
        model.predict(o, deterministic=True)[0],
        reload.predict(o, deterministic=True)[0],
    )
    record("replay_and_policy_reload", True)
    env.close()
    vec = SubprocVecEnv(
        [
            partial(
                SquatEnv, horizon=8, task=task, posture=posture, action_map=action_map
            )
            for _ in range(2)
        ],
        start_method="spawn",
    )
    try:
        o = vec.reset()
        start = perf_counter()
        for i in range(16):
            o, _r, d, _info = vec.step(model.predict(o, deterministic=True)[0])
            require(all(x["valid_transition"] for x in _info), "parallel domain")
            require(np.all(d == (i % 8 == 7)) and np.isfinite(o).all(), "parallel")
            np.testing.assert_array_equal(o[0], o[1])
        record("parallel_steps_s", 32 / (perf_counter() - start))
    finally:
        vec.close()
    if not steps:
        return
    env = SquatEnv(horizon=100, task=task, posture=posture, action_map=action_map)
    env.action_space.seed(7)
    for label, policy in [("hold", "hold"), ("random", "random"), ("before", model)]:
        record(label, episode(env, policy, out / (label + ".npz")))
    start = perf_counter()

    def accept_batch(local, _global):
        # SB3 calls this before buffer insertion. False drops the entire open
        # rollout without train(), including any valid prefix.
        for info in local["infos"]:
            if not info.get("valid_transition", False):
                record("blocked", {"reason": info["reason"], "at": model.num_timesteps})
                return False
        return True

    if steps == model.n_steps:
        # One optimizer smoke test on exactly the inspected, unchanged on-policy buffer.
        require(
            model.rollout_buffer.full and model.num_timesteps == steps,
            "incomplete preflight",
        )
        model.train()
    else:
        model.set_env(env)
        model.learn(total_timesteps=steps, callback=accept_batch)
    if "blocked" in report:
        record("discarded_rollout", True)
        env.close()
        return
    require(
        all(torch.isfinite(p).all() for p in model.policy.parameters()),
        "nonfinite policy",
    )
    require(
        any(
            not torch.equal(p, q)
            for p, q in zip(model.policy.parameters(), reload.policy.parameters())
        ),
        "no update",
    )
    record("learn", {"steps": model.num_timesteps, "seconds": perf_counter() - start})
    model.save(out / "policy")
    trained = PPO.load(out / "policy", device="cpu")
    np.testing.assert_array_equal(
        model.predict(o, deterministic=True)[0],
        trained.predict(o, deterministic=True)[0],
    )
    record("after", episode(env, trained, out / "after.npz"))
    replay(env, out / "after.npz")
    record("trained_replay", True)
    env.close()
    # A short time limit can hide an imminent fall. Always report the full attempt too.
    longer = SquatEnv(horizon=150, task=task, posture=posture, action_map=action_map)
    try:
        for label, policy in [("hold", "hold"), ("before", reload), ("after", trained)]:
            path = out / ("extended_" + label + ".npz")
            record("extended_" + label, episode(longer, policy, path))
            replay(longer, path)
    finally:
        longer.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=0, choices=[0, 16, 64, 128, 256, 512])
    p.add_argument("--task", choices=["stand", "dip", "shallow"], default="stand")
    p.add_argument("--posture", choices=["source", "girdle"], default="girdle")
    p.add_argument("--action-map", choices=["linear", "quadratic"], default="quadratic")
    opts = p.parse_args()
    run(opts.output, opts.steps, opts.task, opts.posture, opts.action_map)
