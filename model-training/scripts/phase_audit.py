"""Audit a frozen 40 mm batch. No optimizer, PPO.train or gradient step."""

import argparse
import json
from pathlib import Path

import dip_train
import numpy as np
from balance_review import ensure
from phase_probe import CASES, weights


def gae(rewards, values, last, gamma, lam):
    """Independent float64 recurrence on exactly one episode."""
    result = np.empty(len(values))
    carry = 0.0
    for j in reversed(range(len(values))):
        carry = (
            float(rewards[j]) + gamma * last - float(values[j]) + gamma * lam * carry
        )
        result[j] = carry
        last = float(values[j])
    return result


def buffer(body, head, episodes, seed):
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    model = PPO(
        "MlpPolicy",
        body,
        device="cpu",
        seed=seed,
        n_steps=768,
        batch_size=128,
        gamma=0.995,
        gae_lambda=0.97,
        learning_rate=0.00015,
        n_epochs=4,
        target_kl=0.012,
        policy_kwargs={"net_arch": {"pi": [], "vf": [32]}, "log_std_init": -5.0},
    )
    with torch.no_grad():
        layer = model.policy.action_net
        layer.weight.copy_(torch.tensor(head[0]))
        layer.bias.zero_()
        frozen = [p.clone() for p in model.policy.parameters()]
        actor = dip_train.actor_weights(model)
        buf = dip_train.build_buffer(model, episodes)
        offset = 0
        records = []
        for index, (row, d) in enumerate(episodes):
            if not row["valid"]:
                continue
            n = row["steps"]
            take = slice(offset, offset + n)
            x = d["states"][:-1]
            rng = np.random.default_rng(seed)
            requests = np.array([dip_train.request(actor, o, rng) for o in x])
            np.testing.assert_array_equal(buf.observations[take, 0], x)
            np.testing.assert_array_equal(buf.actions[take, 0], d["actions"])
            np.testing.assert_array_equal(
                buf.episode_starts[take, 0], np.arange(n) == 0
            )
            v = buf.values[take, 0].astype(float)
            last = (
                model.policy.predict_values(torch.tensor(d["states"][-1:])).item()
                if row["cut"]
                else 0.0
            )
            r = d["rewards"].astype(float)
            a = gae(r, v, last, model.gamma, model.gae_lambda)
            r[-1] += model.gamma * last
            np.testing.assert_array_equal(buf.rewards[take, 0], r.astype(np.float32))
            records.append(
                {
                    "index": index,
                    "begin": offset,
                    "end": offset + n,
                    "bootstrap": model.gamma * last,
                    "request_error": float(abs(requests - d["actions"]).max()),
                    "gae_error": float(abs(a - buf.advantages[take, 0]).max()),
                    "return_error": float(abs(a + v - buf.returns[take, 0]).max()),
                }
            )
            offset += n
        ensure(offset == buf.buffer_size and buf.full, "buffer")
        ensure(model.num_timesteps == 0 and model._n_updates == 0, "no training")
        for a, b in zip(frozen, model.policy.parameters(), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    return {"samples": offset, "updates": model._n_updates, "records": records}


def load_batch(folder, ms, seed, head):
    episodes = []
    rows = []
    for index, (force, start) in enumerate(CASES):
        path = folder / f"p{ms}-{seed}-{index}.npz"
        row = json.loads(path.with_suffix(".json").read_text())
        ensure(
            (row["seed"], row["force_N"], row["start_ms"]) == (seed, force, start),
            "condition",
        )
        with np.load(path) as z:
            ensure(str(z["reason"]) == row["reason"], "outcome")
            d = {
                key: z[key]
                for key in ("states", "actions", "rewards", "metrics", "obs")
            }
        n = row["steps"]
        for key, shape in zip(
            d, [(n + 1, 11), (n, 4), (n,), (n, 4), (n + 1, 1154)], strict=True
        ):
            ensure(d[key].shape == shape and np.isfinite(d[key]).all(), key)
        rng = np.random.default_rng(seed)
        np.testing.assert_array_equal(
            [dip_train.request(head, x, rng) for x in d["states"][:-1]], d["actions"]
        )
        if row["valid"]:
            np.testing.assert_allclose(
                d["rewards"].sum(), row["reward"], rtol=0, atol=1e-10
            )
        count = n - int(not row["valid"])
        obs = d["obs"][: count + 1]
        state = d["states"][: count + 1]
        metrics = d["metrics"][:count]
        np.testing.assert_array_equal(state[:, 1], obs[:, -4])
        np.testing.assert_array_equal(state[:, 6], obs[:, -3])
        np.testing.assert_allclose(state[1:, 2] * 40, metrics[:, 0], rtol=0, atol=1e-5)
        np.testing.assert_allclose(state[1:, 6] * 50, metrics[:, 3], rtol=0, atol=2e-6)
        if index == 0:
            ref = d
        k = start // 10
        ensure(count >= k + 5, "incomplete load")
        for key in ("obs", "states", "actions"):
            np.testing.assert_array_equal(d[key][: k + 1], ref[key][: k + 1])
        q = min(count, len(ref["actions"]))

        def diff(a, b, q=q):
            return np.abs(a[:q].astype(float) - b[:q]).max(axis=1)

        acts = diff(d["actions"], ref["actions"])
        cmd = diff(obs[1:, 709:1147], ref["obs"][1:, 709:1147])
        muscle = diff(obs[1:, 271:709], ref["obs"][1:, 271:709])
        trace = np.column_stack(
            [np.arange(1, count + 1) * 10, metrics, state[1:, 1], state[1:, 9:11]]
        )
        after = k + 4
        result = {
            key: row[key]
            for key in (
                "force_N",
                "start_ms",
                "reason",
                "steps",
                "valid",
                "success",
                "cut",
                "impulse_Ns",
                "work_J",
                "max_step_error_Ns",
                "peak_side_J",
                "reward",
            )
        }
        result.update(
            trace=trace.round(8).tolist(),
            peak_mm=row["peak_mm"],
            prefix_windows=k,
            common_windows=q,
            action_max=float(acts.max()),
            command_max=float(cmd.max()),
            activation_max=float(muscle.max()),
            post_action=float(acts[after + 1]),
            post_command=float(cmd[after]),
            post_activation=float(muscle[after]),
        )
        rows.append(result)
        episodes.append((row, d))
    return episodes, rows


def audit(src, folder, ms, seed):
    from phase_review import validate

    head = weights(src)
    episodes, rows = load_batch(folder, ms, seed, head)
    with np.load(src / "decoder.npz") as p:
        body = dip_train.Dip(dict(p), ms)
    try:
        summary = buffer(body, head, episodes, seed)
    finally:
        body.close()
    out = {
        "seed": seed,
        "ms": ms,
        "columns": [
            "ms",
            "drop_mm",
            "dx_mm",
            "vx_mm_s",
            "lock",
            "bottom",
            "scaled_pitch",
            "scaled_rate",
        ],
        "rows": rows,
        "buffer": summary,
    }
    print(validate(out))
    (folder / f"phase-{ms}-{seed}.json").write_text(
        json.dumps(out, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--ms", type=float, choices=(0.5, 0.25), default=0.5)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    audit(a.src, a.folder, a.ms, a.seed)
