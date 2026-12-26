"""Reference-assisted PPO on separate native stance environments, 100 Hz."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from dip_dynamics import direct
from dip_train import update
from gymnasium.spaces import Box
from squat_tracking import Tracker
from squat_transfer import human, open_body, read
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure


def outcome(info, cut):
    if info["valid_transition"]:
        return True, cut
    # Reject mixed failures; range events use the last valid state and no bootstrap.
    return str(info["reason"]).startswith("joint_range "), False


class Trial:
    def __init__(self, checkpoint, clip, ms=0.5):
        self.env, self.br, pi = open_body(stance=clip["qpos"][0], ms=ms)
        self.model = Tracker(pi, self.br.actor)
        self.model.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
        self.model.eval()
        self.goals, _ = human(clip, self.br)
        self.depth = 0.321

    @torch.no_grad()
    def episode(self, agent, explore):
        e = self.env
        e.reset(seed=7)
        e.goal = self.depth
        k = e.session.live.knee
        k.native_newton = True
        k.acceleration_solver = direct
        e.session.live.drive.base.vectorized = True
        teacher = self.model.relative(e, self.br, self.goals)
        states, actions, rewards = [], [], []
        trace = []
        for t in range(e.horizon):
            x, h, s = read(e, self.br)
            g = self.goals[min(t, len(self.goals) - 1)][None]
            prior = teacher(x, g, h, s)
            features = torch.cat(
                [self.model.pi.obs_norm(x), self.model.pi.goal_norm(g), h, s, prior], 1
            )
            state = features[0].numpy()
            sample = agent.predict(state, deterministic=not explore)[0]
            # Each policy component can traverse the full excitation interval.
            u = np.clip(prior[0].numpy().astype(float) + sample, 0, 1)
            _, reward, end, cut, info = e.step(u - e.bias)
            valid, bootstrap = outcome(info, cut)
            if not valid or bootstrap:
                # On mixed failures / timeout the next observation may be
                # unavailable. Bootstrap only from the last verified boundary.
                if not actions:
                    return {"valid": False, "reason": info["reason"], "steps": 0}, None
                break
            states.append(state)
            actions.append(sample)
            if info["valid_transition"]:
                trace.append(float((e.z0 - e.com[2]) * 1000))
            rewards.append(reward)
            if end or cut:
                break
        if not (end or cut):
            raise RuntimeError("incomplete rollout")
        states.append(state)
        return {
            "valid": True,
            "steps": len(actions),
            "cut": bool(bootstrap or not valid),
            "reason": info["reason"],
            "peak_mm": max([0] + trace),
            "valid_windows": len(trace),
        }, {
            "states": np.array(states),
            "actions": np.array(actions),
            "rewards": np.array(rewards, np.float32),
        }


@torch.no_grad()
def gaussian(policy, obs):
    d = policy.get_distribution(obs).distribution
    return torch.distributions.Normal(d.loc.clone(), d.scale.clone())


@torch.no_grad()
def accept_step(policy, obs, old, params, limit):
    """Backtrack actor parameters only, preserving the separately fitted critic."""
    if limit < 0:
        raise ValueError("negative KL budget")
    direction = {
        k: p.detach().clone() - params[k]
        for k, p in policy.named_parameters()
        if k in params
    }
    for i in range(26):
        fraction = 2.0 ** (-i) if i < 25 else 0.0
        for k, p in policy.named_parameters():
            if k in params:
                p.copy_(params[k] + fraction * direction[k])
        new = gaussian(policy, obs)
        kl = torch.distributions.kl_divergence(old, new).sum(-1).mean().item()
        if i == 0:
            proposed = kl
        if np.isfinite(kl) and (not limit or kl <= limit):
            return {"proposed_kl": proposed, "accepted_kl": kl, "fraction": fraction}
    raise RuntimeError("invalid policy step")


def actor_copy(policy):
    return {
        k: p.detach().clone()
        for k, p in policy.named_parameters()
        if k.startswith(("mlp_extractor.policy_net.", "action_net.", "log_std"))
    }


def run(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    meta = json.loads((a.checkpoint.parent / "results.json").read_text())
    if not meta["relative"]:
        raise ValueError("relative teacher required")
    if len({p.resolve() for p in a.clips}) != len(a.clips) or len(a.clips) < 3:
        raise ValueError(
            "two or more training stances plus a separate evaluation stance"
        )
    a.out.mkdir(parents=True, exist_ok=False)
    pool = []
    try:
        for path in a.clips:
            with np.load(path) as clip:
                pool.append(Trial(a.checkpoint, clip))
        env = pool[0].env
        env.observation_space = Box(
            -np.inf, np.inf, (2141 + 277 + 204 + 64 + 438,), np.float32
        )
        env.action_space = Box(-1e10, 1e10, (438,), np.float32)
        policy = PPO(
            "MlpPolicy",
            env,
            learning_rate=1e-5,
            n_steps=64,
            batch_size=32,
            n_epochs=2,
            seed=a.seed,
            device=a.device,
            policy_kwargs={"log_std_init": -7.0, "net_arch": [128, 128]},
        )
        policy.set_logger(configure(folder=str(a.out), format_strings=[]))
        with torch.no_grad():
            policy.policy.action_net.weight.zero_()
            policy.policy.action_net.bias.zero_()

        def log(entry):
            print(entry, flush=True)
            with (a.out / "episodes.jsonl").open("a") as f:
                f.write(json.dumps(entry) + "\n")

        log({"test": a.clips[-1].stem, "before": pool[-1].episode(policy, False)[0]})
        rng = np.random.default_rng(a.seed)
        for i in range(a.rounds):
            samples = []
            for j in rng.permutation(len(pool) - 1):
                item = pool[j].episode(policy, True)
                log({"batch": i, "train": a.clips[j].stem, **item[0]})
                samples.append(item)
            x = torch.as_tensor(
                np.concatenate([d["states"][:-1] for r, d in samples if r["valid"]]),
                device=a.device,
            )
            old = gaussian(policy.policy, x)
            params = actor_copy(policy.policy)
            n = update(policy, samples)
            change = accept_step(policy.policy, x, old, params, a.kl)
            log({"batch": i, **change})
            file = a.out / f"round-{i}.zip"
            policy.save(file)
            loaded = PPO.load(file, device=a.device)
            for key, value in policy.policy.state_dict().items():
                torch.testing.assert_close(
                    value, loaded.policy.state_dict()[key], atol=0, rtol=0
                )
            log({"batch": i, "used": n, "after": pool[-1].episode(loaded, False)[0]})
    finally:
        for trial in pool:
            trial.env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("clips", type=Path, nargs="+")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", default="cpu")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument(
        "--kl",
        type=float,
        default=0.02,
        help="joint mean KL per decision, zero for unguarded control",
    )
    run(p.parse_args())
