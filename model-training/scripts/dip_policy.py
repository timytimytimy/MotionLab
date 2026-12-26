"""Short muscle-only dip trials. Identification, episodic search and direct SB3 PPO."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gymnasium as gym
import numpy as np
from muscle_qp import allocate
from rib_backward import DiscreteTrial
from stand_regulate import Recruitment


def identify(body, layout, folder):
    """Identify two shared coefficients from interior channels of the standing QP."""
    A = layout.A
    with np.load(folder / "feedback-0.5-discrete.npz") as z:
        obs = z["obs"][:-1]
        du = z["commands"]
    q0 = obs[0, layout.position].astype(float)
    x = (obs[:, layout.position].astype(float) - q0) / layout.span
    v = obs[:, np.array(layout.speed) + 136].astype(float) / layout.span
    u = du + body.bias
    y = (du @ A.T) @ A + 0.01 * du
    use = (u > 0.01) & (u < 0.99)
    w, _, rank, _ = np.linalg.lstsq(
        np.column_stack([(x @ A)[use], (v @ A)[use]]), y[use], rcond=None
    )
    if rank != 2:
        raise ValueError("standing data rank")
    with np.load(folder / "dip-0.5-discrete.npz") as z:
        np.testing.assert_array_equal(z["obs"][0, :-5], obs[0, :-5])
        q = (z["obs"][:, layout.position] - q0) / layout.span
    names = body.session.cache["reset"][1].names
    idx = [
        [
            names.index(n + "_" + side)
            for n in ["hip_flexion", "knee_angle", "ankle_angle"]
        ]
        for side in "rl"
    ]
    # Unordered samples, no phase, cadence, or replay of a trajectory.
    _, _, B = np.linalg.svd(q[:, idx].mean(1), full_matrices=False)
    B = B * np.sign(B[:, 1:2])
    mat = np.zeros((2, len(layout.span)))
    for k in idx:
        mat[:, k] = B[:2]
    return {"q0": q0, "w": w, "basis": mat, "names": np.asarray(body.session.names)}


def progress(drop, bottom, lock, goal):
    # Bounded telescoping progress. Do not pay a survival bonus for standing still.
    if not bottom:
        return float(np.clip(drop / goal, 0, 1))
    return 2.0 + max(0.0, 1 - abs(drop) / goal) + lock / 50


def drift_risk(dx, vx):
    """Bounded proxy for sagittal drift over the next quarter second."""
    x = (dx + 0.25 * vx) / 0.06
    return x * x / (1 + x * x)


def balance_reward(mode, terms, stable, risk, previous):
    # No payment for waiting at the reset state. Recovered windows keep their credit.
    balance = (
        (terms["balance"] - 0.25) + (terms["feet"] - 0.2) + (terms["torso"] - 0.15)
    )
    reward = 0.02 * stable + 0.08 * balance
    if mode == "C":
        reward += 0.5 * (previous - risk) - 0.04 * risk
    return reward


class Dip(gym.Env):
    """Muscle coordinates and two shared proprioceptive weights."""

    scale = np.array([2.0, 0.1])

    def __init__(self, prior, ms=0.5, *, task=None, horizon=None, reward_mode="A"):
        if reward_mode not in ("A", "B", "C"):
            raise ValueError("reward mode")
        self.reward_mode = reward_mode
        metadata = {} if isinstance(prior, Path) else prior
        task = task or str(metadata.get("task", "dip"))
        if task not in ("dip", "bridge", "shallow"):
            raise ValueError("expected a depth task")
        if horizon is None:
            horizon = int(metadata.get("horizon", 150))
        self.body = DiscreteTrial(task=task, posture="girdle", horizon=horizon, ms=ms)
        self.prior = prior
        self.dim = len(metadata["basis"]) if "basis" in metadata else 2
        self.action_space = gym.spaces.Box(-1.0, 1.0, (self.dim + 2,), np.float32)
        self.layout = str(metadata.get("observation_layout", "original"))
        if self.layout not in ("original", "balance-v1"):
            raise ValueError("unknown observation layout")
        self.observation_space = gym.spaces.Box(
            -np.inf,
            np.inf,
            (7 + self.dim + 2 * (self.layout == "balance-v1"),),
            np.float32,
        )

    def features(self):
        b = self.body
        feet = np.mean(
            [b.fk.body(n + "_" + s).xpos for s in "rl" for n in ("calcn", "toes")],
            axis=0,
        )
        self.dx = b.com[0] - feet[0]
        self.drop = b.z0 - b.com[2]
        old = np.array(
            [
                1 - int(b.bottom),
                int(b.bottom),
                self.drop / b.goal,
                b.vcom[2],
                self.dx / 0.1,
                b.vcom[0],
                b.lock / 50,
                *self.act,
            ],
            np.float32,
        )

        if self.layout == "original":
            return old
        from recovery_inputs import encode, torso

        if b.elapsed == 0:
            self.center = self.dx
            self.upright = b.fk.body("torso").xmat.reshape(3, 3).copy()
        return encode(
            old,
            b.goal,
            b.z0,
            -b.m.opt.gravity[2],
            self.center,
            *torso(b.m, b.fk, self.upright),
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options:
            raise ValueError("start a fresh development episode")
        self.raw, info = self.body.reset(seed=seed)
        self.h = Recruitment(self.body)
        if isinstance(self.prior, Path):
            self.prior = identify(self.body, self.h, self.prior)
        np.testing.assert_array_equal(self.prior["names"], self.body.session.names)
        np.testing.assert_array_equal(self.prior["q0"], self.raw[self.h.position])
        self.act = np.zeros(self.dim)
        self.value = 0.0
        obs = self.features()
        self.risk = drift_risk(self.dx, self.body.vcom[0])
        return obs, info

    def distribute(self, y):
        b, h = self.body, self.h
        return allocate(h.A, h.A @ b.bias + y, b.bias) - b.bias

    def step(self, action):
        a = np.asarray(action, float)
        if a.shape != self.action_space.shape or not np.all(abs(a) <= 1):
            raise ValueError("policy input")
        b, h = self.body, self.h
        previous_act = self.act.copy()
        self.act += (a[:-2] - self.act) / 20
        w = a[-2:] * self.scale
        x = (b.fk.qpos[h.position] - self.prior["q0"]) / h.span
        v = b.fk.qvel[h.speed] / h.span
        y = w[0] * x + w[1] * v + self.act @ self.prior["basis"]
        command = self.distribute(y)
        start = len(b.session.live.knee.rescues)
        self.raw, old, end, limit, info = b.step(command)
        info["solver_retries"] = b.session.live.knee.rescues[start:]
        if "failure" in info:
            self.act = previous_act
        obs = self.features()
        info["legacy_reward"] = old
        if not info["valid_transition"]:
            return obs, -5.0, end, limit, info
        value = progress(
            self.drop, b.bottom, b.lock if self.reward_mode == "A" else 0, b.goal
        )
        terms = info.pop("terms")
        reward = (
            value
            - self.value
            + 3 * info["success"]
            - 3 * (info["reason"] == "fall")
            + terms["effort"]
            + terms["smooth"]
        )
        if self.reward_mode != "A":
            risk = drift_risk(self.dx, b.vcom[0])
            reward += balance_reward(
                self.reward_mode, terms, b.lock > 0, risk, self.risk
            )
            self.risk = risk
        self.value = value
        return obs, float(reward), end, limit, info

    def close(self):
        self.body.close()


def episode(env, predict, path=None):
    obs, _ = env.reset(seed=7)
    states = [env.raw]
    actions = []
    metrics = []
    total = old = 0.0
    b = env.body
    while True:
        a = predict(obs)
        obs, r, end, cut, info = env.step(a)
        states.append(env.raw)
        actions.append(a)
        total += r
        old += info["legacy_reward"]
        metrics.append(
            [
                env.drop * 1000,
                env.dx * 1000,
                b.vcom[0] * 1000,
                np.degrees(b.fk.joint("knee_angle_r").qpos[0]),
                int(b.bottom),
                b.lock,
                info.get("support_N", 0),
                info.get("slip_m", 0) * 1000,
                info.get("momentum_error_Ns", 0),
                info.get("contact_balance_J", 0),
            ]
        )
        if end or cut:
            break
    x = np.asarray(metrics)
    if path:
        np.savez_compressed(
            path,
            obs=states,
            actions=actions,
            metrics=x,
            names=b.session.names,
            reason=info["reason"],
            valid_transition=info["valid_transition"],
            rejected_step=info.get("failure", {}).get("rejected_step", -1),
        )
    return {
        **(
            {"completed_windows": b.elapsed, "failure": info["failure"]}
            if "failure" in info
            else {}
        ),
        "reason": info["reason"],
        "valid": info["valid_transition"],
        "steps": len(actions),
        "success": info["success"],
        "return_new": total,
        "return_old": old,
        "peak_mm": x[:, 0].max(),
        "final_mm": x[-1, 0],
        "dx_mm": x[-1, 1],
        "vx_mm_s": x[-1, 2],
        "bottom": bool(b.bottom),
        "lock_max": int(x[:, 5].max()),
        "slip_mm": x[:, 7].max(),
        "impulse_error_Ns": abs(x[:, 8]).max(),
        "contact_max_J": x[:, 9].max(),
    }


def initial(theta, prior):
    return np.vstack(
        [
            np.asarray(theta).reshape(2, 2).T,
            np.tile((prior["w"] / Dip.scale)[:, None], (1, 2)),
        ]
    )


def write(path, data):
    print(path.name, data, flush=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def train(folder, matrix, prior, seed=7):
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    e = Dip(prior)
    try:
        model = PPO(
            "MlpPolicy",
            e,
            n_steps=150,
            batch_size=50,
            n_epochs=1,
            seed=seed,
            device="cpu",
            learning_rate=0.0001,
            policy_kwargs={"net_arch": {"pi": [], "vf": [32]}, "log_std_init": -5.0},
        )
        head = model.policy.action_net
        with torch.no_grad():
            head.weight.zero_()
            head.bias.zero_()
            head.weight[:, : matrix.shape[1]].copy_(torch.tensor(matrix))
        start = head.weight.detach().clone()
        model.save(folder / "initial")
        report = episode(
            e, lambda o: model.predict(o, deterministic=True)[0], folder / "before.npz"
        )
        write(folder / "before.json", report)
        if not report["success"]:
            raise RuntimeError("warm start failed")
        batches = []
        samples = []
        retries = []

        def guard(locals_, globals_):
            info = locals_["infos"][0]
            retries.extend(info["solver_retries"])
            samples.append(locals_["clipped_actions"][0].copy())
            if not info["valid_transition"]:
                np.savez_compressed(
                    folder / "rejected.npz", actions=samples, reason=info["reason"]
                )
                raise RuntimeError(info["reason"])
            if model.num_timesteps % model.n_steps == 0:
                np.savez_compressed(
                    folder / f"batch-{model.num_timesteps}.npz", actions=samples
                )
                samples.clear()
            if info["reason"] != "running":
                batches.append([int(model.num_timesteps), info["reason"]])
            return True

        model.learn(total_timesteps=300, callback=guard)
        delta = float((head.weight.detach() - start).abs().max())
        if delta == 0 or not torch.isfinite(head.weight).all():
            raise RuntimeError("actor update")
        model.save(folder / "policy")
        loaded = PPO.load(folder / "policy", device="cpu")
        for name, value in model.policy.state_dict().items():
            if not torch.isfinite(value).all() or not torch.equal(
                value, loaded.policy.state_dict()[name]
            ):
                raise RuntimeError("policy reload")
        write(
            folder / "training.json",
            {
                "seed": seed,
                "steps": model.num_timesteps,
                "completed": batches,
                "head_change": delta,
                "solver_retries": retries,
                "updates": model._n_updates,
            },
        )
    finally:
        e.close()


def evaluate(folder, ms):
    from stable_baselines3 import PPO

    with np.load(folder / "decoder.npz") as z:
        e = Dip(dict(z), ms)
    try:
        model = PPO.load(folder / "policy", device="cpu")
        out = episode(
            e,
            lambda o: model.predict(o, deterministic=True)[0],
            folder / f"after-{ms}.npz",
        )
        write(folder / f"after-{ms}.json", out)
    finally:
        e.close()


def audit_one(pair):
    """Replay historical commands only for diagnosis. Never used for online decisions."""
    folder, mode = pair
    from stand_residual import ResidualStand, odds

    with np.load(folder / "dip-0.5-discrete.npz") as z:
        commands = z["commands"]
    with np.load(folder / "dip-train/after.npz") as z:
        old = z["actions"]
    with np.load(folder / "dip-train/batch-0.npz") as z:
        amp = z["metrics"][:, 2]
    e = ResidualStand(task="dip")
    try:
        e.reset(seed=7)
        rows = []
        total = 0.0
        for i, command in enumerate(commands):
            neutral = e.bias + e.control.action(e.fk)
            target = e.bias + command
            a = old[i]
            if mode in ("inverse", "matched"):
                if mode == "matched":
                    diff = target - neutral
                    target = neutral + diff * min(
                        1.0, amp[i] / max(1e-15, np.sqrt(np.mean(diff**2)))
                    )
                v = target * (1 - neutral)
                w = (1 - target) * neutral
                a = np.divide(
                    v - w,
                    v + w,
                    out=target - neutral,
                    where=(neutral != 1) & (neutral != 0),
                )
                np.testing.assert_allclose(odds(neutral, a), target, atol=1e-6)
            elif mode == "same":
                a = command
            if mode == "without":
                _, r, end, cut, info = DiscreteTrial.step(e, odds(e.bias, a) - e.bias)
            else:
                _, r, end, cut, info = e.step(a)
            total += r
            rows.append(
                [
                    1000 * (e.z0 - e.com[2]),
                    np.sqrt(np.mean(a**2)),
                    sum(abs(a) > 0.9),
                    np.sqrt(np.mean((e.last - neutral) ** 2)),
                    np.linalg.norm(e.last - target),
                ]
            )
            if end or cut:
                break
        x = np.asarray(rows)
        return {
            "mode": mode,
            "reason": info["reason"],
            "steps": len(x),
            "peak_mm": x[:, 0].max(),
            "reward": total,
            "first60_or_less": x[:60, 1:].mean(0).tolist(),
        }
    finally:
        e.close()


def score(row):
    if not row["valid"]:
        return None
    return (
        min(1, round(row["peak_mm"], 2) / 40)
        + int(row["bottom"])
        + row["lock_max"] / 50
        + 3 * row["success"]
        - abs(round(row["dx_mm"], 2) + 40) / 400
        - abs(round(row["vx_mm_s"], 1)) / 1000
        - int(row["bottom"]) * min(1, abs(round(row["final_mm"], 2)) / 40)
    )


def candidate(args):
    prior, theta, ms, single = args
    e = Dip(prior, ms)
    try:
        matrix = initial(theta, prior)
        if single:
            matrix = matrix.astype(np.float32)
        row = episode(e, lambda o: matrix @ o[:2])
        return dict(**row, score=score(row), ms=ms)
    except ValueError as ex:
        if "iteration is not making good progress" not in str(ex):
            raise
        return {"valid": False, "reason": "solver convergence", "score": None, "ms": ms}
    finally:
        e.close()


def search(prior, folder, workers):
    rng = np.random.default_rng(7)
    mean = np.array([0.34, 0.0, 0.0, 0.0])
    sd = np.array([0.06, 0.085, 0.04, 0.03])
    history = []
    with ProcessPoolExecutor(workers) as pool:
        for it in range(2):
            batch = mean + rng.normal(size=(6, 4)) * sd
            results = pool.map(candidate, [(prior, p, 0.5, False) for p in batch])
            for p, row in zip(batch, results):
                history.append(dict(theta=p.tolist(), **row))
            write(folder / "search.json", history)
            valid = [r for r in history if r["score"] is not None]
            elite = sorted(valid, key=lambda r: r["score"])[-3:]
            if len(elite) < 2:
                raise RuntimeError("insufficient valid episodes")
            params = np.array([r["theta"] for r in elite])
            mean = params.mean(0)
            sd = np.sqrt(0.5 * sd**2 + 0.5 * params.var(0))
            if elite[-1]["success"]:
                return params[-1]
    raise RuntimeError("no successful candidate")


def replay(folder, ms):
    """Validate a complete physical replay separately from the SB3 checkpoint."""
    with np.load(folder / "decoder.npz") as z:
        e = Dip(dict(z), ms)
    try:
        with np.load(folder / f"after-{ms}.npz") as record:
            actions = record["actions"]
            e.reset(seed=7)
            np.testing.assert_array_equal(record["names"], e.body.session.names)
            if len(actions) == 0 or len(record["obs"]) != len(actions) + 1:
                raise ValueError("incomplete episode")
            np.testing.assert_array_equal(e.raw, record["obs"][0])
            for i, a in enumerate(actions):
                _, _, end, cut, info = e.step(a)
                np.testing.assert_array_equal(e.raw, record["obs"][i + 1])
                if not info["valid_transition"] or (end or cut) != (
                    i + 1 == len(actions)
                ):
                    raise RuntimeError("replay termination")
            if not info["success"] or info["reason"] != str(record["reason"]):
                raise RuntimeError("recovery failed")
            write(
                folder / f"replay-{ms}.json",
                {
                    "exact_observations": len(actions) + 1,
                    "reason": info["reason"],
                    "max_side_error_J": float(e.body.surface.peak),
                    "min_elbow_deg": {
                        s: float(
                            np.degrees(
                                record["obs"][
                                    :, e.body.m.joint("elbow_flex_" + s).qposadr[0]
                                ].min()
                            )
                        )
                        for s in "rl"
                    },
                },
            )
    finally:
        e.close()


def cross_check(args):
    prior, M = args
    rows = []
    for ms in (0.25, 0.5):
        e = Dip(prior, ms)
        try:
            row = episode(e, lambda obs: M @ obs[:2])
            rows.append(dict(ms=ms, **row))
            if not row["success"]:
                break
        finally:
            e.close()
    return rows


def select(folder, prior, matrix, workers):
    """Parameter-space exploration of the two shared feedback weights."""
    batch = np.repeat(matrix[None], 6, axis=0)
    batch[:, 2:] += np.random.default_rng(9).normal(size=(6, 2, 1)) * 0.025
    batch = batch.astype(np.float32)
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(cross_check, [(prior, m) for m in batch]))
    write(folder / "cross.json", results)
    success = [
        i
        for i, rows in enumerate(results)
        if len(rows) == 2 and all(r["success"] for r in rows)
    ]
    if not success:
        raise RuntimeError("no common policy")
    return batch[max(success, key=lambda i: min(score(r) for r in results[i]))]


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=["audit", "search", "train", "evaluate", "replay", "cross", "ablate"],
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument("--data", type=Path, help="private standing and dip traces")
    parser.add_argument("--ms", type=float, choices=[0.5, 0.25], default=0.5)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=3)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    folder = args.folder
    if args.mode in ("audit", "search") and not args.data:
        parser.error("--data is required")
    if args.mode == "audit":
        folder.mkdir(exist_ok=True, parents=True)
        with ProcessPoolExecutor(args.workers) as pool:
            write(
                folder / "audit.json",
                list(
                    pool.map(
                        audit_one,
                        [
                            (args.data, m)
                            for m in ("inverse", "same", "matched", "without", "old")
                        ],
                    )
                ),
            )
    elif args.mode == "search":
        folder.mkdir(exist_ok=False, parents=True)
        e = Dip(args.data)
        try:
            e.reset(seed=7)
            prior = e.prior
            np.savez(folder / "decoder.npz", **prior)
        finally:
            e.close()
        theta = search(prior, folder, args.workers)
        np.save(folder / "actor.npy", initial(theta, prior))
    elif args.mode == "evaluate":
        evaluate(folder, args.ms)
    elif args.mode == "replay":
        replay(folder, args.ms)
    else:
        with np.load(folder / "decoder.npz") as z:
            prior = dict(z)
        matrix = np.load(folder / "actor.npy")
        if args.mode == "cross":
            choice = select(folder, prior, matrix, args.workers)
            sub = folder / "cross"
            sub.mkdir()
            np.save(sub / "actor.npy", choice)
            np.savez(sub / "decoder.npz", **prior)
        elif args.mode == "ablate":
            x = matrix[:2].T.copy()
            hold = x.copy()
            hold[1] = x[0]
            samples = {
                "neutral": np.zeros_like(x),
                "prior": [[0.34, 0], [0, 0]],
                "one": x * [1, 0],
                "hold": hold,
            }
            with ProcessPoolExecutor(args.workers) as pool:
                rows = list(
                    pool.map(
                        candidate, [(prior, t, 0.5, True) for t in samples.values()]
                    )
                )
            write(folder / "ablation.json", dict(zip(samples, rows)))
        else:
            if (folder / "initial.zip").exists():
                raise FileExistsError("use a fresh run directory")
            train(folder, matrix, prior, args.seed)


if __name__ == "__main__":
    run()
