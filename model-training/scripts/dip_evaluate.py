"""Paired frozen evaluations. Deliberate disturbance only, never used for training."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from dip_policy import Dip, episode, write
from stand_residual import ResidualStand


class TorsoPulse:
    """Horizontal torso COM load for 50 ms. Never passed as a policy input."""

    latest_ms = 500

    def __init__(self, force, start_ms):
        if not abs(force) <= 20 or not 0 <= start_ms <= self.latest_ms or start_ms % 10:
            raise ValueError("invalid pulse")
        self.start_ms = start_ms
        self.force = force
        self.impulse = 0.0
        self.work = 0.0

    def apply(self, m, d, k):
        dt = m.opt.timestep
        if (
            not round(self.start_ms / (1000 * dt))
            <= k
            < round((self.start_ms + 50) / (1000 * dt))
        ):
            return None
        load = np.array([float(self.force), 0.0, 0.0])
        tau = np.zeros(m.nv)
        torso = m.body("torso").id
        mj.mj_applyFT(m, d, load, np.zeros(3), d.xipos[torso], torso, tau)
        d.qfrc_applied += tau
        self.impulse += self.force * dt
        self.work += float(tau @ d.qvel) * dt
        return load

    def report(self, knee):
        residual = np.asarray(knee.rows)[:, 5:]
        return {
            "force_N": self.force,
            "impulse_Ns": self.impulse,
            "work_J": self.work,
            "max_step_error_Ns": float(abs(residual).max()),
            "peak_side_J": float(knee.surface.peak),
            "solver_retries": knee.rescues,
        }


class RecoveryPulse(TorsoPulse):
    """Leave at least 600 ms after removal in the 1.5 s dip experiment."""

    latest_ms = 850


class Push(TorsoPulse):
    def __init__(self, force):
        if force not in (-20, 0, 20):
            raise ValueError("paired test only")
        super().__init__(force, 200)


def evaluate(weights, folder, stand=False, ms=0.5):
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    model = PPO.load(weights, device="cpu")
    if stand:
        env = body = ResidualStand(task="stand", ms=ms)
    else:
        with np.load(weights.parent / "decoder.npz") as z:
            env = Dip(dict(z), ms)
        body = env.body

    def predict(obs):
        if body.elapsed == 0:
            body.session.live.knee.test_push = push
        return model.predict(obs, deterministic=True)[0]

    folder.mkdir(parents=True, exist_ok=True)
    try:
        for force in (20, -20, 0):
            push = Push(force)
            key = folder / f"{ms}-{force}"
            if stand:
                obs, _ = body.reset(seed=7)
                stable = []
                while True:
                    obs, _, end, cut, info = body.step(predict(obs))
                    stable.append(info.get("stable", False))
                    if end or cut:
                        break
                row = {
                    "valid": info["valid_transition"],
                    "steps": len(stable),
                    "reason": info["reason"],
                    "stable": sum(stable),
                    "success": bool(
                        cut and info["valid_transition"] and all(stable[-50:])
                    ),
                }
            else:
                trace = Path(str(key) + ".npz")
                row = episode(env, predict, trace)
                source = weights.parent / "actor.npy"
                if source.exists() and body.task == "dip":
                    actor = np.load(source).astype(np.float32)
                    if actor.shape == (4, 2):
                        with np.load(trace) as z:
                            old = actor.T[z["obs"][:-1, -4].astype(int)]
                            row["same_obs_output_rms"] = float(
                                np.sqrt(np.mean((z["actions"] - old) ** 2))
                            )
                            row["paired_steps"] = len(old)
            row.update(push.report(body.session.live.knee))
            if row["valid"] and not np.isclose(push.impulse, force * 0.05):
                raise ValueError("incomplete disturbance")
            write(Path(str(key) + ".json"), row)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--stand", action="store_true")
    parser.add_argument("--ms", type=float, choices=[0.5, 0.25], default=0.5)
    args = parser.parse_args()
    evaluate(args.weights, args.folder, args.stand, args.ms)
