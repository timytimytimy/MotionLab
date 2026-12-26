"""Resume the real 438-channel teacher policy; compare shaping on matched samples."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from squat_course_reward import Curriculum
from squat_transfer import human
from whole_body_ab import JointPolicy, Motion, Trial, sample, update


def reference(stance, source, depth):
    # Teacher input only. Keep stance-specific lower-body motion and use the
    # reconstructed relative motion for the previously stationary coordinates.
    q = stance["qpos"].copy()
    b = source["qpos"]
    if q.shape != b.shape or not np.array_equal(stance["dt"], source["dt"]):
        raise ValueError("timing mismatch")
    stationary = np.where(np.ptp(q[:, 7:], axis=0) < 1e-12)[0] + 7
    q[:, stationary] += b[:, stationary] - b[0, stationary]
    fraction = depth / 0.321
    R = Rotation.from_quat(np.roll(q[:, 3:7], -1, axis=1))
    scaled = Rotation.from_rotvec(fraction * (R * R[0].inv()).as_rotvec()) * R[0]
    q = q[0] + fraction * (q - q[0])
    q[:, 3:7] = np.roll(scaled.as_quat(), 1, axis=1)
    return {"dt": stance["dt"], "qpos": q}


def run(a):
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    out = a.out / a.reward
    out.mkdir(parents=True, exist_ok=False)

    def log(**r):
        r["seconds"] = time.monotonic() - start
        print(json.dumps(r), flush=True)
        with (out / "curve.jsonl").open("a") as f:
            f.write(json.dumps(r) + "\n")

    train = ["280-15", "400-30"]
    held = ["165-0", "520-15"]
    trials = {}
    for name in train + held:
        with np.load(a.bank / f"{name}.npz") as c:
            t = Trial(a.tracker, c)
            t.env.close()
            t.env.enable_contact()
            t.progressive = a.reward == "progress"
            trials[name] = t

    def episode(name, depth, budget=300, noise=None, path=None):
        t = trials[name]
        t.depth = depth
        with np.load(a.bank / f"{name}.npz") as c, np.load(a.data) as src:
            ref = reference(c, src, depth)
        t.goals, _ = human(ref, t.br)
        motion = Motion(t.env.m, ref, ref)
        return sample(p, t, motion, True, noise, budget, a.device, path)

    def policy():
        return JointPolicy(trials[train[0]], True, a.seed).to(a.device)

    p = policy()
    saved = torch.load(a.checkpoint, map_location=a.device, weights_only=True)
    if saved["config"]["arm"] != "B":
        raise ValueError("expected adapted B checkpoint")
    p.load_state_dict(saved["policy"])
    opt = torch.optim.Adam(
        [z for z in p.parameters() if z.requires_grad], lr=1e-5, eps=1e-5
    )
    opt.load_state_dict(saved["optimizer"])
    config = saved["config"]
    if "reward" in config and config["reward"] != a.reward:
        raise ValueError("reward mismatch")
    course = Curriculum(
        level=config.get("level", a.start_level), streak=config.get("streak", 0)
    )

    def evaluate(n):
        rows = []
        for name in held:
            _, r = episode(
                name, course.depth, budget=a.eval_windows, path=out / f"{n}-{name}.npz"
            )
            log(eval=n, stance=name, **r)
            rows.append(r)
        if not a.eval_only:
            course.observe(rows)

    log(
        seed=a.seed,
        reward=a.reward,
        budget=a.budget,
        device=a.device,
        eval_windows=a.eval_windows,
    )
    if a.eval_only:
        evaluate(int(a.checkpoint.stem))
        for t in trials.values():
            t.env.close()
        return
    evaluate(0)
    chunk = 2 * a.rollout
    for n in range(0, a.budget, chunk):
        batches = []
        for j, name in enumerate(train):
            left = a.rollout
            i = 0
            while left:
                noise = np.random.default_rng([a.seed, n, j, i]).standard_normal(
                    (300, 438), dtype=np.float32
                )
                batch, r = episode(name, course.depth, left, noise)
                log(train=n, stance=name, **r)
                batches.append(batch)
                left -= r["n"]
                i += 1
        log(update=n + chunk, **update(p, opt, batches))
        if (n + chunk) % (2 * chunk) == 0 or n + chunk == a.budget:
            path = out / f"{n + chunk}.pt"
            torch.save(
                {
                    "policy": p.state_dict(),
                    "optimizer": opt.state_dict(),
                    "config": {
                        "arm": "B",
                        "reward": a.reward,
                        "seed": a.seed,
                        "level": course.level,
                        "streak": course.streak,
                    },
                },
                path,
            )
            restored = policy()
            restored.load_state_dict(
                torch.load(path, map_location=a.device, weights_only=True)["policy"]
            )
            with torch.no_grad():
                x = batches[0][0][:4]
                torch.testing.assert_close(
                    p(x)[0].mean, restored(x)[0].mean, rtol=0, atol=0
                )
            p.load_state_dict(restored.state_dict())
            evaluate(n + chunk)
    for t in trials.values():
        t.env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("tracker", "bank", "data", "checkpoint", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--reward", choices=["base", "progress"], required=True)
    parser.add_argument("--budget", type=int, default=800)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--eval-windows", type=int, default=300)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--start-level", type=int, choices=range(6), default=1)
    parser.add_argument("--rollout", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if not 1 <= args.eval_windows <= 300 or not 1 <= args.rollout <= 300:
        parser.error("invalid horizon")
    if args.budget <= 0 or args.budget % (2 * args.rollout):
        parser.error("budget must span whole paired rollouts")
    run(args)
