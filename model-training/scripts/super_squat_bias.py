"""Counterfactual scoring and 32-step matched MuJoCo Warp / world-model rollouts, without learning."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from super_squat import TASK
from super_squat_phases import ROLES


def candidates(root, m):
    frames = []
    actions = []
    labels = []
    for name, group in [("A", "controltest"), ("B", "phasetest")]:
        for role in ROLES:
            folder = (
                root / group / ("" if role == "standing" else role) / "model_000064"
            )
            for j, clip in enumerate(m.names):
                depth = int(clip.split("-")[-1])
                with np.load(folder / f"{depth}.npz") as z:
                    frames.append(
                        m.clip_start[j]
                        + (
                            0
                            if role == "standing"
                            else (m.clip_len[j] - 1) // 3 - int(z["period"])
                        )
                    )
                    actions.append(z["u"][:32])
                    labels.append([name, role, depth])
    f = torch.stack(frames)
    if not torch.equal(*f.chunk(2)):
        raise ValueError("unpaired starts")
    u = torch.tensor(np.stack(actions, axis=1), dtype=torch.float32)
    if u.shape != (32, len(f), 354) or not ((u >= 0) & (u <= 1)).all():
        raise ValueError("action data")
    return f, u, labels


def state(cmd):
    return tuple(x.clone() for x in cmd.read_state())


def score(r, S, f, u, prev):
    return r._reward_term(S, f, u, prev)[0] / r.max_step_reward


def probes(r):
    m = r.motion
    if not (m.clip_len == 3 * 261 + 1).all():
        raise ValueError("expected the six 261-step squat references")
    f = (m.clip_start[:, None] + torch.arange(261)).flatten()
    u = torch.zeros((len(f), 354))
    ref = m.ref_state(f)

    def values(body):
        v = score(r, body + (u, torch.full_like(u[:, :4], 175.0)), f, u, u).reshape(
            -1, 261
        )
        return [
            [round(x.item(), 6), round(y.item(), 6)]
            for x, y in zip(v.mean(1), v[:, 92], strict=True)
        ]

    s = m.ref_state(m.clip_start.repeat_interleave(261))
    static = tuple(
        x if j in (0, 1, 4) else torch.zeros_like(x) for j, x in enumerate(s)
    )
    return {
        "reference": values(ref),
        "held_standing": values(static),
        "shift_100mm": values((ref[0] + torch.tensor([0.1, 0.0, 0.0]), *ref[1:])),
    }


@torch.no_grad()
def audit(root, out, task_weights=None):
    from muscle_supermimic.tasks.tracking.scripts.evaluate import build

    torch.set_num_threads(1)
    torch.manual_seed(7)
    if task_weights is None:
        env, r = build(TASK, str((root / "set4/train.txt").resolve()), "cpu", copies=10)
    else:
        from types import SimpleNamespace

        from super_squat import build as build_training

        r = build_training(
            SimpleNamespace(
                clips=root / "set4/train.txt",
                out=out,
                weights=task_weights,
                envs=60,
                seed=7,
                device="cpu",
                reward="task",
                horizon=32,
                warmup=16,
                batch=24,
                wm_batches=3,
                lr=2e-5,
                log_every=4,
                save_every=16,
                pi_scale=0.25,
            )
        )
        env = r.env
    try:
        cmd = r.cmd
        f, u, labels = candidates(root, r.motion)
        print("reward", [(fn.__name__, w) for fn, w, p in r.reward_terms])
        print("probes", probes(r))
        cmd.cfg.sampling_mode = "fixed"
        cmd.fixed_frames = f.clone()
        env.reset()
        if not torch.equal(cmd.f, f):
            raise ValueError("reset")
        initial = state(cmd)
        for x in initial[:-1]:
            torch.testing.assert_close(*x.chunk(2), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(*initial[-1].chunk(2), atol=0.02, rtol=0)
        if env.unwrapped.cfg.auto_reset:
            raise ValueError("must preserve terminal state")
        ended = torch.full_like(f, 33)
        actual = []
        reward = []
        last = torch.zeros_like(u[0])
        for i, a in enumerate(u, 1):
            _, rew, done, _ = env.step(a)
            keep = ended > i
            ended[done.bool().reshape(-1) & keep] = i
            real = state(cmd)
            actual.append(real)
            v = score(r, real, f + i, a, last)
            torch.testing.assert_close(
                v[keep], rew.reshape(-1)[keep] / r.max_step_reward, rtol=1e-4, atol=1e-5
            )
            reward.append(v * keep)
            # Upstream requires manual resets. Exclude these worlds from all subsequent comparisons.
            if done.any():
                env.unwrapped.reset(env_ids=done.reshape(-1).nonzero().flatten())
            last = a
        print("physics validated")
        out.mkdir(exist_ok=True)
        (out / "probes.json").write_text(json.dumps(probes(r), indent=2))
        with (out / "horizon.csv").open("w") as file:
            w = csv.writer(file, lineterminator="\n")
            w.writerow(
                [
                    "wm",
                    "policy",
                    "phase",
                    "depth",
                    "ms",
                    "terminal_step_or_33",
                    "site_mm",
                    "touch_mae_N",
                    "true_reward",
                    "model_reward",
                    "true_z_mm",
                    "model_z_mm",
                    "true_toe_mm",
                    "model_toe_mm",
                ]
            )

            def xyz(s):
                return cmd.kin.forward(*s[:6])[0]

            start = xyz(initial)

            def toe(p):
                return 1000 * (p[:, [12, 16], :2] - start[:, [12, 16], :2]).norm(
                    dim=-1
                ).amax(-1)

            for checkpoint in ["control", "phases"]:
                ck = torch.load(
                    root / checkpoint / "model_000064.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                r.wm.load_state_dict(ck["wm"])
                pred = initial
                last = torch.zeros_like(u[0])
                scores = []
                survival = torch.ones_like(f, dtype=torch.float32)
                for i, (a, target) in enumerate(zip(u, actual, strict=True), 1):
                    act, _ = r.muscle.step(pred[6], a)
                    body, touch = r.wm.step(pred, pred[6], act)
                    pred = body + (act, r.wm.touch(touch))
                    benefit, fail = r._reward_term(pred, f + i, a, last)
                    scores.append(benefit * survival / r.max_step_reward)
                    survival = survival * (1 - fail)
                    last = a
                    if i not in (1, 8, 16, 32):
                        continue
                    x, y = xyz(target), xyz(pred)
                    stats = torch.stack(
                        [
                            (x - y).norm(dim=-1).mean(-1) * 1000,
                            (pred[7] - target[7]).abs().mean(-1),
                            torch.stack(reward[:i]).mean(0),
                            torch.stack(scores).mean(0),
                            1000 * (initial[0][:, 2] - target[0][:, 2]),
                            1000 * (initial[0][:, 2] - pred[0][:, 2]),
                            toe(x),
                            toe(y),
                        ],
                        dim=1,
                    )
                    if not torch.isfinite(stats).all():
                        raise ValueError("nonfinite")
                    print(checkpoint, i, "valid endpoints", int((ended >= i).sum()))
                    for tag, values, end in zip(
                        labels, stats.tolist(), ended.tolist(), strict=True
                    ):
                        if end < i:
                            for j in (0, 1, 4, 6):
                                values[j] = ""
                        w.writerow(
                            [checkpoint, *tag, 10 * i, end if end <= i else 33, *values]
                        )
    finally:
        env.close()


def summarize(out):
    with (out / "horizon.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (out / "summary.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "wm",
                "ms",
                "endpoints",
                "site_mm",
                "touch_mae_N",
                "true_reward",
                "model_reward",
                "reward_mae",
                "correct_pairs",
                "pairs",
                "correct_gap_ge_0.02",
                "pairs_gap_ge_0.02",
            ]
        )
        for model in ("control", "phases"):
            for ms in (10, 80, 160, 320):
                data = [r for r in rows if r["wm"] == model and int(r["ms"]) == ms]
                tags = [(r["policy"], r["phase"], r["depth"]) for r in data]
                if (
                    len(tags) != 60
                    or len(set(tags)) != 60
                    or any(
                        a[0] != "A" or b[0] != "B" or a[1:] != b[1:]
                        for a, b in zip(tags[:30], tags[30:], strict=True)
                    )
                ):
                    raise ValueError("expected 30 matched A/B pairs")
                x, y, real, pred = (
                    np.array([float(r[k] or "nan") for r in data])
                    for k in ("site_mm", "touch_mae_N", "true_reward", "model_reward")
                )
                gap = real[:30] - real[30:]
                correct = gap * (pred[:30] - pred[30:]) > 0
                large = abs(gap) >= 0.02
                w.writerow(
                    [
                        model,
                        ms,
                        np.isfinite(x).sum(),
                        *np.round(
                            [
                                np.nanmean(x),
                                np.nanmean(y),
                                real.mean(),
                                pred.mean(),
                                abs(real - pred).mean(),
                            ],
                            5,
                        ),
                        correct.sum(),
                        len(correct),
                        correct[large].sum(),
                        large.sum(),
                    ]
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--task-weights",
        type=Path,
        help="Score identical candidates with the task reward using the original KIT initialization.",
    )
    a = parser.parse_args()
    audit(a.root, a.out, a.task_weights)
    summarize(a.out)
