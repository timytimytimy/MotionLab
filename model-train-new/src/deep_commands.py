"""Train one state encoder and one depth-conditioned muscle policy on verified squats.

The training set uses a common demonstrated cadence. That alignment is used for
supervision only. At inference the hidden state is estimated from the current body
and the scalar depth command, without a trajectory, a counter or an expert selector.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from deep_audit import check, write_csv
from deep_evaluate import motor_noise
from deep_feedback import (
    ResponsiveMotor,
    features,
    fit_context,
    forecast_fit,
    local_policy,
    simulate,
)
from demonstrations import stand_state
from physics import mj, model


def align(axes, gain, anchor):
    """Match signs and changes of basis; keep the learned physical derivative."""
    a, _, b = np.linalg.svd(axes.transpose(0, 2, 1) @ anchor, full_matrices=False)
    rotation = a @ b
    fitted = rotation.transpose(0, 2, 1) @ gain
    k = rotation.shape[-1]
    fitted[:, :, -k:] = fitted[:, :, -k:] @ rotation
    return axes @ rotation, fitted


class CommandMotor(ResponsiveMotor):
    def __init__(self, prediction, span, **kwargs):
        super().__init__(**kwargs)
        self.prediction = nn.Parameter(torch.as_tensor(prediction))
        self.register_buffer("span", torch.as_tensor(span))

    def forward(self, state, goal, correct=True):
        return self.advance(state, goal, None, correct)[0]

    def advance(self, state, goal, memory, correct=True):
        z = (state[..., self.indices].to(self.center) - self.center) / self.scale
        requested = torch.as_tensor(goal, dtype=z.dtype, device=z.device)
        c = (
            ((requested - self.span[0]) / self.span[1])
            .expand(z.shape[:-1])
            .unsqueeze(-1)
        )
        body_only = self.projection.shape[0] == len(self.center)
        if memory is not None and self.forecast.shape[0] == 2 * memory.shape[-1]:
            memory = torch.cat((memory, c * memory), dim=-1)
        h = self.hidden(z if body_only else torch.cat((z, c), dim=-1), memory)
        # Scalar command interacts with the same body features. No per-command weights.
        joint = torch.cat((h, h * c), dim=-1)
        if not correct:
            return (joint @ self.base).clamp(0, 1), h
        return self.readout(z - joint @ self.prediction, joint), h

    def controller(self, goal, correct=True):
        memory = None

        def step(state):
            nonlocal memory
            action, h = self.advance(state, goal, memory, correct=correct)
            if self.forecast is not None:
                memory = h
            return action

        return step

    @classmethod
    def load(cls, path):
        data = torch.load(path, weights_only=True, map_location="cpu")
        if data["architecture"] != "body-depth-v1" or data["mujoco"] != mj.__version__:
            raise ValueError("Unrecognized model or engine")
        return cls(**data.pop("model")), data


def paired_data(paths):
    if len(paths) != 2:
        raise ValueError("Use a pair of distinct depth anchors")
    meta = []
    examples = []
    for path in paths:
        cfg = json.loads((path / "config.json").read_text())
        if cfg["mujoco"] != mj.__version__:
            raise ValueError("Mismatched engine")
        with np.load(path / "impulses.npz", allow_pickle=False) as f:
            data = dict(f)
        if sum(data["ticks"]) != cfg["period"]:
            raise ValueError("Truncated demonstration")
        z, k = data["Z"], local_policy(data)
        if examples:
            if cfg["goal"] == meta[0]["goal"] or any(
                cfg.get(key) != meta[0].get(key)
                for key in [
                    "block",
                    "period",
                    "initial",
                    "history",
                    "interior",
                    "probe",
                ]
            ):
                raise ValueError(
                    "Require distinct commands on the same body and schedule"
                )
            if not np.array_equal(data["ticks"], examples[0]["ticks"]):
                raise ValueError("Different decision intervals")
            z, k = align(z, k, examples[0]["Z"])
        meta.append(cfg)
        examples.append(
            {
                "Z": z,
                "K": k,
                **{key: data[key] for key in ("obs", "action", "ticks", "raw")},
            }
        )
    return meta, examples


def command_forecast(h, code, measured, commands):
    """One linear time-invariant transition conditioned only on desired depth."""
    if (
        measured.shape != (2, *code.shape)
        or commands.shape != (2,)
        or commands[0] == commands[1]
    ):
        raise ValueError("Need distinct paired movements")
    # Fit a common intercept and depth slope for the recurrent logits.
    transitions = np.stack([forecast_fit(h, code, measured=row) for row in measured])
    design = np.column_stack((np.ones(2), commands))
    return np.linalg.solve(design, transitions.reshape(2, -1)).reshape(-1, h.shape[1])


def train(
    m,
    paths,
    out,
    width=192,
    seed=7,
    body_code=False,
    smooth=False,
    predictive=False,
    residual_forecast=False,
    robust_forecast=False,
):
    if (robust_forecast and not residual_forecast) or (
        residual_forecast and (not body_code or not predictive or smooth)
    ):
        raise ValueError(
            "Joint forecasts use a shared initial body code and prediction"
        )
    meta, rows = paired_data(paths)
    goals = np.array([a["goal"] for a in meta], dtype=float)
    span = np.array([goals.mean(), np.ptp(goals) * 0.5])
    length = len(rows[0]["obs"])
    idx, sc = features(m)
    idx = np.r_[idx, np.arange(m.nq + m.nv, m.nq + m.nv + m.na)]
    sc = np.r_[sc, np.full(m.na, 0.18)]
    data = {key: np.concatenate([r[key] for r in rows], axis=0) for key in rows[0]}
    obs = data["obs"][:, idx]
    center = obs.mean(0)
    z = (obs - center) / sc
    U = data["action"]
    # Same movement stages at different depths share a training code.
    distribution = np.column_stack(np.split(U, 2))
    distribution -= distribution.mean(0)
    left, s, _ = np.linalg.svd(distribution, full_matrices=False)
    rng = np.random.default_rng(seed)
    code = np.sign((left * s**0.25) @ rng.normal(size=(len(s), width)))
    g = np.repeat(goals, length)
    c = ((g - span[0]) / span[1])[:, None]
    h, W, projection, phase = fit_context(
        z if body_code else np.column_stack((z, c)),
        data,
        idx,
        sc,
        np.tile(code, (2, 1)),
        width,
        rng,
        True,
        paired_smoothing=smooth,
        residual_forecast=residual_forecast,
        robust_forecast=robust_forecast,
    )
    forecast = None
    if residual_forecast:
        measured = np.cos(z @ projection + phase) @ W[1:] + W[0]
        forecast = command_forecast(
            h[:length], code, measured.reshape(2, length, -1), c[::length, 0]
        )
    elif predictive:
        forecast = forecast_fit(h[:length], code)
    joint = np.column_stack((h, c * h))
    inverse = np.linalg.pinv(joint, rcond=1.0e-10)
    if np.max(abs(joint @ inverse - np.eye(len(z)))) > 1.0e-5:
        raise ValueError("Insufficient independent depth and state features")
    net = CommandMotor(
        indices=idx,
        center=center,
        scale=sc,
        encoder=W[1:],
        bias=W[0],
        base=inverse @ U,
        axes=inverse @ data["Z"].reshape(len(z), -1),
        response=inverse @ data["K"].reshape(len(z), -1),
        projection=projection,
        phase=phase,
        prediction=inverse @ z,
        span=span,
        forecast=forecast,
    )
    with torch.no_grad():
        # Replay in order. A fit to isolated frames would bypass recurrence.
        trials = []
        for a, row in zip(goals, rows, strict=True):
            forward = net.controller(float(a))
            trials.extend(forward(state) for state in torch.from_numpy(row["obs"]))
        predicted = torch.stack(trials).numpy()
    info = {
        "architecture": "body-depth-v1",
        "initial": meta[0]["initial"],
        "period": meta[0]["period"],
        "block": meta[0]["block"],
        "mujoco": mj.__version__,
        "teacher": [x["actions"] for x in meta],
        "goals": goals.tolist(),
        "width": width,
        "body_code": body_code,
        "smooth": smooth,
        "predictive": predictive,
        "residual_forecast": residual_forecast,
        "robust_forecast": robust_forecast,
        "seed": seed,
        "steps": sum(x["steps"] for x in meta),
        "max_error": float(abs(predicted - U).max()),
    }
    if info["max_error"] > 1.0e-7:
        raise ValueError("Failed to fit training actions")
    out.mkdir(exist_ok=False, parents=True)
    torch.save({**info, "model": net.state_dict()}, out / "policy.pt")
    (out / "config.json").write_text(json.dumps(info, indent=2))
    print(info, flush=True)


@torch.no_grad()
def validate(m, web, policy, out, goals, precisions, no_feedback, noise, seed, save):
    with np.load(web, allow_pickle=False) as f:
        x = stand_state(m, f)
    digest = hashlib.sha256(policy.read_bytes()).hexdigest()
    rows = []
    for dtype in precisions:
        net, cfg = CommandMotor.load(policy)
        if hashlib.sha256(x.tobytes()).hexdigest() != cfg["initial"]:
            raise ValueError("Initial state mismatch")
        net.eval().to(dtype=getattr(torch, dtype))
        for goal in goals:
            if not min(cfg["goals"]) <= goal <= max(cfg["goals"]):
                raise ValueError("Do not extrapolate beyond the training interval")

            forward = net.controller(goal, correct=not no_feedback)
            error = motor_noise(cfg["period"], m.nu, noise, seed)
            run = simulate(m, x, forward, cfg["block"], cfg["period"], error=error)
            result = check(m, run, goal)
            rows.append(
                {
                    "network": digest,
                    "precision": dtype,
                    "trained": int(goal in cfg["goals"]),
                    "feedback": int(not no_feedback),
                    "noise": noise,
                    "seed": seed,
                    **result,
                }
            )
            if save:
                dest = policy.parent / out.stem
                dest.mkdir(exist_ok=True)
                np.savez_compressed(dest / f"{dtype}-{goal:g}.npz", **run)
            print(
                dtype,
                goal,
                result["pass"],
                round(result["physical_prefix_peak_mm"], 3),
                result["uninterrupted_ticks"],
                result["first_failure"],
                flush=True,
            )
    write_csv(out, rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="task", required=True)
    t = sub.add_parser("train")
    t.add_argument("paths", type=Path, nargs=2)
    t.add_argument("out", type=Path)
    t.add_argument("--width", type=int, default=192)
    t.add_argument("--seed", type=int, default=7)
    t.add_argument("--body-code", action="store_true")
    t.add_argument("--smooth", action="store_true")
    t.add_argument("--predictive", action="store_true")
    t.add_argument("--residual-forecast", action="store_true")
    t.add_argument("--robust-forecast", action="store_true")
    v = sub.add_parser("verify")
    for name in ("web", "policy", "out"):
        v.add_argument(name, type=Path)
    v.add_argument("--goals", type=float, nargs="+", required=True)
    v.add_argument(
        "--precisions",
        nargs="+",
        choices=["float64", "float32"],
        default=["float64", "float32"],
    )
    v.add_argument("--no-feedback", action="store_true")
    v.add_argument("--noise", type=float, default=0.0)
    v.add_argument("--seed", type=int, default=88)
    v.add_argument("--save", action="store_true")
    args = vars(p.parse_args())
    handler = train if args.pop("task") == "train" else validate
    handler(model(), **args)
