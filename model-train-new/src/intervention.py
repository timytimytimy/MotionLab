"""Paired action interventions in MuJoCo for forecast and muscle-response checks."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from compare import save
from data import HORIZONS
from environment import Batch
from network import Agent, P, synergy
from physics import arms, basis, independent, mj, model


@torch.no_grad()
def paired(m, root, trials):
    seed = json.loads((root / "summary.json").read_text())["seed"]
    raw = dict(np.load(root / "web.npz"))
    raw["reset"] = raw["reset"][raw["reset"][:, 0] == 160]
    net = Agent(synergy(m, raw["stand"]))
    net.load_state_dict(
        torch.load(root / "final.pt", map_location="cpu", weights_only=True)
    )
    net.eval()
    rng = torch.Generator().manual_seed(seed + 613)
    rows = []
    for trial in range(trials):
        # Common initial state and future exploration innovations. Only the first
        # 10 ms excitation differs. Each branch observes its own physical state.
        pair = [Batch(m, raw, 318 + trial) for _ in range(2)]
        x = pair[0].obs()
        torch.testing.assert_close(x, pair[1].obs(), rtol=0, atol=0)
        mu, _, z = net(x)
        noise = net.sample(mu, rng) - mu
        first = [(mu + sign * noise).clip(0, 1) for sign in (1, -1)]
        pa, pb = [net.realized(z, u) for u in first]
        live = np.ones(len(x), dtype=bool)
        for h in range(1, max(HORIZONS) + 1):
            if h == 1:
                commands = first
            else:
                innovation = net.sample(torch.zeros_like(mu), rng)
                commands = [(net(e.obs())[0] + innovation).clip(0, 1) for e in pair]
            states = []
            for e, u in zip(pair, commands, strict=True):
                _, done, after, *_ = e.step(u.numpy())
                live &= ~done
                states.append(after)
            if not live.any():
                break
            if h not in HORIZONS:
                continue
            i = HORIZONS.index(h)
            actual = states[0][live] - states[1][live]
            predicted = (pa - pb)[live, i, :P].numpy()
            for part, scale, cols in (
                ("com_mm", 50, slice(-3, None)),
                ("joints_deg", np.degrees(0.25), slice(0, -3)),
            ):
                a, b = actual[:, cols] * scale, predicted[:, cols] * scale
                norm = lambda v: np.linalg.norm(v, axis=1)
                rows.append(
                    {
                        "seed": seed,
                        "trial": trial,
                        "ms": h * 10,
                        "signal": part,
                        "pairs": len(a),
                        "observed_l2": norm(a).mean(),
                        "forecast_l2": norm(b).mean(),
                        "error_l2": norm(a - b).mean(),
                        "aligned": int(((a * b).sum(1) > 0).sum()),
                    }
                )
    return rows


def muscle_groups(m):
    # Diagnostic only. No muscle labels or prescribed excitations enter training.
    def ids(*names):
        return np.array(
            [m.actuator(f"{name}_{side}").id for side in "rl" for name in names]
        )

    return {
        "Q": ids("recfem", "vasint", "vaslat", "vasmed"),
        "H": ids("bflh", "bfsh", "semimem", "semiten"),
        "G": ids("glmax1", "glmax2", "glmax3"),
    }


def read_moments(m, d, groups, columns):
    B = basis(m, d)
    tension = -d.actuator_force
    # Hip and knee flexion are positive. Project dependent coordinates before
    # changing sign so that positive here always means extension.
    torque = -arms(m, d, B)[:, columns] * tension[:, None]
    if not np.allclose(torque.sum(0), -(B.T @ d.qfrc_actuator)[columns], atol=1e-7):
        raise ValueError("Projected actuator torques disagree")
    out = {}
    for name, ids in groups.items():
        out[name + "_N_per_leg"] = tension[ids].sum() / 2
        out[name + "_activation"] = d.act[ids].mean()
        out[name + "_hip_Nm"], out[name + "_knee_Nm"] = (
            torque[ids].sum(0).reshape(2, 2).mean(1)
        )
    out["muscle_hip_Nm"], out["muscle_knee_Nm"] = torque.sum(0).reshape(2, 2).mean(1)
    return out


def noise_statistics(net, groups):
    """Pre-clipping correlation of group means under the exact sampling covariance."""
    low, high = net.sigmas().tolist()
    q = net.q.detach().cpu().numpy().astype(float)
    weights = np.zeros((len(groups), len(q)))
    for i, ids in enumerate(groups.values()):
        weights[i, ids] = 1 / len(ids)
    proj = weights @ q
    covariance = low**2 * (weights @ weights.T) + (high**2 - low**2) * (proj @ proj.T)
    sigma = np.sqrt(np.diag(covariance))
    corr = covariance / np.outer(sigma, sigma)
    return {
        "sigma_other": low,
        "sigma_coord": high,
        "Q_H_corr": corr[0, 1],
        "Q_G_corr": corr[0, 2],
    }


def summarize_pulses(rows):
    groups = {}
    for row in rows:
        key = row["pulse"], row["width_ms"], row["ms"]
        groups.setdefault(key, []).append(row)
    metrics = (
        "sigma_other",
        "sigma_coord",
        "Q_H_corr",
        "Q_G_corr",
        "mean_applied",
        "Q_N_per_leg",
        "Q_activation",
        "Q_knee_Nm",
        "H_hip_Nm",
        "H_knee_Nm",
        "G_hip_Nm",
        "muscle_hip_Nm",
        "muscle_knee_Nm",
        "rise_mm",
        "extension_deg",
    )
    for (arm, width, time), records in groups.items():
        valid = [r for r in records if r["valid"]]
        yield {
            "arm": arm,
            "width_ms": width,
            "time_ms": time,
            "total": len(records),
            "valid": len(valid),
            "Q_start_peak": sum(r["Q_start_peak"] for r in valid),
            "both_knees_and_rise": sum(r["extended_and_rose"] for r in valid),
            **{
                k: round(float(np.mean([r[k] for r in valid])), 8) if valid else None
                for k in metrics
            },
        }


@torch.no_grad()
def pulses(m, root):
    """Local finite interventions from matched bottom states, without training."""
    folder = root / "sign"
    info = json.loads((folder / "summary.json").read_text())
    if info["mujoco"] != mj.__version__ or info["profile"] != "sign":
        raise ValueError("Need the same simulator and a direction-only checkpoint")
    raw = dict(np.load(root / "web.npz"))
    net = Agent(synergy(m, raw["stand"]))
    net.load_state_dict(
        torch.load(folder / "final.pt", weights_only=True, map_location="cpu")
    )
    net.eval()
    groups = muscle_groups(m)
    rows = np.flatnonzero(raw["reset"][:, 1] == 3)
    cols = [
        6 + list(independent(m)).index(m.joint(name + "_" + s).id)
        for name in ("hip_flexion", "knee_angle")
        for s in "rl"
    ]
    result = []
    seed = info["seed"]
    stats = noise_statistics(net, groups)
    for label, coeff in [
        ("baseline", (0, 0, 0)),
        ("Q-H+", (-1, 1, 0)),
        ("Q+H-", (1, -1, 0)),
        ("Q+G+", (1, 0, 1)),
        ("Q-G-", (-1, 0, -1)),
    ]:
        for width in [0] if label == "baseline" else [1, 5]:
            env = Batch(m, raw, seed, initial_rows=rows)
            knee = env.current["knee"].copy()
            depth = env.current["depth"].copy()
            offset = np.zeros(m.nu, dtype=np.float32)
            for indices, sign in zip(groups.values(), coeff, strict=True):
                offset[indices] = sign * 0.01
            active = offset != 0
            applied = np.zeros(len(rows))
            live = np.ones(len(rows), bool)
            initial_force = np.array(
                [-d.actuator_force[groups["Q"]].sum() / 2 for d in env.ds]
            )
            peak = initial_force.copy()
            for k in range(21):
                if k:
                    mu = net(env.obs())[0].numpy()
                    u = mu.clip(0, 1)
                    if k <= width:
                        cmd = (mu + offset).clip(0, 1)
                        applied += abs(cmd - u)[:, active].mean(1) / width
                        u = cmd
                    _, done, *_ = env.step(u)
                    live &= ~done
                for j, row in enumerate(rows):
                    d = env.ds[j]
                    if live[j]:
                        peak[j] = max(peak[j], -d.actuator_force[groups["Q"]].sum() / 2)
                    if k not in (0, 5, 20) or (not k and width):
                        continue
                    clip, _ = raw["reset_ref"][row]
                    goal, duration, _ = raw["train_clips"][clip]
                    delta = knee[j] - env.current["knee"][j]
                    rise = depth[j] - env.current["depth"][j]
                    rec = {
                        "seed": seed,
                        "goal_mm": goal,
                        "duration": duration,
                        "pulse": label,
                        "width_ms": 10 * width,
                        "ms": k * 10,
                        "valid": bool(live[j]),
                        **stats,
                        "mean_applied": applied[j],
                        "rise_mm": rise if live[j] else None,
                        "extension_deg": delta.mean() if live[j] else None,
                        "extended_and_rose": bool(
                            live[j] and (delta > 0).all() and rise > 0
                        ),
                        "Q_start_peak": bool(initial_force[j] == peak[j])
                        if live[j]
                        else None,
                    }
                    if live[j]:
                        rec.update(read_moments(m, d, groups, cols))
                    result.append(rec)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument(
        "--bottom-pulses",
        action="store_true",
        help="Local paired muscle pulse check on sign-only checkpoints",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    m = model()
    rows = [
        r
        for path in args.paths
        for r in (
            pulses(m, path) if args.bottom_pulses else paired(m, path, args.trials)
        )
    ]
    save(args.out, rows)
    if args.bottom_pulses:
        save(
            args.out.with_name(args.out.stem + "-summary.csv"),
            list(summarize_pulses(rows)),
        )
