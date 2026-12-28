"""Replay optimized trials serially. Never credit the peak of a fall."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from motionlab.body.anatomy import stand_state
from motionlab.data.artifacts import write_csv
from motionlab.evaluation import check, cycles, first_violation
from motionlab.body.physics import mj, model
from motionlab.evaluation.validation import evaluate

__all__ = ["check", "count_steps", "cycles", "first_violation", "replay", "write_csv"]


def count_steps(cfg, ticks, nu=31):
    """One advance for each control tick plus every complete trial branch."""
    block, windows = cfg["block"], cfg["windows"]
    strokes = (ticks + block - 1) // block
    if ticks < 1 or ticks > cfg["duration"] + cfg["hold"]:
        raise ValueError("Invalid recorded motion length")
    batch = 1 + nu * windows + 7
    return ticks + strokes * cfg["iterations"] * batch * block * windows


def replay(m, x, path, *, save=False, common=None):
    cfg = json.loads((path / "config.json").read_text())
    meta = json.loads((path / "result.json").read_text())
    if (
        cfg["mujoco"] != mj.__version__
        or hashlib.sha256(x.tobytes()).hexdigest() != cfg["initial"]
    ):
        raise ValueError("Engine version or initial posture mismatch")
    with np.load(path / "search.npz", allow_pickle=False) as f:
        actions = f["u"]
        expected = f["metrics"]
    if len(actions) != meta["ticks"] or actions.shape != (len(expected), m.nu):
        raise ValueError("Incomplete trial log")
    prefix = cfg.get("prefix_ticks", 0)
    if (
        prefix
        and cfg["prefix_hash"] != hashlib.sha256(actions[:prefix].tobytes()).hexdigest()
    ):
        raise ValueError("The optimization modified a previous repetition")
    period = cfg["duration"] + cfg["hold"]
    if (
        prefix % period
        or prefix + count_steps(cfg, len(actions) - prefix) != meta["steps"]
    ):
        raise ValueError("Unaccounted physical trials")
    indices = iter(actions)
    r = evaluate(
        {"initial": x, "period": period},
        lambda d, state, i: next(indices),
        1 + prefix // period,
        m,
        max_steps=len(actions),
    )
    real = r["metrics"]
    if not np.allclose(real[:, :4], expected[: len(real), :4], rtol=0.0, atol=1e-7):
        raise ValueError(
            "The optimized branch and independent physical replay diverged"
        )
    if save:
        np.savez_compressed(path / "serial.npz", **r)
    if prefix:
        attempts = cycles(m, r, cfg["goal"])
        if len(attempts) != 1 + prefix // period or not all(
            a["pass"] for a in attempts[:-1]
        ):
            raise ValueError("Continuation did not reproduce the successful prefix")
        report = attempts[-1]
    else:
        report = {"rep": 1, **check(m, r, cfg["goal"])}
    paired = {}
    if common:
        if common > len(r["metrics"]) - prefix or common % cfg["block"]:
            raise ValueError("Compare complete windows with a shared budget")
        kept = min(common, report["uninterrupted_ticks"])
        paired = {
            "common_budget": prefix + count_steps(cfg, common),
            "common_valid_ticks": kept,
            "common_peak_mm": float(
                r["metrics"][prefix : prefix + kept, 2].max(initial=0)
            ),
            "common_foot_mm": float(
                r["metrics"][prefix : prefix + kept, 3].max(initial=0)
            ),
        }
    print(
        path.name,
        report["pass"],
        report["uninterrupted_ticks"],
        round(report["physical_prefix_peak_mm"], 3),
        report["first_failure"],
        flush=True,
    )
    return {
        "case": path.name,
        "training_steps": meta["steps"],
        "seconds": meta["seconds"],
        "duration": cfg["duration"],
        "inverse": int(cfg.get("inverse", False)),
        "previous_proposal": int(cfg.get("previous_proposal", False)),
        "anticipate": int(cfg.get("anticipate", False)),
        "band_scale": int(cfg.get("band_scale", False)),
        "geometry": int(cfg.get("geometry", False)),
        "upper": int(cfg.get("upper", False)),
        "relative": int(cfg.get("relative", False)),
        "task": cfg.get("task", "none"),
        "dual_task": int(cfg.get("dual_task", False)),
        "until_turn": int(cfg.get("until_turn", False)),
        "return_state": int(cfg.get("return_state", False)),
        "completed_at": meta.get("completed_at", ""),
        "stance_dx_mm": cfg.get("stance_origin", [0.0, 0.0])[0] * 1000,
        "stance_dy_mm": cfg.get("stance_origin", [0.0, 0.0])[1] * 1000,
        "stance_shape": cfg.get("stance_shape", ""),
        "rearward_room_mm": cfg.get("rearward_room_mm", ""),
        "previous_hash": cfg.get("prefix_hash", ""),
        "refresh": int(cfg.get("refresh", False)),
        "balance": int(cfg.get("balance", False)),
        "shear": int(cfg.get("shear", False)),
        "spatial": int(cfg.get("spatial", False)),
        "bounded": int(cfg.get("bounded", False)),
        "precision": int(cfg.get("precision", False)),
        "block": cfg["block"],
        "windows": cfg["windows"],
        "iterations": cfg["iterations"],
        "initial": cfg["initial"],
        "motion": cfg["source"],
        **(
            {
                "correction": cfg["correction"],
                "calibration_hash": cfg["calibration_hash"],
                "calibration_steps": cfg["calibration_steps"],
                "cumulative_steps": cfg["calibration_steps"] + meta["steps"],
                "depth_gain": cfg.get("response_gain", [1.0, 1.0])[0]
                if cfg["correction"] in ("depth", "both")
                else 0.0,
                "leg_gain": cfg.get("response_gain", [1.0, 1.0])[1]
                if cfg["correction"] in ("hips", "both")
                else 0.0,
                "response_trials": "|".join(cfg.get("response_trials", [])),
            }
            if "calibration_hash" in cfg
            else {}
        ),
        **paired,
        **report,
    }


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("web", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument("paths", nargs="+", type=Path)
    a.add_argument("--save", action="store_true")
    a.add_argument("--common", type=int)
    p = a.parse_args()
    m = model()
    with np.load(p.web, allow_pickle=False) as data:
        x = stand_state(m, data)
    rows = [replay(m, x, d, save=p.save, common=p.common) for d in p.paths]
    if (
        p.common
        and len(
            {
                (
                    r["initial"],
                    r["previous_hash"],
                    r["motion"],
                    r["period_ticks"],
                    r["duration"],
                    r["goal_mm"],
                    r["common_budget"],
                    r.get("calibration_hash"),
                    r.get("calibration_steps"),
                )
                for r in rows
            }
        )
        != 1
    ):
        raise ValueError("Unmatched starting conditions or training budgets")
    write_csv(p.output, rows)
