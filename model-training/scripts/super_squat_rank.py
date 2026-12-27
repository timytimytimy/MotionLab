"""Score archived 354-channel traces against one common 160 mm reference."""

import argparse
import csv
import tempfile
from pathlib import Path

import numpy as np
import torch
from super_squat import TASK
from super_squat_reward import MIMIC_SHARE, analytic_task


@torch.no_grad()
def rank(base, out, passive=None):
    import mjlab.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg
    from muscle_supermimic.assets.robots.myofullbody import compiled_model
    from muscle_supermimic.tasks.tracking.mdp.heads import StepCtx, TrackingHeads
    from muscle_supermimic.tasks.tracking.mdp.kinematics import SkeletonKinematics
    from muscle_supermimic.tasks.tracking.mdp.motion import MotionLib

    torch.set_num_threads(1)
    cfg = load_env_cfg(TASK)
    m = compiled_model()
    kin = SkeletonKinematics(cfg.commands["motion"].body_names, "cpu", m)
    n = 261
    with tempfile.TemporaryDirectory() as work:
        with np.load(base / "repro160.npz") as z:
            clip = dict(z)
        clip["qpos"] = np.concatenate(
            (clip["qpos"], np.repeat(clip["qpos"][:1], 55, axis=0))
        )
        path = Path(work) / "160.npz"
        np.savez(path, **clip)
        mot = MotionLib([str(path)], kin, 0.01, "cpu")
    h = TrackingHeads(kin, mot, None)

    def read(path):
        with np.load(base / path) as z:
            x = torch.tensor(z["states"][1 : n + 1], dtype=torch.float32)
            # Legacy archives record forces per foot, not per toe.
            loads = torch.tensor(z["loads"][:n, -1, :2], dtype=torch.float32)
        v = x[:, 89:177]
        rot = kin.canonical_root(x[:, 3:7])
        ids = kin.info.indep_ids
        return (
            x[:, :3],
            rot,
            v[:, :3],
            ((rot @ kin.R_off.T) @ v[:, 3:6, None]).squeeze(-1),
            x[:, m.jnt_qposadr[ids]],
            v[:, m.jnt_dofadr[ids]],
            x[:, 177:],
            loads.repeat_interleave(2, 1) * 0.5,
        )

    def score(s):
        size = len(s[0])
        ctx = StepCtx(s, torch.arange(1, size + 1), None)
        terms = [
            (c.weight, c.func.analytic(h, ctx, w_exp=c.params["w_exp"]))
            for c in cfg.rewards.values()
        ]
        old = sum(w * v for w, v in terms) / sum(w for w, v in terms)
        new = old * MIMIC_SHARE + analytic_task(h, ctx) * (1 - MIMIC_SHARE)
        return [size, old.sum().item() / n, new.sum().item() / n]

    good = read("final160/checked.npz")
    stop = int(good[0][:, 2].argmin()) + 1
    standing = mot.ref_state(torch.zeros(n, dtype=torch.long))
    static = tuple(
        x if k in (0, 1, 4) else torch.zeros_like(x) for k, x in enumerate(standing)
    )
    cases = {
        "complete160": good,
        "shallow120": read("a120.npz"),
        "cut_at_bottom": tuple(x[:stop] for x in good),
        "static": static + (torch.zeros(n, 354), torch.ones(n, 4) * 175),
        "step_failure": read("abc-long/A-7/end.npz"),
        "drift_failure": read("abc-long/C-7/end.npz"),
        "no_ground_probe": (*good[:-1], torch.zeros_like(good[-1])),
    }
    if passive is not None:
        cases["passive_fall"] = read(passive.resolve())
    rows = {key: score(s) for key, s in cases.items()}
    with out.open("w") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow(["condition", "frames", "mimic", "task"])
        for key, row in rows.items():
            w.writerow([key, *row])
            print(key, row)
    if not (
        rows["complete160"][2]
        > rows["shallow120"][2]
        > rows["cut_at_bottom"][2]
        > rows["static"][2]
        > max(row[2] for key, row in rows.items() if key.endswith(("failure", "fall")))
    ):
        raise ValueError("reward ordering regression")
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--passive", type=Path)
    a = cli.parse_args()
    rank(a.base, a.out, a.passive)
