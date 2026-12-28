"""Offline recovery smoke test. A full squat still needs native validation."""

import hashlib
import sys
from pathlib import Path

import motionlab
import mujoco
import mujoco_warp
import torch
import warp

from motionlab.data.cohort import digest, labels, original, training
from motionlab.experiments.checkpoints import phase_inputs, read_resume
from motionlab.infra.native import NativeWorld
from motionlab.models.policies import load_policy
from motionlab.body.resets import load_starts
from motionlab.body.subjects import Shape, build


def verify():
    torch.set_num_threads(1)
    root = Path.cwd()
    if (Path(motionlab.__file__).resolve().parent != root / "motionlab"
            or not (root / "train.py").is_file()):
        raise RuntimeError("Expected the recovered MotionLab project")
    runtime = (root / "runtime").resolve()
    if Path(sys.prefix).resolve() != runtime or any(
        p.startswith("/root/miniconda3") for p in sys.path
    ):
        raise RuntimeError("Host Python leaked into the recovered environment")
    for pkg in (mujoco, mujoco_warp, torch, warp):
        if not Path(pkg.__file__).resolve().is_relative_to(runtime):
            raise RuntimeError(f"Dependency not in snapshot: {pkg.__name__}")
    if not (
        torch.cuda.is_available()
        and mujoco.__version__ == mujoco_warp.__version__ == "3.16.0"
        and warp.__version__ == "1.18.0"
        and torch.__version__ == "2.8.0+cu128"
    ):
        raise RuntimeError("Unexpected GPU or software versions")
    with Path("student.pt").open("rb") as f:
        student_id = hashlib.file_digest(f, "sha256").hexdigest()
    base = "73a7cdd31298b32975e339d84601877b837cd297c3fc4c854dbf1c5d4771cb0f"
    student, meta = load_policy(Path("student.pt"))
    if meta.get("parent_student", student_id) != base:
        raise ValueError("Incorrect Student lineage")
    training(meta["conditions"], 1024)
    m = build()
    widths = original()[0][1]
    start, c = load_starts(
        m, Path("web"), widths, Shape(), "cpu", torch.float64, Path("reset")
    )
    i = widths.index(310)
    start, c = start[[i]], c[[i]]
    ckpt = Path("resume.pt")
    if ckpt.exists():
        data = read_resume(ckpt)
        if data["meta"]["cohort"] != digest():
            raise ValueError("Not a resumable PPO checkpoint")
        cfg = data["settings"]
        phase_inputs(cfg, Path("geometric-only.csv"), Path("certificates.csv"))
        if (
            cfg["student"] != student_id
            or data["meta"]["source"] != student_id
            or cfg["cases"]
            != labels(
                training(
                    meta["conditions"], cfg["count"], excluded=cfg.get("excluded", [])
                )
            )
            or meta["conditions"] != data["meta"]["conditions"]
            or data["update"] != data["meta"]["update"]
            or len(data["optimizer"]["state"]) != len(cfg["trainable"])
        ):
            raise ValueError("PPO and student checkpoint do not match")
        print(
            "PPO",
            data["update"] + (cfg.get("prior_updates") or 0),
            "rounds",
            len(data["optimizer"]["state"]),
            "LAMB states" if cfg.get("layerwise", False) else "Adam states",
        )
    policy = load_policy(ckpt)[0] if ckpt.exists() else student
    with torch.no_grad():
        policy = policy.cuda().eval()
        x = start.cuda()
        ctx = (
            policy.context(c.cuda(), x)
            if hasattr(policy, "motor")
            else policy.encode(c.cuda())
        )
        command, _ = policy(x, ctx)
        if command.shape != (1, 354) or not torch.all((command >= 0) & (command <= 1)):
            raise ValueError("Invalid GPU commands")
        world = NativeWorld(m, 1, 1)
        try:
            world.start(start)
            state, metrics = world.step(command.double().cpu())
            if not torch.isfinite(state).all() or not torch.isfinite(metrics).all():
                raise ValueError("Nonfinite MuJoCo state")
        finally:
            world.close()
    print(
        "OK",
        torch.cuda.get_device_name(),
        sys.version.split()[0],
        torch.__version__,
        mujoco.__version__,
        warp.__version__,
        m.nu,
    )


if __name__ == "__main__":
    verify()
