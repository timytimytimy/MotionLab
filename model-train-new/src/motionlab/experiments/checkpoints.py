"""Resume exact updates or publish atomic snapshots, including independent noise streams."""

import argparse

import torch

from motionlab.artifacts import save, sha


def read_resume(path, *, metadata_only=False):
    """Reject inference snapshots and contradictory records before changing a learner."""
    record = torch.load(
        path, map_location="meta" if metadata_only else "cpu", weights_only=True
    )
    required = ("settings", "state", "rng", "error_rng", "optimizer", "update", "meta")
    if record.get("architecture") != "muscle-ppo-v1" or not all(
        name in record for name in required
    ):
        raise ValueError("Need a complete muscle PPO --optimizer checkpoint")
    meta, settings = record["meta"], record["settings"]
    if (
        record["update"] != meta["update"]
        or record["relative"] != settings["relative"]
        or meta["source"] != settings["student"]
        or meta["rl_conditions"] != settings["cases"]
        or any(
            meta[k] != settings[k]
            for k in ("cohort", "goal", "period", "block", "mujoco")
        )
    ):
        raise ValueError("Checkpoint metadata and training configuration disagree")
    return record


def phase_inputs(settings, geometry, certificates):
    """Only the two original training inputs may travel with a phase resume."""
    if settings.get("objective") is None:
        return {}
    files = {"geometric-only.csv": geometry, "certificates.csv": certificates}
    expected = (settings["geometry_sha256"], settings["objective"]["certificates"])
    for path, checksum in zip(files.values(), expected, strict=True):
        if not path.is_file() or path.is_symlink() or sha(path) != checksum:
            raise ValueError(f"Missing or changed phase input {path}")
    return files


def restore(learner, args, config):
    actor, opt = learner.actor, learner.optimizer
    rng, error_rng = learner.rng, learner.error_rng
    start = 0
    if args.resume:
        ckpt = read_resume(args.resume)
        start = ckpt["update"]
        if args.updates <= start:
            raise ValueError("Resume needs a larger final update")
        if ckpt["settings"].get("geometry_sha256") != args.geometry_sha256:
            raise ValueError("Changed geometry report")
        if ckpt["settings"].get("tile_pairs") != args.tile_pairs:
            raise ValueError("Changed physical batch schedule")
        if ckpt["settings"].get("slots") != args.slots:
            raise ValueError("Changed physical slot count")
        if ckpt["settings"].get("acceleration") != config.get("acceleration"):
            raise ValueError("Changed physical dispatch when resuming")
        for key in ("fused_mass", "parallel_paths"):
            if ckpt["settings"].get(key, False) != config.get(key, False):
                raise ValueError("Changed backend when resuming")
        for key in (
            "seed",
            "lr",
            "goal",
            "trainable",
            "torch",
            "pairs",
            "count",
            "relative",
            "recenter",
            "context_only",
            "layerwise",
            "compact",
            "dynamics_only",
            "recover_limits",
            "error",
            "sigma",
            "max_kl",
            "epochs",
            "cohort",
            "device",
            "student",
            "cases",
            "mujoco",
            "block",
            "period",
        ):
            if ckpt["settings"].get(key, False) != config[key]:
                raise ValueError(f"Changed resume configuration {key}")
        if ckpt["settings"].get("objective") != config.get("objective"):
            raise ValueError("Resume must use the original learning objective")
        for key in ("warm", "prior_updates"):
            config[key] = ckpt["settings"].get(key)
        actor.motor.load_state_dict(ckpt["state"])
        if args.recenter:
            actor.sensor_origin.copy_(ckpt["sensor_origin"])
        opt.load_state_dict(ckpt["optimizer"])
        rng.set_state(ckpt["rng"])
        error_rng.set_state(ckpt["error_rng"])

    return start


def publish(learner, args, meta, config, update, on_checkpoint=None):
    actor, opt = learner.actor, learner.optimizer
    rng, error_rng = learner.rng, learner.error_rng
    milestone = update in args.keep
    if milestone or update % args.save_every == 0 or update == args.updates:
        updated = {
            **meta,
            "rl_conditions": config["cases"],
            "cohort": config["cohort"],
            "update": update,
            "prior_updates": config.get("prior_updates") or 0,
            "source": config["student"],
            "algorithm": "muscle-ppo-v1",
        }
        record = actor.record(updated)
        if milestone:
            save(record, args.out / f"step{update}.pt")
        if args.optimizer:
            record.update(
                settings=config,
                optimizer=opt.state_dict(),
                update=update,
                rng=rng.get_state(),
                error_rng=error_rng.get_state(),
            )
        save(record, args.out / "policy.pt")
        # A failed evaluator must not lose the optimizer state for this round.
        if on_checkpoint is not None and (milestone or update == args.updates):
            name = f"step{update}.pt" if milestone else "policy.pt"
            on_checkpoint(update, args.out / name)


def extension(student, web, checkpoint, out, cache, more):
    """Resume with the recorded optimizer and identical task, sampling and device."""
    if more < 1:
        raise ValueError("Specify a positive number of additional rounds")
    record = read_resume(checkpoint)
    settings = record["settings"]
    if settings.get("objective") is not None:
        raise ValueError(
            "Use train.py phase --resume with the original arm and certificates"
        )
    args = {
        key: settings[key]
        for key in (
            "count",
            "pairs",
            "epochs",
            "threads",
            "seed",
            "lr",
            "sigma",
            "max_kl",
            "error",
            "device",
            "relative",
            "context_only",
            "save_every",
        )
    }
    return argparse.Namespace(
        **args,
        task="train",
        student=student,
        web=web,
        cache=cache,
        out=out,
        warm=None,
        resume=checkpoint,
        optimizer=True,
        keep=[],
        updates=record["update"] + more,
        geometry=None,
        geometry_sha256=settings.get("geometry_sha256"),
        excluded=settings.get("excluded", []),
        layerwise=settings.get("layerwise", False),
        compact=settings.get("compact", False),
        tile_pairs=settings.get("tile_pairs"),
        slots=settings.get("slots"),
        dynamics_only=settings.get("dynamics_only", False),
        fused_mass=settings.get("fused_mass", False),
        parallel_paths=settings.get("parallel_paths", False),
        acceleration=settings.get("acceleration"),
        recenter=settings.get("recenter", False),
        recover_limits=settings.get("recover_limits", False),
    )
