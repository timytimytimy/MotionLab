"""Collect physical deviations encountered by a student and their consequences.

The master is a verified uninterrupted physical sequence. Only training forks
are cloned, at their actual simulation times. No predicted controls are labels.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from motionlab.body.anatomy import FEET
from motionlab.data.feedback import MotorNet, features
from motionlab.data.search import initial
from motionlab.body.anatomy import stand_state
from motionlab.infra.native_batch import NativeBatch
from motionlab.body.physics import independent, mj, model


def project(delta, cols, scale, axes):
    return np.column_stack(
        (delta[:, cols] / scale, delta[:, -len(axes) :] @ axes / 0.18)
    )


def neighborhood(positions):
    # Limit first-order regression to shifts smaller than one adjacent
    # observed movement. This is a sampling rule, not a rollout termination.
    step = np.linalg.norm(np.diff(positions, axis=0), axis=-1)
    return np.minimum(np.r_[step[0], step], np.r_[step, step[-1]])


@torch.no_grad()
def collect_visits(
    m,
    x,
    folder,
    actor,
    out,
    lanes=96,
    seed=239,
    threads=6,
    low=1e-5,
    high=1e-3,
    family=False,
    *,
    branch_file=None,
    hold_error=False,
    policy_precision=False,
    continuous_limits=False,
):
    if not 0 < low <= high <= 1 or lanes < 1 or threads < 1:
        raise ValueError("Invalid sampling settings")
    if family and policy_precision:
        raise ValueError("Family visits require the original float32 encoder")
    if family:
        from motionlab.models import FamilyMotor
        from motionlab.body.anatomy import measurements

        policy, meta = FamilyMotor.load(actor)
        policy.eval().float().requires_grad_(False)
        condition = policy.encode(torch.as_tensor(measurements(m, x)))
        net = policy.body
    else:
        net, meta = MotorNet.load(actor)
    net.eval().requires_grad_(False)
    if not policy_precision:
        net.float()
    cfg = json.loads((folder / "config.json").read_text())
    if (
        cfg["initial"] != hashlib.sha256(x.tobytes()).hexdigest()
        or cfg["mujoco"] != mj.__version__
    ):
        raise ValueError("Mismatched body")
    keys = (
        ("period", "block", "goal")
        if family
        else ("actions", "initial", "period", "block", "goal")
    )
    if branch_file is not None:
        if (
            family
            or meta["inputs"]["data"] != cfg["samples"]
            or meta["inputs"]["source"] != cfg["trace"]
        ):
            raise ValueError("Guided actor was trained with different branches")
        from motionlab.data.artifacts import sha

        if (
            sha(branch_file) != cfg["samples"]
            or meta["inputs"]["reset"] != cfg["initial"]
        ):
            raise ValueError("Invalid training branch source")
        meta = dict(meta, actions=cfg["actions"], initial=meta["inputs"]["reset"])
    if not family and branch_file is None and "actions" not in meta:
        # The complete motion digest anchors earlier physical policies without
        # modifying their weight file or writing provisional copies.
        from motionlab.data.artifacts import sha

        source = meta.get("inputs", {})
        if (not cfg.get("trace") or source.get("data")!=cfg["trace"]
            or source.get("physics")!=cfg.get("physics") or source.get("reset")!=cfg["initial"]
            or sha(folder / "impulses.npz")!=cfg.get("samples")):
            raise ValueError("Actor and measured branches have different sources")
        meta=dict(meta,actions=cfg["actions"],initial=source["reset"])
    if any(meta[key] != cfg[key] for key in keys):
        raise ValueError("The student must use this verified demonstration")
    with np.load(branch_file or folder / "impulses.npz", allow_pickle=False) as f:
        nominal, actions, axes, ticks = (f[k] for k in ("obs", "action", "Z", "ticks"))
    if (
        sum(ticks) != cfg["period"] * cfg.get("reps", 1)
        or meta.get("reps", 1) != cfg.get("reps", 1)
        or not np.array_equal(nominal[0, : len(x)], x)
    ):
        raise ValueError("Unmatched visit schedule")
    out.mkdir(parents=True, exist_ok=False)
    master = initial(m, x)
    scaled = (nominal[:, net.indices.numpy()] - net.center.numpy()) / net.scale.numpy()
    radius = neighborhood(scaled)
    rng = np.random.default_rng(seed)
    sigmas = np.geomspace(low, high, lanes)
    cols, scale = features(m)
    ids = independent(m)
    qidx = m.jnt_qposadr[ids]
    lo, hi = m.jnt_range[ids].T
    feet = [m.body(k).id for k in FEET]
    origin = master.subtree_com[1].copy()
    foot0 = master.xpos[feet].copy()
    students = [mj.MjData(m) for _ in range(lanes)]
    test = [mj.MjData(m) for _ in range(lanes)]
    all_ds = [master, *students, *test]
    pool = NativeBatch(m, all_ds, threads, clearance_ids=ids if continuous_limits else ())
    fresh = np.ones(lanes, bool)
    outputs = {k: [] for k in ("raw", "X", "Y", "fresh", "invalid", "remote")}

    def observe(ds):
        return np.column_stack(
            ([d.qpos for d in ds], [d.qvel for d in ds], [d.act for d in ds])
        )

    begin = time.monotonic()
    previous = None
    memory = None
    reference_memory = None
    try:
        for i, (u, n) in enumerate(zip(actions, ticks, strict=True)):
            if not np.allclose(
                observe([master])[0], nominal[i, : len(x)], rtol=0, atol=1e-9
            ):
                raise ValueError("The physical teacher deviated")
            for lane in np.flatnonzero(fresh):
                mj.mj_copyData(students[lane], m, master)
            for a, b in zip(test, students, strict=True):
                mj.mj_copyData(a, m, b)
            outputs["fresh"].append(fresh)
            actual = observe(students)
            delta = actual - nominal[i, : len(x)]
            outputs["raw"].append(delta.astype(np.float32))
            outputs["X"].append(project(delta, cols, scale, axes[i]))
            recurrent = getattr(net, "forecast", None) is not None
            if getattr(net, "lagged", False) or recurrent:
                if previous is not None and fresh.any():
                    previous[fresh] = nominal[i - 1, : len(x)]
                past = None if previous is None else torch.from_numpy(previous)
                if recurrent:
                    # Only restarted training replicas inherit memory from the
                    # student as it observed the corresponding nominal prefix.
                    if memory is not None and fresh.any():
                        memory[torch.from_numpy(fresh)] = reference_memory
                    nominal_now = torch.from_numpy(nominal[i, : len(x)])
                    nominal_then = (
                        None if i == 0 else torch.from_numpy(nominal[i - 1, : len(x)])
                    )
                    if family:
                        at_center, reference_memory = policy(
                            nominal_now, condition, reference_memory
                        )
                        if np.max(abs(at_center.numpy() - u)) > 1e-4:
                            raise ValueError(
                                "Unmatched nominal control for this subject"
                            )
                        output, memory = policy(
                            torch.from_numpy(actual), condition, memory
                        )
                        predicted = output.double().numpy()
                    else:
                        _, reference_memory = net.observe(
                            nominal_now, nominal_then, reference_memory
                        )
                        sensor, memory = net.observe(
                            torch.from_numpy(actual), past, memory
                        )
                        predicted = net.readout(sensor, memory).double().numpy()
                else:
                    predicted = net(torch.from_numpy(actual), past).double().numpy()
                previous = actual.copy()
            else:
                predicted = net(torch.from_numpy(actual)).double().numpy()
            control = np.tile(u, (len(all_ds), 1))
            failed = np.zeros(lanes, bool)
            for tick in range(int(n)):
                # Draw in the same order for matched experiments. Only the
                # time for which the first draw is held differs between arms.
                error = sigmas[:, None] * rng.standard_normal(predicted.shape)
                if tick == 0 or not hold_error:
                    control[1 : 1 + lanes] = np.clip(predicted + error, 0.0, 1.0)
                loads = pool.integrate(control)[1 : 1 + lanes]
                failed |= (loads[:, :, :2].min((1, 2)) <= 0) | (
                    loads[:, :, 2].max(1) >= 1
                )
                if continuous_limits:
                    failed |= pool.margin[1:1+lanes] < 0
                q = np.array([d.qpos[qidx] for d in students])
                failed |= np.any((q < lo) | (q > hi), axis=1)
                drift = np.stack([d.subtree_com[1, :2] for d in students]) - origin[:2]
                foot = np.stack([d.xpos[feet, :2] for d in students]) - foot0[:, :2]
                failed |= (abs(drift).max(1) >= 0.03) | (
                    np.linalg.norm(foot, axis=2).max(1) >= 0.03
                )
                failed |= np.array([d.body("head").xpos[2] < 0.7 for d in students])
            j = min(i + 1, len(ticks) - 1)
            diff = observe(all_ds)
            outputs["Y"].append(
                project(diff[1 + lanes :] - diff[:1], cols, scale, axes[j])
            )
            deviation = (diff[1 : 1 + lanes] - diff[:1])[
                :, net.indices.numpy()
            ] / net.scale.numpy()
            remote = np.linalg.norm(deviation, axis=1) >= radius[j]
            outputs["invalid"].append(failed)
            outputs["remote"].append(remote)
            fresh = failed | remote
            if i % 24 == 0:
                print(
                    i,
                    int(failed.sum()),
                    int(remote.sum()),
                    round(time.monotonic() - begin, 2),
                    flush=True,
                )
    finally:
        pool.close()
    active = np.sum(~np.array(outputs["fresh"]))
    report = {
        "family": family,
        "steps": int(sum(ticks) * (2 * lanes + 1)),
        "reps": cfg.get("reps", 1),
        "seed": seed,
        "lanes": lanes,
        "low": low,
        "high": high,
        "hold_error": hold_error,
        "visitor_dtype": str(net.center.dtype),
        "student": hashlib.sha256(actor.read_bytes()).hexdigest(),
        "source": cfg["actions"],
        "initial": cfg["initial"],
        "block": cfg["block"],
        "interior": cfg.get("interior", False),
        "history": cfg["history"],
        "probe": cfg["probe"],
        "mujoco": mj.__version__,
        "active": int(active),
        "invalid": int(np.sum(outputs["invalid"])),
        "remote": int(np.sum(outputs["remote"])),
        "restored": int(np.sum(outputs["fresh"][1:])),
        "seconds": time.monotonic() - begin,
    }
    if continuous_limits:
        report["continuous_limits"]=True
    np.savez(out / "branches.npz", **outputs, sigma=sigmas)
    (out / "config.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["web", "folder", "actor", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument("--lanes", type=int, default=96)
    p.add_argument("--family", action="store_true")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--seed", type=int, default=239)
    p.add_argument("--low", type=float, default=1e-5)
    p.add_argument("--high", type=float, default=1e-3)
    a = vars(p.parse_args())
    m = model()
    with np.load(a.pop("web"), allow_pickle=False) as f:
        x = stand_state(m, f)
    collect_visits(m, x, **a)
