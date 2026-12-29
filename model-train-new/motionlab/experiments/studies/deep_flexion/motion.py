"""First find a fully physical high-flexion trajectory, not a controlled replay."""

import argparse
import json
from pathlib import Path
import shlex
import sys
import time

import numpy as np

from motionlab.body.anatomy import stand_state
from motionlab.body.physics import independent, mj
from motionlab.body.subjects import standing, Shape
from motionlab.data.artifacts import sha, store
from motionlab.data.examples import provenance
from motionlab.data.reference import Posture, smooth_path
from motionlab.data.search import initial_guess, reference
from motionlab.experiments.scratch import revision
from motionlab.tasks.squat_progress import BLOCK, PERIOD
from motionlab.training.guided import improve
from .anatomy import assemble, source, fingerprint
from .profile import hint, assess


def target(m, stand, a):
    body = Posture(m, stand)
    seed = hint(a.web, body)
    row, end = assess(
        m,
        body,
        seed,
        a.goal + 2.5,
        a.compression,
        a.reserve,
        a.drift,
        a.spine,
        a.balance,
        a.head,
    )
    print("IK", row, flush=True)
    raw = []
    for t in np.linspace(0.0, 1.0, 26):
        fraction = 0.5 * (1 - np.cos(np.pi * t))
        body.set(body.start + fraction * (end - body.start))
        raw.append(body.d.qpos.copy())
    path = smooth_path(
        body, raw, a.goal + 2.5, total=400, lim=a.reserve, reserve=a.drift
    )
    q = []
    for y in path(np.linspace(0.0, 1.0, 201)):
        body.set(y)
        q.append(body.d.qpos.copy())
    ref = a.out / "reference.npz"
    np.savez(ref, qpos=np.array(q + q[-2::-1]), duration=400, goal=a.goal)
    return reference(ref, m, 400, PERIOD - 400), row


def anatomy_metrics(m, roll, grade):
    result = dict(grade)
    peak = grade["bottom_tick"]
    if not peak:
        result.update(atg_contact=0)
        return result
    states = roll["states"]
    d = mj.MjData(m)
    d.qpos[:] = states[peak, : m.nq]
    mj.mj_forward(m, d)
    lum = m.joint("flex_extension").qposadr[0]
    result["lumbar_change_deg"] = np.degrees(states[peak, lum] - states[0, lum])
    for side in "rl":
        j = m.tendon("thigh_calf_" + side).id
        length = m.tendon_lengthspring[j, 0] - d.ten_length[j]
        result["compression_" + side + "_mm"] = 1000 * length
        result["hip_ankle_" + side + "_mm"] = 1000 * np.linalg.norm(
            d.body("femur_" + side).xpos - d.body("talus_" + side).xpos
        )
        for name in (
            "hip_flexion",
            "hip_adduction",
            "hip_rotation",
            "knee_angle",
            "ankle_angle",
        ):
            result[name + "_" + side + "_deg"] = np.degrees(
                d.joint(name + "_" + side).qpos[0]
            )
    result["atg_contact"] = int(
        grade["success"] and all(result["compression_" + s + "_mm"] > 0 for s in "rl")
    )
    if grade["uninterrupted_ticks"] < len(states) - 1:
        q = states[grade["uninterrupted_ticks"] + 1, : m.nq]
        ks = independent(m)
        y = q[m.jnt_qposadr[ks]]
        idx = np.minimum(y - m.jnt_range[ks, 0], m.jnt_range[ks, 1] - y).argmin()
        result["nearest_joint"] = m.joint(ks[idx]).name
    return result


def run(a):
    began = time.perf_counter()
    a.out.mkdir(parents=True, exist_ok=False)
    model = assemble(source(a.archive), Shape(*a.shape))
    init = standing(model, a.web, a.width, pitch=a.pitch)
    x = stand_state(model, init)
    info = dict(
        command=shlex.join([sys.executable, "-m", __spec__.name, *sys.argv[1:]]),
        revision=revision(),
        measurements=sha(a.archive),
        mujoco=mj.__version__,
        body=provenance(model),
        fingerprint=fingerprint(model),
        width=a.width,
        pitch=a.pitch,
        shape=a.shape,
        goal=a.goal,
        alignment=dict(
            compression=a.compression,
            reserve=a.reserve,
            drift=a.drift,
            spine=a.spine,
            balance=a.balance,
            minimum_head=a.head,
        ),
    )
    store(a.out / "config.json", info)
    ref, row = target(model, init["stand"], a)
    store(a.out / "kinematic.json", row)
    print("kinematics", time.perf_counter() - began, flush=True)
    proposal = initial_guess(model, ref, x, BLOCK, a.windows, shear=a.shear)
    prefix = None
    if a.continue_from:
        folder = a.continue_from
        prev = json.loads((folder / "config.json").read_text())
        report = json.loads((folder / "summary.json").read_text())
        if any(
            prev.get(k) != info[k]
            for k in ("body", "width", "pitch", "shape", "goal", "measurements")
        ):
            raise ValueError("Incompatible body or goal for suffix search")
        if (
            sha(folder / "movement.npz") != report["candidate"]
            or a.resume_tick <= 0
            or a.resume_tick > report["grade"]["uninterrupted_ticks"]
        ):
            raise ValueError("Require a verified, uninterrupted muscle-only prefix")
        with np.load(folder / "movement.npz", allow_pickle=False) as f:
            prefix = f["u"][: a.resume_tick]
            np.testing.assert_array_equal(f["states"][0], x)
        info.update(prefix=report["candidate"], resume_tick=a.resume_tick)
        store(a.out / "config.json", info)
    t = time.perf_counter()
    with (a.out / "curve.jsonl").open("x") as stream:

        def report(line):
            print(json.dumps(line), file=stream, flush=True)
            if line["tick"] % 20 == 0:
                print(line, flush=True)

        r, grade, steps = improve(
            model,
            x,
            ref,
            proposal,
            threads=a.threads,
            iterations=a.iterations,
            windows=a.windows,
            report=report,
            carry=a.carry,
            goal=a.goal,
            prefix=prefix,
            continuous_limits=a.continuous_limits,
        )
    grade = anatomy_metrics(model, r, grade)
    np.savez_compressed(a.out / "movement.npz", **r)
    summary = dict(
        grade=grade,
        steps=steps,
        setup_s=t - began,
        search_and_review_s=time.perf_counter() - t,
        candidate=sha(a.out / "movement.npz"),
    )
    store(a.out / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("web", "archive", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--width", type=int, default=450)
    p.add_argument("--pitch", type=float, default=25.0)
    p.add_argument("--shape", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    p.add_argument("--goal", type=float, default=480.0)
    p.add_argument("--compression", type=float, default=3.0)
    p.add_argument("--reserve", type=float, default=1.5)
    p.add_argument("--spine", type=float, default=14.0)
    p.add_argument("--balance", type=float, default=1.6)
    p.add_argument("--drift", type=float, default=16.0)
    p.add_argument("--head", type=float, default=0.0)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--windows", type=int, default=3)
    p.add_argument("--iterations", type=int, default=2)
    p.add_argument("--carry", action="store_true")
    p.add_argument("--shear", action="store_true")
    p.add_argument("--continue-from", type=Path)
    p.add_argument("--resume-tick", type=int, default=360)
    p.add_argument("--continuous-limits", action="store_true")
    run(p.parse_args())
