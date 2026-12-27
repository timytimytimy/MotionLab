"""Paired native rollouts. Only the independently recovered suffix is a label."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import torch
from high_knee import check_model, model_id
from lifters_corpus import admit, validate_pair
from lifters_direct import Direct
from lifters_rebase import precise_rows
from lifters_recovery import DIRECTIONS
from squat_distill import simulate
from web_body import KEY
from web_calibration import validate_glute
from web_learn import setup
from web_plan import run
from web_ppo import fingerprint, load


class Pulse:
    """A disclosed disturbance at the torso COM, strictly before the branch."""

    def __init__(self, start, vector):
        self.start = start
        self.vector = np.array([*vector, 0.0])
        self.impulse = np.zeros(3)
        self.work = 0.0

    def apply(self, m, d, k):
        dt = m.opt.timestep
        if not self.start * 20 <= k < (self.start + 5) * 20:
            return None
        if dt != 0.0005:
            raise ValueError("unexpected simulation frequency")
        torso = m.body("torso").id
        tau = np.zeros(m.nv)
        mj.mj_applyFT(m, d, self.vector, np.zeros(3), d.xipos[torso], torso, tau)
        d.qfrc_applied += tau
        self.impulse += dt * self.vector
        self.work += dt * float(tau @ d.qvel)
        return self.vector


def perturb(u, names, event, start):
    prefix = u[: start + 5].copy()
    if event == "asymmetry":
        mask = [i for i, name in enumerate(names) if name.endswith("_r")]
        prefix[start:, mask] *= 0.85
    if event in ("early", "late"):
        # Advance or delay the muscle sequence. No state or velocity edits.
        offset = 2 if event == "early" else -2
        prefix[start:] = u[start + offset : start + offset + 5]
    return prefix


@torch.no_grad()
def recover(a):
    torch.set_num_threads(1)
    root = a.parent.parent.parent
    ck = load(a.source)
    saved = torch.load(a.student, map_location="cpu", weights_only=True)
    if (
        saved["source"] != fingerprint(a.source)
        or saved["kind"] != "direct"
        or saved["knee_model"] != model_id()
    ):
        raise ValueError("student lineage")
    net = Direct(ck["state"], 0.001)
    net.load_state_dict(saved["policy"])
    net.eval()
    # Use the original student's feature convention for the counterfactual.
    from live_feedback import PreciseMuscles, fixture

    model = fixture(False).compile()
    geo = PreciseMuscles(model)

    def predict(row, context):
        x = precise_rows(row[None, :2686].double().clone(), geometry=(model, geo))
        return (
            net(torch.cat([x, torch.tensor(context)[None]], 1))[0]
            .mean[0]
            .clamp(0, 1)
            .numpy()
        )

    os.environ[KEY] = str(root / "clip.json")
    with np.load(a.parent) as parent:
        check_model(parent)
        stance, goal, r = admit(parent, ck["names"])
        if r or not 2 <= a.start < len(parent["u"]) - 8 or not 0 < a.force <= 20:
            raise ValueError("invalid branch")
        prefix = perturb(parent["u"], parent["names"], a.event, a.start)
        parent_q = parent["qpos"]
        release = a.start + 4
        nominal_vz = float(parent["metrics"][release, 1])
    c = json.loads((root / "clip.json").read_text())["clips"][0]
    vector = np.array(DIRECTIONS.get(a.event, (0, 0))) * a.force

    def pulse():
        return Pulse(a.start, vector)

    stop = len(prefix) + a.visits
    a.out.mkdir(parents=True, exist_ok=False)
    t = setup(goal, stance)
    try:
        baseline = pulse()
        student = simulate(
            t,
            prefix,
            a.out / "student.npz",
            pulse=baseline,
            student=(len(prefix), predict),
        )
        print("student", student, flush=True)
        if student["reason"] not in ("fall", "timeout") or student["n"] <= stop:
            return
        with np.load(a.out / "student.npz") as data:
            prefix = data["u"][:stop]
            failed = data["metrics"][stop:]
            measured_vz = float(data["metrics"][release, 1])
            branch_physical = data["physical"][: stop + 1]
            branch_q = data["qpos"][: stop + 1]
            branch_act = data["act"][: stop + 1]
        np.testing.assert_array_equal(parent_q[: a.start + 1], branch_q[: a.start + 1])
        if np.array_equal(parent_q[release + 1], branch_q[release + 1]):
            raise ValueError("unchanged state")
        proposal = a.out / "plan.npz"
        args = SimpleNamespace(
            root=root / "run",
            out=proposal,
            stance=stance,
            goal=goal,
            style=c["style"],
            window=4,
            reg=1.0,
            refine=None,
            pressure=True,
            finish=True,
            settle=True,
            cone=True,
            segment=True,
            isometric=False,
            centroid=False,
            balance_load=False,
            support=False,
            stationary_feet=False,
        )
        run(args, branch=prefix, pulse=pulse())
        with np.load(proposal) as plan:
            check_model(plan)
            if str(plan["reason"]) != "recovered":
                return
            u = plan["u"]
            expected = plan["qpos"]
        replay = pulse()
        result = simulate(t, u, a.out / "replay.npz", pulse=replay)
        if result["reason"] != "recovered" or result["lock"] < 50:
            raise ValueError("unverified")
        np.testing.assert_allclose(replay.impulse[:2], vector * 0.05, atol=1e-12)
        np.testing.assert_array_equal(replay.impulse, baseline.impulse)
        with np.load(a.out / "replay.npz") as d:
            np.testing.assert_array_equal(d["qpos"], expected)
            np.testing.assert_array_equal(expected[: stop + 1], branch_q)
            np.testing.assert_array_equal(d["act"][: stop + 1], branch_act)
            np.testing.assert_array_equal(d["physical"][: stop + 1], branch_physical)
            np.testing.assert_array_equal(d["u"][:stop], prefix)
            validate_glute(t.env.m, mj.MjData(t.env.m), expected)
            info = {
                "parent": fingerprint(a.parent),
                "student": fingerprint(a.student),
                "event": a.event,
                "start": a.start,
                "stop": stop,
                "visits": a.visits,
                "stance": stance,
                "goal": goal,
                "baseline": student["reason"],
                "score": int(result["reason"] == "recovered"),
                "anchor": int(student["reason"] == "recovered"),
                "impulse_Ns": replay.impulse.tolist(),
                "work_J": replay.work,
                "force_N": vector.tolist(),
                "nominal_vz_m_s": nominal_vz,
                "release_vz_m_s": measured_vz,
            }
            passed = d["metrics"][stop:]
            validate_pair(info, failed, passed)
            fields = {
                k: d[k]
                for k in (
                    "knee_model",
                    "names",
                    "web_subject",
                    "web_kg",
                    "web_measured",
                    "web_ratio",
                    "context",
                    "contact",
                )
            }
            x = d["x"][stop:, :2686].astype(float)
            x = np.column_stack([x, np.tile(d["context"], (len(x), 1))])
            np.savez(
                a.out / "verified.npz",
                **fields,
                metadata=json.dumps(info),
                student_metrics=failed,
                metrics=passed,
                prefix=prefix,
                x=x,
                physical=d["physical"][stop:],
                u=d["u"][stop:],
                qpos=expected[stop:],
                depth=d["depth"][stop:],
                act=d["act"][stop:],
            )
            print("accepted", len(x), info, flush=True)
    finally:
        t.env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "student", "parent", "out"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--event", required=True, choices=[*DIRECTIONS, "early", "late", "asymmetry"]
    )
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--force", type=float, default=6.0)
    p.add_argument("--visits", type=int, choices=range(4), default=1)
    recover(p.parse_args())
