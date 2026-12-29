"""Run the pinned KINESIS legs/back startup path on the public training IK cache.

No hydra launch, worker management, training or checkpoint loading. Only the data
provider is substituted. Target positions/velocities are estimates, not SMPL.
"""

from __future__ import annotations

import argparse
import ast
from abc import abstractmethod
from collections import OrderedDict
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from motionlab.experiments.workspace import MIB, workdir

ROOT = Path("runs/experiments/transformer-lattice")
COMMIT = "bfee51db8207c6f494a278acc04094b59f3d4fad"
BUNDLE = "263137aee8a97b5035f108aa4cbc91905a1d07980cf34ce2296274d1610b4932"
POSES = {
    "motion_id": "88118e2498adb3ff3670ef5b7e22b96fff91c130c3add812e8aab0bba8ff4e9f",
    "time_s": "b6a216b5bab7db20325b1c7a4d410b08728f5641ccd343c43b0ca2b726161085",
    "qpos": "da4e4e544526960ab80ad36afed49bcb3ba512857d31e7a8e4a3347ab57d774e",
}
SOURCES = (
    "utils/tracking_constants",
    "utils/np_transform_utils",
    "env/myolegs_base_env",
    "env/myolegs_env",
    "env/myolegs_task",
    "env/myolegs_im",
    "learning/policy",
    "learning/running_norm",
    "learning/mlp",
    "learning/policy_lattice",
    "learning/learning_utils",
    "agents/agent",
)
YAMLS = {
    "": "config_legs_back",
    "env": "env/env_im",
    "learning": "learning/im_mlp",
    "run": "run/train_run_legs_back",
}
XML = "data/xml/legs_back/leg_soccer/myolegs_soccer.xml"
ASSETS = (
    "myohead_simple_assets myohead_rigid_chain myolegs_assets myolegs_muscle "
    "myolegs_tendon myolegs_chain myotorso_assets myotorso_chain"
).split()
MESHES = (
    [
        f"{side}_{part}"
        for side in "rl"
        for part in "pelvis femur tibia fibula talus foot bofoot patella".split()
    ]
    + ["sacrum", "thorax", "hat_cervical", "hat_jaw", "hat_skull"]
    + [f"lumbar{i}" for i in range(1, 6)]
    + [f"thoracic{i}_s" for i in range(1, 13)]
)
TOUCH = slice(377, 381)


def bundle(folder):
    """Validate the actual source bytes used by the isolated interpreter."""
    root = Path(folder).resolve(strict=True)
    paths = ["src/" + key + ".py" for key in SOURCES]
    paths.extend("cfg/" + key + ".yaml" for key in YAMLS.values())
    paths.append(XML)
    assets = Path(XML).parent / "soccer_assets"
    paths.extend((assets / (stem + ".xml")).as_posix() for stem in ASSETS)
    meshes = assets.parents[1] / "meshes"
    paths.extend((meshes / (stem + ".stl")).as_posix() for stem in MESHES)
    h = sha256()
    records = {}
    for name in sorted(paths):
        file = root / name
        if file.resolve() != file:
            raise ValueError("Expected regular upstream source files")
        data = file.read_bytes()
        h.update(name.encode() + b"\0" + sha256(data).digest())
        records[name] = data
    if len(records) != 63 or h.hexdigest() != BUNDLE:
        raise ValueError(
            f"Unexpected KINESIS source or assets. Use the pinned {COMMIT} subset."
        )
    return records


def upstream(folder):
    """Load only exact, hash-checked declarations. Exclude launchers and management."""
    files = bundle(folder)
    import gymnasium
    from easydict import EasyDict
    import mujoco
    import yaml

    cfg = EasyDict(yaml.safe_load(files["cfg/config_legs_back.yaml"]))
    for key, name in YAMLS.items():
        if key:
            cfg[key] = EasyDict(yaml.safe_load(files["cfg/" + name + ".yaml"]))
    if cfg.run.xml_path != XML:
        raise ValueError("Unexpected XML")
    cfg.run.xml_path = str(Path(folder).resolve() / XML)
    cfg.learning.actor_type = "lattice"
    ns = dict(
        __name__="pinned_kinesis",
        gym=gymnasium,
        torch=torch,
        nn=torch.nn,
        MultivariateNormal=torch.distributions.MultivariateNormal,
        np=np,
        mujoco=mujoco,
        sRot=Rotation,
        OrderedDict=OrderedDict,
        EasyDict=EasyDict,
        abstractmethod=abstractmethod,
    )
    for key in SOURCES:
        path = "src/" + key + ".py"
        tree = ast.parse(files[path], filename=path)
        decl = []
        for node in tree.body:
            if key == "utils/tracking_constants" and isinstance(node, ast.Assign):
                decl.append(node)
            if isinstance(node, ast.ClassDef):
                if node.name == "Agent":
                    decl.extend(
                        x
                        for x in node.body
                        if isinstance(x, ast.FunctionDef)
                        and x.name in {"preprocess_obs", "preprocess_actions"}
                    )
                elif key != "learning/learning_utils":
                    decl.append(node)
            if isinstance(node, ast.FunctionDef) and node.name != "main":
                if key != "learning/learning_utils" or node.name == "rescale_actions":
                    decl.append(node)
        module = ast.Module(body=decl, type_ignores=[])
        exec(compile(module, path, "exec"), ns)
        if key == "utils/np_transform_utils":
            ns["npt_utils"] = SimpleNamespace(**{fn.name: ns[fn.name] for fn in decl})
    return SimpleNamespace(**ns, cfg=cfg)


def pose_data(path):
    with np.load(path, allow_pickle=False) as data:
        out = {k: data[k] for k in POSES}
    for key, arr in out.items():
        if sha256(arr.tobytes()).hexdigest() != POSES[key]:
            raise ValueError("Expected official KINESIS legs/back train pose cache")
    return out


class CacheFK:
    """Single-motion fixture. Current root pose is exact, target markers estimated."""

    def __init__(self, env, data, motion_id):
        import mujoco

        model = env.mj_model
        ids = data["motion_id"] == motion_id
        self.q = data["qpos"][ids]
        self.t = data["time_s"][ids]
        self.motion_id = motion_id
        if len(self.t) < 2 or not np.all(np.diff(self.t) > 0):
            raise ValueError("Expected chronological IK poses from a single motion")
        self.initial_rot = Rotation.from_euler("XYZ", [-np.pi / 2, 0, -np.pi / 2])
        body = [model.body(x).id for x in env.tracked_bodies]
        self.smpl = env.smpl_tracked_ids
        self.x = np.zeros((len(self.t), 24, 3))
        self.rot = np.zeros((len(self.t), 24, 4))
        self.rot[..., 0] = 1.0
        self.vel = np.zeros((len(self.t), model.nv))
        scratch = mujoco.MjData(model)
        for i, q in enumerate(self.q):
            scratch.qpos[:] = q
            mujoco.mj_kinematics(model, scratch)
            self.x[i, self.smpl] = scratch.xpos[body]
            self.rot[i, self.smpl] = scratch.xquat[body]
            # Same motion only. Round-trip through the upstream root frame.
            lo, hi = max(0, i - 1), min(len(self.t) - 1, i + 1)
            mujoco.mj_differentiatePos(
                model, self.vel[i], self.t[hi] - self.t[lo], self.q[lo], self.q[hi]
            )
        self.dx = np.gradient(self.x, self.t, axis=0)

    def sample_motions(self):
        return np.array([self.motion_id])

    def get_motion_length(self, ids):
        return np.array([self.t[-1]])

    def get_motion_state_intervaled(self, ids, times, offset=None):
        if list(ids) != [self.motion_id] or np.any(offset):
            raise ValueError("Only one cached motion without offset is available")
        t = float(np.clip(times[0], self.t[0], self.t[-1]))
        i = int(
            np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, len(self.t) - 2)
        )
        u = (t - self.t[i]) / (self.t[i + 1] - self.t[i])

        def between(arr):
            return ((1 - u) * arr[i] + u * arr[i + 1])[None]

        # Only qpos and qvel at reset feed the upstream environment.
        # The returned root and quaternion are used only at exact reset times.
        # The active task observes and scores interpolated marker positions and velocities.
        q = self.q[i].copy()
        r = Rotation.from_quat(q[[4, 5, 6, 3]]) * self.initial_rot.inv()
        q[3:7] = np.roll(r.as_quat(), 1)
        v = self.vel[i].copy()
        v[3:6] = self.initial_rot.apply(v[3:6])
        return dict(
            qpos=q[None],
            qvel=v[None],
            xpos=between(self.x),
            body_vel=between(self.dx),
            xquat=self.rot[i : i + 1],
        )


def environment(api, data, motion_id):
    class Fixture(api.MyoLegsIm):
        def setup_motionlib(self):
            self._sampled_motion_ids = np.array([0])
            self._motion_start_times = np.zeros(1)
            self._motion_start_times_offset = np.zeros(1)
            self.motion_lib = CacheFK(self, data, motion_id)

        def load_initial_pose_data(self):
            lib = self.motion_lib
            self.initial_pos_data = {motion_id: dict(zip(lib.t, lib.q, strict=True))}

    return Fixture(api.cfg)


def setup_policy(api, env, seed):
    torch.manual_seed(seed)
    actor = api.PolicyLattice(
        api.cfg,
        action_dim=env.mj_model.nu,
        latent_dim=512,
        state_dim=env.observation_space.shape[0],
    ).eval()
    return SimpleNamespace(
        policy_net=actor,
        np_dtype=np.float32,
        clip_obs=api.cfg.learning.clip_obs,
        clip_actions=api.cfg.env.clip_actions,
        actions_low=env.action_space.low,
        actions_high=env.action_space.high,
    )


def step(api, env, agent, obs, mean=False):
    x = torch.from_numpy(api.preprocess_obs(agent, obs)).to(torch.float32)
    raw = agent.policy_net.select_action(x, mean)[0].numpy()
    mapped = api.preprocess_actions(agent, raw)
    obs, reward, terminated, truncated, info = env.step(mapped)
    return raw, obs, float(reward), bool(terminated), bool(truncated), info


def joint_groups(m):
    import mujoco as mj

    dependent = (
        m.eq_obj1id[(m.eq_type == mj.mjtEq.mjEQ_JOINT) & m.eq_active0.astype(bool)]
        if hasattr(m, "eq_active0")
        else m.eq_obj1id[m.eq_type == mj.mjtEq.mjEQ_JOINT]
    )
    limited = np.flatnonzero(m.jnt_limited)
    independent = np.setdiff1d(limited, dependent)
    knee = np.array([m.joint("knee_angle_" + side).id for side in "rl"])
    hinge = limited[m.jnt_type[limited] == mj.mjtJoint.mjJNT_HINGE]
    slide = limited[m.jnt_type[limited] == mj.mjtJoint.mjJNT_SLIDE]
    if not set(knee).issubset(independent) or not set(independent).issubset(hinge):
        raise ValueError("Unexpected knee dependencies")
    return knee, independent, hinge, slide


def margins(m, d, groups):
    """Read qpos. No forward call, tolerance, termination or state change."""
    knee, independent, hinge, slide = groups
    q = d.qpos[m.jnt_qposadr]
    gap = np.minimum(q - m.jnt_range[:, 0], m.jnt_range[:, 1] - q)
    return dict(
        knee_deg=np.rad2deg(gap[knee].min()),
        independent_deg=np.rad2deg(gap[independent].min()),
        hinge_deg=np.rad2deg(gap[hinge].min()),
        slide_mm=gap[slide].min() * 1000,
        beyond=bool(np.any(gap[m.jnt_limited.astype(bool)] < 0)),
    )


def snapshot(d):
    return dict(
        act=d.act.copy(),
        ctrl=d.ctrl.copy(),
        time=np.asarray(d.time),
        qacc_warmstart=d.qacc_warmstart.copy(),
    )


def episode(api, e, a, motion, frame, seed, rep, repeat):
    m, d = e.mj_model, e.mj_data
    lib = e.motion_lib
    t = lib.t[frame]
    groups = joint_groups(m)
    mode = "mean" if rep < 0 else "sample"
    start = dict(
        motion=motion,
        frame=frame,
        start_time_s=t,
        phase="middle" if frame else "start",
        seed=seed,
        draw=rep,
        mode=mode,
        reset="reuse" if repeat else "fresh",
    )
    before = snapshot(d)
    obs, _ = e.reset(options={"start_time": t})
    if e.cur_t != 0 or e.mj_data is not d or obs.shape != (453,):
        raise ValueError("Unexpected reset")
    if not np.array_equal(obs[TOUCH], e.get_touch().astype(obs.dtype)):
        raise ValueError("Foot-contact indices in the upstream observation changed")
    if not np.allclose(d.qpos, lib.q[frame], atol=1e-10, rtol=0):
        raise ValueError("Root rotation round-trip failed")
    if not np.allclose(d.qvel[:6], lib.vel[frame, :6], atol=1e-10, rtol=0) or np.any(
        d.qvel[6:]
    ):
        raise ValueError("Unexpected velocity reset")
    initial = {
        **start,
        **{"initial_" + k: v for k, v in margins(m, d, groups).items()},
        "initial_act": d.act.mean(),
        "initial_ctrl": d.ctrl.mean(),
        "initial_time": d.time,
        "initial_nonzero": np.count_nonzero(d.act),
    }
    for key, v in snapshot(d).items():
        initial[key + "_unchanged"] = np.array_equal(v, before[key])
    if not repeat and (
        initial["initial_act"] or initial["initial_nonzero"] or np.any(d.ctrl) or d.time
    ):
        raise ValueError("First activation or control is nonzero")
    stream = seed + motion * 10000 + int(frame != 0) * 1000 + rep * 100
    torch.manual_seed(stream)
    obs0 = obs.copy()
    rows = []
    for n in range(1, 31):
        raw, obs, reward, terminated, truncated, info = step(api, e, a, obs, rep < 0)
        dist = a.policy_net.lattice_dist
        exact = (np.clip(raw, -1.0, 1.0) + 1.0) * 0.5
        map_error = np.max(np.abs(d.ctrl - exact))
        target = lib.get_motion_state_intervaled(
            [motion], [t + n * e.dt], e.global_offset
        )
        marker = e.get_body_xpos()[e.reset_bodies_id]
        discrepancy = np.linalg.norm(
            marker - target["xpos"][0, e.smpl_reset_ids], axis=-1
        )
        scalar = {k: float(np.asarray(v).item()) for k, v in info.items()}
        weighted = sum(
            scalar[k] * w
            for k, w in zip(
                ("r_body_pos", "r_vel", "upright_reward", "energy_reward"),
                (0.6, 0.2, 0.1, 0.1),
                strict=True,
            )
        )
        if (
            abs(weighted - reward) > 1e-6
            or map_error > 1e-6
            or bool(discrepancy.max() > 0.15) != terminated
            or abs(d.time - initial["initial_time"] - n / 30) > 1e-10
        ):
            raise ValueError("Upstream timing, termination, reward or control drift")
        rows.append(
            dict(
                **start,
                step=n,
                task_time_ms=1000 * n * e.dt,
                physical_time_s=d.time,
                ctrl=d.ctrl.mean(),
                act=d.act.mean(),
                reward=reward,
                **scalar,
                mean_raw=dist.loc.mean().item(),
                std_mean_raw=dist.loc.std().item(),
                marginal_sigma=dist.stddev.mean().item(),
                sample_raw=raw.mean(),
                clip_rate=float(np.mean(np.abs(raw) > 1)),
                mapping_error=map_error,
                marker_max_mm=1000 * discrepancy.max(),
                terminated=terminated,
                truncated=truncated,
                **margins(m, d, groups),
            )
        )
        if n == 1:
            ctrl0 = d.ctrl.copy()
        if terminated or truncated:
            break
    initial.update(
        rows[0],
        decisions=len(rows),
        end_act=d.act.mean(),
        end_ctrl=d.ctrl.mean(),
        end_terminated=terminated,
        end_truncated=truncated,
        survived3=len(rows) > 3,
        survived5=len(rows) > 5,
    )
    return initial, rows, obs0, ctrl0


def summary(rows):
    def rate(k, pred=lambda x: x):
        return sum(bool(pred(row[k])) for row in rows)

    def avg(k):
        return float(np.mean([row[k] for row in rows]))

    numeric = (
        "initial_act",
        "initial_ctrl",
        "act",
        "ctrl",
        "clip_rate",
        "marker_max_mm",
        "reward",
        "r_body_pos",
        "r_vel",
        "upright_reward",
        "energy_reward",
        "mean_raw",
        "marginal_sigma",
        "decisions",
        "obs_delta",
        "touch_delta",
        "non_touch_delta",
        "ctrl_delta",
    )
    return dict(
        n=len(rows),
        **{k: avg(k) for k in numeric},
        pass1=len(rows) - rate("terminated") - rate("truncated"),
        pass3=rate("survived3"),
        pass5=rate("survived5"),
        complete_episodes=sum(
            bool(r["end_terminated"] or r["end_truncated"]) for r in rows
        ),
        range_initial=rate("initial_beyond"),
        range_first=rate("beyond"),
        independent_initial=rate("initial_independent_deg", lambda x: x < 0),
        independent_first=rate("independent_deg", lambda x: x < 0),
        knee_initial=rate("initial_knee_deg", lambda x: x < 0),
        knee_first=rate("knee_deg", lambda x: x < 0),
        beyond_survived=sum(bool(r["beyond"] and not r["terminated"]) for r in rows),
        knee_survived=sum(
            bool(r["knee_deg"] < 0 and not r["terminated"]) for r in rows
        ),
        smallest_knee_deg=min(r["knee_deg"] for r in rows),
        reward_range=[min(r["reward"] for r in rows), max(r["reward"] for r in rows)],
        max_map_error=max(r["mapping_error"] for r in rows),
        **{
            k + "_unchanged": rate(k + "_unchanged")
            for k in ("act", "ctrl", "time", "qacc_warmstart")
        },
    )


@torch.no_grad()
def run(api, data, folder):
    from time import perf_counter

    start = perf_counter()
    records, steps = [], []
    for seed in (7, 19, 31):
        a = None
        for motion in range(0, 946, 135):
            n = np.count_nonzero(data["motion_id"] == motion)
            for frame in (0, n // 2):
                for draw in (0, 1, 2, 3, -1):
                    e = environment(api, data, motion)
                    if a is None:
                        a = setup_policy(api, e, seed)
                    first, trace, fobs, fctrl = episode(
                        api, e, a, motion, frame, seed, draw, False
                    )
                    second, trace2, sobs, sctrl = episode(
                        api, e, a, motion, frame, seed, draw, True
                    )
                    e.close()
                    first.update(
                        obs_delta=0.0,
                        touch_delta=0.0,
                        non_touch_delta=0.0,
                        ctrl_delta=0.0,
                    )
                    second.update(
                        obs_delta=np.max(np.abs(fobs - sobs)),
                        touch_delta=np.max(np.abs(fobs[TOUCH] - sobs[TOUCH])),
                        non_touch_delta=np.max(np.abs(np.delete(fobs - sobs, TOUCH))),
                        ctrl_delta=np.max(np.abs(fctrl - sctrl)),
                    )
                    records.extend([first, second])
                    steps.extend(trace + trace2)
            print(
                seed, motion, len(records), round(perf_counter() - start, 2), flush=True
            )
    results = {}
    for mode in ("sample", "mean"):
        for phase in ("start", "middle", "both"):
            for reset in ("fresh", "reuse"):
                matched = [
                    r
                    for r in records
                    if r["mode"] == mode
                    and r["reset"] == reset
                    and phase in (r["phase"], "both")
                ]
                results[f"{mode}-{phase}-{reset}"] = summary(matched)
    folder.csv("episodes.csv", records)
    folder.csv("steps.csv", steps)
    folder.json(
        "summary.json",
        dict(
            commit=COMMIT,
            bundle=BUNDLE,
            training_cache=POSES,
            marker_source="IK training cache FK interpolation + finite differences (no SMPL)",
            seconds=perf_counter() - start,
            episodes=len(records),
            controls=len(steps),
            mujoco=api.mujoco.__version__,
            torch=str(torch.__version__),
            numpy=np.__version__,
            results=results,
        ),
    )
    print(results["sample-both-fresh"])
    print(results["sample-both-reuse"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--poses", type=Path, default=ROOT / "upstream/legs_back_train.npz")
    p.add_argument("--name", default="kinesis-official")
    args = p.parse_args()
    if not args.name.replace("-", "_").isidentifier():
        p.error("Use a new local run name")
    torch.set_num_threads(1)
    api = upstream(args.source)
    data = pose_data(args.poses)
    with workdir(ROOT / args.name, peak=16 * MIB) as log:
        run(api, data, log)


if __name__ == "__main__":
    main()
