"""Causal observations and on-policy physical transitions at 100 Hz."""

import numpy as np
import torch

from data import FEET, STARTS, TRACK_NAMES, angles, future, geom, kin, track_ids
from physics import independent, mj, tangent
from reward import DirectionReward, direction_only_reward, reward, tracking_reward

PERIOD = 261


class Sensors:
    def __init__(self, m, stand):
        self.m = m
        self.stand = stand
        self.vid, self.qid = tangent(m)
        self.joint = m.jnt_qposadr[independent(m)]
        self.knee = [m.joint("knee_angle_" + s).qposadr[0] for s in "rl"]
        self.feet = [m.body(n).id for n in FEET]
        self.floor = m.geom("floor").id
        self.foot_map = {b: i // 2 for i, b in enumerate(self.feet)}
        d = geom(m, stand)
        self.c0 = d.subtree_com[1].copy()
        self.f0 = d.xpos[self.feet, :2].copy()
        self.yaw = angles(self.f0)

    def initial_contact(self, d):
        """There is no previous control interval at a fresh physical reset."""
        f = np.zeros(6)
        result = np.zeros(2)
        for j, c in enumerate(d.contact):
            a, b = c.geom
            if self.floor not in (a, b):
                continue
            side = self.foot_map.get(self.m.geom_bodyid[b if a == self.floor else a])
            if side is not None:
                mj.mj_contactForce(self.m, d, j, f)
                result[side] += (1 if a == self.floor else -1) * (
                    f[:3] @ c.frame.reshape(3, 3)
                )[2]
        return result

    def read(self, ds):
        for d in ds:
            mj.mj_subtreeVel(self.m, d)
        q = np.stack([d.qpos for d in ds])
        v = np.stack([d.qvel for d in ds])
        com = np.stack([d.subtree_com[1] for d in ds]) - self.c0
        feet = np.stack([d.xpos[self.feet, :2] for d in ds])
        vel = np.stack([d.subtree_linvel[1] for d in ds])
        support = np.stack([d.sensordata for d in ds]).reshape(len(ds), 2, 2).sum(2)
        return {
            "q": q,
            "dq": v,
            "depth": -com[:, 2] * 1000,
            "xy": com[:, :2] * 1000,
            "com": com,
            "foot": (feet - self.f0) * 1000,
            "yaw": np.rad2deg(angles(feet) - self.yaw),
            "v": vel * 1000,
            "support": support,
            "knee": np.rad2deg(q[:, self.knee] - self.stand[self.knee]),
            "act": np.stack([d.act for d in ds]),
            "last": np.stack([d.ctrl for d in ds]),
        }

    def obs(self, s, goal, peak, rise, *, contact=None):
        x = kin(
            s["q"][:, self.qid] - self.stand[self.qid],
            s["dq"][:, self.vid],
            s["com"],
            goal,
            peak,
            rise,
        )
        sensor = np.column_stack(
            (
                s["act"],
                s["last"],
                s["foot"].reshape(len(x), 8) / 30,
                s["yaw"] / 15,
                (s["support"] if contact is None else contact) / 400,
                s["v"] / 500,
            )
        )
        return torch.from_numpy(np.column_stack((x, sensor)).astype("f"))

    def outcome(self, s):
        return future(s["q"][:, self.joint], s["com"])


class PoseReference:
    """Training-only lookup keyed by the exact reset row and physical time."""

    def __init__(self, m, web):
        if "track_names" not in web or tuple(web["track_names"]) != TRACK_NAMES:
            raise ValueError("Rebuild Web library with data.py for joint tracking")
        self.ids = track_ids(m)
        self.stand = web["stand"][self.ids]
        self.angles = web["train_angles"]
        self.clips = web["train_clips"]
        self.index = web["reset_ref"]
        pool = web["reset"]
        self.phase = pool[:, 1].astype(int)
        if self.index.shape != (len(pool), 2):
            raise ValueError("Reset rows must match reference indices")
        clip, start = self.index.T
        if (
            np.any(self.index < 0)
            or np.any(clip >= len(self.clips))
            or np.any(start >= self.clips[clip, 2])
            or not np.array_equal(self.clips[clip, 0], pool[:, 0])
            or not np.allclose(
                self.angles[clip, start], pool[:, 5 + self.ids], rtol=0, atol=1e-10
            )
        ):
            raise ValueError("Reset pose and reference frame do not agree")

    def at(self, rows, age):
        clip, start = self.index[rows].T
        frame = start + age
        length = self.clips[clip, 2]
        return self.angles[clip, np.minimum(frame, length - 1)], frame < length


class Batch:
    def __init__(
        self,
        m,
        web,
        seed,
        n=20,
        *,
        tracking=False,
        initial_rows=None,
        coach=None,
        credit=None,
        ground=False,
        progress=False,
        archive=False,
        min_future=0,
        threads=0,
    ):
        self.coach = coach
        self.credit = credit
        self.sense = Sensors(m, web["stand"])
        self.m = m
        self.pool = web["reset"]
        self.profile = "tracking" if tracking is True else tracking
        if self.profile and self.profile not in (
            "tracking",
            "broad",
            "direction",
            "sign",
        ):
            raise ValueError("Unknown tracking reward")
        self.motion = (
            DirectionReward(n, len(TRACK_NAMES))
            if self.profile == "direction"
            else None
        )
        self.reference = PoseReference(m, web) if self.profile else None
        if initial_rows is not None:
            n = len(initial_rows)
        if progress:
            from phase_reference import ProgressReference

            if self.profile != "sign":
                raise ValueError("Progress matching requires direction-only tracking")
            self.reference = ProgressReference(m, web, n)
        self.progress = progress
        self.contact = np.zeros((n, 2)) if ground else None
        self.rows = np.zeros(n, int)
        self.rng = np.random.default_rng(seed)
        self.ds = [mj.MjData(m) for _ in range(n)]
        self.age = np.zeros(n, int)
        self.role = np.resize(STARTS, n)
        if initial_rows is not None:
            self.role = self.pool[initial_rows, 1].astype(int)
        self.count = np.zeros(5, int)
        self.goal, self.peak, self.rise, self.hold = np.zeros((4, n))
        self.physical_steps = 0
        self.noise_age = np.zeros(n, int)
        self.archive = None
        if min_future and not archive:
            raise ValueError("Screening requires an archive")
        if archive:
            from visit_archive import VisitArchive

            if initial_rows is not None or self.profile != "sign" or self.coach is None:
                raise ValueError("Visited states require online direction training")
            self.archive = VisitArchive(m, self.role, seed + 312, min_future=min_future)
            # A restored row still uses its source Web reference, but it
            # never counts as a standing start or a standing turnaround.
            self.coach.reset_roles = self.role
        self.native = None
        if threads < 0:
            raise ValueError("threads must be nonnegative")
        if threads:
            from native_batch import NativeBatch

            self.native = NativeBatch(m, self.ds, threads)
        for i in range(n):
            self.reset(i, None if initial_rows is None else initial_rows[i])
        self.current = self.sense.read(self.ds)
        self.force = np.zeros(6)
        self.foot_map = {b: i // 2 for i, b in enumerate(self.sense.feet)}

    def reset(self, i, initial_row=None):
        m, d = self.m, self.ds[i]
        slot = self.role[i]
        random_reset = initial_row is None
        if random_reset:
            samples = np.flatnonzero(self.pool[:, 1] == slot)
            initial_row = samples[self.rng.integers(len(samples))]
        self.rows[i] = initial_row
        row = self.pool[self.rows[i]]
        self.goal[i], self.peak[i], self.rise[i] = row[[0, 2, 3]]
        self.hold[i] = self.age[i] = 0
        if self.motion is not None:
            self.motion.reset(i)
        if self.coach is not None:
            self.coach.reset(i)
        if self.credit is not None:
            self.credit.reset(i)
        self.count[slot] += 1
        self.noise_age[i] = 0
        if self.archive is not None and not random_reset:
            self.archive.active[i] = False
        if self.archive is not None and random_reset and self.archive.restore(self, i):
            if self.contact is not None:
                self.contact[i] = self.archive.support[i]
            return
        mj.mj_resetData(m, d)
        mj.mj_setState(m, d, np.r_[0.0, row[5:]], mj.mjtState.mjSTATE_FULLPHYSICS)
        d.ctrl[:] = d.act
        mj.mj_forward(m, d)
        if self.contact is not None:
            self.contact[i] = self.sense.initial_contact(d)

    def obs(self):
        return self.sense.obs(
            self.current, self.goal, self.peak, self.rise, contact=self.contact
        )

    def integrate(self, commands):
        if self.native is not None:
            loads = self.native.integrate(commands)
            self.physical_steps += 5 * len(self.ds)
            return loads
        m = self.m
        loads = np.zeros((len(self.ds), 5, 3))
        for i, d in enumerate(self.ds):
            d.ctrl[:] = commands[i]
            before = d.time
            for t in range(5):
                mj.mj_step(m, d)
                for j, c in enumerate(d.contact):
                    a, b = c.geom
                    if self.sense.floor not in (a, b):
                        continue
                    body = m.geom_bodyid[b if a == self.sense.floor else a]
                    k = self.foot_map.get(body, 2)
                    mj.mj_contactForce(m, d, j, self.force)
                    loads[i, t, k] += (1 if a == self.sense.floor else -1) * (
                        self.force[:3] @ c.frame.reshape(3, 3)
                    )[2]
            if any(w.number for w in d.warning) or abs(d.time - before - 0.01) > 1e-8:
                warning = [
                    (mj.mjtWarning(j).name, int(w.lastinfo))
                    for j, w in enumerate(d.warning)
                    if w.number
                ]
                raise RuntimeError(
                    f"invalid physical transition, stopping batch: slot={i}, "
                    f"reset_row={self.rows[i]}, phase={self.role[i]}, "
                    f"goal_mm={self.goal[i]:g}, previous_time={before:.4f}, "
                    f"next_time={d.time:.4f}, warnings={warning}"
                )
            mj.mj_forward(m, d)
        self.physical_steps += len(self.ds) * 5
        return loads

    def step(self, commands):
        loads = self.integrate(commands)
        cur = self.sense.read(self.ds)
        self.age += 1
        self.noise_age += 1
        prev_peak, prev_rise = self.peak, self.rise
        if self.contact is not None:
            self.contact[:] = loads[:, :, :2].mean(1)
        fail = (
            (loads[:, :, :2].min((1, 2)) <= 0)
            | (loads[:, :, 2].max(1) >= 1)
            | (np.linalg.norm(cur["foot"], axis=2).max(1) >= 30)
            | (abs(cur["xy"]).max(1) >= 30)
        )
        # Contact forces for the reward and labels are measured over the actual
        # transition. Current observations are computed before the next command.
        terms, self.peak, self.rise, self.hold = reward(
            self.current,
            cur | {"support": loads[:, :, :2].mean(1)},
            self.goal,
            self.peak,
            self.rise,
            self.hold,
            commands,
            self.current["last"],
            fail,
        )
        if self.reference is not None:
            ref = self.reference
            if self.progress:
                ref.prepare(
                    self.rows,
                    self.age,
                    self.current,
                    cur,
                    self.goal,
                    prev_peak,
                    prev_rise,
                )
            # age is now the number of completed 10 ms commands since reset.
            target, active = ref.at(self.rows, self.age)
            if self.profile in ("direction", "sign"):
                previous_target, _ = ref.at(self.rows, self.age - 1)
                score = (
                    self.motion.step
                    if self.motion is not None
                    else direction_only_reward
                )
                terms["tracking"] = score(
                    self.current["q"][:, ref.ids],
                    cur["q"][:, ref.ids],
                    previous_target,
                    target,
                    active & ~fail,
                )
            else:
                terms["tracking"] = tracking_reward(
                    cur["q"][:, ref.ids],
                    target,
                    ref.stand,
                    active & ~fail,
                    broad=self.profile == "broad",
                )
        completed = (
            (self.peak >= self.goal) & (self.hold >= 50) & (self.rise >= 0.9) & ~fail
        )
        limit = self.age >= PERIOD
        done = fail | limit | completed
        if self.coach is not None:
            terms.update(
                self.coach.step(
                    self.current,
                    cur,
                    self.goal,
                    self.age,
                    self.rows,
                    self.reference,
                    fail,
                    done,
                    completed,
                )
            )
        if self.credit is not None:
            self.credit.settle(terms, self.current, cur, self.goal, self.peak, fail)
        outcome = self.sense.outcome(cur)
        support = loads[:, :, :2].min(1) > 0
        if self.archive is not None:
            self.archive.capture(self, cur, done, loads)
        for i in np.flatnonzero(done):
            self.reset(i)
        self.current = self.sense.read(self.ds) if done.any() else cur
        return terms, done, outcome, support, fail, completed
