"""Training-only short-horizon derivatives of muscle commands in native MuJoCo.

One impulse per free-muscle direction. Every probe starts at a state reached
by actual integration. Its measured effect is also used at later decisions.
"""

import numpy as np

from motionlab.body.anatomy import Anatomy
from motionlab.body.physics import tangent, mj
from motionlab.data.search import mechanics, initial
from motionlab.tasks.squat_progress import BLOCK, PERIOD
from motionlab.infra.native_batch import NativeBatch


class Output:
    def __init__(self, m):
        self.a = Anatomy(m)
        self.vi, self.qi = tangent(m)
        self.joints = np.arange(7, len(self.qi))
        self.com = len(self.qi) + len(self.vi)
        self.foot = self.com + 6
        self.hip = self.foot + 12

    def window(self, batch):
        from motionlab.infra.native_batch import Window

        a = self.a
        return Window(batch, self.qi, self.vi, [*a.feet, *a.hips, *a.shins, a.head])

    def sampled(self, trace):
        # Selected body positions, in the same order as window().
        d = self.foot
        point = trace[..., d:-16].reshape(*trace.shape[:-1], 9, 3)
        obs = np.concatenate(
            (trace[..., : self.hip], point[..., 4:6, 2] - point[..., 6:8, 2]), axis=-1
        )
        loads = trace[..., -16:-1].reshape(*trace.shape[:-1], 5, 3)
        return obs, point[..., 8, 2], trace[..., -1], loads

    def __call__(self, ds):
        a = self.a
        for d in ds:
            mj.mj_subtreeVel(d.model, d)
        p = np.stack([d.xpos for d in ds])
        return np.column_stack(
            [
                np.stack([d.qpos for d in ds])[:, self.qi],
                np.stack([d.qvel for d in ds])[:, self.vi],
                np.stack([d.subtree_com[1] for d in ds]),
                np.stack([d.subtree_linvel[1] for d in ds]),
                p[:, a.feet, :].reshape(len(ds), -1),
                p[:, a.hips, 2] - p[:, a.shins, 2],
            ]
        )


def directions(m, d, u, eps):
    z = mechanics(m, d)
    margin = np.minimum(u, 1 - u)
    # Normalise available drives without changing the physical control bounds.
    cost = np.minimum(1.0, margin / 0.04)
    w = cost[:, None] * z
    return z, w @ np.linalg.pinv(z.T @ w, rcond=1e-7)


def measure(m, x, run, horizon, threads, eps, *, output=Output):
    step_ticks = np.diff(np.r_[np.arange(0, PERIOD, BLOCK), PERIOD])
    controls = run["u"][::BLOCK]
    np.testing.assert_array_equal(np.repeat(controls, step_ticks, axis=0), run["u"])
    d = initial(m, x)
    out = output(m)
    count = 2 * len(Anatomy(m).idx)
    ds = [mj.MjData(m) for _ in range(count)]
    jac = []
    axes = []
    signal = [out([d])[0]]
    batch = NativeBatch(m, ds, threads)
    centre = NativeBatch(m, [d], 1)
    ticks = steps = 0
    try:
        for i, u in enumerate(controls):
            z, prop = directions(m, d, u, eps)
            axes.append(z)
            probes = np.clip(u + eps * np.r_[prop.T, -prop.T], 0, 1)
            dc = (probes[: count // 2] - probes[count // 2 :]) @ z
            inverse = np.linalg.pinv(dc, rcond=1e-6)
            for b in ds:
                mj.mj_copyData(b, m, d)
            row = []
            for j in range(i, min(i + horizon, len(controls))):
                actions = (
                    probes if j == i else np.broadcast_to(controls[j], probes.shape)
                )
                for _ in range(step_ticks[j]):
                    batch.integrate(actions)
                    steps += count
                values = out(ds)
                row.append(inverse @ (values[: count // 2] - values[count // 2 :]))
            jac.append(row + [np.zeros_like(row[0])] * (horizon - len(row)))
            for _ in range(step_ticks[i]):
                centre.integrate(u[None])
                steps += 1
                ticks += 1
            signal.append(out([d])[0])
            np.testing.assert_allclose(
                np.r_[d.qpos, d.qvel, d.act], run["states"][ticks], atol=1e-9, rtol=0
            )
            if i % 20 == 0:
                print("probe", i, steps * 5, flush=True)
    finally:
        batch.close()
        centre.close()
    return dict(
        J=np.array(jac),
        axes=np.array(axes),
        values=np.array(signal),
        u=controls,
        ticks=step_ticks,
    ), steps * 5
