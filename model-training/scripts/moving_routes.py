"""CPU path transmission with material-point derivatives, no additive torque."""

import json
import sys
from contextlib import contextmanager
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from mechanics import arms, build, independent, project, setup
from paired_mechanics import MOB, digest, paired

SHOULDER = ["DELT2", "PECM1", "PECM2", "PECM3", "LAT1", "LAT2", "LAT3"]
BICEPS = ["BICshort", "BIClong"]


class Routes:
    def __init__(self, m, path, names=("DELT2",)):
        if digest(path) != MOB:
            raise ValueError(path)
        os.Logger.setLevelString("error")
        self.o = os.Model(str(path))
        self.state = self.o.initSystem()
        self.routes = {}
        for name in names:
            pts = self.o.getMuscles().get(name).getGeometryPath().getPathPointSet()
            for s in "rl":
                suffix = "" if s == "r" else "_left"
                i = m.actuator(name + suffix).id
                items = []
                for b in range(pts.getSize()):
                    p = pts.get(b)
                    moving = os.MovingPathPoint.safeDownCast(p)
                    body = p.getParentFrame().getName()
                    if body == "hand" or os.ConditionalPathPoint.safeDownCast(p):
                        raise ValueError("unmatched point")
                    owner = m.body("thorax" if body == "ground" else body + "_" + s).id
                    if moving:
                        keys = {
                            f().getName()
                            for f in [
                                moving.getXCoordinate,
                                moving.getYCoordinate,
                                moving.getZCoordinate,
                            ]
                        }
                        if len(keys) != 1:
                            raise ValueError(keys)
                        key = keys.pop()
                        items.append(
                            (
                                owner,
                                moving,
                                self.o.getCoordinateSet().get(key),
                                m.joint(key + "_" + s).id,
                            )
                        )
                    else:
                        items.append(
                            (owner, p.getLocation(self.state).to_numpy(), None, None)
                        )
                self.routes[i] = (
                    items,
                    np.array([1.0, 1.0, 1.0 if s == "r" else -1.0]),
                )

    def geometry(self, m, d, i):
        items, mirror = self.routes[i]
        points = []
        jac = []
        for body, p, c, j in items:
            if c is not None:
                c.setValue(self.state, float(d.qpos[m.jnt_qposadr[j]]), False)
                loc = p.getLocation(self.state).to_numpy()
            else:
                loc = p
            R = d.xmat[body].reshape(3, 3)
            x = d.xpos[body] + R @ (loc * mirror)
            J = np.zeros((3, m.nv))
            mj.mj_jac(m, d, J, None, x, body)
            if c is not None:
                J[:, m.jnt_dofadr[j]] += R @ (
                    p.getdPointdQ(self.state).to_numpy() * mirror
                )
            points.append(x)
            jac.append(J)
        segments = np.diff(points, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        if min(lengths) < 1e-10:
            raise ValueError("degenerate segment")
        grad = np.einsum("ij,ijk->k", segments / lengths[:, None], np.diff(jac, axis=0))
        return lengths.sum(), grad, np.asarray(points)

    def apply(self, m, d):
        if hasattr(self, "knee"):
            self.knee.apply(m, d)
        for i in self.routes:
            L, G, _ = self.geometry(m, d, i)
            start = d.moment_rowadr[i]
            window = slice(start, start + d.moment_rownnz[i])
            ids = d.moment_colind[window]
            if np.max(abs(np.delete(G, ids)), initial=0) > 1e-9:
                raise ValueError("sparse row misses parent motion")
            d.actuator_length[i] = L
            d.actuator_moment[window] = G[ids]
            d.actuator_velocity[i] = G @ d.qvel


@contextmanager
def install(m, routes):
    if mj.get_mjcb_control() is not None:
        raise RuntimeError("use a dedicated process")

    def callback(model, data):
        if model is not m:
            raise ValueError("foreign model in callback")
        routes.apply(model, data)

    try:
        mj.set_mjcb_control(callback)
        yield
    finally:
        mj.set_mjcb_control(None)


def compare(folder):
    m = build(False)
    routes = Routes(m, folder / "mob7.osim", SHOULDER + BICEPS)
    for mode in ("stock", "moving"):
        if mode == "moving":
            with install(m, routes):
                data = list(paired(m, folder, "arm"))
        else:
            data = list(paired(m, folder, "arm"))
        for x in data:
            if x["donor"] in SHOULDER + BICEPS:
                yield dict(mode=mode, **x)


def verify(m, routes, p):
    d, B = setup(m, p)
    G = arms(m, d, B)
    ids = independent(m)
    v = np.cos(np.arange(len(ids)))
    d.qvel[:] = B @ v
    d.act[:] = 0.3
    mj.mj_forward(m, d)
    power = abs(d.qfrc_actuator @ d.qvel - d.actuator_force @ d.actuator_velocity)
    err = abs(d.actuator_velocity + G @ v)
    check = {}
    for s in "rl":
        i = m.actuator("DELT2" + ("_left" if s == "l" else "")).id
        for k, name in enumerate(["elv_angle", "shoulder_elv", "shoulder_rot"]):
            j = m.joint(name + "_" + s).id
            x = d.joint(m.joint(j).name).qpos[0]
            vals = []
            for h in [-1e-6, 1e-6]:
                d.qpos[m.jnt_qposadr[j]] = x + h
                project(m, d)
                vals.append(d.actuator_length[i])
            d.qpos[m.jnt_qposadr[j]] = x
            check[(s, k)] = abs((vals[0] - vals[1]) / 2e-6 - G[i, list(ids).index(j)])
    return dict(
        p=p,
        power_error_W=power,
        speed_error=max(err),
        gradient_error_m=max(check.values()),
    )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    for row in compare(folder):
        print(json.dumps(row), flush=True)
    m = build(False)
    routes = Routes(m, folder / "mob7.osim")
    with install(m, routes):
        for p in range(5):
            print(json.dumps(verify(m, routes, p)), flush=True)
