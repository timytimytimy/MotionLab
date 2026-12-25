"""Measure anatomical motion on the worst surviving CPU97 edge; no raw pose export."""

import sys, os
from pathlib import Path
import numpy as np
from palm_graph import audit, save, Rotation, mj, host


def check(folder, files, side):
    record = {}

    def observe(p, s, keys, z, B, prev):
        m, d = p.m, p.d

        def rotation(name):
            body = name + "_" + s
            J = np.zeros((3, m.nv))
            mj.mj_jacBody(m, d, None, J, m.body(body).id)
            return host(d, body)[1], J @ B[:, [p.ex.names.index(k) for k in keys[5:8]]]

        S, J = rotation("scapula")
        H, K = rotation("humerus")
        G = S.T @ H
        condition = np.linalg.cond(K - J)
        if prev is not None:
            v, b, h, g, c = prev
            angle = lambda X, Y: np.degrees(Rotation.from_matrix(X.T @ Y).magnitude())
            step = np.degrees(abs(z - v))
            if step.max() > record.get("step_deg", 0):
                record.update(
                    side=s,
                    axis=keys[step.argmax()],
                    step_deg=step.max(),
                    blade_step_deg=angle(b, S),
                    humerus_step_deg=angle(h, H),
                    relative_step_deg=angle(g, G),
                    condition_start=c,
                    condition_end=condition,
                )
        return z, S, H, G, condition

    baseline = audit(folder, files, side, plan=True, observe=observe)
    if abs(baseline["step_deg"] - record["step_deg"]) > 1e-8:
        raise ValueError("identity")
    return record


if __name__ == "__main__":
    folder, out, side = sys.argv[1:]
    files = list(map(Path, os.environ["KIT_DEV_FILES"].split(os.pathsep)))
    save(Path(out), "condition_" + side, [check(Path(folder), files, side)])
