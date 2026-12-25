"""One-to-many donor crosswalk. Compare the ODE before comparing time steppers."""

import csv
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from joint_source import model
from paired_mechanics import FILES, alias, digest, key


def pulse(f, ms, rk=False):
    a = 0.2
    out = []
    for x in [0.9, 0.1, 0.6, 0.2]:
        for _ in range(round(40 / ms)):
            h = ms * 0.001
            k = f(a, x)
            if rk:
                b = f(a + h * k / 2, x)
                c = f(a + h * b / 2, x)
                k = (k + 2 * b + 2 * c + f(a + h * c, x)) / 6
            a += h * k
            out.append(a)
    return np.array(out)


def rows(folder):
    os.Logger.setLevelString("error")
    m = model(folder)
    seen = set()
    cache = {}
    for group, (file, sha) in FILES.items():
        path = folder / file
        if digest(path) != sha:
            raise ValueError(path)
        o = os.Model(str(path))
        state = o.initSystem()
        muscles = {key(a.getName()): a for a in o.getMuscles()}
        for i in range(m.nu):
            n = m.actuator(i).name
            if alias(n) not in muscles:
                continue
            if i in seen:
                raise ValueError(n)
            seen.add(i)
            a = muscles[alias(n)]
            family = a.getConcreteClassName()
            muscle = getattr(os, family).safeDownCast(a)
            if muscle.getIgnoreActivationDynamics(state):
                raise ValueError(n)
            src = muscle.getActivationModel()
            ref = src.calcDerivative
            p = m.actuator_dynprm[i, :3].copy()
            base = np.array(
                [
                    muscle.getActivationTimeConstant(),
                    muscle.getDeactivationTimeConstant(),
                    0.0,
                ]
            )
            grid = [(v, x) for v in (0.05, 0.2, 0.6, 0.9) for x in (0.1, 0.3, 0.8, 1.0)]

            def rate(v, x, params=p):
                return mj.mju_muscleDynamics(x, v, params)

            row = dict(
                name=n,
                group=group,
                source=a.getName(),
                family=family,
                src_on=base[0],
                src_off=base[1],
                minimum=muscle.getMinimumActivation(),
                host_on=p[0],
                host_off=p[1],
                rate_error=max(abs(ref(v, x) - rate(v, x)) for v, x in grid),
                aligned_error=max(abs(ref(v, x) - rate(v, x, base)) for v, x in grid),
            )
            # Cache only identical derivative fingerprints, recheck every donor on the grid.
            stamp = family, tuple(p), tuple(base), tuple(ref(v, x) for v, x in grid)
            if stamp not in cache:
                truth = pulse(ref, 0.125, True)
                data = {}
                for ms in (2, 1, 0.5, 0.25):
                    target = truth[round(ms / 0.125) - 1 :: round(ms / 0.125)]
                    for mode, f in [
                        ("host", rate),
                        ("matched", lambda v, x: rate(v, x, base)),
                    ]:
                        data[f"{mode}_{ms}ms"] = max(abs(pulse(f, ms) - target))
                cache[stamp] = data
            yield dict(**row, **cache[stamp])
    if len(seen) != 344 or m.nu != 416:
        raise ValueError(len(seen))
    for i in sorted(set(range(m.nu)) - seen):
        yield dict(
            name=m.actuator(i).name,
            group="unmatched",
            host_on=m.actuator_dynprm[i, 0],
            host_off=m.actuator_dynprm[i, 1],
        )


def apply_source(m, records):
    """Only for an isolated diagnostic model. Do not silently override an unknown host."""
    updates = {}
    for row in records:
        if row["group"] == "unmatched":
            continue
        i = m.actuator(row["name"]).id
        if not np.array_equal(
            m.actuator_dynprm[i, :3], [row["host_on"], row["host_off"], 0.0]
        ):
            raise ValueError(row["name"])
        if row["rate_error"] > 1e-10:
            if row["aligned_error"] > 1e-10 or i in updates:
                raise ValueError(row["name"])
            updates[i] = [row["src_on"], row["src_off"]]
    if len(updates) != 20:
        raise ValueError("unexpected source differences")
    for i, params in updates.items():
        m.actuator_dynprm[i, :2] = params


if __name__ == "__main__":
    data = list(rows(Path(sys.argv[1])))
    out = csv.DictWriter(sys.stdout, fieldnames=data[0].keys(), lineterminator="\n")
    out.writeheader()
    for r in data:
        out.writerow(
            {k: format(v, ".8g") if isinstance(v, float) else v for k, v in r.items()}
        )
