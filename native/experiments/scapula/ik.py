from types import SimpleNamespace

import numpy as np
from scipy.optimize import brentq, least_squares


def unit(v):
    return v / np.linalg.norm(v)


def fit(model, frames, *, skip_unreachable=False, adapt_reach=False, state=None, neutral=None, try_root=False):
    """Project shoulder offsets onto the AC constraint and fit the wrist and elbow plane."""
    if state is None:
        state = model.initSystem()
    coords = [model.getCoordinateSet().get(i) for i in range(17)]
    defaults = np.array([c.getDefaultValue() for c in coords])
    defaults[:6] = 0
    joints = [
        model.getJointSet().get(n).getChildFrame()
        for n in ("GlenoHumeral", "elbow", "rc")
    ]

    def positions():
        model.realizePosition(state)
        return np.array([j.getPositionInGround(state).to_numpy() for j in joints])

    def setq(cs, values):
        for c, v in zip(cs, values):
            c.setValue(state, float(v), False)

    def offset(delta):
        setq(coords, defaults)
        coords[8].setValue(state, defaults[8] - np.radians(delta), False)
        model.assemble(state)
        return np.degrees(defaults[8] - coords[8].getValue(state)) - target

    if neutral is None:
        neutral = {
            fr["phase"]: np.array(fr["points"]) for fr in frames if fr["retract"] == 0
        }
    setq(coords, defaults)
    model.assemble(state)
    shift = positions()[0] - neutral[0.51][0]
    shift[2] = 0  # retain true palm-to-palm width about torso midline
    for fr in frames:
        target = fr["retract"]
        defaults[9] = coords[9].getDefaultValue() + np.deg2rad(fr.get("elevation_shift", 0))
        offset(brentq(offset, -25, 30))
        S, E, W, G = np.asarray(fr["points"])
        _, _, _, bar = neutral[fr["phase"]] + shift
        wrist = bar - (G - W)
        shoulder = positions()[0]
        axis = unit(wrist - shoulder)
        normal = unit(np.cross(axis, E - S))
        coords[16].setValue(state, np.radians(75), False)

        # The display rig and OpenSim have different reach. Blend constraints
        # on pose, never blend forces from two incompatible IK branches.
        flex = np.arccos(np.clip(unit(E-S) @ unit(W-E), -1., 1.))
        u = np.clip((85. - np.degrees(flex)) / 40., 0., 1.) if adapt_reach else 0.
        weight = u**3 * (10. - 15.*u + 6.*u*u)
        # Scale the angular residual to metres using the avatar forearm.
        length = np.linalg.norm(W-E)

        def error(x):
            setq(coords[12:16], x)
            a, b, c = positions()
            if not weight:
                return np.r_[c - wrist, normal @ (b - a)]
            dest = wrist.copy()
            dest[0] = c[0]
            plane = unit(np.cross(unit(dest-shoulder), E-S))
            height = (1-weight)*(c[0]-wrist[0]) - weight*length*(x[3]-flex)
            return np.r_[height, c[1:]-wrist[1:], plane @ (b-a)]

        bounds = np.array([[c.getRangeMin(), c.getRangeMax()] for c in coords[12:16]]).T
        seed = np.radians([20, 85, 20, 90])
        if weight > .5:
            seed = np.r_[np.radians([40., 80., 20.]), flex]
        r = None
        if try_root:
            from scipy.optimize import root
            candidate = root(error, seed, tol=1e-10)
            if (candidate.success and np.all(candidate.x >= bounds[0])
                    and np.all(candidate.x <= bounds[1])
                    and np.linalg.norm(error(candidate.x)) < 1e-9):
                a, b, _ = positions()
                if (b-a) @ np.cross(normal, axis) >= 0:
                    r = candidate
        if r is None:
            r = least_squares(error, seed, bounds=bounds, ftol=1e-12, gtol=1e-12)
        diff = error(r.x)
        a, b, _c = positions()
        lower = 0.
        if weight:
            lower = wrist[0] - _c[0]
            if abs(lower) > .06 or not bounds[0,3] <= flex <= bounds[1,3]:
                if skip_unreachable:
                    continue
                raise ValueError("reach correction exceeds model bounds")
            bar = bar - [lower,0,0]
            axis = unit(wrist-[lower,0,0]-shoulder)
            normal = unit(np.cross(axis,E-S))
        if (b - a) @ np.cross(normal, axis) < 0:
            if skip_unreachable:
                continue
            raise RuntimeError("elbow flipped")
        q = np.array([coord.getValue(state) for coord in coords])
        contact = (
            model.getMarkerSet()
            .get("ScapulaMassCenter")
            .getLocationInGround(state)
            .to_numpy()
        )
        audit = {
            "retract": target,
            "phase": fr["phase"],
            "ik_error_mm": np.linalg.norm(diff) * 1000,
            "bar_x_m": bar[0],
            "bar_y_m": bar[1],
            "bar_z_m": bar[2],
            "gh_right_m": a[2],
            "actual_offset_deg": np.degrees(defaults[8] - q[8]),
        }
        audit.update(
            {c.getName() + "_deg": np.degrees(x) for c, x in zip(coords[6:], q[6:])}
        )
        if (
            not r.success
            or not np.isfinite(q).all()
            or audit["ik_error_mm"] > 0.1
            or abs(audit["actual_offset_deg"] - target) > 0.001
        ):
            if skip_unreachable:
                continue
            raise ValueError(audit)
        if adapt_reach:
            audit.update(lower_mm=float(lower*1000), reach_weight=float(weight),
                         avatar_flex_deg=float(np.degrees(flex)))
        yield SimpleNamespace(
            retract=target,
            phase=fr["phase"],
            q=q,
            contact=contact,
            bar=bar,
            audit=audit,
        )
