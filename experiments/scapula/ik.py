from types import SimpleNamespace

import numpy as np
from scipy.optimize import brentq, least_squares


def unit(v):
    return v / np.linalg.norm(v)


def fit(model, frames, *, skip_unreachable=False):
    """Project shoulder offsets onto the AC constraint and fit the wrist and elbow plane."""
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

        def error(x, wrist=wrist, normal=normal):
            setq(coords[12:16], x)
            a, b, c = positions()
            return np.r_[c - wrist, normal @ (b - a)]

        bounds = np.array([[c.getRangeMin(), c.getRangeMax()] for c in coords[12:16]]).T
        r = least_squares(
            error, np.radians([20, 85, 20, 90]), bounds=bounds, ftol=1e-12, gtol=1e-12
        )
        diff = error(r.x)
        a, b, _c = positions()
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
        yield SimpleNamespace(
            retract=target,
            phase=fr["phase"],
            q=q,
            contact=contact,
            bar=bar,
            audit=audit,
        )
