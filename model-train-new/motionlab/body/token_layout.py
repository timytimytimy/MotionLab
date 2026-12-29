"""One ordered semantic vocabulary per physical actuator/joint layout.

Only construction needs MuJoCo. A checkpoint contains plain strings, numbers and
indices. Never use a sorted muscle name as the position of a control channel.
"""

from dataclasses import asdict, dataclass
import numpy as np


def _split(name, names=()):
    for suffix, side in (("_left", "l"), ("_right", "r"), ("_l", "l"), ("_r", "r")):
        if name.endswith(suffix):
            return name[: -len(suffix)], side
    # The upper-body donor calls one member DELT1 and its mate DELT1_left.
    if name + "_left" in names:
        return name, "r"
    return name, "mid"


def _joint(name, segment):
    dof, side = _split(name)
    family, _, axis = dof.partition("_")
    if family not in {"hip", "knee", "ankle", "shoulder", "elbow", "mtp", "subtalar"}:
        family, axis = _split(segment)[0], dof
    return (
        "side:" + side,
        "joint:" + family,
        "axis:" + axis,
        "segment:" + _split(segment)[0],
    )


# The six conditional features of the current 354-muscle training corpus.
CONDITIONS = (
    ("stance", "width"),
    ("segment:femur", "length"),
    ("segment:tibia", "length"),
    ("segment:lumbar", "length"),
    ("segment:toes", "side:r", "yaw"),
    ("segment:toes", "side:l", "yaw"),
)
SEGMENTS = (
    "femur_r",
    "femur_l",
    "tibia_r",
    "tibia_l",
    "pelvis",
    "torso",
    "calcn_r",
    "calcn_l",
)


@dataclass(frozen=True)
class BodyLayout:
    muscles: tuple
    joints: tuple
    ranges: tuple
    indices: tuple

    def __post_init__(self):
        n, j = len(self.muscles), len(self.joints)
        if (
            not n
            or not j
            or len(self.ranges) != j
            or len(self.indices) != 13 + 2 * j + n
            or len(set(self.indices)) != len(self.indices)
            or min(self.indices) < 0
        ):
            raise ValueError("Invalid root, independent joint or actuator ordering")
        for rows in (self.muscles, self.joints):
            if len(set(rows)) != len(rows) or any(
                not row or not all(row) for row in rows
            ):
                raise ValueError("Missing or ambiguous anatomical identities")
        if any(not np.isfinite([a, b]).all() or a >= b for a, b in self.ranges):
            raise ValueError("Expected finite ordered joint bounds")

    def record(self):
        return asdict(self)

    def matches(self, other):
        # Model compilation on different platforms can round an angle by a few
        # ulps. This comparison never changes engine limits or episode criteria.
        return (
            self.muscles == other.muscles
            and self.joints == other.joints
            and self.indices == other.indices
            and np.allclose(self.ranges, other.ranges, atol=1e-12, rtol=0.0)
        )

    @classmethod
    def from_model(cls, m):
        from .physics import independent, mj, tangent

        ids = independent(m)
        if (
            m.na != m.nu
            or not np.array_equal(m.actuator_actadr, np.arange(m.nu))
            or np.any(m.actuator_trntype != mj.mjtTrn.mjTRN_TENDON)
            or np.any(m.actuator_dyntype != mj.mjtDyn.mjDYN_MUSCLE)
            or m.jnt_type[0] != mj.mjtJoint.mjJNT_FREE
            or not m.jnt_limited[ids].all()
            or not np.isin(
                m.jnt_type[ids], [mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE]
            ).all()
        ):
            raise ValueError(
                "Expected a free root, bounded scalar joints and one activation per tendon actuator"
            )
        names = [m.actuator(i).name for i in range(m.nu)]
        if not all(names) or len(set(names)) != m.nu:
            raise ValueError("Each muscle needs a unique MuJoCo actuator name")
        muscles = []
        for i, name in enumerate(names):
            base, side = _split(name, names)
            t = m.actuator_trnid[i, 0]
            first = m.tendon_adr[t]
            endpoints = []
            for w in (first, first + m.tendon_num[t] - 1):
                if m.wrap_type[w] != mj.mjtWrap.mjWRAP_SITE:
                    raise ValueError("Missing attachment site for " + name)
                body = m.site_bodyid[m.wrap_objid[w]]
                part, endpoint_side = _split(m.body(body).name)
                if endpoint_side != "mid" and side != "mid" and side != endpoint_side:
                    raise ValueError("Inconsistent attachment side for " + name)
                endpoints.append("segment:" + part)
            muscles.append(("side:" + side, "muscle:" + base, *endpoints))
        joints = tuple(
            _joint(m.joint(i).name, m.body(m.jnt_bodyid[i]).name) for i in ids
        )
        v, q = tangent(m)
        idx = np.r_[q, m.nq + v, m.nq + m.nv + m.actuator_actadr]
        return cls(
            tuple(muscles),
            joints,
            tuple(map(tuple, m.jnt_range[ids].tolist())),
            tuple(idx.tolist()),
        )

    def roles(self, rich):
        """Encoder roles followed by one output query per physical actuator."""
        rows = [("sensor:muscle", *m) for m in self.muscles]
        rows += [("sensor:joint", *j) for j in self.joints]
        rows += [("sensor:root",), ("sensor:progress",)]
        rows += [("condition", *key) for key in CONDITIONS]
        if rich:
            rows += [
                ("balance:com",),
                ("balance:trunk",),
                ("balance:foot", "side:r"),
                ("balance:foot", "side:l"),
            ]
            for segment in SEGMENTS:
                part, side = _split(segment)
                rows.append(("bone", "segment:" + part, "side:" + side))
            rows.append(("body:mass",))
        rows += [("actuator", *m) for m in self.muscles]
        vocab = sorted({word for row in rows for word in row})
        ids = {word: i + 1 for i, word in enumerate(vocab)}
        width = max(map(len, rows))
        table = [[ids[w] for w in row] + [0] * (width - len(row)) for row in rows]
        return vocab, table
