"""Precompute only topology. World poses, wrap decisions and forces stay dynamic."""

import numpy as np


def paths(m):
    """Build (segment, endpoint, generalized coordinate, sparse entry) tuples.

    A wrap contributes either the site-to-site chord or the two tangent
    segments. Keep both choices in the plan. The per-world geometry selects
    the active contributions at every substep. No motion-dependent culling.
    """
    names = (
        "site_bodyid geom_bodyid body_parentid body_dofadr body_dofnum "
        "ten_J_colind ten_J_rowadr ten_J_rownnz wrap_objid "
        "wrap_site_pair_adr tendon_site_pair_adr wrap_geom_adr tendon_geom_adr"
    )
    values = {}
    for name in names.split():
        value = getattr(m, name)
        array = value.numpy() if hasattr(value, "numpy") else np.asarray(value)
        if array.ndim != 1:
            raise ValueError(f"Expected shared one-dimensional topology for {name}")
        values[name] = array
    parent = values["body_parentid"]
    starts = values["body_dofadr"]
    counts = values["body_dofnum"]
    sites, geoms = values["site_bodyid"], values["geom_bodyid"]
    obj = values["wrap_objid"]
    span = values["wrap_site_pair_adr"]
    curves = values["wrap_geom_adr"]
    jobs = []

    def segment(s, tendon, b0, b1):
        if b0 == b1:
            return
        start = values["ten_J_rowadr"][tendon]
        count = values["ten_J_rownnz"][tendon]
        columns = values["ten_J_colind"][start : start + count]
        if len(columns) != count or (np.diff(columns) <= 0).any():
            raise ValueError("Invalid sparse tendon row")
        slots = {int(j): start + i for i, j in enumerate(columns)}
        for end, body in enumerate((b0, b1)):
            while body:
                if not (0 < body < len(parent) and 0 <= parent[body] < body):
                    raise ValueError("Invalid body tree")
                for dof in reversed(range(starts[body], starts[body] + counts[body])):
                    if dof in slots:
                        jobs.append((s, end, dof, slots[dof]))
                body = parent[body]

    for j, (adr, tendon) in enumerate(
        zip(span, values["tendon_site_pair_adr"], strict=True)
    ):
        segment(j, tendon, sites[obj[adr]], sites[obj[adr + 1]])
    for j, (adr, tendon) in enumerate(
        zip(curves, values["tendon_geom_adr"], strict=True)
    ):
        left, via, right = sites[obj[adr - 1]], geoms[obj[adr]], sites[obj[adr + 1]]
        direct = len(span) + j
        segment(direct, tendon, left, right)
        segment(direct + len(curves), tendon, left, via)
        segment(direct + 2 * len(curves), tendon, via, right)
    if not jobs:
        raise ValueError("No spatial tendon Jacobian work")
    return np.asarray(jobs, dtype=np.int32), np.concatenate(
        (span, curves, curves, curves)
    ).astype(np.int32)
