"""Offline mechanical ablation only. Replace a complete family, never stack two sets."""

import sys
from pathlib import Path

import numpy as np
from native_report import save
from paired_mechanics import axes as mapping
from trc_capacity import Captured, Static, capacity, probe
from trc_donor import run
from trc_family import family


def collect(folder, root, bind=None):
    bank = {}

    def capture(f, u, model, state, qs, muscles, force):
        cs = model.getCoordinateSet()
        keys = list(qs)
        R = np.array(
            [[a.computeMomentArm(state, cs.get(n)) for a in muscles] for n in keys]
        )
        h = 1e-6
        errors = []
        for i, k in enumerate(keys):

            def sample(x, k=k):
                cs.get(k).setValue(state, qs[k] + x, False)
                model.realizePosition(state)
                return np.array([a.getLength(state) for a in muscles])

            fd = (sample(-h) - sample(h)) / (2 * h)
            sample(0)
            errors.append(max(abs(R[i] - fd)))
        if not np.isfinite(errors).all() or max(errors) > 1e-6:
            raise ValueError(("donor Jacobian", max(errors)))
        if bind is not None and u == 0:
            bind(f, model, state, muscles)
        bank[f, u] = (keys, R, force, max(errors))

    list(run(folder, root, capture))
    return bank


class Swap(Static):
    def support(self, d, P, *args):
        super().support(d, P, *args)
        self.m = d.model
        self.P = P.copy()

    def __call__(self, A, lo, hi, target, names, axes, lengths):
        if len(names) != 438:
            raise ValueError("host")
        keep = np.array([family(n) not in ("IL_R", "LTpT_R", "LTpT_T") for n in names])
        if sum(~keep) != 58:
            raise ValueError("group")
        keys, R, a, err = self.low
        keys2, R2, b, err2 = self.high
        if keys != keys2:
            raise ValueError("axes")
        np.testing.assert_allclose(R, R2, atol=1e-8, rtol=0)
        table = {v: k for k, v in mapping("torso")[1].items()}
        J = self.P[[self.m.joint(table[n]).dofadr[0] for n in keys]]
        np.testing.assert_allclose(J[:, :6], 0, atol=1e-12)
        other = J[:, 6:].T @ R
        used = np.flatnonzero(abs(other).max(axis=1) > 1e-10)
        if {axes[i] for i in used} != set(mapping("torso")[0]):
            raise ValueError("projection")
        self.rows = []
        self.witness = []
        for label, C, l, h in [
            ("host", A, lo, hi),
            ("without", A[:, keep], lo[keep], hi[keep]),
            (
                "donor",
                np.column_stack([A[:, keep], other]),
                np.r_[lo[keep], a],
                np.r_[hi[keep], b],
            ),
        ]:
            rhs = self.gravity - self.passive - np.r_[np.zeros(6), C @ l]
            M = np.vstack([np.zeros((6, len(l))), C * (h - l)])
            for tag, G in [("inner", self.inside), ("outer", self.Q)]:

                def check(w, bound, label=label, tag=tag):
                    for j in np.flatnonzero(abs(w[6:]) > 1e-7):
                        self.witness.append(
                            {
                                "mode": label,
                                "cone": tag,
                                "axis": axes[j],
                                "weight": w[6 + j],
                                "bound_Nm": bound,
                            }
                        )

                val, _ = capacity(G, M, rhs, witness=check)
                if label == "donor" and tag == "inner" and hasattr(self, "replay"):
                    self.replay(G, C, l, h, keep, axes, val)
                self.rows.append(
                    {
                        "mode": label,
                        "cone": tag,
                        "columns": len(l),
                        "max_residual_Nm": val,
                        "fd_error_m": max(err, err2),
                    }
                )
        raise Captured()


if __name__ == "__main__":
    folder, lib, source, dest = map(Path, sys.argv[1:])
    bank = collect(folder, source)
    rows = []
    detail = []
    for i, f in enumerate([240, 654, 1080, 1496, 1911], 1):
        audit = Swap()
        audit.low = bank[f, 0]
        audit.high = bank[f, 1]
        try:
            probe(folder, str(lib), source / f"dev01_{i}.npz", f, 0.5, audit=audit)
        except Captured:
            rows.extend(dict(frame=f, **r) for r in audit.rows)
            detail.extend(dict(frame=f, **r) for r in audit.witness)
            print(f, audit.rows[-1], flush=True)
        else:
            raise RuntimeError("missing probe")
    save(dest, "ablation", rows)
    save(dest, "dual", detail)
