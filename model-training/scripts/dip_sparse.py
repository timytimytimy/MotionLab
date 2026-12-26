"""Symbolic reverse elimination shared across worlds with the same topology."""

import ctypes as ct

import numpy as np
import torch


def plan(pattern):
    """Pack upper A and rows of the accumulating elimination matrix.

    At pivot k, subtract A[i,k]/A[k,k] times row k from each earlier
    neighbor i. Apply exactly the same operations to an identity RHS.
    """
    p = np.asarray(pattern, bool).copy()
    n = len(p)
    if p.shape != (n, n) or not np.array_equal(p, p.T) or not p.diagonal().all():
        raise ValueError("expected symmetric structural support including diagonal")
    inverse = np.eye(n, dtype=bool)
    slots = {}

    def slot(i, j):
        return slots.setdefault(i * n + j, len(slots))

    def rhs(i, j):
        return slot(j, i) if i != j else -1

    program, offsets = [], []
    for k in reversed(range(n)):
        offsets.append((slot(k, k), len(program)))
        ids = np.flatnonzero(p[k, :k]).tolist()
        for i in ids:
            for j in ids:
                if j >= i:
                    program.append((slot(i, j), slot(i, k), slot(j, k)))
                    p[i, j] = p[j, i] = True
            for j in np.flatnonzero(inverse[k]).tolist():
                program.append((rhs(i, j), slot(i, k), rhs(k, j)))
                inverse[i, j] = True
    offsets.append((0, len(program)))
    return (
        np.array(list(slots), np.int32),
        np.array(offsets, np.int32),
        np.pad(np.array(program, np.int16).reshape(-1, 3), ((0, 0), (0, 1))),
    )


class Sparse:
    def __init__(self, fn, pattern, device):
        self.fn = fn
        self.fn.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int] + [
            ct.c_void_p
        ] * 6
        self.fn.restype = ct.c_int
        self.arrays = [torch.as_tensor(x, device=device) for x in pattern]

    def __call__(self, A, B):
        batch, n, _ = A.shape
        root = A.new_zeros(A.shape)
        info = A.new_zeros(batch, dtype=torch.int32)
        matrix = A.contiguous()
        rc = self.fn(
            torch.cuda.current_stream().cuda_stream,
            batch,
            n,
            len(self.arrays[0]),
            *(t.data_ptr() for t in [*self.arrays, matrix, root, info]),
        )
        if rc:
            raise RuntimeError(("sparse factor", rc))
        return root.mT @ (root @ B), info


def prepare(fn, b):
    def array(x):
        return x.cpu().numpy() != 0

    p = array(b.chart.base)
    p[b.chart.i.cpu().numpy(), b.chart.cols.cpu().numpy()] = True
    if b.solve.project_fn and (p.sum(1) == 1).all():
        b.solve.project = Project(b.solve.project_fn, p, b.device)
    tree = array(b.rig.related)
    mass = p.T @ (tree | tree.T) @ p
    constraints = (array(b.constraints.first) | array(b.constraints.second)) @ p
    drop = b.drop.cpu().numpy()
    block = (mass | (constraints.T @ constraints))[np.ix_(drop, drop)]
    return {
        len(x): Sparse(fn, symbolic, b.device)
        for x in (mass, block)
        if 0 < len(x) <= 121 and len((symbolic := plan(x))[0]) <= b.solve.capacity
    }


class Project:
    def __init__(self, fn, p, device):
        self.fn = fn
        fn.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_double] + [
            ct.c_void_p
        ] * 12
        fn.restype = ct.c_int
        self.index = [
            torch.tensor(a, dtype=torch.int32, device=device)
            for a in (np.r_[0, p.sum(0).cumsum()], np.where(p.T)[1])
        ]

    def __call__(self, rig, terms, p, h):
        batch, n, d = p.shape
        mass = p.new_empty(batch, n, n)
        a = p.new_empty(batch, d, d)
        system = torch.empty_like(a)
        arrays = [
            *self.index,
            *terms,
            rig.related,
            rig.arm,
            p,
            rig.damping,
            mass,
            a,
            system,
        ]
        assert all(x.is_contiguous() for x in arrays)
        rc = self.fn(
            torch.cuda.current_stream().cuda_stream,
            batch,
            n,
            d,
            h,
            *(x.data_ptr() for x in arrays),
        )
        if rc:
            raise RuntimeError(("projected mass", rc))
        return mass, a, system
