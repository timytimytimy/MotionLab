"""Optional sparse mass factorization for the CUDA Euler backend.

One block owns a single spatial tree. Reuse MuJoCo Warp's topology, inputs,
and output layout. Only combine the eliminated levels and triangular solves.
"""

import ctypes as ct
import itertools
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import warp as wp


@lru_cache(maxsize=8)
def library(capability, shape=None):
    with TemporaryDirectory() as folder:
        lib = Path(folder) / "factor.so"
        flags = []
        if shape is not None:
            nv, nc, offsets, rows = shape
            header = Path(folder) / "schedule.h"
            header.write_text(
                f"#define ML_DOF {nv}\n#define ML_PACKED {nc}\n"
                f"#define ML_DEPTH {len(rows)-1}\n"
                f"#define ML_BEGIN {{{','.join(map(str,offsets))}}}\n"
                f"#define ML_START {{{','.join(map(str,rows))}}}\n"
            )
            flags = ["-include", str(header)]
        subprocess.run(
            [
                "nvcc",
                "-O3",
                "-Xcompiler",
                "-fPIC",
                "--shared",
                "--cudart=shared",
                "-arch=sm_" + "".join(map(str, capability)),
                *flags,
                "-o",
                str(lib),
                str(Path(__file__).with_suffix(".cu")),
            ],
            check=True,
        )
        result = ct.CDLL(str(lib))
    result.ml_factor.restype = ct.c_int
    result.ml_factor.argtypes = [ct.c_void_p] + [ct.c_int] * 4 + [ct.c_void_p] * 10
    return result


def check_schedule(addr, width, cols, levels, edges):
    """A column may be overwritten only after its final source read."""
    n = len(width)
    if (
        len(addr) != n
        or n == 0
        or (width <= 0).any()
        or not np.array_equal(addr, np.cumsum(width) - width)
        or len(cols) != width.sum()
        or len(edges) != len(cols) - n
        or levels[0] != 0
        or levels[-1] != len(edges)
        or (np.diff(levels) <= 0).any()
    ):
        raise ValueError("Not a packed sparse mass tree")
    seen = set()
    for start, stop in reversed(list(itertools.pairwise(levels))):
        children = set()
        parents = set()
        for i, k, ki in edges[start:stop]:
            a, b = addr[i], addr[k]
            if not (
                0 <= i < k < n
                and width[k] > width[i]
                and ki == b + width[i] - 1
                and k not in children
                and ki not in seen
                and cols[ki] == i
                and cols[b + width[k] - 1] == k
                and np.array_equal(cols[b : ki + 1], cols[a : a + width[i]])
                and not any(v in seen for v in range(b, ki + 1))
            ):
                raise ValueError("Invalid sparse elimination order")
            seen.add(int(ki))
            children.add(int(k))
            parents.add(int(i))
        if children & parents:
            raise ValueError("Conflicting level of the mass tree")


class SparseFactor:
    def __init__(self, m, d):
        if not d.M.device.is_cuda or m.M_tiles or m.qLD_block_total:
            raise ValueError("Need the CUDA sparse LDL path")
        topology = [m.M_rowadr, m.M_rownnz, m.qLD_level_offsets, m.qLD_all_updates]
        if (
            d.M.shape != d.qLD.shape
            or d.M.shape[0] != d.nworld
            or (d.M.shape[1] + 2 * m.nv + len(m.qLD_updates) + 1) * 8 > 48 * 1024
            or any(not v.is_contiguous for v in topology)
            or not all(v.dtype == wp.int32 for v in topology[:3])
            or topology[3].dtype != wp.vec3i
        ):
            raise ValueError("Unsupported CUDA sparse matrix layout")
        check_schedule(
            m.M_rowadr.numpy(),
            m.M_rownnz.numpy(),
            m.M_colind.numpy(),
            m.qLD_level_offsets.numpy(),
            m.qLD_all_updates.numpy(),
        )
        self.device = wp.to_torch(d.qpos).device
        self.lib = library(torch.cuda.get_device_capability(self.device))
        addr, width, levels, edges = [v.numpy() for v in topology]
        diag = addr + width - 1
        tasks, back, offsets = [], [], [0]
        nc = d.M.shape[1]
        if nc + m.nv >= 65536 or nc != int(width.sum()):
            raise ValueError("Unsupported packed coordinate size")
        for start, stop in itertools.pairwise(levels):
            by_row = {}
            for i, k, ki in edges[start:stop]:
                back.append((i, k, ki, diag[k]))
                by_row[i] = by_row.get(i, 0) + 1
            first = 0
            for i, count in sorted(by_row.items()):
                # Scatter indices need not be contiguous in upstream order.
                # The level is independent, so sort it by destination once.
                for j in range(width[i]):
                    tasks.append((addr[i] + j, first, count, width[i] - 1 - j))
                tasks.append((nc + i, first, count, 65535))
                first += count
            back[start:stop] = sorted(back[start:stop], key=lambda edge: edge[0])
            offsets.append(len(tasks))
        self.layout = [
            torch.as_tensor(np.array(x, dtype=dtype), device=self.device)
            for x, dtype in (
                (diag, np.int32),
                (offsets, np.int32),
                (levels, np.int32),
                (tasks, np.uint16),
                (back, np.uint16),
            )
        ]
        self.args = (
            d.nworld,
            m.nv,
            nc,
            len(m.qLD_updates),
            *(v.data_ptr() for v in self.layout),
        )
        self.m, self.d = m, d
        self.matrix = wp.empty_like(d.M)
        self.shape = (m.nv, nc, tuple(offsets), tuple(map(int, levels)))
        self.factor = wp.empty_like(d.qLD)
        self.inv = wp.empty_like(d.qLDiagInv)
        self.deriv = wp.empty_like(d.qvel)
        self.result = wp.empty_like(d.qvel)

    def specialize(self):
        """Fix loop bounds to this validated topology, never matrix values."""
        nv, nc, offsets, rows = self.shape
        if (
            not 0 < nv < nc
            or (2 * nc + nv + len(rows)) * 8 > 48 * 1024
            or len(rows) > 65
            or max(np.diff(rows)) > 256
            or max(np.diff(offsets)) > 256
        ):
            return False
        self.lib = library(torch.cuda.get_device_capability(self.device), self.shape)
        return True

    def solve(self, matrix, rhs, lower, reciprocal, output):
        fields = (matrix, rhs, lower, reciprocal, output)
        if any(
            a.dtype != wp.float32
            or not a.is_contiguous
            or a.device != self.d.M.device
            or a.shape != (self.d.nworld, k)
            for a, k in zip(
                fields,
                [self.args[2], self.m.nv, self.args[2], self.m.nv, self.m.nv],
                strict=True,
            )
        ):
            raise ValueError("Unexpected sparse buffers")
        status = self.lib.ml_factor(
            torch.cuda.current_stream(self.device).cuda_stream,
            *self.args,
            *(v.ptr for v in fields),
        )
        if status:
            raise RuntimeError(f"GPU mass factorization failed ({status})")

    def acceleration(self):
        from mujoco_warp._src import forward

        m, d = self.m, self.d
        wp.launch(
            forward._qfrc_smooth(False),
            dim=(d.nworld, m.nv),
            inputs=[
                m.body_treeid,
                m.dof_bodyid,
                d.qfrc_applied,
                d.tree_awake,
                d.qfrc_bias,
                d.qfrc_passive,
                d.qfrc_actuator,
            ],
            outputs=[d.qfrc_smooth],
        )
        forward.xfrc_accumulate(m, d, d.qfrc_smooth)
        self.solve(d.M, d.qfrc_smooth, d.qLD, d.qLDiagInv, d.qacc_smooth)

    def euler(self):
        from mujoco_warp._src import forward

        m, d = self.m, self.d
        wp.launch(
            forward._compute_damping_deriv,
            dim=(d.nworld, m.nv),
            inputs=[m.dof_damping, m.dof_dampingpoly, d.qvel],
            outputs=[self.deriv],
        )
        wp.copy(self.matrix, d.M)
        wp.launch(
            forward._euler_damp_qfrc,
            dim=(d.nworld, m.nv),
            inputs=[m.opt.timestep, m.M_rownnz, m.M_rowadr, self.deriv],
            outputs=[self.matrix],
        )
        self.solve(self.matrix, d.efc.Ma, self.factor, self.inv, self.result)
        forward._advance(m, d, self.result)
