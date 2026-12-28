"""Subtree accumulation for the checked MuJoCo Warp Euler path.

Replace only the repeated upward reductions. Upstream computes the per-body
values, divides by subtree mass and constructs the same sparse mass matrix.
All data and sums remain float32. No constraint or contact budget is changed.
"""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

import numpy as np
import torch


def schedule(parent):
    """Return one job per nonleaf and disjoint child ranges, by depth."""
    if len(parent) < 2 or parent[0] != 0:
        raise ValueError("Expected a world root")
    height = [0]
    children = [[] for _ in parent]
    for i in range(1, len(parent)):
        p = int(parent[i])
        if not 0 <= p < i:
            raise ValueError("Parents must precede their children")
        children[p].append(i)
        height.append(height[p] + 1)
    levels = [[] for _ in range(max(height))]
    for i, subtree in enumerate(children):
        if subtree:
            levels[height[i]].append(i)
    ends, jobs, sources = [0], [], []
    for level in levels:
        for dest in level:
            start = len(sources)
            sources.extend(children[dest])
            jobs.append((dest, start, len(sources), 0))
        ends.append(len(jobs))
    return ends, jobs, sources


@lru_cache(maxsize=4)
def library(capability):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "tree.so"
        subprocess.run(
            [
                "nvcc",
                "-O3",
                "-Xcompiler",
                "-fPIC",
                "--shared",
                "--cudart=shared",
                "-arch=sm_" + "".join(map(str, capability)),
                "-o",
                str(path),
                str(Path(__file__).with_suffix(".cu")),
            ],
            check=True,
        )
        lib = ct.CDLL(str(path))
    lib.ml_reduce.restype = ct.c_int
    lib.ml_reduce.argtypes = [ct.c_void_p] + [ct.c_int] * 4 + [ct.c_void_p] * 5
    return lib


class TreeReduction:
    def __init__(self, m, d):
        import warp as wp

        if not d.M.device.is_cuda:
            raise ValueError("Tree reduction requires CUDA")
        tables = schedule(m.body_parentid.numpy())
        self.depth = len(tables[0]) - 1
        if (10 * m.nbody + self.depth + 1) * 4 > 48 * 1024:
            raise ValueError("Tree too large for block work space")
        for field, width in (
            (d.subtree_com, 3),
            (d.cfrc_int, 6),
            (d.cinert, 10),
            (d.crb, 10),
        ):
            tensor = wp.to_torch(field)
            if (
                field.device != d.M.device
                or not tensor.is_contiguous()
                or tensor.shape != (d.nworld, m.nbody, width)
                or tensor.dtype != torch.float32
            ):
                raise ValueError("Unsupported packed tree layout")
        self.m, self.d = m, d
        self.device = torch.device("cuda", d.M.device.ordinal)
        self.arrays = [
            torch.as_tensor(np.asarray(t, dtype=np.int32), device=self.device)
            for t in tables
        ]
        self.lib = library(torch.cuda.get_device_capability(self.device))

    def reduce(self, width, src, dst):
        code = self.lib.ml_reduce(
            torch.cuda.current_stream(self.device).cuda_stream,
            self.d.nworld,
            self.m.nbody,
            self.depth,
            width,
            *(a.data_ptr() for a in self.arrays),
            src.ptr,
            dst.ptr,
        )
        if code:
            raise RuntimeError(f"CUDA tree reduction failed ({code})")

    def com(self, *, position_only=False):
        import warp as wp
        from mujoco_warp._src import smooth

        m, d = self.m, self.d
        dim = (d.nworld, m.nbody)
        wp.launch(
            smooth._subtree_com_init,
            dim=dim,
            inputs=[m.body_mass, d.xipos],
            outputs=[d.subtree_com],
        )
        self.reduce(3, d.subtree_com, d.subtree_com)
        wp.launch(
            smooth._subtree_div,
            dim=dim,
            inputs=[m.body_subtreemass, d.subtree_com],
            outputs=[d.subtree_com],
        )
        if position_only:
            return
        wp.launch(
            smooth._cinert,
            dim=dim,
            inputs=[
                m.body_rootid,
                m.body_mass,
                m.body_inertia,
                d.xipos,
                d.ximat,
                d.subtree_com,
            ],
            outputs=[d.cinert],
        )
        wp.launch(
            smooth._cdof,
            dim=(d.nworld, m.njnt),
            inputs=[
                m.body_rootid,
                m.jnt_type,
                m.jnt_dofadr,
                m.jnt_bodyid,
                d.xmat,
                d.xanchor,
                d.xaxis,
                d.subtree_com,
            ],
            outputs=[d.cdof],
        )

    def crb(self):
        import warp as wp
        from mujoco_warp._src import smooth

        m, d = self.m, self.d
        self.reduce(10, d.cinert, d.crb)
        d.M.zero_()
        wp.launch(
            smooth._M,
            dim=(d.nworld, m.nv),
            inputs=[
                m.dof_bodyid,
                m.dof_parentid,
                m.dof_armature,
                m.M_rownnz,
                m.M_rowadr,
                d.cdof,
                d.crb,
            ],
            outputs=[d.M],
        )

    def rne(self):
        import warp as wp
        from mujoco_warp._src import smooth

        m, d = self.m, self.d
        smooth._rne_cacc_world(m, d)
        smooth._rne_cacc_forward(m, d, flg_acc=False)
        smooth._rne_cfrc(m, d)
        self.reduce(6, d.cfrc_int, d.cfrc_int)
        wp.launch(
            smooth._qfrc_bias,
            dim=(d.nworld, m.nv),
            inputs=[m.dof_bodyid, d.cdof, d.cfrc_int],
            outputs=[d.qfrc_bias],
        )
