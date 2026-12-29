"""Opt-in FP32 attention for isolated Metal execution replicas.

One SIMD group processes eight queries, including the last partial tile.
CPU evaluation, checkpoint tensors and PyTorch's global functions are untouched.
"""

from functools import lru_cache
from pathlib import Path
from types import MethodType

import torch as T
import torch.nn.functional as F


@lru_cache(maxsize=1)
def kernels():
    compile_shader = getattr(T.mps, "compile_shader", None) or getattr(
        T.mps, "_compile_shader", None
    )
    if compile_shader is None:
        raise RuntimeError("This PyTorch build cannot compile Metal shaders")
    lib = compile_shader(Path(__file__).with_suffix(".metal").read_text())
    probe = T.full((64,), -1.0, device="mps", dtype=T.float32)
    lib.layout_probe(probe, threads=32, group_size=32)
    if not T.equal(probe.cpu(), T.arange(64, dtype=T.float32)):
        raise RuntimeError(
            "Incompatible SIMD matrix layout. Disable --metal-attention."
        )
    return lib


def packed(x):
    y = x.contiguous()
    return y if not y.storage_offset() else y.clone()


def forward(q, k, v, lib):
    B, H, N, _ = q.shape
    M = k.shape[2]
    out = T.empty_like(q, memory_format=T.contiguous_format)
    stats = T.empty((B, H, N, 2), dtype=q.dtype, device="mps")
    lib.attn_fwd(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        out,
        stats,
        N,
        M,
        threads=32 * B * H * ((N + 8 - 1) // (8)),
        group_size=32,
    )
    return out, stats


def backward(q, k, v, o, stats, g, lib):
    B, H, N, _ = q.shape
    M = k.shape[2]
    g = packed(g)
    dq, dk, dv = map(T.empty_like, (q, k, v))
    delta = T.empty((B, H, N), dtype=q.dtype, device="mps")
    lib.attn_dq(
        q,
        k,
        v,
        o,
        stats,
        g,
        dq,
        delta,
        N,
        M,
        threads=32 * B * H * ((N + 8 - 1) // (8)),
        group_size=32,
    )
    lib.attn_dkv(
        q,
        k,
        v,
        stats,
        g,
        delta,
        dk,
        dv,
        N,
        M,
        threads=32 * B * H * ((M + 8 - 1) // (8)),
        group_size=32,
    )
    return dq, dk, dv


class Flash(T.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        q, k, v = [packed(x) for x in (q, k, v)]
        out, stats = forward(q, k, v, kernels())
        ctx.save_for_backward(q, k, v, out, stats)
        return out

    @staticmethod
    def backward(ctx, g):
        return backward(*ctx.saved_tensors, g, kernels())


def tiled_forward(
    self,
    query,
    key,
    value,
    key_padding_mask=None,
    need_weights=True,
    attn_mask=None,
    average_attn_weights=True,
    is_causal=False,
):
    if (
        T.is_autocast_enabled("mps")
        or need_weights
        or key_padding_mask is not None
        or attn_mask is not None
        or is_causal
        or query.ndim != 3
        or key.ndim != 3
        or key is not value
        or query.shape[1] < 8
        or key.shape[1] < 8
        or query.device.type != "mps"
        or query.dtype != T.float32
        or key.dtype != query.dtype
        or key.device != query.device
        or query.shape[0] != key.shape[0]
        or not query.shape[0]
        or self.training
        and self.dropout
        or self.in_proj_weight.dtype != query.dtype
    ):
        return T.nn.MultiheadAttention.forward(
            self,
            query,
            key,
            value,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
            attn_mask=attn_mask,
            average_attn_weights=average_attn_weights,
            is_causal=is_causal,
        )
    b, t, e = query.shape
    s = key.shape[1]
    h = self.num_heads
    w, bias = self.in_proj_weight, self.in_proj_bias
    if query is key:
        q, k, v = F.linear(query, w, bias).view(b, t, 3, h, 32).unbind(2)
    else:
        q = F.linear(query, w[:e], None if bias is None else bias[:e]).view(b, t, h, 32)
        k, v = (
            F.linear(key, w[e:], None if bias is None else bias[e:])
            .view(b, s, 2, h, 32)
            .unbind(2)
        )
    y = Flash.apply(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return self.out_proj(y.transpose(1, 2).reshape(b, t, e)), None


def install(replica):
    count = 0
    for m in replica.modules():
        if (
            type(m) is T.nn.MultiheadAttention
            and m.head_dim == 32
            and m._qkv_same_embed_dim
            and not m.dropout
            and m.batch_first
            and not m.add_zero_attn
            and m.bias_k is None
            and m.bias_v is None
        ):
            kernels()
            m.forward = MethodType(tiled_forward, m)
            count += 1
    if not count:
        raise ValueError("No compatible attention layers in the execution replica")
    return count
