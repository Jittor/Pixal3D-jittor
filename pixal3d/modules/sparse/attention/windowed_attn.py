from typing import *
import math
import numpy as np
import jittor as jt
from jittor import nn
from ..basic import SparseTensor
from .. import config
from .full_attn import _get_flash_attn

__all__ = [
    "sparse_windowed_scaled_dot_product_self_attention",
    "sparse_windowed_scaled_dot_product_cross_attention",
]


def calc_window_partition(
    tensor: SparseTensor,
    window_size: Union[int, Tuple[int, ...]],
    shift_window: Union[int, Tuple[int, ...]] = 0,
):
    DIM = int(tensor.coords.shape[1]) - 1
    shift_window = (shift_window,) * DIM if isinstance(shift_window, int) else shift_window
    window_size = (window_size,) * DIM if isinstance(window_size, int) else window_size

    shifted_coords = tensor.coords.int32().clone()
    shifted_coords[:, 1:] = shifted_coords[:, 1:] + jt.array(shift_window, dtype="int32").unsqueeze(0)

    MAX_COORDS = [i + j for i, j in zip(tensor.spatial_shape, shift_window)]
    NUM_WINDOWS = [math.ceil((mc + 1) / ws) for mc, ws in zip(MAX_COORDS, window_size)]
    offset = [1]
    for nw in reversed(NUM_WINDOWS):
        offset.append(offset[-1] * nw)
    offset = list(reversed(offset))

    shifted_coords[:, 1:] = shifted_coords[:, 1:] // jt.array(window_size, dtype="int32").unsqueeze(0)
    shifted_indices = (
        shifted_coords.int64() * jt.array(offset, dtype="int64").unsqueeze(0)
    ).sum(dim=1)

    si_np = shifted_indices.numpy()
    fwd_np = np.argsort(si_np, kind="stable").astype(np.int32)
    bwd_np = np.empty_like(fwd_np)
    bwd_np[fwd_np] = np.arange(fwd_np.shape[0], dtype=np.int32)
    _, counts = np.unique(si_np[fwd_np], return_counts=True)

    fwd_indices = jt.array(fwd_np, dtype="int32")
    bwd_indices = jt.array(bwd_np, dtype="int32")
    seq_lens = counts.astype(np.int32).tolist()
    cu = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
    attn_func_args = {
        "cu_seqlens": jt.array(cu, dtype="int32"),
        "max_seqlen": int(counts.max()) if len(counts) > 0 else 0,
    }
    return fwd_indices, bwd_indices, seq_lens, attn_func_args


def sparse_windowed_scaled_dot_product_self_attention(
    qkv: SparseTensor,
    window_size: int,
    shift_window: Tuple[int, int, int] = (0, 0, 0),
) -> SparseTensor:
    cache_name = f"windowed_attention_{window_size}_{shift_window}"
    cache = qkv.get_spatial_cache(cache_name)
    if cache is None:
        cache = calc_window_partition(qkv, window_size, shift_window)
        qkv.register_spatial_cache(cache_name, cache)
    fwd_indices, bwd_indices, seq_lens, attn_func_args = cache

    qkv_feats = qkv.feats[fwd_indices]  # [M, 3, H, C]
    fa = _get_flash_attn() if config.ATTN == "flash_attn" else None
    if fa is not None and jt.flags.use_cuda and str(qkv_feats.dtype) in ("float16", "bfloat16"):
        out = fa.flash_attn_varlen_qkvpacked_func(
            qkv_feats, attn_func_args["cu_seqlens"], attn_func_args["max_seqlen"]
        )
    else:
        q, k, v = qkv_feats[:, 0], qkv_feats[:, 1], qkv_feats[:, 2]
        outs = []
        start = 0
        for l in seq_lens:
            qi = q[start:start + l].unsqueeze(0).permute(0, 2, 1, 3)
            ki = k[start:start + l].unsqueeze(0).permute(0, 2, 1, 3)
            vi = v[start:start + l].unsqueeze(0).permute(0, 2, 1, 3)
            outs.append(nn.scaled_dot_product_attention(qi, ki, vi).permute(0, 2, 1, 3).squeeze(0))
            start += l
        out = jt.concat(outs, dim=0)

    return qkv.replace(out[bwd_indices])


def sparse_windowed_scaled_dot_product_cross_attention(
    q: SparseTensor,
    kv: SparseTensor,
    q_window_size: int,
    kv_window_size: int,
    q_shift_window: Tuple[int, int, int] = (0, 0, 0),
    kv_shift_window: Tuple[int, int, int] = (0, 0, 0),
) -> SparseTensor:
    q_name = f"windowed_attention_{q_window_size}_{q_shift_window}"
    q_cache = q.get_spatial_cache(q_name)
    if q_cache is None:
        q_cache = calc_window_partition(q, q_window_size, q_shift_window)
        q.register_spatial_cache(q_name, q_cache)
    q_fwd, q_bwd, q_lens, q_args = q_cache

    kv_name = f"windowed_attention_{kv_window_size}_{kv_shift_window}"
    kv_cache = kv.get_spatial_cache(kv_name)
    if kv_cache is None:
        kv_cache = calc_window_partition(kv, kv_window_size, kv_shift_window)
        kv.register_spatial_cache(kv_name, kv_cache)
    kv_fwd, _, kv_lens, kv_args = kv_cache

    q_feats = q.feats[q_fwd]
    kv_feats = kv.feats[kv_fwd]
    fa = _get_flash_attn() if config.ATTN == "flash_attn" else None
    if fa is not None and jt.flags.use_cuda and str(q_feats.dtype) in ("float16", "bfloat16"):
        out = fa.flash_attn_varlen_kvpacked_func(
            q_feats, kv_feats,
            q_args["cu_seqlens"], kv_args["cu_seqlens"],
            q_args["max_seqlen"], kv_args["max_seqlen"],
        )
    else:
        k, v = kv_feats[:, 0], kv_feats[:, 1]
        outs = []
        qs, kvs = 0, 0
        for ql, kvl in zip(q_lens, kv_lens):
            qi = q_feats[qs:qs + ql].unsqueeze(0).permute(0, 2, 1, 3)
            ki = k[kvs:kvs + kvl].unsqueeze(0).permute(0, 2, 1, 3)
            vi = v[kvs:kvs + kvl].unsqueeze(0).permute(0, 2, 1, 3)
            outs.append(nn.scaled_dot_product_attention(qi, ki, vi).permute(0, 2, 1, 3).squeeze(0))
            qs += ql
            kvs += kvl
        out = jt.concat(outs, dim=0)
    return q.replace(out[q_bwd])
