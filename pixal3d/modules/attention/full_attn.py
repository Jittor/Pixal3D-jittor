from typing import *
import math
import jittor as jt
from jittor import nn
from . import config

__all__ = [
    "scaled_dot_product_attention",
]

_FLASH_ATTN = None
_FLASH_ATTN_TRIED = False


def _get_flash_attn():
    global _FLASH_ATTN, _FLASH_ATTN_TRIED
    if not _FLASH_ATTN_TRIED:
        _FLASH_ATTN_TRIED = True
        try:
            import flash_attn_jittor
            _FLASH_ATTN = flash_attn_jittor
        except Exception:
            _FLASH_ATTN = None
    return _FLASH_ATTN


def _naive_sdpa(q: jt.Var, k: jt.Var, v: jt.Var) -> jt.Var:
    q = q.permute(0, 2, 1, 3)  # [N, H, L, C]
    k = k.permute(0, 2, 1, 3)
    v = v.permute(0, 2, 1, 3)
    scale_factor = 1.0 / math.sqrt(int(q.shape[-1]))
    attn_weight = nn.matmul(q.float32(), k.float32().transpose(-2, -1)) * scale_factor
    attn_weight = nn.softmax(attn_weight, dim=-1)
    out = nn.matmul(attn_weight, v.float32()).cast(q.dtype)
    return out.permute(0, 2, 1, 3)


def _jittor_sdpa(q: jt.Var, k: jt.Var, v: jt.Var) -> jt.Var:
    q = q.permute(0, 2, 1, 3)  # [N, H, L, C]
    k = k.permute(0, 2, 1, 3)
    v = v.permute(0, 2, 1, 3)
    out = nn.scaled_dot_product_attention(q, k, v)
    return out.permute(0, 2, 1, 3)


def scaled_dot_product_attention(*args, **kwargs) -> jt.Var:
    arg_names_dict = {1: ["qkv"], 2: ["q", "kv"], 3: ["q", "k", "v"]}
    num_all_args = len(args) + len(kwargs)
    assert num_all_args in arg_names_dict, f"Invalid number of arguments, got {num_all_args}"
    for key in arg_names_dict[num_all_args][len(args):]:
        assert key in kwargs, f"Missing argument {key}"

    if num_all_args == 1:
        qkv = args[0] if len(args) > 0 else kwargs["qkv"]
        assert len(qkv.shape) == 5 and qkv.shape[2] == 3
        ref_dtype = str(qkv.dtype)
    elif num_all_args == 2:
        q = args[0] if len(args) > 0 else kwargs["q"]
        kv = args[1] if len(args) > 1 else kwargs["kv"]
        assert q.shape[0] == kv.shape[0]
        ref_dtype = str(q.dtype)
    else:
        q = args[0] if len(args) > 0 else kwargs["q"]
        k = args[1] if len(args) > 1 else kwargs["k"]
        v = args[2] if len(args) > 2 else kwargs["v"]
        assert q.shape[0] == k.shape[0] == v.shape[0]
        ref_dtype = str(q.dtype)

    backend = config.BACKEND
    fa = _get_flash_attn() if backend == "flash_attn" else None
    can_use_fa = (
        fa is not None
        and jt.flags.use_cuda
        and ref_dtype in ("float16", "bfloat16")
    )

    if backend == "flash_attn" and can_use_fa:
        if num_all_args == 1:
            return fa.flash_attn_qkvpacked_func(qkv)
        elif num_all_args == 2:
            return fa.flash_attn_kvpacked_func(q, kv)
        else:
            return fa.flash_attn_func(q, k, v)
    elif backend in ("sdpa", "flash_attn"):
        if num_all_args == 1:
            q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        elif num_all_args == 2:
            k, v = kv[:, :, 0], kv[:, :, 1]
        return _jittor_sdpa(q, k, v)
    elif backend == "naive":
        if num_all_args == 1:
            q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        elif num_all_args == 2:
            k, v = kv[:, :, 0], kv[:, :, 1]
        return _naive_sdpa(q, k, v)
    else:
        raise ValueError(f"Unknown attention backend: {backend}")
