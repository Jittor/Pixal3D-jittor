from typing import *
import jittor as jt
from jittor import nn
from ..basic import VarLenTensor
from .. import config

__all__ = ["sparse_scaled_dot_product_attention"]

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


def _cu_seqlens(seqlens: List[int]) -> jt.Var:
    acc = [0]
    for l in seqlens:
        acc.append(acc[-1] + int(l))
    return jt.array(acc, dtype="int32")


def sparse_scaled_dot_product_attention(*args, **kwargs):
    arg_names_dict = {1: ["qkv"], 2: ["q", "kv"], 3: ["q", "k", "v"]}
    num_all_args = len(args) + len(kwargs)
    assert num_all_args in arg_names_dict, f"Invalid number of arguments, got {num_all_args}"
    for key in arg_names_dict[num_all_args][len(args):]:
        assert key in kwargs, f"Missing argument {key}"

    if num_all_args == 1:
        qkv = args[0] if len(args) > 0 else kwargs["qkv"]
        assert isinstance(qkv, VarLenTensor)
        s = qkv
        q_seqlen = [qkv.layout[i].stop - qkv.layout[i].start for i in range(qkv.shape[0])]
        kv_seqlen = q_seqlen
        qkv = qkv.feats  # [T, 3, H, C]
        ref_dtype = str(qkv.dtype)
    elif num_all_args == 2:
        q = args[0] if len(args) > 0 else kwargs["q"]
        kv = args[1] if len(args) > 1 else kwargs["kv"]
        assert q.shape[0] == kv.shape[0]
        if isinstance(q, VarLenTensor):
            s = q
            q_seqlen = [q.layout[i].stop - q.layout[i].start for i in range(q.shape[0])]
            q = q.feats
        else:
            s = None
            N, L, H, C = q.shape
            q_seqlen = [L] * N
            q = q.reshape(N * L, H, C)
        if isinstance(kv, VarLenTensor):
            kv_seqlen = [kv.layout[i].stop - kv.layout[i].start for i in range(kv.shape[0])]
            kv = kv.feats
        else:
            N_kv, L_kv, _, H_kv, C_kv = kv.shape
            kv_seqlen = [L_kv] * N_kv
            kv = kv.reshape(N_kv * L_kv, 2, H_kv, C_kv)
        ref_dtype = str(q.dtype)
    else:
        q = args[0] if len(args) > 0 else kwargs["q"]
        k = args[1] if len(args) > 1 else kwargs["k"]
        v = args[2] if len(args) > 2 else kwargs["v"]
        assert q.shape[0] == k.shape[0] == v.shape[0]
        if isinstance(q, VarLenTensor):
            s = q
            q_seqlen = [q.layout[i].stop - q.layout[i].start for i in range(q.shape[0])]
            q = q.feats
        else:
            s = None
            N, L, H, CI = q.shape
            q_seqlen = [L] * N
            q = q.reshape(N * L, H, CI)
        if isinstance(k, VarLenTensor):
            kv_seqlen = [k.layout[i].stop - k.layout[i].start for i in range(k.shape[0])]
            k = k.feats
            v = v.feats
        else:
            N_k, L_k, H_k, CI_k = k.shape
            CO_k = v.shape[-1]
            kv_seqlen = [L_k] * N_k
            k = k.reshape(N_k * L_k, H_k, CI_k)
            v = v.reshape(N_k * L_k, H_k, CO_k)
        ref_dtype = str(q.dtype)

    backend = config.ATTN
    fa = _get_flash_attn() if backend == "flash_attn" else None
    can_use_fa = (
        fa is not None
        and jt.flags.use_cuda
        and ref_dtype in ("float16", "bfloat16")
    )

    if backend == "flash_attn" and can_use_fa:
        cu_seqlens_q = _cu_seqlens(q_seqlen)
        max_q = int(max(q_seqlen))
        if num_all_args == 1:
            out = fa.flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens_q, max_q)
        elif num_all_args == 2:
            cu_seqlens_kv = _cu_seqlens(kv_seqlen)
            out = fa.flash_attn_varlen_kvpacked_func(q, kv, cu_seqlens_q, cu_seqlens_kv, max_q, int(max(kv_seqlen)))
        else:
            cu_seqlens_kv = _cu_seqlens(kv_seqlen)
            out = fa.flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_kv, max_q, int(max(kv_seqlen)))
    elif backend in ("sdpa", "flash_attn"):
        if num_all_args == 1:
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        elif num_all_args == 2:
            k, v = kv[:, 0], kv[:, 1]
        q_offs = [0]
        for l in q_seqlen:
            q_offs.append(q_offs[-1] + int(l))
        kv_offs = [0]
        for l in kv_seqlen:
            kv_offs.append(kv_offs[-1] + int(l))
        outs = []
        for i in range(len(q_seqlen)):
            qi = q[q_offs[i]:q_offs[i + 1]].unsqueeze(0).permute(0, 2, 1, 3)
            ki = k[kv_offs[i]:kv_offs[i + 1]].unsqueeze(0).permute(0, 2, 1, 3)
            vi = v[kv_offs[i]:kv_offs[i + 1]].unsqueeze(0).permute(0, 2, 1, 3)
            oi = nn.scaled_dot_product_attention(qi, ki, vi)
            outs.append(oi.permute(0, 2, 1, 3).squeeze(0))
        out = jt.concat(outs, dim=0)
    else:
        raise ValueError(f"Unknown sparse attention backend: {backend}")

    if s is not None:
        return s.replace(out)
    return out.reshape(N, L, H, -1)
