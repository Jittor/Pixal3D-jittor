"""
FlexGEMM backend for SparseConv3d bridged via Jittor 2.0's `jittor.compat`.

Parameters (`weight`, `bias`) remain native `jt.Var` tensors matching FlexGEMM's
`(Co, Kw, Kh, Kd, Ci)` layout. On CUDA when `flex_gemm` is installed, forward
dispatches to `flex_gemm.ops.spconv.sparse_submanifold_conv3d` (CUDA hashmap +
Triton split-K Tensor Core GEMM); on CPU it falls back to `conv_jittor`.
"""

from __future__ import annotations

import math
import jittor as jt

from ..basic import SparseTensor
from . import config
from . import conv_jittor
from ....utils.compat_bridge import ensure_torch_compat, to_compat_tensor, to_jittor

_FLEX_GEMM_MOD = None


def _get_flex_gemm():
    global _FLEX_GEMM_MOD
    if _FLEX_GEMM_MOD is None:
        ensure_torch_compat()
        import flex_gemm
        from flex_gemm.ops.spconv import sparse_submanifold_conv3d
        _FLEX_GEMM_MOD = (flex_gemm, sparse_submanifold_conv3d)
    return _FLEX_GEMM_MOD


def sparse_conv3d_init(
    self,
    in_channels: int,
    out_channels: int,
    kernel_size,
    stride=1,
    dilation=1,
    padding=None,
    bias: bool = True,
    indice_key=None,
):
    conv_jittor.sparse_conv3d_init(
        self, in_channels, out_channels, kernel_size, stride, dilation, padding, bias, indice_key
    )


def sparse_conv3d_forward(self, x: SparseTensor) -> SparseTensor:
    if not jt.flags.use_cuda:
        return conv_jittor.sparse_conv3d_forward(self, x)

    flex_gemm, sparse_submanifold_conv3d = _get_flex_gemm()
    flex_gemm.ops.spconv.set_algorithm(config.FLEX_GEMM_ALGO)
    flex_gemm.ops.spconv.set_hashmap_ratio(config.FLEX_GEMM_HASHMAP_RATIO)

    Co, Kd, Kh, Kw, Ci = [int(s) for s in self.weight.shape]
    neighbor_cache_key = f"SubMConv3d_flex_gemm_neighbor_cache_{Kw}x{Kh}x{Kd}_dilation{self.dilation}"
    neighbor_cache = x.get_spatial_cache(neighbor_cache_key)

    feats_t = to_compat_tensor(x.feats)
    coords_t = to_compat_tensor(x.coords.int32())
    weight_t = to_compat_tensor(self.weight.cast(x.feats.dtype))
    bias_t = to_compat_tensor(self.bias.cast(x.feats.dtype)) if self.bias is not None else None

    out_t, neighbor_cache_ = sparse_submanifold_conv3d(
        feats_t,
        coords_t,
        (*x.shape, *x.spatial_shape),
        weight_t,
        bias_t,
        neighbor_cache,
        self.dilation,
    )

    if neighbor_cache is None:
        x.register_spatial_cache(neighbor_cache_key, neighbor_cache_)

    return x.replace(to_jittor(out_t))


def sparse_inverse_conv3d_init(self, *args, **kwargs):
    raise NotImplementedError("SparseInverseConv3d with flex_gemm is not implemented yet")


def sparse_inverse_conv3d_forward(self, x: SparseTensor) -> SparseTensor:
    raise NotImplementedError("SparseInverseConv3d with flex_gemm is not implemented yet")
