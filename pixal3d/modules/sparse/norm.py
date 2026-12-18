import jittor as jt
from jittor import nn
from ..utils import manual_cast
from .basic import VarLenTensor

__all__ = [
    "SparseGroupNorm",
    "SparseLayerNorm",
    "SparseGroupNorm32",
    "SparseLayerNorm32",
]


class SparseGroupNorm(nn.GroupNorm):
    def __init__(self, num_groups, num_channels, eps=1e-5, affine=True):
        super().__init__(num_groups, num_channels, eps=eps, affine=affine)

    def execute(self, input: VarLenTensor) -> VarLenTensor:
        outs = []
        for k in range(input.shape[0]):
            bfeats = input.feats[input.layout[k]]
            bfeats = bfeats.permute(1, 0).reshape(1, input.shape[1], -1)
            bfeats = super().execute(bfeats)
            bfeats = bfeats.reshape(input.shape[1], -1).permute(1, 0)
            outs.append(bfeats)
        return input.replace(jt.concat(outs, dim=0))


class SparseLayerNorm(nn.LayerNorm):
    def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True):
        super().__init__(normalized_shape, eps=eps, elementwise_affine=elementwise_affine)

    def execute(self, input: VarLenTensor) -> VarLenTensor:
        outs = []
        for k in range(input.shape[0]):
            bfeats = input.feats[input.layout[k]]
            bfeats = super().execute(bfeats)
            outs.append(bfeats)
        return input.replace(jt.concat(outs, dim=0))


class SparseGroupNorm32(SparseGroupNorm):
    def execute(self, x: VarLenTensor) -> VarLenTensor:
        x_dtype = x.dtype
        x = manual_cast(x, "float32")
        o = super().execute(x)
        return manual_cast(o, x_dtype)


class SparseLayerNorm32(SparseLayerNorm):
    def execute(self, x: VarLenTensor) -> VarLenTensor:
        x_dtype = x.dtype
        x = manual_cast(x, "float32")
        o = super().execute(x)
        return manual_cast(o, x_dtype)
