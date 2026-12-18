import jittor as jt
from jittor import nn
from .basic import VarLenTensor

__all__ = ["SparseLinear"]


class SparseLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__(in_features, out_features, bias=bias)

    def execute(self, input: VarLenTensor) -> VarLenTensor:
        return input.replace(super().execute(input.feats))
