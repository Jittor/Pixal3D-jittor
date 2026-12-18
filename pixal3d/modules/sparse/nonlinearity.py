import jittor as jt
from jittor import nn
from .basic import VarLenTensor

__all__ = ["SparseReLU", "SparseSiLU", "SparseGELU", "SparseActivation"]


class SparseReLU(nn.ReLU):
    def execute(self, input: VarLenTensor) -> VarLenTensor:
        return input.replace(super().execute(input.feats))


class SparseSiLU(nn.SiLU):
    def execute(self, input: VarLenTensor) -> VarLenTensor:
        return input.replace(super().execute(input.feats))


class SparseGELU(nn.GELU):
    def execute(self, input: VarLenTensor) -> VarLenTensor:
        return input.replace(super().execute(input.feats))


class SparseActivation(nn.Module):
    def __init__(self, activation: nn.Module):
        super().__init__()
        self.activation = activation

    def execute(self, input: VarLenTensor) -> VarLenTensor:
        return input.replace(self.activation(input.feats))
