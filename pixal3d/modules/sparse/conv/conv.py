import importlib
import jittor as jt
from jittor import nn
from .. import config
from ..basic import SparseTensor

_backends = {}


class SparseConv3d(nn.Module):
    def __init__(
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
        super().__init__()
        backend = config.CONV
        if backend not in _backends:
            _backends[backend] = importlib.import_module(f"..conv_{backend}", __name__)
        _backends[backend].sparse_conv3d_init(
            self, in_channels, out_channels, kernel_size, stride, dilation, padding, bias, indice_key
        )

    def execute(self, x: SparseTensor) -> SparseTensor:
        return _backends[config.CONV].sparse_conv3d_forward(self, x)


class SparseInverseConv3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        dilation=1,
        bias: bool = True,
        indice_key=None,
    ):
        super().__init__()
        backend = config.CONV
        if backend not in _backends:
            _backends[backend] = importlib.import_module(f"..conv_{backend}", __name__)
        _backends[backend].sparse_inverse_conv3d_init(
            self, in_channels, out_channels, kernel_size, stride, dilation, bias, indice_key
        )

    def execute(self, x: SparseTensor) -> SparseTensor:
        return _backends[config.CONV].sparse_inverse_conv3d_forward(self, x)
