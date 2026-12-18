import jittor as jt
from jittor import nn
from .utils import manual_cast


class LayerNorm32(nn.LayerNorm):
    def execute(self, x: jt.Var) -> jt.Var:
        x_dtype = x.dtype
        x = manual_cast(x, "float32")
        o = super().execute(x)
        return manual_cast(o, x_dtype)


class GroupNorm32(nn.GroupNorm):
    """
    A GroupNorm layer that converts to float32 before the forward pass.
    """
    def execute(self, x: jt.Var) -> jt.Var:
        x_dtype = x.dtype
        x = manual_cast(x, "float32")
        o = super().execute(x)
        return manual_cast(o, x_dtype)


class ChannelLayerNorm32(LayerNorm32):
    def execute(self, x: jt.Var) -> jt.Var:
        dim = x.ndim
        perm_to_last = (0,) + tuple(range(2, dim)) + (1,)
        perm_back = (0, dim - 1) + tuple(range(1, dim - 1))
        x = x.permute(*perm_to_last).contiguous()
        x = super().execute(x)
        x = x.permute(*perm_back).contiguous()
        return x
