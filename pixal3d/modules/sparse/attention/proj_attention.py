"""
Sparse View-Aligned Projection Attention Module for Pixal3D (Native Jittor 2.0).
"""

from typing import *
import jittor as jt
from jittor import nn
from ..basic import SparseTensor, VarLenTensor


class SparseProjectAttention(nn.Module):
    def __init__(self, cross_attn_block: nn.Module, channels: int, proj_in_channels: int):
        super().__init__()
        self.cross_attn_block = cross_attn_block
        self.proj_linear = nn.Linear(proj_in_channels, channels, bias=True)

    def execute(self, x: SparseTensor, context) -> SparseTensor:
        if isinstance(context, dict):
            global_context = context["global"]
            proj_context = context["proj"]
        else:
            global_context, proj_context = context

        global_out = self.cross_attn_block(x, global_context)
        if isinstance(proj_context, SparseTensor):
            proj_feats = self.proj_linear(proj_context.feats)
        else:
            proj_feats = self.proj_linear(proj_context)
        return global_out.replace(proj_feats + global_out.feats)


class SparseGatedProjectAttention(nn.Module):
    def __init__(
        self,
        cross_attn_block: nn.Module,
        channels: int,
        dino_in_channels: int,
        vae_in_channels: int,
    ):
        super().__init__()
        self.cross_attn_block = cross_attn_block
        self.proj_linear = nn.Linear(dino_in_channels + vae_in_channels, channels, bias=True)
        with jt.no_grad():
            self.proj_linear.weight.assign(jt.zeros_like(self.proj_linear.weight))
            self.proj_linear.bias.assign(jt.zeros_like(self.proj_linear.bias))

    @staticmethod
    def _get_feats(t):
        return t.feats if isinstance(t, SparseTensor) else t

    def execute(self, x: SparseTensor, context) -> SparseTensor:
        if isinstance(context, dict):
            global_context = context["global"]
            proj_semantic = context["proj_semantic"]
            proj_color = context["proj_color"]
        else:
            global_context, proj_semantic, proj_color = context

        global_out = self.cross_attn_block(x, global_context)
        fused = self.proj_linear(
            jt.concat([self._get_feats(proj_semantic), self._get_feats(proj_color)], dim=-1)
        )
        return global_out.replace(fused + global_out.feats)
