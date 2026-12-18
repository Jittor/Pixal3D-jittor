"""
View-Aligned Projection Attention Module for Pixal3D (Native Jittor 2.0).
"""

from typing import *
import jittor as jt
from jittor import nn


class ProjectAttention(nn.Module):
    def __init__(self, cross_attn_block: nn.Module, channels: int, proj_in_channels: int):
        super().__init__()
        self.cross_attn_block = cross_attn_block
        self.proj_linear = nn.Linear(proj_in_channels, channels, bias=True)

    def execute(
        self,
        x: jt.Var,
        context: Union[Dict[str, jt.Var], Tuple[jt.Var, jt.Var]],
    ) -> jt.Var:
        if isinstance(context, dict):
            global_context = context["global"]
            proj_context = context["proj"]
        else:
            global_context, proj_context = context

        global_out = self.cross_attn_block(x, global_context)
        proj_out = self.proj_linear(proj_context)
        return proj_out + global_out


class GatedProjectAttention(nn.Module):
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

    def execute(self, x: jt.Var, context: Union[Dict[str, jt.Var], Tuple]) -> jt.Var:
        if isinstance(context, dict):
            global_context = context["global"]
            proj_semantic = context["proj_semantic"]
            proj_color = context["proj_color"]
        else:
            global_context, proj_semantic, proj_color = context

        global_out = self.cross_attn_block(x, global_context)
        fused = self.proj_linear(jt.concat([proj_semantic, proj_color], dim=-1))
        return fused + global_out
