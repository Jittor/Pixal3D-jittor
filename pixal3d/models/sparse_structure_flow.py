from typing import *
from functools import partial
import math
import numpy as np
import jittor as jt
from jittor import nn
from ..modules.utils import convert_module_to, manual_cast, str_to_dtype
from ..modules.transformer import AbsolutePositionEmbedder, ModulatedTransformerCrossBlock
from ..modules.attention import RotaryPositionEmbedder


class TimestepEmbedder(nn.Module):
    """Embeds scalar timesteps into vector representations."""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t: jt.Var, dim: int, max_period: float = 10000.0) -> jt.Var:
        half = dim // 2
        freqs = jt.exp(
            -math.log(max_period) * jt.arange(0, half, dtype="float32") / half
        )
        args = t[:, None].float32() * freqs[None, :]
        embedding = jt.concat([jt.cos(args), jt.sin(args)], dim=-1)
        if dim % 2:
            embedding = jt.concat([embedding, jt.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def execute(self, t: jt.Var) -> jt.Var:
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        return self.mlp(t_freq)


class SparseStructureFlowModel(nn.Module):
    """
    Native Jittor Sparse Structure Flow Model for 3D generation.
    """

    def __init__(
        self,
        resolution: int,
        in_channels: int,
        model_channels: int,
        cond_channels: int,
        out_channels: int,
        num_blocks: int,
        num_heads: Optional[int] = None,
        num_head_channels: Optional[int] = 64,
        mlp_ratio: float = 4,
        pe_mode: Literal["ape", "rope"] = "ape",
        rope_freq: Tuple[float, float] = (1.0, 10000.0),
        dtype: str = "float32",
        use_checkpoint: bool = False,
        share_mod: bool = False,
        initialization: str = "vanilla",
        qk_rms_norm: bool = False,
        qk_rms_norm_cross: bool = False,
        image_attn_mode: Literal["cross", "proj", "gated_proj"] = "cross",
        proj_in_channels: Optional[int] = None,
        vae_in_channels: Optional[int] = None,
        **kwargs,
    ):
        super().__init__()
        self.resolution = resolution
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.cond_channels = cond_channels
        self.out_channels = out_channels
        self.num_blocks = num_blocks
        self.num_heads = num_heads or model_channels // num_head_channels
        self.mlp_ratio = mlp_ratio
        self.pe_mode = pe_mode
        self.use_checkpoint = use_checkpoint
        self.share_mod = share_mod
        self.initialization = initialization
        self.qk_rms_norm = qk_rms_norm
        self.qk_rms_norm_cross = qk_rms_norm_cross
        self.image_attn_mode = image_attn_mode
        self.proj_in_channels = proj_in_channels
        self.vae_in_channels = vae_in_channels
        self.dtype = str_to_dtype(dtype)

        self.t_embedder = TimestepEmbedder(model_channels)
        if share_mod:
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(model_channels, 6 * model_channels, bias=True),
            )

        if pe_mode == "ape":
            pos_embedder = AbsolutePositionEmbedder(model_channels, 3)
            r = jt.arange(resolution, dtype="float32")
            coords = jt.stack(jt.meshgrid(r, r, r), dim=-1).reshape(-1, 3)
            pos_emb = pos_embedder(coords)
            self.register_buffer("pos_emb", pos_emb)
            self.rope_phases = None
        elif pe_mode == "rope":
            pos_embedder = RotaryPositionEmbedder(self.model_channels // self.num_heads, 3, rope_freq=rope_freq)
            r = jt.arange(resolution, dtype="float32")
            coords = jt.stack(jt.meshgrid(r, r, r), dim=-1).reshape(-1, 3)
            rope_phases = pos_embedder(coords)
            self.register_buffer("rope_phases", rope_phases)
        else:
            self.rope_phases = None

        self.input_layer = nn.Linear(in_channels, model_channels)
        self.blocks = nn.ModuleList([
            ModulatedTransformerCrossBlock(
                model_channels,
                cond_channels,
                num_heads=self.num_heads,
                mlp_ratio=self.mlp_ratio,
                attn_mode="full",
                use_checkpoint=self.use_checkpoint,
                use_rope=(pe_mode == "rope"),
                rope_freq=rope_freq,
                share_mod=share_mod,
                qk_rms_norm=self.qk_rms_norm,
                qk_rms_norm_cross=self.qk_rms_norm_cross,
                image_attn_mode=image_attn_mode,
                proj_in_channels=proj_in_channels,
                vae_in_channels=vae_in_channels,
            )
            for _ in range(num_blocks)
        ])
        self.out_layer = nn.Linear(model_channels, out_channels)
        self.convert_to(self.dtype)

    def convert_to(self, dtype: str) -> None:
        self.dtype = str_to_dtype(dtype)
        self.blocks.apply(partial(convert_module_to, dtype=self.dtype))

    def execute(self, x: jt.Var, t: jt.Var, cond) -> jt.Var:
        assert list(int(s) for s in x.shape) == [int(x.shape[0]), self.in_channels, self.resolution, self.resolution, self.resolution], (
            f"Input shape mismatch, got {x.shape}"
        )

        h = x.reshape(int(x.shape[0]), int(x.shape[1]), -1).permute(0, 2, 1).contiguous()
        h = self.input_layer(h)
        if self.pe_mode == "ape":
            h = h + self.pos_emb[None]

        t_emb = self.t_embedder(t)
        if self.share_mod:
            t_emb = self.adaLN_modulation(t_emb)
        t_emb = manual_cast(t_emb, self.dtype)
        h = manual_cast(h, self.dtype)

        if self.image_attn_mode == "proj":
            if isinstance(cond, dict):
                global_cond = cond["global"]
                proj_cond = cond["proj"]
            else:
                global_cond, proj_cond = cond
            global_cond = manual_cast(global_cond, self.dtype)
            proj_cond = manual_cast(proj_cond, self.dtype)
            cond = (global_cond, proj_cond)
        elif self.image_attn_mode == "gated_proj":
            cond = {
                "global": manual_cast(cond["global"], self.dtype),
                "proj_semantic": manual_cast(cond["proj_semantic"], self.dtype),
                "proj_color": manual_cast(cond["proj_color"], self.dtype),
            }
        else:
            cond = manual_cast(cond, self.dtype)

        for i, block in enumerate(self.blocks):
            h = block(h, t_emb, cond, self.rope_phases)
            if (i & 5) == 5:
                h.sync()

        h = manual_cast(h, x.dtype)
        h = nn.layer_norm(h, (int(h.shape[-1]),))
        h = self.out_layer(h)
        h = h.permute(0, 2, 1).reshape(int(h.shape[0]), int(h.shape[2]), self.resolution, self.resolution, self.resolution).contiguous()
        return h
