from typing import *
import jittor as jt
from jittor import nn
from ...modules import sparse as sp
from .sparse_unet_vae import (
    SparseResBlock3d,
    SparseConvNeXtBlock3d,
    SparseResBlockDownsample3d,
    SparseResBlockUpsample3d,
    SparseResBlockS2C3d,
    SparseResBlockC2S3d,
    SparseUnetVaeEncoder,
    SparseUnetVaeDecoder,
)
from ...representations import Mesh
from ...utils.o_voxel_backend import flexible_dual_grid_to_mesh


class FlexiDualGridVaeEncoder(SparseUnetVaeEncoder):
    def __init__(
        self,
        model_channels: List[int],
        latent_channels: int,
        num_blocks: List[int],
        block_type: List[str],
        down_block_type: List[str],
        block_args: List[Dict[str, Any]],
        use_fp16: bool = False,
    ):
        super().__init__(
            6, model_channels, latent_channels, num_blocks,
            block_type, down_block_type, block_args, use_fp16,
        )

    def execute(self, vertices: sp.SparseTensor, intersected: sp.SparseTensor, sample_posterior=False, return_raw=False):
        x = vertices.replace(jt.concat([
            vertices.feats - 0.5,
            intersected.feats.float32() - 0.5,
        ], dim=1))
        return super().execute(x, sample_posterior, return_raw)


class FlexiDualGridVaeDecoder(SparseUnetVaeDecoder):
    def __init__(
        self,
        resolution: int,
        model_channels: List[int],
        latent_channels: int,
        num_blocks: List[int],
        block_type: List[str],
        up_block_type: List[str],
        block_args: List[Dict[str, Any]],
        voxel_margin: float = 0.5,
        use_fp16: bool = False,
    ):
        self.resolution = resolution
        self.voxel_margin = voxel_margin
        super().__init__(
            7, model_channels, latent_channels, num_blocks,
            block_type, up_block_type, block_args, use_fp16,
        )

    def set_resolution(self, resolution: int) -> None:
        self.resolution = resolution

    def execute(self, x: sp.SparseTensor, gt_intersected: Optional[sp.SparseTensor] = None, **kwargs):
        decoded = super().execute(x, **kwargs)
        out_list = list(decoded) if isinstance(decoded, tuple) else [decoded]
        h = out_list[0]
        vertices = h.replace((1.0 + 2.0 * self.voxel_margin) * jt.sigmoid(h.feats[..., 0:3]) - self.voxel_margin)
        intersected = h.replace(h.feats[..., 3:6] > 0)
        quad_lerp = h.replace(nn.softplus(h.feats[..., 6:7]))
        mesh = [
            Mesh(*flexible_dual_grid_to_mesh(
                v.coords[:, 1:], v.feats, i.feats, q.feats,
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                grid_size=self.resolution,
                train=False,
            ))
            for v, i, q in zip(vertices, intersected, quad_lerp)
        ]
        out_list[0] = mesh
        return out_list[0] if len(out_list) == 1 else tuple(out_list)
