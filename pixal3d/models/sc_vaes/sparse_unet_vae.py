from typing import *
import jittor as jt
from jittor import nn
from ...modules.utils import convert_module_to_f16, convert_module_to_f32, zero_module
from ...modules import sparse as sp
from ...modules.norm import LayerNorm32


def _repeat_channels(feats: jt.Var, factor: int) -> jt.Var:
    if factor == 1:
        return feats
    N, C = int(feats.shape[0]), int(feats.shape[1])
    return feats.unsqueeze(2).broadcast((N, C, factor)).reshape(N, C * factor)


class SparseResBlock3d(nn.Module):
    def __init__(
        self,
        channels: int,
        out_channels: Optional[int] = None,
        downsample: bool = False,
        upsample: bool = False,
        resample_mode: Literal["nearest", "spatial2channel"] = "nearest",
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.downsample = downsample
        self.upsample = upsample
        self.resample_mode = resample_mode
        self.use_checkpoint = use_checkpoint
        assert not (downsample and upsample)

        self.norm1 = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.norm2 = LayerNorm32(self.out_channels, elementwise_affine=False, eps=1e-6)
        if resample_mode == "nearest":
            self.conv1 = sp.SparseConv3d(channels, self.out_channels, 3)
        elif resample_mode == "spatial2channel" and not self.downsample:
            self.conv1 = sp.SparseConv3d(channels, self.out_channels * 8, 3)
        else:
            self.conv1 = sp.SparseConv3d(channels, self.out_channels // 8, 3)
        self.conv2 = zero_module(sp.SparseConv3d(self.out_channels, self.out_channels, 3))

        if resample_mode == "nearest":
            self.skip_connection = (
                sp.SparseLinear(channels, self.out_channels)
                if channels != self.out_channels
                else nn.Identity()
            )
        elif resample_mode == "spatial2channel" and self.downsample:
            oc = self.out_channels
            grp = channels * 8 // oc
            self.skip_connection = lambda x: x.replace(x.feats.reshape(int(x.feats.shape[0]), oc, grp).mean(dim=-1))
        else:
            rep = self.out_channels // (channels // 8)
            self.skip_connection = lambda x: x.replace(_repeat_channels(x.feats, rep))

        self.updown = None
        if self.downsample:
            self.updown = sp.SparseDownsample(2) if resample_mode == "nearest" else sp.SparseSpatial2Channel(2)
        elif self.upsample:
            self.to_subdiv = sp.SparseLinear(channels, 8)
            self.updown = sp.SparseUpsample(2) if resample_mode == "nearest" else sp.SparseChannel2Spatial(2)

    def _updown(self, x: sp.SparseTensor, subdiv: Optional[sp.SparseTensor] = None) -> sp.SparseTensor:
        if self.downsample:
            return self.updown(x)
        if self.upsample:
            return self.updown(x, subdiv.replace(subdiv.feats > 0))
        return x

    def execute(self, x: sp.SparseTensor):
        subdiv = self.to_subdiv(x) if self.upsample else None
        h = x.replace(self.norm1(x.feats))
        h = h.replace(nn.silu(h.feats))
        if self.resample_mode == "spatial2channel":
            h = self.conv1(h)
        h = self._updown(h, subdiv)
        x = self._updown(x, subdiv)
        if self.resample_mode == "nearest":
            h = self.conv1(h)
        h = h.replace(self.norm2(h.feats))
        h = h.replace(nn.silu(h.feats))
        h = self.conv2(h)
        h = h + self.skip_connection(x)
        if self.upsample:
            return h, subdiv
        return h


class SparseResBlockDownsample3d(nn.Module):
    def __init__(self, channels: int, out_channels: Optional[int] = None, use_checkpoint: bool = False):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.norm1 = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.norm2 = LayerNorm32(self.out_channels, elementwise_affine=False, eps=1e-6)
        self.conv1 = sp.SparseConv3d(channels, self.out_channels, 3)
        self.conv2 = zero_module(sp.SparseConv3d(self.out_channels, self.out_channels, 3))
        self.skip_connection = (
            sp.SparseLinear(channels, self.out_channels) if channels != self.out_channels else nn.Identity()
        )
        self.updown = sp.SparseDownsample(2)

    def execute(self, x: sp.SparseTensor) -> sp.SparseTensor:
        h = x.replace(nn.silu(self.norm1(x.feats)))
        h = self.updown(h)
        x = self.updown(x)
        h = self.conv1(h)
        h = h.replace(nn.silu(self.norm2(h.feats)))
        h = self.conv2(h)
        return h + self.skip_connection(x)


class SparseResBlockUpsample3d(nn.Module):
    def __init__(
        self,
        channels: int,
        out_channels: Optional[int] = None,
        use_checkpoint: bool = False,
        pred_subdiv: bool = True,
    ):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.pred_subdiv = pred_subdiv
        self.norm1 = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.norm2 = LayerNorm32(self.out_channels, elementwise_affine=False, eps=1e-6)
        self.conv1 = sp.SparseConv3d(channels, self.out_channels, 3)
        self.conv2 = zero_module(sp.SparseConv3d(self.out_channels, self.out_channels, 3))
        self.skip_connection = (
            sp.SparseLinear(channels, self.out_channels) if channels != self.out_channels else nn.Identity()
        )
        if self.pred_subdiv:
            self.to_subdiv = sp.SparseLinear(channels, 8)
        self.updown = sp.SparseUpsample(2)

    def execute(self, x: sp.SparseTensor, subdiv: Optional[sp.SparseTensor] = None):
        if self.pred_subdiv:
            subdiv = self.to_subdiv(x)
        h = x.replace(nn.silu(self.norm1(x.feats)))
        subdiv_bin = subdiv.replace(subdiv.feats > 0) if subdiv is not None else None
        h = self.updown(h, subdiv_bin)
        x = self.updown(x, subdiv_bin)
        h = self.conv1(h)
        h = h.replace(nn.silu(self.norm2(h.feats)))
        h = self.conv2(h)
        h = h + self.skip_connection(x)
        return (h, subdiv) if self.pred_subdiv else h


class SparseResBlockS2C3d(nn.Module):
    def __init__(self, channels: int, out_channels: Optional[int] = None, use_checkpoint: bool = False):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.norm1 = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.norm2 = LayerNorm32(self.out_channels, elementwise_affine=False, eps=1e-6)
        self.conv1 = sp.SparseConv3d(channels, self.out_channels // 8, 3)
        self.conv2 = zero_module(sp.SparseConv3d(self.out_channels, self.out_channels, 3))
        oc = self.out_channels
        grp = channels * 8 // oc
        self.skip_connection = lambda x: x.replace(x.feats.reshape(int(x.feats.shape[0]), oc, grp).mean(dim=-1))
        self.updown = sp.SparseSpatial2Channel(2)

    def execute(self, x: sp.SparseTensor) -> sp.SparseTensor:
        h = x.replace(nn.silu(self.norm1(x.feats)))
        h = self.conv1(h)
        h = self.updown(h)
        x = self.updown(x)
        h = h.replace(nn.silu(self.norm2(h.feats)))
        h = self.conv2(h)
        return h + self.skip_connection(x)


class SparseResBlockC2S3d(nn.Module):
    def __init__(
        self,
        channels: int,
        out_channels: Optional[int] = None,
        use_checkpoint: bool = False,
        pred_subdiv: bool = True,
    ):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.pred_subdiv = pred_subdiv
        self.norm1 = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.norm2 = LayerNorm32(self.out_channels, elementwise_affine=False, eps=1e-6)
        self.conv1 = sp.SparseConv3d(channels, self.out_channels * 8, 3)
        self.conv2 = zero_module(sp.SparseConv3d(self.out_channels, self.out_channels, 3))
        self._skip_rep = self.out_channels // (channels // 8)
        if pred_subdiv:
            self.to_subdiv = sp.SparseLinear(channels, 8)
        self.updown = sp.SparseChannel2Spatial(2)

    def execute(self, x: sp.SparseTensor, subdiv: Optional[sp.SparseTensor] = None):
        if self.pred_subdiv:
            subdiv = self.to_subdiv(x)
        h = x.replace(nn.silu(self.norm1(x.feats)))
        h = self.conv1(h)
        subdiv_bin = subdiv.replace(subdiv.feats > 0) if subdiv is not None else None
        h = self.updown(h, subdiv_bin)
        x = self.updown(x, subdiv_bin)
        h = h.replace(nn.silu(self.norm2(h.feats)))
        h = self.conv2(h)
        h = h + x.replace(_repeat_channels(x.feats, self._skip_rep))
        return (h, subdiv) if self.pred_subdiv else h


class SparseConvNeXtBlock3d(nn.Module):
    def __init__(self, channels: int, mlp_ratio: float = 4.0, use_checkpoint: bool = False):
        super().__init__()
        self.channels = channels
        self.norm = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.conv = sp.SparseConv3d(channels, channels, 3)
        hidden = int(channels * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.SiLU(),
            zero_module(nn.Linear(hidden, channels)),
        )

    def execute(self, x: sp.SparseTensor) -> sp.SparseTensor:
        h = self.conv(x)
        h = h.replace(self.norm(h.feats))
        h = h.replace(self.mlp(h.feats))
        return h + x


class SparseUnetVaeEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        model_channels: List[int],
        latent_channels: int,
        num_blocks: List[int],
        block_type: List[str],
        down_block_type: List[str],
        block_args: List[Dict[str, Any]],
        use_fp16: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.num_blocks = num_blocks
        self.dtype = "float16" if use_fp16 else "float32"

        self.input_layer = sp.SparseLinear(in_channels, model_channels[0])
        self.to_latent = sp.SparseLinear(model_channels[-1], 2 * latent_channels)
        self.blocks = nn.ModuleList([])
        for i in range(len(num_blocks)):
            stage = nn.ModuleList([])
            for _ in range(num_blocks[i]):
                stage.append(globals()[block_type[i]](model_channels[i], **block_args[i]))
            if i < len(num_blocks) - 1:
                stage.append(globals()[down_block_type[i]](model_channels[i], model_channels[i + 1], **block_args[i]))
            self.blocks.append(stage)

        if use_fp16:
            self.convert_to_fp16()

    def convert_to_fp16(self) -> None:
        self.blocks.apply(convert_module_to_f16)

    def convert_to_fp32(self) -> None:
        self.blocks.apply(convert_module_to_f32)

    def execute(self, x: sp.SparseTensor, sample_posterior: bool = False, return_raw: bool = False):
        h = self.input_layer(x).type(self.dtype)
        for res in self.blocks:
            for block in res:
                h = block(h)
        h = h.type(x.dtype)
        h = h.replace(nn.layer_norm(h.feats, (int(h.feats.shape[-1]),)))
        h = self.to_latent(h)
        mean, logvar = jt.chunk(h.feats, 2, dim=-1)
        if sample_posterior:
            std = jt.exp(0.5 * logvar)
            z = mean + std * jt.randn_like(std)
        else:
            z = mean
        z = h.replace(z)
        return (z, mean, logvar) if return_raw else z


class SparseUnetVaeDecoder(nn.Module):
    def __init__(
        self,
        out_channels: int,
        model_channels: List[int],
        latent_channels: int,
        num_blocks: List[int],
        block_type: List[str],
        up_block_type: List[str],
        block_args: List[Dict[str, Any]],
        use_fp16: bool = False,
        pred_subdiv: bool = True,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.model_channels = model_channels
        self.num_blocks = num_blocks
        self.use_fp16 = use_fp16
        self.pred_subdiv = pred_subdiv
        self.dtype = "float16" if use_fp16 else "float32"
        self.low_vram = False

        self.output_layer = sp.SparseLinear(model_channels[-1], out_channels)
        self.from_latent = sp.SparseLinear(latent_channels, model_channels[0])

        self.blocks = nn.ModuleList([])
        for i in range(len(num_blocks)):
            stage = nn.ModuleList([])
            for _ in range(num_blocks[i]):
                stage.append(globals()[block_type[i]](model_channels[i], **block_args[i]))
            if i < len(num_blocks) - 1:
                stage.append(
                    globals()[up_block_type[i]](
                        model_channels[i],
                        model_channels[i + 1],
                        pred_subdiv=pred_subdiv,
                        **block_args[i],
                    )
                )
            self.blocks.append(stage)

        if use_fp16:
            self.convert_to_fp16()

    def convert_to_fp16(self) -> None:
        self.blocks.apply(convert_module_to_f16)

    def convert_to_fp32(self) -> None:
        self.blocks.apply(convert_module_to_f32)

    def execute(
        self,
        x: sp.SparseTensor,
        guide_subs: Optional[List[sp.SparseTensor]] = None,
        return_subs: bool = False,
    ):
        assert guide_subs is None or self.pred_subdiv is False
        assert return_subs is False or self.pred_subdiv is True

        h = self.from_latent(x).type(self.dtype)
        subs = []
        for i, res in enumerate(self.blocks):
            for j, block in enumerate(res):
                if i < len(self.blocks) - 1 and j == len(res) - 1:
                    if self.pred_subdiv:
                        h, sub = block(h)
                        subs.append(sub)
                    else:
                        h = block(h, subdiv=guide_subs[i] if guide_subs is not None else None)
                else:
                    h = block(h)
                # Keep memory bounded across resolutions
                h.feats.sync()
        h = h.type(x.dtype)
        h = h.replace(nn.layer_norm(h.feats, (int(h.feats.shape[-1]),)))
        h = self.output_layer(h)
        if return_subs:
            return h, subs
        return h

    def upsample(self, x: sp.SparseTensor, upsample_times: int) -> jt.Var:
        assert self.pred_subdiv is True
        h = self.from_latent(x).type(self.dtype)
        for i, res in enumerate(self.blocks):
            if i == upsample_times:
                return h.coords
            for j, block in enumerate(res):
                if i < len(self.blocks) - 1 and j == len(res) - 1:
                    h, _ = block(h)
                else:
                    h = block(h)
                h.feats.sync()
        return h.coords
