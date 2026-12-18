"""
Native Jittor 2.0 implementation of NAF (Neighborhood Attention Filtering)
from `valeoai/NAF`, with a native Jittor CUDA cross-scale 2D neighborhood
attention kernel (`na2d_cross_scale_cuda`).

This eliminates the PyTorch-only `natten` C++ extension while loading the
exact official `naf_release.pth` checkpoint and matching NATTEN numerics.
"""

from __future__ import annotations

import math
import os
import urllib.request
from typing import Literal, Optional, Tuple

import numpy as np
import jittor as jt
from jittor import nn


class EncBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        norm_kwargs: Optional[dict] = None,
        pad_mode: str = "zeros",
        norm_fn=None,
        activation_fn=nn.SiLU,
        use_conv_shortcut: bool = False,
        bias: bool = True,
        residual: bool = False,
    ):
        super().__init__()
        norm_kwargs = norm_kwargs or {}
        self.use_conv_shortcut = use_conv_shortcut
        self.norm1 = norm_fn(**norm_kwargs)
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            padding_mode=pad_mode,
            bias=bias,
        )
        self.norm2 = norm_fn(**norm_kwargs)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            padding_mode=pad_mode,
            bias=bias,
        )
        self.activation_fn = activation_fn()
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                padding=0,
                padding_mode=pad_mode,
                bias=bias,
            )
        self.residual = residual

    def execute(self, x: jt.Var) -> jt.Var:
        residual = x
        x = self.norm1(x)
        x = self.activation_fn(x)
        x = self.conv1(x)
        x = self.norm2(x)
        x = self.activation_fn(x)
        x = self.conv2(x)
        if self.use_conv_shortcut or residual.shape != x.shape:
            residual = self.shortcut(residual)
        if self.residual:
            return x + residual
        return x


def _make_encoder(
    in_dim: int,
    hidden_dim: int,
    kernel_size: int = 1,
    ks_res: int = 1,
    num_layers: int = 2,
    bias: bool = True,
    num_groups: int = 8,
    residual: bool = False,
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(
            in_dim,
            hidden_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            padding_mode="reflect",
            bias=bias,
        ),
        *[
            EncBlock(
                hidden_dim,
                hidden_dim,
                kernel_size=ks_res,
                pad_mode="reflect",
                norm_fn=nn.GroupNorm,
                norm_kwargs={"num_groups": num_groups, "num_channels": hidden_dim},
                activation_fn=nn.SiLU,
                use_conv_shortcut=False,
                bias=bias,
                residual=residual,
            )
            for _ in range(num_layers)
        ],
    )


def _rope_rotate_half(x: jt.Var) -> jt.Var:
    x1, x2 = jt.chunk(x, 2, dim=-1)
    return jt.concat([-x2, x1], dim=-1)


def _rope_apply(x: jt.Var, sin: jt.Var, cos: jt.Var) -> jt.Var:
    return (x * cos) + (_rope_rotate_half(x) * sin)


class RoPE2D(nn.Module):
    """Exact native Jittor port of `valeoai/NAF` axial 2D RoPE."""

    def __init__(
        self,
        embed_dim: int,
        *,
        num_heads: int,
        base: float = 100.0,
        min_period: Optional[float] = None,
        max_period: Optional[float] = None,
        normalize_coords: Literal["min", "max", "separate"] = "separate",
        rescale_coords: Optional[float] = None,
    ):
        super().__init__()
        assert embed_dim % (4 * num_heads) == 0
        self.num_heads = num_heads
        self.base = base
        self.min_period = min_period
        self.max_period = max_period
        self.D_head = embed_dim // num_heads
        self.normalize_coords = normalize_coords
        self.rescale_coords = rescale_coords
        self._cached_coords = None
        self._cached_hw = None

        if self.base is not None:
            periods = self.base ** (
                2.0 * jt.arange(self.D_head // 4, dtype="float32") / (self.D_head // 2)
            )
        else:
            periods = jt.array(
                np.logspace(math.log10(min_period), math.log10(max_period), self.D_head // 4),
                dtype="float32",
            )
        self.register_buffer("periods", periods)

    def create_coordinate(self, H: int, W: int) -> jt.Var:
        if self.normalize_coords == "max":
            denom_h = denom_w = float(max(H, W))
        elif self.normalize_coords == "min":
            denom_h = denom_w = float(min(H, W))
        elif self.normalize_coords == "separate":
            denom_h, denom_w = float(H), float(W)
        else:
            raise ValueError(f"Unknown normalize_coords: {self.normalize_coords}")

        coords_h = (jt.arange(H, dtype="float32") + 0.5) / denom_h
        coords_w = (jt.arange(W, dtype="float32") + 0.5) / denom_w
        gh, gw = jt.meshgrid(coords_h, coords_w)
        coords = jt.stack([gh, gw], dim=-1).reshape(H * W, 2)
        return 2.0 * coords - 1.0

    def execute(self, x: jt.Var) -> jt.Var:
        B, C, H, W = x.shape
        D = self.D_head
        N = self.num_heads
        x_flat = x.reshape(B, N, D, H * W).permute(0, 1, 3, 2)  # [B, N, HW, D]

        if (H, W) != self._cached_hw:
            self._cached_coords = self.create_coordinate(H, W)
            self._cached_hw = (H, W)

        coords = self._cached_coords  # [HW, 2]
        periods = self.periods.float32()
        angles = 2.0 * math.pi * coords[:, :, None] / periods[None, None, :]  # [HW, 2, D//4]
        angles = angles.reshape(H * W, D // 2)
        angles = jt.concat([angles, angles], dim=-1)  # [HW, D]
        cos = jt.cos(angles).cast(x.dtype)
        sin = jt.sin(angles).cast(x.dtype)

        x_rot = _rope_apply(x_flat, sin, cos)  # [B, N, HW, D]
        return x_rot.permute(0, 1, 3, 2).reshape(B, C, H, W)


class ImageEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 256,
        heads_rope: int = 4,
        use_encoder: bool = True,
        rope_base: float = 100.0,
        rope_rescale: float = 2.0,
        img_layers: int = 2,
    ):
        super().__init__()
        self.use_encoder = use_encoder
        self.out_channels = out_channels
        self.encoder = _make_encoder(
            in_channels, out_channels // 2, kernel_size=1, ks_res=1, num_layers=img_layers
        )
        self.sem_encoder = _make_encoder(
            in_channels, out_channels // 2, kernel_size=3, ks_res=3, num_layers=img_layers
        )
        self.rope = RoPE2D(
            embed_dim=out_channels,
            num_heads=heads_rope,
            base=rope_base,
            rescale_coords=rope_rescale,
        )

    def execute(self, x: jt.Var, output_size: Tuple[int, int]) -> jt.Var:
        o_size = output_size
        if x.shape[-2] > 4 * o_size[0] or x.shape[-1] > 4 * o_size[1]:
            x = nn.interpolate(
                x,
                size=(
                    min(x.shape[-2], 4 * o_size[0], 4 * o_size[1]),
                    min(x.shape[-1], 4 * o_size[1], 4 * o_size[0]),
                ),
                mode="bilinear",
                align_corners=False,
            )
        if self.use_encoder:
            x = jt.concat([self.encoder(x), self.sem_encoder(x)], dim=1)
        x = nn.adaptive_avg_pool2d(x, output_size=o_size)
        x = self.rope(x)
        return x


class QueryEncoder(nn.Module):
    def execute(self, x: jt.Var) -> jt.Var:
        return x


class KeyEncoder(nn.Module):
    def execute(self, x: jt.Var, features: jt.Var) -> jt.Var:
        return nn.adaptive_avg_pool2d(x, output_size=(int(features.shape[-2]), int(features.shape[-1])))


def na2d_cross_scale(
    q: jt.Var,
    k_lr: jt.Var,
    v_lr: jt.Var,
    num_heads: int = 4,
    kernel_size: int = 9,
) -> jt.Var:
    """
    Native Jittor CUDA cross-scale 2D neighborhood attention matching NATTEN's
    `na2d(q, nearest_exact(k_lr), nearest_exact(v_lr), kernel_size=(K,K), dilation=(Hq//Hk, Wq//Wk))`
    without materializing the upsampled (Hq, Wq, Cv) tensor.

    Args:
        q:    [B, Cq, Hq, Wq] float32 (Cq = num_heads * Dq)
        k_lr: [B, Cq, Hk, Wk] float32
        v_lr: [B, Cv, Hk, Wk] float32 (Cv = num_heads * Dv)
    Returns:
        out:  [B, Cv, Hq, Wq] float32
    """
    B, Cq, Hq, Wq = [int(s) for s in q.shape]
    _, _, Hk, Wk = [int(s) for s in k_lr.shape]
    Cv = int(v_lr.shape[1])
    H = int(num_heads)
    Dq = Cq // H
    Dv = Cv // H
    K = int(kernel_size)
    scale = float(Dq ** -0.5)

    # Convert to channel-last per head:
    # q:    [B, H, Hq, Wq, Dq]
    # k_lr: [B, H, Hk, Wk, Dq]
    # v_lr: [B, H, Hk, Wk, Dv]
    q_nh = q.float32().reshape(B, H, Dq, Hq, Wq).permute(0, 1, 3, 4, 2).contiguous()
    k_nh = k_lr.float32().reshape(B, H, Dq, Hk, Wk).permute(0, 1, 3, 4, 2).contiguous()
    v_nh = v_lr.float32().reshape(B, H, Dv, Hk, Wk).permute(0, 1, 3, 4, 2).contiguous()

    # Exact dilation mapping: nearest-exact maps qi in [0, Hq) -> pi = floor(qi * Hk / Hq)
    # When Hq % Hk == 0 (standard 512/32=16, 1024/64=16), this is exact integer division qi // dil.
    out_nh = jt.code(
        shape=(B, H, Hq, Wq, Dv),
        dtype="float32",
        inputs=[q_nh, k_nh, v_nh],
        cuda_header=r"""
        #include <cmath>
        #include <cfloat>
        // One warp (32 threads) cooperatively computes one (b, head, hq, wq) output vector of length Dv.
        __global__ void na2d_cross_scale_warp_kernel(
            const float* __restrict__ q,
            const float* __restrict__ k,
            const float* __restrict__ v,
            float* __restrict__ out,
            int B, int num_heads, int Hq, int Wq, int Hk, int Wk,
            int Dq, int Dv, int K, float scale
        ) {
            int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
            int lane = threadIdx.x & 31;
            int total = B * num_heads * Hq * Wq;
            if (warp_id >= total) return;

            int tmp = warp_id;
            int wq = tmp % Wq; tmp /= Wq;
            int hq = tmp % Hq; tmp /= Hq;
            int head = tmp % num_heads; tmp /= num_heads;
            int b = tmp;

            int kh = K / 2;
            // Exact nearest-exact index in LR grid
            int ph = (hq * Hk) / Hq;
            int pw = (wq * Wk) / Wq;

            // NATTEN boundary window clamping
            int h_start = ph - kh;
            if (h_start < 0) h_start = 0;
            if (h_start + K > Hk) h_start = max(0, Hk - K);
            int w_start = pw - kh;
            if (w_start < 0) w_start = 0;
            if (w_start + K > Wk) w_start = max(0, Wk - K);
            int kh_eff = min(K, Hk - h_start);
            int kw_eff = min(K, Wk - w_start);
            int K2 = kh_eff * kw_eff;

            const float* q_ptr = q + static_cast<size_t>(warp_id) * Dq;
            size_t bh_k_off = (static_cast<size_t>(b) * num_heads + head) * Hk * Wk;

            // Load Q into registers (Dq <= 256, typically 64 -> 2 floats per lane)
            float q_reg[8];
            int q_iters = (Dq + 31) >> 5;
            for (int i = 0; i < q_iters; ++i) {
                int d = lane + i * 32;
                q_reg[i] = (d < Dq) ? q_ptr[d] : 0.0f;
            }

            // Compute K2 attention logits (max 81 for K=9)
            float logits[121];
            float max_l = -FLT_MAX;
            int idx = 0;
            for (int dy = 0; dy < kh_eff; ++dy) {
                int ky = h_start + dy;
                for (int dx = 0; dx < kw_eff; ++dx) {
                    int kx = w_start + dx;
                    const float* k_ptr = k + (bh_k_off + static_cast<size_t>(ky) * Wk + kx) * Dq;
                    float partial = 0.0f;
                    for (int i = 0; i < q_iters; ++i) {
                        int d = lane + i * 32;
                        if (d < Dq) partial += q_reg[i] * k_ptr[d];
                    }
                    // Warp sum reduction
                    for (int offset = 16; offset > 0; offset >>= 1) {
                        partial += __shfl_down_sync(0xffffffff, partial, offset);
                    }
                    float dot = __shfl_sync(0xffffffff, partial, 0) * scale;
                    logits[idx++] = dot;
                    if (dot > max_l) max_l = dot;
                }
            }

            // Softmax weights
            float sum_exp = 0.0f;
            for (int i = 0; i < K2; ++i) {
                logits[i] = expf(logits[i] - max_l);
                sum_exp += logits[i];
            }
            float inv_sum = 1.0f / (sum_exp + 1e-12f);
            for (int i = 0; i < K2; ++i) {
                logits[i] *= inv_sum;
            }

            // Accumulate weighted V across Dv (coalesced across 32 lanes)
            float* out_ptr = out + static_cast<size_t>(warp_id) * Dv;
            for (int d = lane; d < Dv; d += 32) {
                float acc = 0.0f;
                int j = 0;
                for (int dy = 0; dy < kh_eff; ++dy) {
                    int ky = h_start + dy;
                    for (int dx = 0; dx < kw_eff; ++dx) {
                        int kx = w_start + dx;
                        const float* v_ptr = v + (bh_k_off + static_cast<size_t>(ky) * Wk + kx) * Dv;
                        acc += logits[j++] * v_ptr[d];
                    }
                }
                out_ptr[d] = acc;
            }
        }
        """,
        cuda_src=f"""
        int total_warps = {B} * {H} * {Hq} * {Wq};
        if (total_warps > 0) {{
            int warps_per_block = 8;
            int threads = warps_per_block * 32;
            int blocks = (total_warps + warps_per_block - 1) / warps_per_block;
            na2d_cross_scale_warp_kernel<<<blocks, threads>>>(
                in0_p, in1_p, in2_p, out_p,
                {B}, {H}, {Hq}, {Wq}, {Hk}, {Wk}, {Dq}, {Dv}, {K}, {scale}f
            );
        }}
        """,
        cpu_src=f"""
        int B = {B}, NH = {H}, Hq = {Hq}, Wq = {Wq}, Hk = {Hk}, Wk = {Wk};
        int Dq = {Dq}, Dv = {Dv}, K = {K}, kh = K / 2;
        float scale = {scale}f;
        for (int b = 0; b < B; ++b)
        for (int head = 0; head < NH; ++head) {{
            size_t bh_k = ((size_t)b * NH + head) * Hk * Wk;
            size_t bh_q = ((size_t)b * NH + head) * Hq * Wq;
            for (int hq = 0; hq < Hq; ++hq) {{
                int ph = (hq * Hk) / Hq;
                int hs = std::max(0, std::min(ph - kh, Hk - K));
                int kh_eff = std::min(K, Hk - hs);
                for (int wq = 0; wq < Wq; ++wq) {{
                    int pw = (wq * Wk) / Wq;
                    int ws = std::max(0, std::min(pw - kh, Wk - K));
                    int kw_eff = std::min(K, Wk - ws);
                    size_t qoff = bh_q + (size_t)hq * Wq + wq;
                    const float* qp = in0_p + qoff * Dq;
                    float logits[121];
                    float max_l = -1e30f;
                    int idx = 0;
                    for (int dy = 0; dy < kh_eff; ++dy)
                    for (int dx = 0; dx < kw_eff; ++dx) {{
                        const float* kp = in1_p + (bh_k + (size_t)(hs+dy)*Wk + (ws+dx)) * Dq;
                        float dot = 0.0f;
                        for (int d = 0; d < Dq; ++d) dot += qp[d] * kp[d];
                        dot *= scale;
                        logits[idx++] = dot;
                        if (dot > max_l) max_l = dot;
                    }}
                    float se = 0.0f;
                    for (int i = 0; i < idx; ++i) {{ logits[i] = expf(logits[i] - max_l); se += logits[i]; }}
                    float inv_s = 1.0f / (se + 1e-12f);
                    for (int i = 0; i < idx; ++i) logits[i] *= inv_s;
                    float* op = out_p + qoff * Dv;
                    for (int d = 0; d < Dv; ++d) op[d] = 0.0f;
                    int j = 0;
                    for (int dy = 0; dy < kh_eff; ++dy)
                    for (int dx = 0; dx < kw_eff; ++dx) {{
                        const float* vp = in2_p + (bh_k + (size_t)(hs+dy)*Wk + (ws+dx)) * Dv;
                        float w = logits[j++];
                        for (int d = 0; d < Dv; ++d) op[d] += w * vp[d];
                    }}
                }}
            }}
        }}
        """,
    )
    # [B, H, Hq, Wq, Dv] -> [B, Cv, Hq, Wq]
    return out_nh.permute(0, 1, 4, 2, 3).reshape(B, Cv, Hq, Wq)


_NATTEN_MOD = None
_NATTEN_CHECKED = False


def _get_natten():
    global _NATTEN_MOD, _NATTEN_CHECKED
    if _NATTEN_CHECKED:
        return _NATTEN_MOD
    _NATTEN_CHECKED = True
    pref = os.environ.get("PIXAL3D_NAF_BACKEND", "auto").strip().lower()
    if pref == "jittor":
        return None
    import importlib.util
    if importlib.util.find_spec("natten") is None:
        return None
    try:
        from ..utils.compat_bridge import ensure_torch_compat
        ensure_torch_compat()
        import natten
        if hasattr(natten, "na2d"):
            _NATTEN_MOD = natten
            print("[NAF] Using external CUDA backend: natten (via jittor.compat)")
    except Exception:
        _NATTEN_MOD = None
    return _NATTEN_MOD


class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, kernel_size: Tuple[int, int] = (9, 9)):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.kernel_size = kernel_size
        self.scale = (dim // num_heads) ** -0.5

    def execute(self, q: jt.Var, k: jt.Var, v: jt.Var, image=None) -> jt.Var:
        natten_mod = _get_natten() if jt.flags.use_cuda else None
        if natten_mod is not None:
            from ..utils.compat_bridge import to_compat_tensor, to_jittor
            B, Cq, Hq, Wq = [int(s) for s in q.shape]
            _, Cv, Hk, Wk = [int(s) for s in v.shape]
            if Hq % Hk == 0 and Wq % Wk == 0:
                H = self.num_heads
                dil = (Hq // Hk, Wq // Wk)
                k_up = nn.interpolate(k, size=(Hq, Wq), mode="nearest")
                v_up = nn.interpolate(v, size=(Hq, Wq), mode="nearest")
                q_t = to_compat_tensor(q.reshape(B, H, Cq // H, Hq, Wq).permute(0, 3, 4, 1, 2).contiguous())
                k_t = to_compat_tensor(k_up.reshape(B, H, Cq // H, Hq, Wq).permute(0, 3, 4, 1, 2).contiguous())
                v_t = to_compat_tensor(v_up.reshape(B, H, Cv // H, Hq, Wq).permute(0, 3, 4, 1, 2).contiguous())
                out_t = natten_mod.na2d(q_t, k_t, v_t, kernel_size=self.kernel_size, dilation=dil)
                return to_jittor(out_t).permute(0, 3, 4, 1, 2).reshape(B, Cv, Hq, Wq)
        return na2d_cross_scale(
            q, k, v, num_heads=self.num_heads, kernel_size=int(self.kernel_size[0])
        )


class NAF(nn.Module):
    """Native Jittor NAF (Neighborhood Attention Filtering) upsampler."""

    def __init__(
        self,
        dim: int = 256,
        heads_attn: int = 4,
        heads_rope: int = 4,
        kernel_size: int = 9,
        use_encoder: bool = True,
        rope_base: float = 100.0,
        rope_rescale: float = 2.0,
        img_layers: int = 2,
    ):
        super().__init__()
        self.image_encoder = ImageEncoder(
            in_channels=3,
            out_channels=dim,
            heads_rope=heads_rope,
            use_encoder=use_encoder,
            rope_base=rope_base,
            rope_rescale=rope_rescale,
            img_layers=img_layers,
        )
        self.query_encoder = QueryEncoder()
        self.key_encoder = KeyEncoder()
        self.upsampler = CrossAttention(
            dim=dim, num_heads=heads_attn, kernel_size=(kernel_size, kernel_size)
        )

    def execute(
        self,
        image: jt.Var,
        features: jt.Var,
        output_size: Tuple[int, int],
    ) -> jt.Var:
        x = self.image_encoder(image, output_size=output_size)
        queries = self.query_encoder(x)
        keys = self.key_encoder(x, features)
        return self.upsampler(queries, keys, features, image)


_NAF_URL = "https://github.com/valeoai/NAF/releases/download/model/naf_release.pth"


def load_naf_pretrained(cache_path: Optional[str] = None) -> NAF:
    """Download (if needed) and load the official NAF release checkpoint into native Jittor."""
    if cache_path is None:
        env_path = os.environ.get("PIXAL3D_NAF_CACHE")
        if env_path:
            if env_path.endswith(".pth"):
                cache_path = env_path
            else:
                os.makedirs(env_path, exist_ok=True)
                cache_path = os.path.join(env_path, "naf_release.pth")
        else:
            cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "pixal3d")
            os.makedirs(cache_dir, exist_ok=True)
            cache_path = os.path.join(cache_dir, "naf_release.pth")

    if not os.path.exists(cache_path) or os.path.getsize(cache_path) < 100000:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        print(f"[NAF] Downloading pretrained weights to {cache_path}...")
        tmp_path = cache_path + ".tmp"
        urllib.request.urlretrieve(_NAF_URL, tmp_path)
        os.replace(tmp_path, cache_path)

    model = NAF()
    raw_sd = jt.load(cache_path)
    jt_sd = {}
    for k, v in raw_sd.items():
        if isinstance(v, jt.Var):
            jt_sd[k] = v
        else:
            jt_sd[k] = jt.array(np.asarray(v))
    from ..utils.safetensors_utils import load_state_dict_flexible
    missing, unexpected = load_state_dict_flexible(model, jt_sd, strict=False)
    if missing:
        print(f"[NAF] Warning: missing keys during load: {missing}")
    model.eval()
    return model
