from typing import *
import jittor as jt
from jittor import nn
from ..basic import VarLenTensor, SparseTensor
from .full_attn import sparse_scaled_dot_product_attention
from .windowed_attn import sparse_windowed_scaled_dot_product_self_attention
from .rope import SparseRotaryPositionEmbedder


class SparseMultiHeadRMSNorm(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = jt.ones((heads, dim), dtype="float32")

    def execute(self, x: Union[VarLenTensor, jt.Var]):
        x_type = x.dtype
        if isinstance(x, VarLenTensor):
            return x.replace(
                (nn.normalize(x.feats.float32(), dim=-1) * self.gamma * self.scale).cast(x_type)
            )
        return (nn.normalize(x.float32(), dim=-1) * self.gamma * self.scale).cast(x_type)


class SparseMultiHeadAttention(nn.Module):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        ctx_channels: Optional[int] = None,
        type: Literal["self", "cross"] = "self",
        attn_mode: Literal["full", "windowed", "double_windowed"] = "full",
        window_size: Optional[int] = None,
        shift_window: Optional[Tuple[int, int, int]] = None,
        qkv_bias: bool = True,
        use_rope: bool = False,
        rope_freq: Tuple[float, float] = (1.0, 10000.0),
        qk_rms_norm: bool = False,
    ):
        super().__init__()
        assert channels % num_heads == 0
        assert type in ["self", "cross"]
        assert attn_mode in ["full", "windowed", "double_windowed"]
        assert type == "self" or attn_mode == "full"
        assert type == "self" or use_rope is False

        self.channels = channels
        self.head_dim = channels // num_heads
        self.ctx_channels = ctx_channels if ctx_channels is not None else channels
        self.num_heads = num_heads
        self._type = type
        self.attn_mode = attn_mode
        self.window_size = window_size
        self.shift_window = shift_window
        self.use_rope = use_rope
        self.qk_rms_norm = qk_rms_norm

        if self._type == "self":
            self.to_qkv = nn.Linear(channels, channels * 3, bias=qkv_bias)
        else:
            self.to_q = nn.Linear(channels, channels, bias=qkv_bias)
            self.to_kv = nn.Linear(self.ctx_channels, channels * 2, bias=qkv_bias)

        if self.qk_rms_norm:
            self.q_rms_norm = SparseMultiHeadRMSNorm(self.head_dim, num_heads)
            self.k_rms_norm = SparseMultiHeadRMSNorm(self.head_dim, num_heads)

        self.to_out = nn.Linear(channels, channels)

        if use_rope:
            self.rope = SparseRotaryPositionEmbedder(self.head_dim, rope_freq=rope_freq)

    @staticmethod
    def _linear(module: nn.Linear, x):
        if isinstance(x, VarLenTensor):
            return x.replace(module(x.feats))
        return module(x)

    @staticmethod
    def _reshape_chs(x, shape: Tuple[int, ...]):
        if isinstance(x, VarLenTensor):
            return x.reshape(*shape)
        return x.reshape(*x.shape[:2], *shape)

    def _fused_pre(self, x, num_fused: int):
        if isinstance(x, VarLenTensor):
            x_feats = x.feats.reshape(int(x.feats.shape[0]), num_fused, self.num_heads, -1)
            return x.replace(x_feats)
        return x.reshape(*x.shape[:2], num_fused, self.num_heads, -1)

    def execute(self, x: SparseTensor, context=None) -> SparseTensor:
        if self._type == "self":
            qkv = self._linear(self.to_qkv, x)
            qkv = self._fused_pre(qkv, num_fused=3)
            if self.qk_rms_norm or self.use_rope:
                q = qkv.replace(qkv.feats[:, 0])
                k = qkv.replace(qkv.feats[:, 1])
                v = qkv.replace(qkv.feats[:, 2])
                if self.qk_rms_norm:
                    q = self.q_rms_norm(q)
                    k = self.k_rms_norm(k)
                if self.use_rope:
                    q, k = self.rope(q, k)
                qkv = qkv.replace(jt.stack([q.feats, k.feats, v.feats], dim=1))
            if self.attn_mode == "full":
                h = sparse_scaled_dot_product_attention(qkv)
            elif self.attn_mode == "windowed":
                h = sparse_windowed_scaled_dot_product_self_attention(
                    qkv, self.window_size, shift_window=self.shift_window
                )
            elif self.attn_mode == "double_windowed":
                qkv0 = qkv.replace(qkv.feats[:, :, self.num_heads // 2:])
                qkv1 = qkv.replace(qkv.feats[:, :, :self.num_heads // 2])
                h0 = sparse_windowed_scaled_dot_product_self_attention(
                    qkv0, self.window_size, shift_window=(0, 0, 0)
                )
                h1 = sparse_windowed_scaled_dot_product_self_attention(
                    qkv1, self.window_size, shift_window=tuple([self.window_size // 2] * 3)
                )
                h = qkv.replace(jt.concat([h0.feats, h1.feats], dim=1))
        else:
            q = self._linear(self.to_q, x)
            q = self._reshape_chs(q, (self.num_heads, -1))
            kv = self._linear(self.to_kv, context)
            kv = self._fused_pre(kv, num_fused=2)
            if self.qk_rms_norm:
                q = self.q_rms_norm(q)
                if isinstance(kv, VarLenTensor):
                    k = kv.replace(kv.feats[:, 0])
                    v = kv.replace(kv.feats[:, 1])
                else:
                    k = kv[:, :, 0]
                    v = kv[:, :, 1]
                k = self.k_rms_norm(k)
                h = sparse_scaled_dot_product_attention(q, k, v)
            else:
                h = sparse_scaled_dot_product_attention(q, kv)
        h = self._reshape_chs(h, (-1,))
        h = self._linear(self.to_out, h)
        return h
