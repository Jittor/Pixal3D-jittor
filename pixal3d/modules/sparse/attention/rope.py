from typing import *
import jittor as jt
from jittor import nn
from ..basic import SparseTensor


class SparseRotaryPositionEmbedder(nn.Module):
    """
    Native Jittor 3D Sparse Rotary Position Embedder using real (cos, sin) rotation,
    matching complex polar RoPE exactly.
    """

    def __init__(
        self,
        head_dim: int,
        dim: int = 3,
        rope_freq: Tuple[float, float] = (1.0, 10000.0),
    ):
        super().__init__()
        assert head_dim % 2 == 0, "Head dim must be divisible by 2"
        self.head_dim = head_dim
        self.dim = dim
        self.rope_freq = rope_freq
        self.freq_dim = head_dim // 2 // dim
        freqs = jt.arange(self.freq_dim, dtype="float32") / self.freq_dim
        self.register_buffer("freqs", rope_freq[0] / (rope_freq[1] ** freqs), persistent=False)

    def _get_phases(self, indices: jt.Var) -> jt.Var:
        angles = indices.float32().unsqueeze(-1) * self.freqs.unsqueeze(0)
        return jt.stack([jt.cos(angles), jt.sin(angles)], dim=-1)

    @staticmethod
    def _rotary_embedding(x: jt.Var, phases: jt.Var) -> jt.Var:
        orig_dtype = x.dtype
        x_pair = x.float32().reshape(*x.shape[:-1], -1, 2)
        x0 = x_pair[..., 0]
        x1 = x_pair[..., 1]
        cos = phases[..., 0].unsqueeze(-2)
        sin = phases[..., 1].unsqueeze(-2)
        out0 = x0 * cos - x1 * sin
        out1 = x0 * sin + x1 * cos
        return jt.stack([out0, out1], dim=-1).reshape(*x.shape).cast(orig_dtype)

    def execute(self, q: SparseTensor, k: Optional[SparseTensor] = None):
        assert q.coords.shape[-1] == self.dim + 1, "Last dimension of coords must be equal to dim+1"
        phases_cache_name = f"rope_phase_{self.dim}d_freq{self.rope_freq[0]}-{self.rope_freq[1]}_hd{self.head_dim}"
        phases = q.get_spatial_cache(phases_cache_name)
        if phases is None:
            coords = q.coords[..., 1:]
            phases = self._get_phases(coords.reshape(-1)).reshape(*coords.shape[:-1], -1, 2)
            if phases.shape[-2] < self.head_dim // 2:
                padn = self.head_dim // 2 - int(phases.shape[-2])
                ones = jt.ones((*phases.shape[:-2], padn), dtype="float32")
                zeros = jt.zeros((*phases.shape[:-2], padn), dtype="float32")
                pad_phases = jt.stack([ones, zeros], dim=-1)
                phases = jt.concat([phases, pad_phases], dim=-2)
            q.register_spatial_cache(phases_cache_name, phases)
        q_embed = q.replace(self._rotary_embedding(q.feats, phases))
        if k is None:
            return q_embed
        k_embed = k.replace(self._rotary_embedding(k.feats, phases))
        return q_embed, k_embed
