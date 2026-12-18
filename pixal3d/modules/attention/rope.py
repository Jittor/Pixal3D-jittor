from typing import *
import jittor as jt
from jittor import nn


class RotaryPositionEmbedder(nn.Module):
    """
    Native Jittor 3D Rotary Position Embedder (real cos/sin formulation,
    mathematically identical to complex polar rotation).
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
        # indices: [M] -> angles: [M, freq_dim] -> [M, freq_dim, 2] (cos, sin)
        angles = indices.float32().unsqueeze(-1) * self.freqs.unsqueeze(0)
        return jt.stack([jt.cos(angles), jt.sin(angles)], dim=-1)

    @staticmethod
    def apply_rotary_embedding(x: jt.Var, phases: jt.Var) -> jt.Var:
        """
        x:      [..., H, D]
        phases: [..., D//2, 2]  (last dim: cos, sin)
        """
        orig_dtype = x.dtype
        x_pair = x.float32().reshape(*x.shape[:-1], -1, 2)
        x0 = x_pair[..., 0]
        x1 = x_pair[..., 1]
        cos = phases[..., 0].unsqueeze(-2)
        sin = phases[..., 1].unsqueeze(-2)
        out0 = x0 * cos - x1 * sin
        out1 = x0 * sin + x1 * cos
        return jt.stack([out0, out1], dim=-1).reshape(*x.shape).cast(orig_dtype)

    def execute(self, indices: jt.Var) -> jt.Var:
        """
        Args:
            indices: [..., dim] spatial coordinates.
        Returns:
            phases: [..., head_dim // 2, 2] (cos, sin) float32 tensor.
        """
        assert indices.shape[-1] == self.dim, f"Last dim of indices must be {self.dim}"
        phases = self._get_phases(indices.reshape(-1)).reshape(*indices.shape[:-1], -1, 2)
        if phases.shape[-2] < self.head_dim // 2:
            padn = self.head_dim // 2 - int(phases.shape[-2])
            ones = jt.ones((*phases.shape[:-2], padn), dtype="float32")
            zeros = jt.zeros((*phases.shape[:-2], padn), dtype="float32")
            pad_phases = jt.stack([ones, zeros], dim=-1)
            phases = jt.concat([phases, pad_phases], dim=-2)
        return phases
