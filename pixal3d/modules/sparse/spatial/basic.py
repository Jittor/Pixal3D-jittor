from typing import *
import numpy as np
import jittor as jt
from jittor import nn
from ..basic import SparseTensor

__all__ = [
    "SparseDownsample",
    "SparseUpsample",
]


def _unique_inverse_1d(code: jt.Var) -> Tuple[jt.Var, jt.Var]:
    """Return sorted unique values and inverse indices for a 1D int64 Var."""
    arr = code.numpy()
    uniq, inv = np.unique(arr, return_inverse=True)
    return jt.array(uniq, dtype="int64"), jt.array(inv.astype(np.int32), dtype="int32")


class SparseDownsample(nn.Module):
    def __init__(self, factor: int, mode: Literal["mean", "max"] = "mean"):
        super().__init__()
        self.factor = factor
        self.mode = mode
        assert self.mode in ["mean", "max"], f"Invalid mode: {self.mode}"

    def execute(self, x: SparseTensor) -> SparseTensor:
        cache = x.get_spatial_cache(f"downsample_{self.factor}")
        if cache is None:
            DIM = int(x.coords.shape[-1]) - 1
            coords_i64 = x.coords.int64()
            coord = [coords_i64[:, 0]] + [coords_i64[:, i + 1] // self.factor for i in range(DIM)]
            MAX = [(s + self.factor - 1) // self.factor for s in x.spatial_shape]
            offset = [1]
            for m in reversed(MAX):
                offset.append(offset[-1] * m)
            offset = list(reversed(offset))
            code = sum(c * o for c, o in zip(coord, offset))
            uniq_code, idx = _unique_inverse_1d(code)
            new_coords = jt.stack(
                [uniq_code // offset[0]]
                + [(uniq_code // offset[i + 1]) % MAX[i] for i in range(DIM)],
                dim=-1,
            ).int32()
        else:
            new_coords, idx = cache

        M = int(new_coords.shape[0])
        C = int(x.feats.shape[1])
        idx_exp = idx.unsqueeze(1).broadcast((int(x.feats.shape[0]), C))
        if self.mode == "mean":
            sums = jt.zeros((M, C), dtype="float32").scatter(0, idx_exp, x.feats.float32(), reduce="add")
            cnts = jt.zeros((M, 1), dtype="float32").scatter(
                0, idx.unsqueeze(1), jt.ones((int(x.feats.shape[0]), 1), dtype="float32"), reduce="add"
            )
            new_feats = (sums / jt.maximum(cnts, 1.0)).cast(x.feats.dtype)
        else:
            new_feats = jt.full((M, C), -1e38, dtype="float32").scatter(
                0, idx_exp, x.feats.float32(), reduce="maximum"
            ).cast(x.feats.dtype)

        out = SparseTensor(new_feats, new_coords, x._shape)
        out._scale = tuple(s * self.factor for s in x._scale)
        out._spatial_cache = x._spatial_cache

        if cache is None:
            x.register_spatial_cache(f"downsample_{self.factor}", (new_coords, idx))
            out.register_spatial_cache(f"upsample_{self.factor}", (x.coords, idx))
            out.register_spatial_cache("shape", tuple(MAX))

        return out


class SparseUpsample(nn.Module):
    def __init__(self, factor: int):
        super().__init__()
        self.factor = factor

    def execute(self, x: SparseTensor, subdivision: Optional[SparseTensor] = None) -> SparseTensor:
        DIM = int(x.coords.shape[-1]) - 1
        cache = x.get_spatial_cache(f"upsample_{self.factor}")
        if cache is None:
            if subdivision is None:
                raise ValueError("Cache not found. Provide subdivision tensor or pair with SparseDownsample.")
            sub = subdivision.feats.bool()
            N_leaf = sub.int32().sum(dim=-1)
            nz = jt.nonzero(sub)
            idx = nz[:, 0].int32()
            subidx = nz[:, 1].int32()
            base_coords = x.coords[idx].clone()
            base_coords[:, 1:] = base_coords[:, 1:] * self.factor
            for i in range(DIM):
                base_coords[:, i + 1] = base_coords[:, i + 1] + (subidx // (self.factor ** i)) % self.factor
            new_coords = base_coords.int32()
        else:
            new_coords, idx = cache

        new_feats = x.feats[idx]
        out = SparseTensor(new_feats, new_coords, x._shape)
        out._scale = tuple(s / self.factor for s in x._scale)
        if cache is not None:
            out._spatial_cache = x._spatial_cache
        return out
