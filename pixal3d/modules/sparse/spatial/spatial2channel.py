from typing import *
import numpy as np
import jittor as jt
from jittor import nn
from ..basic import SparseTensor


def _unique_inverse_1d(code: jt.Var) -> Tuple[jt.Var, jt.Var]:
    arr = code.numpy()
    uniq, inv = np.unique(arr, return_inverse=True)
    return jt.array(uniq, dtype="int64"), jt.array(inv.astype(np.int32), dtype="int32")


class SparseSpatial2Channel(nn.Module):
    def __init__(self, factor: int = 2):
        super().__init__()
        self.factor = factor

    def execute(self, x: SparseTensor) -> SparseTensor:
        DIM = int(x.coords.shape[-1]) - 1
        cache = x.get_spatial_cache(f"spatial2channel_{self.factor}")
        if cache is None:
            coords_i64 = x.coords.int64()
            coord = [coords_i64[:, 0]] + [coords_i64[:, i + 1] // self.factor for i in range(DIM)]
            sub_mod = x.coords[:, 1:] % self.factor
            subidx = sum(sub_mod[:, i] * (self.factor ** i) for i in range(DIM)).int32()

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
            new_coords, idx, subidx = cache

        f_pow = self.factor ** DIM
        new_feats = jt.zeros((int(new_coords.shape[0]) * f_pow, int(x.feats.shape[1])), dtype=x.feats.dtype)
        new_feats[idx * f_pow + subidx] = x.feats

        out_shape = None if x._shape is None else (x._shape[0], x._shape[1] * f_pow)
        out = SparseTensor(new_feats.reshape(int(new_coords.shape[0]), -1), new_coords, out_shape)
        out._scale = tuple(s * self.factor for s in x._scale)
        out._spatial_cache = x._spatial_cache

        if cache is None:
            x.register_spatial_cache(f"spatial2channel_{self.factor}", (new_coords, idx, subidx))
            out.register_spatial_cache(f"channel2spatial_{self.factor}", (x.coords, idx, subidx))
            out.register_spatial_cache("shape", tuple(MAX))

        return out


class SparseChannel2Spatial(nn.Module):
    def __init__(self, factor: int = 2):
        super().__init__()
        self.factor = factor

    def execute(self, x: SparseTensor, subdivision: Optional[SparseTensor] = None) -> SparseTensor:
        DIM = int(x.coords.shape[-1]) - 1
        f_pow = self.factor ** DIM

        cache = x.get_spatial_cache(f"channel2spatial_{self.factor}")
        if cache is None:
            if subdivision is None:
                raise ValueError("Cache not found. Provide subdivision tensor or pair with SparseSpatial2Channel.")
            sub = subdivision.feats.bool()  # [N, factor^DIM]
            nz = jt.nonzero(sub)
            idx = nz[:, 0].int32()
            subidx = nz[:, 1].int32()
            new_coords = x.coords[idx].clone()
            new_coords[:, 1:] = new_coords[:, 1:] * self.factor
            for i in range(DIM):
                new_coords[:, i + 1] = new_coords[:, i + 1] + (subidx // (self.factor ** i)) % self.factor
            new_coords = new_coords.int32()
        else:
            new_coords, idx, subidx = cache

        x_feats = x.feats.reshape(int(x.feats.shape[0]) * f_pow, -1)
        new_feats = x_feats[idx * f_pow + subidx]
        out_shape = None if x._shape is None else (x._shape[0], x._shape[1] // f_pow)
        out = SparseTensor(new_feats, new_coords, out_shape)
        out._scale = tuple(s / self.factor for s in x._scale)
        if cache is not None:
            out._spatial_cache = x._spatial_cache
        return out
