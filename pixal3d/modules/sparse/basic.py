from typing import *
from fractions import Fraction
import numpy as np
import jittor as jt
from . import config

__all__ = [
    "VarLenTensor",
    "varlen_cat",
    "varlen_unbind",
    "SparseTensor",
    "sparse_cat",
    "sparse_unbind",
]


class VarLenTensor:
    """
    Native Jittor sequential tensor with variable length per batch item.
    """

    def __init__(self, feats: jt.Var, layout: Optional[List[slice]] = None):
        self.feats = feats
        self.layout = layout if layout is not None else [slice(0, int(feats.shape[0]))]
        self._cache = {}

    @staticmethod
    def layout_from_seqlen(seqlen: list) -> List[slice]:
        layout = []
        start = 0
        for l in seqlen:
            layout.append(slice(start, start + int(l)))
            start += int(l)
        return layout

    @staticmethod
    def from_tensor_list(tensor_list: List[jt.Var]) -> "VarLenTensor":
        feats = jt.concat(tensor_list, dim=0)
        layout = []
        start = 0
        for tensor in tensor_list:
            n = int(tensor.shape[0])
            layout.append(slice(start, start + n))
            start += n
        return VarLenTensor(feats, layout)

    def to_tensor_list(self) -> List[jt.Var]:
        return [self.feats[s] for s in self.layout]

    def __len__(self) -> int:
        return len(self.layout)

    @property
    def shape(self) -> Tuple[int, ...]:
        return (len(self.layout),) + tuple(int(s) for s in self.feats.shape[1:])

    def dim(self) -> int:
        return len(self.shape)

    @property
    def ndim(self) -> int:
        return self.dim()

    @property
    def dtype(self):
        return self.feats.dtype

    @property
    def device(self):
        return "cuda" if jt.flags.use_cuda else "cpu"

    @property
    def seqlen(self) -> jt.Var:
        if "seqlen" not in self._cache:
            self._cache["seqlen"] = jt.array(
                [l.stop - l.start for l in self.layout], dtype="int64"
            )
        return self._cache["seqlen"]

    @property
    def cum_seqlen(self) -> jt.Var:
        if "cum_seqlen" not in self._cache:
            lens = [l.stop - l.start for l in self.layout]
            acc = [0]
            for l in lens:
                acc.append(acc[-1] + l)
            self._cache["cum_seqlen"] = jt.array(acc, dtype="int64")
        return self._cache["cum_seqlen"]

    @property
    def batch_boardcast_map(self) -> jt.Var:
        if "batch_boardcast_map" not in self._cache:
            if len(self.layout) == 1:
                self._cache["batch_boardcast_map"] = jt.zeros(
                    (self.layout[0].stop - self.layout[0].start,), dtype="int32"
                )
            else:
                self._cache["batch_boardcast_map"] = jt.repeat_interleave(
                    jt.arange(len(self.layout), dtype="int32"),
                    self.seqlen.int32(),
                )
        return self._cache["batch_boardcast_map"]

    def to(self, *args, **kwargs) -> "VarLenTensor":
        dtype = kwargs.get("dtype", None)
        device = kwargs.get("device", None)
        if len(args) == 2:
            device, dtype = args
        elif len(args) == 1:
            a = args[0]
            if isinstance(a, str) and a in ("float16", "bfloat16", "float32", "float64", "int32", "int64", "bool"):
                dtype = a
            else:
                device = a
        new_feats = self.feats
        if dtype is not None:
            new_feats = new_feats.cast(dtype)
        if device is not None:
            new_feats = new_feats.to(device)
        return self.replace(new_feats)

    def type(self, dtype) -> "VarLenTensor":
        return self.replace(self.feats.cast(dtype))

    def cpu(self) -> "VarLenTensor":
        return self.replace(self.feats.cpu())

    def cuda(self) -> "VarLenTensor":
        return self.replace(self.feats.cuda())

    def half(self) -> "VarLenTensor":
        return self.replace(self.feats.float16())

    def float(self) -> "VarLenTensor":
        return self.replace(self.feats.float32())

    def detach(self) -> "VarLenTensor":
        return self.replace(self.feats.detach())

    def reshape(self, *shape) -> "VarLenTensor":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        new_feats = self.feats.reshape(int(self.feats.shape[0]), *shape)
        return self.replace(new_feats)

    def unbind(self, dim: int) -> List["VarLenTensor"]:
        return varlen_unbind(self, dim)

    def replace(self, feats: jt.Var) -> "VarLenTensor":
        new_tensor = VarLenTensor(feats=feats, layout=self.layout)
        new_tensor._cache = self._cache
        return new_tensor

    def __neg__(self) -> "VarLenTensor":
        return self.replace(-self.feats)

    def __elemwise__(self, other, op) -> "VarLenTensor":
        if isinstance(other, jt.Var):
            if other.ndim >= 1 and other.shape[0] == len(self.layout) and (
                other.shape[0] != self.feats.shape[0] or other.ndim == len(self.shape)
            ):
                try:
                    other = jt.broadcast(other, self.shape)
                    other = other[self.batch_boardcast_map]
                except Exception:
                    pass
        if isinstance(other, VarLenTensor):
            other = other.feats
        new_feats = op(self.feats, other)
        return self.replace(new_feats)

    def __add__(self, other) -> "VarLenTensor":
        return self.__elemwise__(other, lambda x, y: x + y)

    def __radd__(self, other) -> "VarLenTensor":
        return self.__elemwise__(other, lambda x, y: y + x)

    def __sub__(self, other) -> "VarLenTensor":
        return self.__elemwise__(other, lambda x, y: x - y)

    def __rsub__(self, other) -> "VarLenTensor":
        return self.__elemwise__(other, lambda x, y: y - x)

    def __mul__(self, other) -> "VarLenTensor":
        return self.__elemwise__(other, lambda x, y: x * y)

    def __rmul__(self, other) -> "VarLenTensor":
        return self.__elemwise__(other, lambda x, y: y * x)

    def __truediv__(self, other) -> "VarLenTensor":
        return self.__elemwise__(other, lambda x, y: x / y)

    def __rtruediv__(self, other) -> "VarLenTensor":
        return self.__elemwise__(other, lambda x, y: y / x)

    def __getitem__(self, idx):
        if isinstance(idx, int):
            idx = [idx]
        elif isinstance(idx, slice):
            idx = list(range(*idx.indices(self.shape[0])))
        elif isinstance(idx, jt.Var):
            idx = idx.numpy().tolist()

        new_feats = []
        new_layout = []
        start = 0
        for old_idx in idx:
            seg = self.feats[self.layout[int(old_idx)]]
            new_feats.append(seg)
            new_layout.append(slice(start, start + int(seg.shape[0])))
            start += int(seg.shape[0])
        return VarLenTensor(feats=jt.concat(new_feats, dim=0).contiguous(), layout=new_layout)

    def reduce(self, op: str, dim=None, keepdim: bool = False) -> jt.Var:
        if isinstance(dim, int):
            dim = (dim,)
        elif isinstance(dim, list):
            dim = tuple(dim)

        feats = self.feats.float32()
        if dim is None:
            if op == "mean":
                return feats.mean()
            elif op == "sum":
                return feats.sum()
            elif op == "prod":
                return feats.prod()
            raise ValueError(f"Unsupported reduce op: {op}")

        if op == "mean":
            red = feats.mean(dims=dim, keepdims=keepdim)
        elif op == "sum":
            red = feats.sum(dims=dim, keepdims=keepdim)
        elif op == "prod":
            red = feats.prod(dims=dim, keepdims=keepdim)
        else:
            raise ValueError(f"Unsupported reduce op: {op}")

        if 0 in dim:
            return red

        # Segment reduce over batch layout
        segs = []
        for s in self.layout:
            seg = red[s]
            if op == "mean":
                segs.append(seg.mean(dim=0))
            elif op == "sum":
                segs.append(seg.sum(dim=0))
            elif op == "prod":
                segs.append(seg.prod(dim=0))
        return jt.stack(segs, dim=0)

    def mean(self, dim=None, keepdim: bool = False) -> jt.Var:
        return self.reduce("mean", dim=dim, keepdim=keepdim)

    def sum(self, dim=None, keepdim: bool = False) -> jt.Var:
        return self.reduce("sum", dim=dim, keepdim=keepdim)

    def prod(self, dim=None, keepdim: bool = False) -> jt.Var:
        return self.reduce("prod", dim=dim, keepdim=keepdim)

    def std(self, dim=None, keepdim: bool = False) -> jt.Var:
        mean = self.mean(dim=dim, keepdim=True)
        mean2 = self.replace(self.feats.float32() ** 2).mean(dim=dim, keepdim=True)
        return jt.sqrt(jt.maximum(mean2 - mean ** 2, 1e-12))

    def __repr__(self) -> str:
        return f"VarLenTensor(shape={self.shape}, dtype={self.dtype})"


def varlen_cat(inputs: List[VarLenTensor], dim: int = 0) -> VarLenTensor:
    if dim == 0:
        new_feats = jt.concat([inp.feats for inp in inputs], dim=0)
        start = 0
        new_layout = []
        for inp in inputs:
            for l in inp.layout:
                n = l.stop - l.start
                new_layout.append(slice(start, start + n))
                start += n
        return VarLenTensor(feats=new_feats, layout=new_layout)
    feats = jt.concat([inp.feats for inp in inputs], dim=dim)
    return inputs[0].replace(feats)


def varlen_unbind(input: VarLenTensor, dim: int) -> List[VarLenTensor]:
    if dim == 0:
        return [input[i] for i in range(len(input))]
    # Normalize negative dim against VarLenTensor.shape -> feats dim (same index because feats replaces batch+seq with T)
    if dim < 0:
        dim = input.feats.ndim + dim
    slices = [jt.index_select(input.feats, dim, jt.array([i], dtype="int32")).squeeze(dim) for i in range(int(input.feats.shape[dim]))]
    return [input.replace(f) for f in slices]


class SparseTensor(VarLenTensor):
    """
    Native Jittor 3D SparseTensor holding `(feats, coords)` with spatial caching.
    """

    def __init__(self, *args, **kwargs):
        method_id = 0
        if len(args) != 0:
            method_id = 0 if isinstance(args[0], jt.Var) else 1
        else:
            method_id = 1 if "data" in kwargs else 0

        if method_id == 0:
            feats, coords, shape = args + (None,) * (3 - len(args))
            if "feats" in kwargs:
                feats = kwargs.pop("feats")
            if "coords" in kwargs:
                coords = kwargs.pop("coords")
            if "shape" in kwargs:
                shape = kwargs.pop("shape")
            self.data = {"feats": feats, "coords": coords}
        else:
            data, shape = args + (None,) * (2 - len(args))
            if "data" in kwargs:
                data = kwargs.pop("data")
            if "shape" in kwargs:
                shape = kwargs.pop("shape")
            self.data = data

        self._shape = tuple(int(s) for s in shape) if shape is not None else None
        self._scale = kwargs.get("scale", (Fraction(1, 1), Fraction(1, 1), Fraction(1, 1)))
        self._spatial_cache = kwargs.get("spatial_cache", {})

    @staticmethod
    def from_tensor_list(feats_list: List[jt.Var], coords_list: List[jt.Var]) -> "SparseTensor":
        feats = jt.concat(feats_list, dim=0)
        coords = []
        for i, coord in enumerate(coords_list):
            bcol = jt.full((int(coord.shape[0]), 1), i, dtype="int32")
            coords.append(jt.concat([bcol, coord[:, 1:].int32()], dim=1))
        return SparseTensor(feats, jt.concat(coords, dim=0))

    def to_tensor_list(self) -> Tuple[List[jt.Var], List[jt.Var]]:
        return [self.feats[s] for s in self.layout], [self.coords[s] for s in self.layout]

    def __len__(self) -> int:
        return len(self.layout)

    def __cal_shape(self, feats: jt.Var, coords: jt.Var) -> Tuple[int, ...]:
        batch_size = int(coords[:, 0].max().item()) + 1 if int(coords.shape[0]) > 0 else 1
        return (batch_size,) + tuple(int(s) for s in feats.shape[1:])

    def __cal_layout(self, coords: jt.Var, batch_size: int) -> List[slice]:
        if batch_size == 1:
            return [slice(0, int(coords.shape[0]))]
        b_np = coords[:, 0].numpy().astype(np.int64)
        seq_len = np.bincount(b_np, minlength=batch_size)
        offset = np.cumsum(seq_len)
        return [slice(int(offset[i] - seq_len[i]), int(offset[i])) for i in range(batch_size)]

    def __cal_spatial_shape(self, coords: jt.Var) -> Tuple[int, ...]:
        if int(coords.shape[0]) == 0:
            return (1, 1, 1)
        mx = (coords[:, 1:].max(dim=0) + 1).numpy().astype(int).tolist()
        return tuple(mx)

    @property
    def shape(self) -> Tuple[int, ...]:
        if self._shape is None:
            self._shape = self.__cal_shape(self.feats, self.coords)
        return self._shape

    @property
    def layout(self) -> List[slice]:
        layout = self.get_spatial_cache("layout")
        if layout is None:
            layout = self.__cal_layout(self.coords, self.shape[0])
            self.register_spatial_cache("layout", layout)
        return layout

    @property
    def spatial_shape(self) -> Tuple[int, ...]:
        spatial_shape = self.get_spatial_cache("shape")
        if spatial_shape is None:
            spatial_shape = self.__cal_spatial_shape(self.coords)
            self.register_spatial_cache("shape", spatial_shape)
        return spatial_shape

    @property
    def feats(self) -> jt.Var:
        return self.data["feats"]

    @feats.setter
    def feats(self, value: jt.Var):
        self.data["feats"] = value

    @property
    def coords(self) -> jt.Var:
        return self.data["coords"]

    @coords.setter
    def coords(self, value: jt.Var):
        self.data["coords"] = value

    @property
    def dtype(self):
        return self.feats.dtype

    @property
    def seqlen(self) -> jt.Var:
        seqlen = self.get_spatial_cache("seqlen")
        if seqlen is None:
            seqlen = jt.array([l.stop - l.start for l in self.layout], dtype="int64")
            self.register_spatial_cache("seqlen", seqlen)
        return seqlen

    @property
    def cum_seqlen(self) -> jt.Var:
        cum_seqlen = self.get_spatial_cache("cum_seqlen")
        if cum_seqlen is None:
            lens = [l.stop - l.start for l in self.layout]
            acc = [0]
            for l in lens:
                acc.append(acc[-1] + l)
            cum_seqlen = jt.array(acc, dtype="int64")
            self.register_spatial_cache("cum_seqlen", cum_seqlen)
        return cum_seqlen

    @property
    def batch_boardcast_map(self) -> jt.Var:
        bmap = self.get_spatial_cache("batch_boardcast_map")
        if bmap is None:
            if len(self.layout) == 1:
                bmap = jt.zeros((self.layout[0].stop - self.layout[0].start,), dtype="int32")
            else:
                bmap = jt.repeat_interleave(
                    jt.arange(len(self.layout), dtype="int32"),
                    self.seqlen.int32(),
                )
            self.register_spatial_cache("batch_boardcast_map", bmap)
        return bmap

    def to(self, *args, **kwargs) -> "SparseTensor":
        dtype = kwargs.get("dtype", None)
        device = kwargs.get("device", None)
        if len(args) == 2:
            device, dtype = args
        elif len(args) == 1:
            a = args[0]
            if isinstance(a, str) and a in ("float16", "bfloat16", "float32", "float64", "int32", "int64", "bool"):
                dtype = a
            else:
                device = a
        new_feats = self.feats
        new_coords = self.coords
        if dtype is not None:
            new_feats = new_feats.cast(dtype)
        if device is not None:
            new_feats = new_feats.to(device)
            new_coords = new_coords.to(device)
        return self.replace(new_feats, new_coords)

    def cpu(self) -> "SparseTensor":
        return self.replace(self.feats.cpu(), self.coords.cpu())

    def cuda(self) -> "SparseTensor":
        return self.replace(self.feats.cuda(), self.coords.cuda())

    def detach(self) -> "SparseTensor":
        return self.replace(self.feats.detach(), self.coords.detach())

    def unbind(self, dim: int) -> List["SparseTensor"]:
        return sparse_unbind(self, dim)

    def replace(self, feats: jt.Var, coords: Optional[jt.Var] = None) -> "SparseTensor":
        new_data = {
            "feats": feats,
            "coords": self.data["coords"] if coords is None else coords,
        }
        new_shape = (
            (self._shape[0],) + tuple(int(s) for s in feats.shape[1:])
            if self._shape is not None
            else None
        )
        return SparseTensor(
            new_data,
            shape=new_shape,
            scale=self._scale,
            spatial_cache=self._spatial_cache,
        )

    def __merge_sparse_cache(self, other: "SparseTensor") -> dict:
        new_cache = {}
        for k in set(list(self._spatial_cache.keys()) + list(other._spatial_cache.keys())):
            if k in self._spatial_cache:
                new_cache[k] = dict(self._spatial_cache[k])
            if k in other._spatial_cache:
                if k not in new_cache:
                    new_cache[k] = dict(other._spatial_cache[k])
                else:
                    new_cache[k].update(other._spatial_cache[k])
        return new_cache

    def __elemwise__(self, other, op) -> "SparseTensor":
        other_is_st = isinstance(other, SparseTensor)
        if isinstance(other, jt.Var):
            if other.ndim >= 1 and other.shape[0] == len(self.layout) and (
                other.shape[0] != self.feats.shape[0] or other.ndim == len(self.shape)
            ):
                try:
                    other = jt.broadcast(other, self.shape)
                    other = other[self.batch_boardcast_map]
                except Exception:
                    pass
        other_val = other.feats if isinstance(other, VarLenTensor) else other
        new_feats = op(self.feats, other_val)
        new_tensor = self.replace(new_feats)
        if other_is_st:
            new_tensor._spatial_cache = self.__merge_sparse_cache(other)
        return new_tensor

    def __getitem__(self, idx):
        if isinstance(idx, int):
            idx = [idx]
        elif isinstance(idx, slice):
            idx = list(range(*idx.indices(self.shape[0])))
        elif isinstance(idx, jt.Var):
            idx = idx.numpy().tolist()

        new_coords = []
        new_feats = []
        new_layout = []
        new_shape = (len(idx),) + tuple(self.shape[1:])
        start = 0
        for new_idx, old_idx in enumerate(idx):
            c = self.coords[self.layout[int(old_idx)]].clone()
            c[:, 0] = new_idx
            f = self.feats[self.layout[int(old_idx)]]
            new_coords.append(c)
            new_feats.append(f)
            new_layout.append(slice(start, start + int(c.shape[0])))
            start += int(c.shape[0])
        new_tensor = SparseTensor(
            feats=jt.concat(new_feats, dim=0).contiguous(),
            coords=jt.concat(new_coords, dim=0).contiguous(),
            shape=new_shape,
        )
        new_tensor.register_spatial_cache("layout", new_layout)
        return new_tensor

    def clear_spatial_cache(self) -> None:
        self._spatial_cache = {}

    def register_spatial_cache(self, key, value) -> None:
        scale_key = str(self._scale)
        if scale_key not in self._spatial_cache:
            self._spatial_cache[scale_key] = {}
        self._spatial_cache[scale_key][key] = value

    def get_spatial_cache(self, key=None):
        scale_key = str(self._scale)
        cur_scale_cache = self._spatial_cache.get(scale_key, {})
        if key is None:
            return cur_scale_cache
        return cur_scale_cache.get(key, None)

    def __repr__(self) -> str:
        return f"SparseTensor(shape={self.shape}, dtype={self.dtype})"


def sparse_cat(inputs: List[SparseTensor], dim: int = 0) -> SparseTensor:
    if dim == 0:
        start = 0
        coords = []
        for inp in inputs:
            c = inp.coords.clone()
            c[:, 0] = c[:, 0] + start
            coords.append(c)
            start += inp.shape[0]
        return SparseTensor(
            coords=jt.concat(coords, dim=0),
            feats=jt.concat([inp.feats for inp in inputs], dim=0),
        )
    feats = jt.concat([inp.feats for inp in inputs], dim=dim)
    return inputs[0].replace(feats)


def sparse_unbind(input: SparseTensor, dim: int) -> List[SparseTensor]:
    if dim == 0:
        return [input[i] for i in range(len(input))]
    if dim < 0:
        dim = input.feats.ndim + dim
    slices = [
        jt.index_select(input.feats, dim, jt.array([i], dtype="int32")).squeeze(dim)
        for i in range(int(input.feats.shape[dim]))
    ]
    return [input.replace(f) for f in slices]
