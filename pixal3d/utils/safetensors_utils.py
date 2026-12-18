"""
Native Jittor 2.0 safetensors loader (supports BF16, F16, F32, F64, integer, bool)
without requiring PyTorch.
"""

from __future__ import annotations

import json
import struct
from typing import Dict, Tuple

import numpy as np
import jittor as jt

_NP_DTYPE_MAP = {
    "F64": np.float64,
    "F32": np.float32,
    "F16": np.float16,
    "I64": np.int64,
    "I32": np.int32,
    "I16": np.int16,
    "I8": np.int8,
    "U8": np.uint8,
    "BOOL": np.bool_,
}


def load_safetensors(path: str, device: str = "cpu") -> Dict[str, jt.Var]:
    """
    Load a `.safetensors` file directly into native `jt.Var` tensors.
    Handles BF16 losslessly via uint16 -> float32 bit-shift -> jt.bfloat16.
    """
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_offset = 8 + header_len
        mm = np.memmap(path, mode="r", dtype=np.uint8)

    tensors: Dict[str, jt.Var] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dtype_str = info["dtype"]
        shape = tuple(info["shape"])
        start, end = info["data_offsets"]
        raw = mm[data_offset + start : data_offset + end]

        if dtype_str == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
            f32 = (u16.astype(np.uint32) << 16).view(np.float32)
            var = jt.array(f32).bfloat16()
        elif dtype_str in _NP_DTYPE_MAP:
            np_dtype = _NP_DTYPE_MAP[dtype_str]
            arr = np.frombuffer(raw, dtype=np_dtype).reshape(shape).copy()
            var = jt.array(arr)
        elif dtype_str == "C64":
            # Complex64 buffer (e.g., deterministic RoPE phases); store as (..., 2) float32
            arr = np.frombuffer(raw, dtype=np.float32).reshape(*shape, 2).copy()
            var = jt.array(arr)
        else:
            raise ValueError(f"Unsupported safetensors dtype: {dtype_str} for key {name}")

        if device == "cpu":
            var = var.cpu()
        tensors[name] = var

    del mm
    return tensors


def load_state_dict_flexible(
    model: jt.Module,
    state_dict: Dict[str, jt.Var],
    strict: bool = False,
) -> Tuple[list[str], list[str]]:
    """
    Load a state dict into a native `jt.Module` with optional `strict=False`
    and automatic dtype matching to each parameter's current dtype.
    """
    model_state = model.state_dict()
    missing = [k for k in model_state.keys() if k not in state_dict]
    unexpected = [k for k in state_dict.keys() if k not in model_state]

    if strict and (missing or unexpected):
        raise RuntimeError(
            f"State dict mismatch: missing={missing[:10]} (total {len(missing)}), "
            f"unexpected={unexpected[:10]} (total {len(unexpected)})"
        )

    matched = {}
    for k, target in model_state.items():
        if k in state_dict:
            v = state_dict[k]
            if isinstance(target, jt.Var) and isinstance(v, jt.Var):
                if tuple(int(s) for s in v.shape) != tuple(int(s) for s in target.shape):
                    if strict:
                        raise RuntimeError(f"Shape mismatch for {k}: ckpt={v.shape}, model={target.shape}")
                    continue
                if str(v.dtype) != str(target.dtype):
                    v = v.cast(target.dtype)
            matched[k] = v

    model.load_parameters(matched)
    return missing, unexpected
