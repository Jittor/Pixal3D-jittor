import jittor as jt
from jittor import nn
from ..modules import sparse as sp


def _mix_precision_modules():
    return (
        nn.Conv1d,
        nn.Conv2d,
        nn.Conv3d,
        nn.ConvTranspose,
        nn.ConvTranspose3d,
        nn.Linear,
        sp.SparseConv3d,
        sp.SparseInverseConv3d,
        sp.SparseLinear,
    )


def _cast_param(p: jt.Var, dtype: str):
    if p is None or not isinstance(p, jt.Var):
        return
    if str(p.dtype) == str(dtype):
        return
    was_stopped = p.is_stop_grad()
    casted = p.cast(dtype)
    if was_stopped:
        casted = casted.stop_grad()
    p._rebind_detached(casted)


def convert_module_to_f16(l):
    """Convert primitive modules to float16."""
    if isinstance(l, _mix_precision_modules()):
        for p in l.parameters():
            _cast_param(p, "float16")


def convert_module_to_f32(l):
    """Convert primitive modules to float32."""
    if isinstance(l, _mix_precision_modules()):
        for p in l.parameters():
            _cast_param(p, "float32")


def convert_module_to(l, dtype):
    """Convert primitive modules to the given dtype."""
    dtype_str = str_to_dtype(dtype) if isinstance(dtype, str) else str(dtype)
    if isinstance(l, _mix_precision_modules()):
        for p in l.parameters():
            _cast_param(p, dtype_str)


def zero_module(module):
    """Zero out the parameters of a module and return it."""
    with jt.no_grad():
        for p in module.parameters():
            p.assign(jt.zeros_like(p))
    return module


def scale_module(module, scale):
    """Scale the parameters of a module and return it."""
    with jt.no_grad():
        for p in module.parameters():
            p.assign(p * scale)
    return module


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def manual_cast(tensor, dtype):
    """Cast tensor (jt.Var or VarLenTensor/SparseTensor) to dtype."""
    if dtype is None:
        return tensor
    dtype_str = str_to_dtype(dtype) if isinstance(dtype, str) else str(dtype)
    if isinstance(tensor, jt.Var):
        if str(tensor.dtype) == dtype_str:
            return tensor
        return tensor.cast(dtype_str)
    if hasattr(tensor, "type"):
        return tensor.type(dtype_str)
    return tensor


def str_to_dtype(dtype_str: str) -> str:
    if not isinstance(dtype_str, str):
        return str(dtype_str)
    return {
        "f16": "float16",
        "fp16": "float16",
        "float16": "float16",
        "bf16": "bfloat16",
        "bfloat16": "bfloat16",
        "f32": "float32",
        "fp32": "float32",
        "float32": "float32",
        "f64": "float64",
        "float64": "float64",
    }[dtype_str]
