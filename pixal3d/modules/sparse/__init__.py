from . import config
import importlib

__attributes = {
    "VarLenTensor": "basic",
    "varlen_cat": "basic",
    "varlen_unbind": "basic",
    "SparseTensor": "basic",
    "sparse_cat": "basic",
    "sparse_unbind": "basic",
    "SparseGroupNorm": "norm",
    "SparseLayerNorm": "norm",
    "SparseGroupNorm32": "norm",
    "SparseLayerNorm32": "norm",
    "SparseReLU": "nonlinearity",
    "SparseSiLU": "nonlinearity",
    "SparseGELU": "nonlinearity",
    "SparseActivation": "nonlinearity",
    "SparseLinear": "linear",
    "sparse_scaled_dot_product_attention": "attention",
    "sparse_windowed_scaled_dot_product_self_attention": "attention",
    "sparse_windowed_scaled_dot_product_cross_attention": "attention",
    "SparseRotaryPositionEmbedder": "attention",
    "SparseMultiHeadAttention": "attention",
    "SparseProjectAttention": "attention",
    "SparseGatedProjectAttention": "attention",
    "SparseConv3d": "conv",
    "SparseInverseConv3d": "conv",
    "SparseDownsample": "spatial",
    "SparseUpsample": "spatial",
    "SparseSpatial2Channel": "spatial",
    "SparseChannel2Spatial": "spatial",
}

__submodules = ["transformer", "conv", "attention", "spatial"]
__all__ = list(__attributes.keys()) + __submodules


def __getattr__(name):
    if name not in globals():
        if name in __attributes:
            module = importlib.import_module(f".{__attributes[name]}", __name__)
            globals()[name] = getattr(module, name)
        elif name in __submodules:
            globals()[name] = importlib.import_module(f".{name}", __name__)
        else:
            raise AttributeError(f"module {__name__} has no attribute {name}")
    return globals()[name]
