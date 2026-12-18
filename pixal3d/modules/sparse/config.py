import importlib.util
from typing import Literal
import os

CONV = "jittor"
DEBUG = False
ATTN = "flash_attn"


def _has_flex_gemm() -> bool:
    return importlib.util.find_spec("flex_gemm") is not None


def __from_env():
    global CONV, DEBUG, ATTN
    env_sparse_conv_backend = os.environ.get("SPARSE_CONV_BACKEND")
    env_sparse_debug = os.environ.get("SPARSE_DEBUG")
    env_sparse_attn_backend = os.environ.get("SPARSE_ATTN_BACKEND") or os.environ.get("ATTN_BACKEND")

    if env_sparse_conv_backend is not None and env_sparse_conv_backend in ["flex_gemm", "jittor", "none"]:
        CONV = env_sparse_conv_backend
    elif _has_flex_gemm():
        CONV = "flex_gemm"
    else:
        CONV = "jittor"

    if env_sparse_debug is not None:
        DEBUG = env_sparse_debug == "1"
    if env_sparse_attn_backend is not None and env_sparse_attn_backend in ["flash_attn", "sdpa"]:
        ATTN = env_sparse_attn_backend

    print(f"[SPARSE] Conv backend: {CONV}; Attention backend: {ATTN}")


__from_env()


def set_conv_backend(backend: Literal["flex_gemm", "jittor", "none"]):
    global CONV
    CONV = backend


def set_debug(debug: bool):
    global DEBUG
    DEBUG = debug


def set_attn_backend(backend: Literal["flash_attn", "sdpa"]):
    global ATTN
    ATTN = backend
