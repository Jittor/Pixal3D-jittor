from typing import Literal
import os

BACKEND = "flash_attn"
DEBUG = False


def __from_env():
    global BACKEND, DEBUG
    env_attn_backend = os.environ.get("ATTN_BACKEND")
    env_attn_debug = os.environ.get("ATTN_DEBUG")
    if env_attn_backend is not None and env_attn_backend in ["flash_attn", "sdpa", "naive"]:
        BACKEND = env_attn_backend
    if env_attn_debug is not None:
        DEBUG = env_attn_debug == "1"
    print(f"[ATTENTION] Using backend: {BACKEND}")


__from_env()


def set_backend(backend: Literal["flash_attn", "sdpa", "naive"]):
    global BACKEND
    BACKEND = backend


def set_debug(debug: bool):
    global DEBUG
    DEBUG = debug
