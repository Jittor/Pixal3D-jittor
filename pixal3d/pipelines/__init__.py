import importlib
import json
import os

__attributes = {
    "Trellis2ImageTo3DPipeline": "trellis2_image_to_3d",
    "Pixal3DImageTo3DPipeline": "pixal3d_image_to_3d",
    "Pixal3DMVImageTo3DPipeline": "pixal3d_mv_image_to_3d",
}

__submodules = ["samplers", "rembg"]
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


def from_pretrained(path: str, config_file: str = "pipeline.json"):
    is_local = os.path.exists(f"{path}/{config_file}")
    if is_local:
        cfg_path = f"{path}/{config_file}"
    else:
        from huggingface_hub import hf_hub_download
        cfg_path = hf_hub_download(path, config_file)
    with open(cfg_path, "r") as f:
        config = json.load(f)
    return __getattr__(config["name"]).from_pretrained(path, config_file)
