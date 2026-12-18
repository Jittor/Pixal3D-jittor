import importlib
import json
import os
import jittor as jt
from ..utils.safetensors_utils import load_safetensors, load_state_dict_flexible

__attributes = {
    # Sparse Structure
    "SparseStructureEncoder": "sparse_structure_vae",
    "SparseStructureDecoder": "sparse_structure_vae",
    "SparseStructureFlowModel": "sparse_structure_flow",
    # SLat Generation
    "SLatFlowModel": "structured_latent_flow",
    "ElasticSLatFlowModel": "structured_latent_flow",
    # SC-VAEs
    "SparseUnetVaeEncoder": "sc_vaes.sparse_unet_vae",
    "SparseUnetVaeDecoder": "sc_vaes.sparse_unet_vae",
    "FlexiDualGridVaeEncoder": "sc_vaes.fdg_vae",
    "FlexiDualGridVaeDecoder": "sc_vaes.fdg_vae",
}

__submodules = []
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


def from_pretrained(path: str, **kwargs):
    """
    Load a native Jittor model from a local checkpoint or HuggingFace repo.
    """
    is_local = os.path.exists(f"{path}.json") and os.path.exists(f"{path}.safetensors")
    if is_local:
        config_file = f"{path}.json"
        model_file = f"{path}.safetensors"
    else:
        from huggingface_hub import hf_hub_download
        path_parts = path.split("/")
        repo_id = f"{path_parts[0]}/{path_parts[1]}"
        model_name = "/".join(path_parts[2:])
        config_file = hf_hub_download(repo_id, f"{model_name}.json")
        model_file = hf_hub_download(repo_id, f"{model_name}.safetensors")

    with open(config_file, "r") as f:
        config = json.load(f)

    with jt.flag_scope(use_cuda=0):
        model = __getattr__(config["name"])(**config["args"], **kwargs)
        state_dict = load_safetensors(model_file, device="cpu")
        load_state_dict_flexible(model, state_dict, strict=False)
        del state_dict
    return model
