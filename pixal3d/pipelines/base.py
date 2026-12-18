from typing import *
import json
import os
import jittor as jt
from jittor import nn
from .. import models


class Pipeline:
    """Base class for native Jittor Pixal3D pipelines."""

    def __init__(self, models_dict: Optional[Dict[str, nn.Module]] = None):
        if models_dict is None:
            return
        self.models = models_dict
        for model in self.models.values():
            model.eval()

    @classmethod
    def from_pretrained(cls, path: str, config_file: str = "pipeline.json") -> "Pipeline":
        is_local = os.path.exists(f"{path}/{config_file}")
        if is_local:
            cfg_path = f"{path}/{config_file}"
        else:
            from huggingface_hub import hf_hub_download
            cfg_path = hf_hub_download(path, config_file)

        with open(cfg_path, "r") as f:
            args = json.load(f)["args"]

        _models = {}
        for k, v in args["models"].items():
            if hasattr(cls, "model_names_to_load") and k not in cls.model_names_to_load:
                continue
            try:
                _models[k] = models.from_pretrained(f"{path}/{v}")
            except Exception:
                _models[k] = models.from_pretrained(v)

        new_pipeline = cls(_models)
        new_pipeline._pretrained_args = args
        return new_pipeline

    @property
    def device(self) -> str:
        if hasattr(self, "_device"):
            return self._device
        return "cuda" if jt.flags.use_cuda else "cpu"

    def to(self, device: str) -> None:
        self._device = device
        for model in self.models.values():
            model.to(device)

    def cuda(self) -> None:
        self.to("cuda")

    def cpu(self) -> None:
        self.to("cpu")
