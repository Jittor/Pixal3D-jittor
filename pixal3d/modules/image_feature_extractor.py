from typing import List, Union
import numpy as np
from PIL import Image
import jittor as jt
from jittor import nn

from ..utils.compat_bridge import ensure_torch_compat, to_compat_tensor, to_jittor


class DinoV3FeatureExtractor:
    """
    Feature extractor for DINOv3 models.
    Uses HuggingFace `transformers.DINOv3ViTModel` via `jittor.compat` at the boundary,
    returning native `jt.Var` features.
    """

    def __init__(self, model_name: str, image_size: int = 512):
        self.model_name = model_name
        ensure_torch_compat()
        from transformers import DINOv3ViTModel

        self.model = DINOv3ViTModel.from_pretrained(model_name)
        self.model.eval()
        self.image_size = image_size
        self._mean = jt.array([0.485, 0.456, 0.406], dtype="float32").reshape(1, 3, 1, 1)
        self._std = jt.array([0.229, 0.224, 0.225], dtype="float32").reshape(1, 3, 1, 1)

    def to(self, device):
        self.model.to(device)
        self._mean = self._mean.to(device)
        self._std = self._std.to(device)
        return self

    def cuda(self):
        return self.to("cuda")

    def cpu(self):
        return self.to("cpu")

    def extract_features(self, image: jt.Var) -> jt.Var:
        ensure_torch_compat()
        dtype = self.model.embeddings.patch_embeddings.weight.dtype
        image = to_compat_tensor(image).to(dtype)
        hidden_states = self.model.embeddings(image, bool_masked_pos=None)
        position_embeddings = self.model.rope_embeddings(image)
        for layer_module in self.model.layer:
            hidden_states = layer_module(
                hidden_states,
                position_embeddings=position_embeddings,
            )
        hidden_states = to_jittor(hidden_states)
        return nn.layer_norm(hidden_states, (int(hidden_states.shape[-1]),))

    @jt.no_grad()
    def __call__(self, image: Union[jt.Var, List[Image.Image]]) -> jt.Var:
        if isinstance(image, jt.Var):
            assert image.ndim == 4, "Image tensor should be batched (B, C, H, W)"
        elif isinstance(image, list):
            assert all(isinstance(i, Image.Image) for i in image), "Image list should be list of PIL images"
            imgs = [i.resize((self.image_size, self.image_size), Image.LANCZOS) for i in image]
            imgs = [np.array(i.convert("RGB"), dtype=np.float32) / 255.0 for i in imgs]
            image = jt.array(np.stack(imgs, axis=0)).permute(0, 3, 1, 2)
        else:
            raise ValueError(f"Unsupported type of image: {type(image)}")

        image = (image.float32() - self._mean) / self._std
        return self.extract_features(image)
