import numpy as np
from PIL import Image
import jittor as jt

from ...utils.compat_bridge import ensure_torch_compat, to_compat_tensor, to_jittor


class BiRefNet:
    """
    Background removal via HuggingFace `briaai/RMBG-2.0` / `ZhengPeng7/BiRefNet`.
    Uses `jittor.compat` at the boundary for `transformers.AutoModelForImageSegmentation`.
    """

    def __init__(self, model_name: str = "ZhengPeng7/BiRefNet"):
        self.model_name = model_name
        ensure_torch_compat()
        from transformers import AutoModelForImageSegmentation

        self.model = AutoModelForImageSegmentation.from_pretrained(
            model_name, trust_remote_code=True
        )
        self.model.eval()
        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
        self._std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    def to(self, device: str):
        self.model.to(device)
        return self

    def cuda(self):
        self.model.cuda()
        return self

    def cpu(self):
        self.model.cpu()
        return self

    @jt.no_grad()
    def __call__(self, image: Image.Image) -> Image.Image:
        ensure_torch_compat()
        image_size = image.size
        resized = image.convert("RGB").resize((1024, 1024), Image.BILINEAR)
        arr = np.array(resized, dtype=np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))[None, ...]  # [1, 3, 1024, 1024]
        arr = (arr - self._mean) / self._std
        input_images = jt.array(arr, dtype="float32")
        if jt.flags.use_cuda:
            input_images = input_images.cuda()

        preds = self.model(to_compat_tensor(input_images))[-1]
        preds = jt.sigmoid(to_jittor(preds).float32()).numpy()
        pred = np.squeeze(preds[0])
        mask_u8 = (np.clip(pred, 0.0, 1.0) * 255.0).astype(np.uint8)
        mask = Image.fromarray(mask_u8, mode="L").resize(image_size, Image.BILINEAR)
        out = image.convert("RGBA")
        out.putalpha(mask)
        return out
