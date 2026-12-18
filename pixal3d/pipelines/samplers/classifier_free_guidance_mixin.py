from typing import *
import jittor as jt


def _sample_std(x, dims: List[int]):
    """Compute per-sample std for either dense jt.Var or SparseTensor/VarLenTensor."""
    if isinstance(x, jt.Var):
        xf = x.float32()
        mean = xf.mean(dims=dims, keepdims=True)
        var = ((xf - mean) ** 2).mean(dims=dims, keepdims=True)
        return jt.sqrt(jt.maximum(var, 1e-12)).cast(x.dtype)
    return x.std(dim=dims, keepdim=True)


class ClassifierFreeGuidanceSamplerMixin:
    def _inference_model(self, model, x_t, t, cond, neg_cond, guidance_strength, guidance_rescale=0.0, **kwargs):
        if guidance_strength == 1:
            return super()._inference_model(model, x_t, t, cond, **kwargs)
        elif guidance_strength == 0:
            return super()._inference_model(model, x_t, t, neg_cond, **kwargs)
        else:
            pred_pos = super()._inference_model(model, x_t, t, cond, **kwargs)
            pred_neg = super()._inference_model(model, x_t, t, neg_cond, **kwargs)
            pred = guidance_strength * pred_pos + (1 - guidance_strength) * pred_neg

            if guidance_rescale > 0:
                x_0_pos = self._pred_to_xstart(x_t, t, pred_pos)
                x_0_cfg = self._pred_to_xstart(x_t, t, pred)
                dims = list(range(1, x_0_pos.ndim))
                std_pos = _sample_std(x_0_pos, dims)
                std_cfg = _sample_std(x_0_cfg, dims)
                x_0_rescaled = x_0_cfg * (std_pos / std_cfg)
                x_0 = guidance_rescale * x_0_rescaled + (1 - guidance_rescale) * x_0_cfg
                pred = self._xstart_to_pred(x_t, t, x_0)

            return pred
