from typing import *
import jittor as jt
from jittor import nn
from .pixal3d_image_to_3d import Pixal3DImageTo3DPipeline, _clear_cuda_cache
from ..modules.sparse import SparseTensor


class Pixal3DMVImageTo3DPipeline(Pixal3DImageTo3DPipeline):
    """
    Native Jittor 2.0 multi-view variant of the Pixal3D proj pipeline.
    """

    def _views_of(self, image) -> dict:
        views = image[0] if isinstance(image, (list, tuple)) else image
        if not isinstance(views, dict) or "images" not in views:
            raise TypeError(
                f"Pixal3DMVImageTo3DPipeline expects a views dict (use run_mv()), got {type(views).__name__}."
            )
        return views

    @staticmethod
    def _image_for(views: dict, image_cond_model: nn.Module) -> jt.Var:
        size = image_cond_model.image_size
        if size not in views["images"]:
            raise KeyError(f"No view images at resolution {size}; got {sorted(views['images'])}.")
        return views["images"][size]

    def _run_extractor(self, image_cond_model: nn.Module, views: dict, camera_angle_x, distance, mesh_scale):
        image = self._image_for(views, image_cond_model)
        cam_angle = jt.array(camera_angle_x, dtype="float32") if not isinstance(camera_angle_x, jt.Var) else camera_angle_x.float32()
        dist = jt.array(distance, dtype="float32") if not isinstance(distance, jt.Var) else distance.float32()
        transform_matrix = views["transform_matrix"].float32()
        scale = (
            jt.array([mesh_scale], dtype="float32")
            if not isinstance(mesh_scale, jt.Var)
            else mesh_scale.float32().reshape(-1)
        )
        return image_cond_model(
            image,
            camera_angle_x=cam_angle,
            distance=dist,
            mesh_scale=scale,
            transform_matrix=transform_matrix,
        )

    @jt.no_grad()
    def get_proj_cond_ss(self, image, camera_angle_x=None, distance=None, mesh_scale=1.0) -> dict:
        views = self._views_of(image)
        image_cond_model = self.image_cond_model_ss
        if self.low_vram:
            image_cond_model.to(self.device)
        z_global, z_proj = self._run_extractor(
            image_cond_model, views, camera_angle_x, distance, mesh_scale
        )
        z_global.sync()
        z_proj.sync()
        if self.low_vram:
            image_cond_model.cpu()
            _clear_cuda_cache()
        return {
            "cond": {"global": z_global, "proj": z_proj},
            "neg_cond": {"global": jt.zeros_like(z_global), "proj": jt.zeros_like(z_proj)},
        }

    @jt.no_grad()
    def get_proj_cond_shape(
        self,
        image_cond_model: nn.Module,
        image,
        coords: jt.Var,
        camera_angle_x=None,
        distance=None,
        mesh_scale=1.0,
        grid_resolution_override: Optional[int] = None,
    ) -> dict:
        views = self._views_of(image)
        if self.low_vram:
            image_cond_model.to(self.device)

        orig_grid_res = image_cond_model.grid_resolution
        override = grid_resolution_override is not None and grid_resolution_override != orig_grid_res
        if override:
            image_cond_model.grid_resolution = grid_resolution_override
            image_cond_model.proj_grid = image_cond_model.proj_grid.__class__(
                grid_resolution=grid_resolution_override,
                image_resolution=image_cond_model.proj_grid.image_resolution,
            )

        z_global, z_proj = self._run_extractor(
            image_cond_model, views, camera_angle_x, distance, mesh_scale
        )
        B = int(z_global.shape[0])
        grid_res = image_cond_model.grid_resolution
        b_idx = coords[:, 0].int32()
        x_idx = coords[:, 1].int32()
        y_idx = coords[:, 2].int32()
        z_idx = coords[:, 3].int32()
        z_proj_grid = z_proj.reshape(B, grid_res, grid_res, grid_res, -1)
        z_proj_sparse = z_proj_grid[b_idx, x_idx, y_idx, z_idx]
        z_proj_sparse.sync()
        z_global.sync()
        z_proj_st = SparseTensor(feats=z_proj_sparse, coords=coords)

        if override:
            image_cond_model.grid_resolution = orig_grid_res
            image_cond_model.proj_grid = image_cond_model.proj_grid.__class__(
                grid_resolution=orig_grid_res,
                image_resolution=image_cond_model.proj_grid.image_resolution,
            )

        if self.low_vram:
            image_cond_model.cpu()
            _clear_cuda_cache()

        return {
            "cond": {"global": z_global, "proj": z_proj_st},
            "neg_cond": {
                "global": jt.zeros_like(z_global),
                "proj": SparseTensor(feats=jt.zeros_like(z_proj_sparse), coords=coords),
            },
        }

    @jt.no_grad()
    def run_mv(self, views: dict, **kwargs):
        return super().run(
            views,
            camera_params={
                "camera_angle_x": views["camera_angle_x"],
                "distance": views["camera_distance"],
                "mesh_scale": views["mesh_scale"],
            },
            preprocess_image=False,
            **kwargs,
        )
