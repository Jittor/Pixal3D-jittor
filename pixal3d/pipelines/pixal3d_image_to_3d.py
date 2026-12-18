from typing import *
import numpy as np
from PIL import Image
import jittor as jt
from jittor import nn

from .base import Pipeline
from . import samplers, rembg
from ..modules.sparse import SparseTensor
from ..representations import Mesh, MeshWithVoxel


def _clear_cuda_cache():
    if jt.flags.use_cuda:
        jt.sync_all(True)
        jt.gc()


def _unique_coords_4d(coords: jt.Var) -> jt.Var:
    c_np = coords.numpy().astype(np.int32)
    if c_np.shape[0] == 0:
        return coords.int32()
    uniq = np.unique(c_np, axis=0)
    return jt.array(uniq, dtype="int32")


class Pixal3DImageTo3DPipeline(Pipeline):
    """
    Native Jittor 2.0 Pipeline for inferring Pixal3D (proj mode) image-to-3D models.
    """

    model_names_to_load = [
        "sparse_structure_flow_model",
        "sparse_structure_decoder",
        "shape_slat_flow_model_512",
        "shape_slat_flow_model_1024",
        "shape_slat_decoder",
        "tex_slat_flow_model_512",
        "tex_slat_flow_model_1024",
        "tex_slat_decoder",
    ]

    def __init__(
        self,
        models: dict = None,
        sparse_structure_sampler: samplers.Sampler = None,
        shape_slat_sampler: samplers.Sampler = None,
        tex_slat_sampler: samplers.Sampler = None,
        sparse_structure_sampler_params: dict = None,
        shape_slat_sampler_params: dict = None,
        tex_slat_sampler_params: dict = None,
        shape_slat_normalization: dict = None,
        tex_slat_normalization: dict = None,
        image_cond_model_ss: nn.Module = None,
        image_cond_model_shape_512: nn.Module = None,
        image_cond_model_shape_1024: nn.Module = None,
        image_cond_model_tex_1024: nn.Module = None,
        rembg_model: Callable = None,
        low_vram: bool = True,
        default_pipeline_type: str = "1024_cascade",
    ):
        if models is None:
            return
        super().__init__(models)
        self.sparse_structure_sampler = sparse_structure_sampler
        self.shape_slat_sampler = shape_slat_sampler
        self.tex_slat_sampler = tex_slat_sampler
        self.sparse_structure_sampler_params = sparse_structure_sampler_params
        self.shape_slat_sampler_params = shape_slat_sampler_params
        self.tex_slat_sampler_params = tex_slat_sampler_params
        self.shape_slat_normalization = shape_slat_normalization
        self.tex_slat_normalization = tex_slat_normalization
        self.image_cond_model_ss = image_cond_model_ss
        self.image_cond_model_shape_512 = image_cond_model_shape_512
        self.image_cond_model_shape_1024 = image_cond_model_shape_1024
        self.image_cond_model_tex_1024 = image_cond_model_tex_1024
        self.rembg_model = rembg_model
        self.low_vram = low_vram
        self.default_pipeline_type = default_pipeline_type
        self.pbr_attr_layout = {
            "base_color": slice(0, 3),
            "metallic": slice(3, 4),
            "roughness": slice(4, 5),
            "alpha": slice(5, 6),
        }
        self._device = "cpu"

    @classmethod
    def from_pretrained(cls, path: str, config_file: str = "pipeline.json") -> "Pixal3DImageTo3DPipeline":
        pipeline = super().from_pretrained(path, config_file)
        args = pipeline._pretrained_args

        pipeline.sparse_structure_sampler = getattr(samplers, args["sparse_structure_sampler"]["name"])(
            **args["sparse_structure_sampler"]["args"]
        )
        pipeline.sparse_structure_sampler_params = args["sparse_structure_sampler"]["params"]

        pipeline.shape_slat_sampler = getattr(samplers, args["shape_slat_sampler"]["name"])(
            **args["shape_slat_sampler"]["args"]
        )
        pipeline.shape_slat_sampler_params = args["shape_slat_sampler"]["params"]

        pipeline.tex_slat_sampler = getattr(samplers, args["tex_slat_sampler"]["name"])(
            **args["tex_slat_sampler"]["args"]
        )
        pipeline.tex_slat_sampler_params = args["tex_slat_sampler"]["params"]

        pipeline.shape_slat_normalization = args["shape_slat_normalization"]
        pipeline.tex_slat_normalization = args["tex_slat_normalization"]

        pipeline.image_cond_model_ss = None
        pipeline.image_cond_model_shape_512 = None
        pipeline.image_cond_model_shape_1024 = None
        pipeline.image_cond_model_tex_1024 = None

        pipeline._rembg_cfg = args.get("rembg_model")
        pipeline.rembg_model = None
        pipeline.low_vram = args.get("low_vram", True)
        pipeline.default_pipeline_type = args.get("default_pipeline_type", "1024_cascade")
        pipeline.pbr_attr_layout = {
            "base_color": slice(0, 3),
            "metallic": slice(3, 4),
            "roughness": slice(4, 5),
            "alpha": slice(5, 6),
        }
        pipeline._device = "cpu"
        return pipeline

    def _ensure_rembg(self):
        if self.rembg_model is None and self._rembg_cfg is not None:
            self.rembg_model = getattr(rembg, self._rembg_cfg["name"])(**self._rembg_cfg["args"])
        return self.rembg_model

    def to(self, device: str) -> None:
        self._device = device
        if not self.low_vram:
            super().to(device)
            if self.rembg_model is not None:
                self.rembg_model.to(device)

    def preprocess_image(self, input: Image.Image, bg_color: tuple = (0, 0, 0)) -> Image.Image:
        has_alpha = False
        if input.mode == "RGBA":
            alpha = np.array(input)[:, :, 3]
            if not np.all(alpha == 255):
                has_alpha = True
        max_size = max(input.size)
        scale = min(1.0, 1024.0 / max_size)
        if scale < 1.0:
            input = input.resize((int(input.width * scale), int(input.height * scale)), Image.Resampling.LANCZOS)
        if has_alpha:
            output = input
        else:
            input = input.convert("RGB")
            rmbg = self._ensure_rembg()
            if self.low_vram:
                rmbg.to(self.device)
            output = rmbg(input)
            if self.low_vram:
                rmbg.cpu()
                _clear_cuda_cache()

        output_np = np.array(output)
        alpha = output_np[:, :, 3]
        bbox = np.argwhere(alpha > 0.8 * 255)
        bbox = np.min(bbox[:, 1]), np.min(bbox[:, 0]), np.max(bbox[:, 1]), np.max(bbox[:, 0])
        center = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
        size = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
        size = int(size * 1.1)
        bbox = (
            center[0] - size // 2,
            center[1] - size // 2,
            center[0] + size // 2,
            center[1] + size // 2,
        )
        output = output.crop(bbox)
        output = np.array(output).astype(np.float32) / 255.0
        rgb = output[:, :, :3]
        a = output[:, :, 3:4]
        bg = np.array(bg_color, dtype=np.float32) / 255.0
        output = rgb * a + bg * (1.0 - a)
        return Image.fromarray((np.clip(output, 0.0, 1.0) * 255.0).astype(np.uint8))

    # =========================================================================
    # Proj mode condition building
    # =========================================================================

    @jt.no_grad()
    def get_proj_cond_ss(
        self,
        image: list,
        camera_angle_x: float = 0.8575560450553894,
        distance: float = 2.0,
        mesh_scale: float = 1.0,
    ) -> dict:
        image_cond_model = self.image_cond_model_ss
        if self.low_vram:
            image_cond_model.to(self.device)
        cam_angle = jt.array([camera_angle_x], dtype="float32")
        dist_tensor = jt.array([distance], dtype="float32")
        scale_tensor = jt.array([mesh_scale], dtype="float32")
        z_global, z_proj = image_cond_model(
            image, camera_angle_x=cam_angle, distance=dist_tensor, mesh_scale=scale_tensor,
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
        image: list,
        coords: jt.Var,
        camera_angle_x: float = 0.8575560450553894,
        distance: float = 2.0,
        mesh_scale: float = 1.0,
        grid_resolution_override: Optional[int] = None,
    ) -> dict:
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

        B = 1
        cam_angle = jt.array([camera_angle_x], dtype="float32")
        dist_tensor = jt.array([distance], dtype="float32")
        scale_tensor = jt.array([mesh_scale], dtype="float32")
        z_global, z_proj = image_cond_model(
            image, camera_angle_x=cam_angle, distance=dist_tensor, mesh_scale=scale_tensor,
        )
        grid_res = image_cond_model.grid_resolution
        z_proj_grid = z_proj.reshape(B, grid_res, grid_res, grid_res, -1)
        b_idx = coords[:, 0].int32()
        x_idx = coords[:, 1].int32()
        y_idx = coords[:, 2].int32()
        z_idx = coords[:, 3].int32()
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

    # =========================================================================
    # Sampling & Decoding
    # =========================================================================

    def sample_sparse_structure(
        self,
        cond: dict,
        resolution: int,
        num_samples: int = 1,
        sampler_params: dict = {},
    ) -> jt.Var:
        flow_model = self.models["sparse_structure_flow_model"]
        reso = flow_model.resolution
        in_channels = flow_model.in_channels
        noise = jt.randn((num_samples, in_channels, reso, reso, reso), dtype="float32")
        sampler_params = {**self.sparse_structure_sampler_params, **sampler_params}
        if self.low_vram:
            flow_model.to(self.device)
        z_s = self.sparse_structure_sampler.sample(
            flow_model,
            noise,
            **cond,
            **sampler_params,
            verbose=True,
            tqdm_desc="Sampling sparse structure (proj)",
        ).samples
        z_s.sync()
        if self.low_vram:
            flow_model.cpu()
            _clear_cuda_cache()

        decoder = self.models["sparse_structure_decoder"]
        if self.low_vram:
            decoder.to(self.device)
        decoded = decoder(z_s) > 0
        decoded.sync()
        if self.low_vram:
            decoder.cpu()
            _clear_cuda_cache()

        if resolution != int(decoded.shape[2]):
            ratio = int(decoded.shape[2]) // resolution
            decoded = nn.max_pool3d(decoded.float32(), ratio, ratio, 0) > 0.5
        nz = jt.nonzero(decoded)
        coords = nz[:, [0, 2, 3, 4]].int32()
        return coords

    def sample_shape_slat(
        self,
        cond: dict,
        flow_model,
        coords: jt.Var,
        sampler_params: dict = {},
    ) -> SparseTensor:
        noise = SparseTensor(
            feats=jt.randn((int(coords.shape[0]), flow_model.in_channels), dtype="float32"),
            coords=coords,
        )
        sampler_params = {**self.shape_slat_sampler_params, **sampler_params}
        if self.low_vram:
            flow_model.to(self.device)
        slat = self.shape_slat_sampler.sample(
            flow_model,
            noise,
            **cond,
            **sampler_params,
            verbose=True,
            tqdm_desc="Sampling shape SLat (proj)",
        ).samples
        slat.feats.sync()
        if self.low_vram:
            flow_model.cpu()
            _clear_cuda_cache()

        std = jt.array(self.shape_slat_normalization["std"], dtype="float32").unsqueeze(0)
        mean = jt.array(self.shape_slat_normalization["mean"], dtype="float32").unsqueeze(0)
        return slat * std + mean

    def decode_shape_slat(self, slat: SparseTensor, resolution: int):
        dec = self.models["shape_slat_decoder"]
        dec.set_resolution(resolution)
        if self.low_vram:
            dec.to(self.device)
            dec.low_vram = True
        ret = dec(slat, return_subs=True)
        if self.low_vram:
            dec.cpu()
            dec.low_vram = False
            _clear_cuda_cache()
        return ret

    def sample_tex_slat(
        self,
        cond: dict,
        flow_model,
        shape_slat: SparseTensor,
        sampler_params: dict = {},
    ) -> SparseTensor:
        std = jt.array(self.shape_slat_normalization["std"], dtype="float32").unsqueeze(0)
        mean = jt.array(self.shape_slat_normalization["mean"], dtype="float32").unsqueeze(0)
        shape_slat = (shape_slat - mean) / std

        in_channels = flow_model.in_channels
        noise = shape_slat.replace(
            feats=jt.randn((int(shape_slat.coords.shape[0]), in_channels - int(shape_slat.feats.shape[1])), dtype="float32")
        )
        sampler_params = {**self.tex_slat_sampler_params, **sampler_params}
        if self.low_vram:
            flow_model.to(self.device)
        slat = self.tex_slat_sampler.sample(
            flow_model,
            noise,
            concat_cond=shape_slat,
            **cond,
            **sampler_params,
            verbose=True,
            tqdm_desc="Sampling texture SLat (proj)",
        ).samples
        slat.feats.sync()
        if self.low_vram:
            flow_model.cpu()
            _clear_cuda_cache()

        std_t = jt.array(self.tex_slat_normalization["std"], dtype="float32").unsqueeze(0)
        mean_t = jt.array(self.tex_slat_normalization["mean"], dtype="float32").unsqueeze(0)
        return slat * std_t + mean_t

    def decode_tex_slat(self, slat: SparseTensor, subs: List[SparseTensor]) -> SparseTensor:
        dec = self.models["tex_slat_decoder"]
        if self.low_vram:
            dec.to(self.device)
        ret = dec(slat, guide_subs=subs) * 0.5 + 0.5
        ret.feats.sync()
        if self.low_vram:
            dec.cpu()
            _clear_cuda_cache()
        return ret

    @jt.no_grad()
    def decode_latent(
        self,
        shape_slat: SparseTensor,
        tex_slat: SparseTensor,
        resolution: int,
    ) -> List[MeshWithVoxel]:
        meshes, subs = self.decode_shape_slat(shape_slat, resolution)
        tex_voxels = self.decode_tex_slat(tex_slat, subs)
        out_mesh = []
        if jt.flags.use_cuda:
            jt.sync_all(True)
        for m, v in zip(meshes, tex_voxels):
            m.fill_holes()
            out_mesh.append(
                MeshWithVoxel(
                    m.vertices,
                    m.faces,
                    origin=[-0.5, -0.5, -0.5],
                    voxel_size=1.0 / resolution,
                    coords=v.coords[:, 1:],
                    attrs=v.feats,
                    voxel_shape=(*v.shape, *v.spatial_shape),
                    layout=self.pbr_attr_layout,
                )
            )
        return out_mesh

    @jt.no_grad()
    def run(
        self,
        image: Image.Image,
        camera_params: dict,
        num_samples: int = 1,
        seed: int = 42,
        sparse_structure_sampler_params: dict = {},
        shape_slat_sampler_params: dict = {},
        tex_slat_sampler_params: dict = {},
        preprocess_image: bool = True,
        return_latent: bool = False,
        pipeline_type: Optional[str] = None,
        max_num_tokens: int = 49152,
    ):
        pipeline_type = pipeline_type or self.default_pipeline_type
        if pipeline_type == "1024_cascade":
            hr_resolution = 1024
        elif pipeline_type == "1536_cascade":
            hr_resolution = 1536
        else:
            raise ValueError(f"Invalid pipeline type: {pipeline_type}. Supported: '1024_cascade', '1536_cascade'.")

        assert self.image_cond_model_ss is not None
        assert self.image_cond_model_shape_512 is not None
        assert self.image_cond_model_shape_1024 is not None
        assert self.image_cond_model_tex_1024 is not None

        camera_angle_x = camera_params["camera_angle_x"]
        distance = camera_params["distance"]
        mesh_scale = camera_params.get("mesh_scale", 1.0)

        if preprocess_image:
            image = self.preprocess_image(image)
        jt.set_global_seed(seed)

        # ---- Stage 1: Sparse Structure (proj) ----
        cond_ss = self.get_proj_cond_ss(
            [image], camera_angle_x=camera_angle_x, distance=distance, mesh_scale=mesh_scale
        )
        ss_res = 32
        coords = self.sample_sparse_structure(cond_ss, ss_res, num_samples, sparse_structure_sampler_params)
        del cond_ss
        _clear_cuda_cache()

        # ---- Stage 2: Shape LR 512 (proj) ----
        cond_shape_lr = self.get_proj_cond_shape(
            self.image_cond_model_shape_512, [image], coords,
            camera_angle_x=camera_angle_x, distance=distance, mesh_scale=mesh_scale,
        )
        lr_slat = self.sample_shape_slat(
            cond_shape_lr, self.models["shape_slat_flow_model_512"], coords, shape_slat_sampler_params
        )
        del cond_shape_lr
        _clear_cuda_cache()

        # ---- Stage 3a: Upsample LR -> HR ----
        shape_dec = self.models["shape_slat_decoder"]
        if self.low_vram:
            shape_dec.to(self.device)
            shape_dec.low_vram = True
        hr_coords = shape_dec.upsample(lr_slat, upsample_times=4)
        hr_coords.sync()
        if self.low_vram:
            shape_dec.cpu()
            shape_dec.low_vram = False
            _clear_cuda_cache()

        lr_resolution = 512
        actual_hr_resolution = hr_resolution
        while True:
            grid_res = actual_hr_resolution // 16
            quant_coords = jt.concat([
                hr_coords[:, :1].int32(),
                jt.round((hr_coords[:, 1:].float32() + 0.5) / float(lr_resolution) * float(grid_res - 1)).int32(),
            ], dim=1)
            hr_coords_unique = _unique_coords_4d(quant_coords)
            num_tokens = int(hr_coords_unique.shape[0])
            if num_tokens < max_num_tokens or actual_hr_resolution == 1024:
                if actual_hr_resolution != hr_resolution:
                    print(f"Due to token budget ({num_tokens}), resolution adjusted to {actual_hr_resolution}.")
                break
            actual_hr_resolution -= 128

        actual_grid_res = actual_hr_resolution // 16
        del lr_slat, hr_coords, quant_coords
        _clear_cuda_cache()

        # ---- Stage 3b: Shape HR (proj) ----
        cond_shape_hr = self.get_proj_cond_shape(
            self.image_cond_model_shape_1024, [image], hr_coords_unique,
            camera_angle_x=camera_angle_x, distance=distance, mesh_scale=mesh_scale,
            grid_resolution_override=actual_grid_res,
        )
        flow_model_hr = self.models["shape_slat_flow_model_1024"]
        noise_hr = SparseTensor(
            feats=jt.randn((int(hr_coords_unique.shape[0]), flow_model_hr.in_channels), dtype="float32"),
            coords=hr_coords_unique,
        )
        sampler_params_hr = {**self.shape_slat_sampler_params, **shape_slat_sampler_params}
        if self.low_vram:
            flow_model_hr.to(self.device)
        hr_slat = self.shape_slat_sampler.sample(
            flow_model_hr,
            noise_hr,
            **cond_shape_hr,
            **sampler_params_hr,
            verbose=True,
            tqdm_desc=f"Sampling HR shape SLat (proj, {actual_hr_resolution})",
        ).samples
        hr_slat.feats.sync()
        if self.low_vram:
            flow_model_hr.cpu()
            _clear_cuda_cache()

        std = jt.array(self.shape_slat_normalization["std"], dtype="float32").unsqueeze(0)
        mean = jt.array(self.shape_slat_normalization["mean"], dtype="float32").unsqueeze(0)
        shape_slat = hr_slat * std + mean
        del cond_shape_hr, noise_hr, hr_slat, hr_coords_unique
        _clear_cuda_cache()

        # ---- Stage 4: Texture (proj) ----
        tex_grid_res = actual_hr_resolution // 16
        cond_tex = self.get_proj_cond_shape(
            self.image_cond_model_tex_1024, [image], shape_slat.coords,
            camera_angle_x=camera_angle_x, distance=distance, mesh_scale=mesh_scale,
            grid_resolution_override=tex_grid_res,
        )
        tex_slat = self.sample_tex_slat(
            cond_tex, self.models["tex_slat_flow_model_1024"], shape_slat, tex_slat_sampler_params
        )
        del cond_tex
        _clear_cuda_cache()

        # ---- Stage 5: Decode ----
        res = actual_hr_resolution
        out_mesh = self.decode_latent(shape_slat, tex_slat, res)
        if return_latent:
            return out_mesh, (shape_slat, tex_slat, res)
        return out_mesh
