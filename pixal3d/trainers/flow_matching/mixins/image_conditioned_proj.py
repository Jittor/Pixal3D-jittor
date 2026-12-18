"""
View-Aligned (Projection) Image Conditioned Extractor for Pixal3D (Native Jittor 2.0).

All 3D-to-2D projection math (`ProjGrid`, `ProjGridMV`, `compute_relative_calc_mat`)
and NAF upsampling (`pixal3d.modules.naf`) are 100% native Jittor 2.0.
HuggingFace `transformers.DINOv3ViTModel` is bridged at the boundary via
`pixal3d.utils.compat_bridge.ensure_torch_compat()`.
"""

from typing import *
import os
import numpy as np
from PIL import Image
import jittor as jt
from jittor import nn

from ....modules.naf import load_naf_pretrained
from ....utils.compat_bridge import ensure_torch_compat, to_compat_tensor, to_jittor


# =============================================================================
# Projection Utilities (100% Native Jittor)
# =============================================================================

def _inv_matrix(m: jt.Var) -> jt.Var:
    """CuPy-free batched small-matrix inverse (4x4 camera transforms)."""
    return jt.array(np.linalg.inv(m.float32().numpy()), dtype="float32")


def project_points_to_image_batch(
    points_3d: jt.Var,
    transform_matrix: jt.Var,
    camera_angle_x: jt.Var,
    resolution: int = 518,
) -> Tuple[jt.Var, jt.Var, jt.Var]:
    """
    Project 3D points to 2D image coordinates (batch processing).
    """
    transform_matrix = jt.array(transform_matrix, dtype="float32") if not isinstance(transform_matrix, jt.Var) else transform_matrix.float32()
    points_3d = jt.array(points_3d, dtype="float32") if not isinstance(points_3d, jt.Var) else points_3d.float32()
    camera_angle_x = jt.array(camera_angle_x, dtype="float32") if not isinstance(camera_angle_x, jt.Var) else camera_angle_x.float32()

    B = int(transform_matrix.shape[0])
    if points_3d.ndim == 2:
        points_3d_batch = points_3d.unsqueeze(0).broadcast((B, int(points_3d.shape[0]), 3))
    else:
        points_3d_batch = points_3d
    N = int(points_3d_batch.shape[1])

    ones = jt.ones((B, N, 1), dtype="float32")
    points_homogeneous = jt.concat([points_3d_batch, ones], dim=-1)  # [B, N, 4]

    world_to_camera = _inv_matrix(transform_matrix.float32())  # [B, 4, 4]
    points_camera = jt.bmm(points_homogeneous, world_to_camera.transpose(-2, -1))[..., :3]

    x_cam = points_camera[..., 0]
    y_cam = points_camera[..., 1]
    z_cam = points_camera[..., 2]
    depth = -z_cam

    sensor_width = 32.0
    focal_length = 16.0 / jt.tan(camera_angle_x / 2.0)  # [B]
    focal_length_pixels = (focal_length * resolution / sensor_width).unsqueeze(1)  # [B, 1]

    x_ndc = focal_length_pixels * x_cam / (-z_cam + 1e-8)
    y_ndc = focal_length_pixels * y_cam / (-z_cam + 1e-8)

    x_pixel = x_ndc + resolution / 2.0
    y_pixel = -y_ndc + resolution / 2.0

    valid_mask = (
        (x_pixel >= 0) & (x_pixel < resolution)
        & (y_pixel >= 0) & (y_pixel < resolution)
        & (depth > 0)
    )
    points_2d = jt.stack([x_pixel, y_pixel], dim=-1)
    return points_2d, depth, valid_mask


def sample_features(fmap: jt.Var, queries_ndc: jt.Var) -> jt.Var:
    """
    Sample features from feature map `[B, C, H, W]` at NDC coordinates `[B, K, 2]`.
    Returns `[B, C, K]`.
    """
    B, C, H, W = [int(s) for s in fmap.shape]
    Bq, K, _ = [int(s) for s in queries_ndc.shape]
    assert Bq == B, "Batch size mismatch"

    grid = queries_ndc.reshape(B, K, 1, 2).float32()
    feat = nn.grid_sample(
        fmap.float32(),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )  # [B, C, K, 1]
    return feat.squeeze(-1).cast(fmap.dtype)


# =============================================================================
# Projection Grid Modules
# =============================================================================

class ProjGrid(nn.Module):
    def __init__(self, grid_resolution: int = 16, image_resolution: int = 518):
        super().__init__()
        self.grid_resolution = grid_resolution
        self.image_resolution = image_resolution

        one_dim = jt.linspace(-1.0, 1.0, grid_resolution)
        x, y, z = jt.meshgrid(one_dim, one_dim, one_dim)
        grid_points = jt.stack([x, y, z], dim=-1)

        rotation_matrix = jt.array([
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
        ], dtype="float32")
        grid_points = nn.matmul(grid_points, rotation_matrix.transpose(0, 1)).reshape(-1, 3)
        self.register_buffer("grid_points", grid_points)

        front_view_transform_matrix = jt.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, -2.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype="float32")
        self.register_buffer("front_view_transform_matrix", front_view_transform_matrix)

    def execute(
        self,
        features_map: jt.Var,
        camera_angle_x: jt.Var,
        distance: jt.Var,
        mesh_scale: jt.Var,
        transform_matrix: Optional[jt.Var] = None,
        BHWC: bool = True,
    ) -> jt.Var:
        B = int(features_map.shape[0])
        grid_points = self.grid_points.unsqueeze(0).broadcast((B, int(self.grid_points.shape[0]), 3))
        grid_points = grid_points / mesh_scale.float32().reshape(B, 1, 1) / 2.0
        assert transform_matrix is None, "transform_matrix must be None for single-view ProjGrid"

        tmat = self.front_view_transform_matrix.unsqueeze(0).broadcast((B, 4, 4)).clone()
        tmat[:, 1, 3] = -distance.float32().reshape(B)

        image_points, _, _ = project_points_to_image_batch(
            grid_points, tmat, camera_angle_x, self.image_resolution
        )
        image_points_norm = (image_points + 0.5) / float(self.image_resolution) * 2.0 - 1.0

        if BHWC:
            features_map = features_map.permute(0, 3, 1, 2)
        x = sample_features(features_map, image_points_norm)  # [B, C, K]
        return x.permute(0, 2, 1)  # [B, K, C]


class ProjGridMV(ProjGrid):
    """Multi-view variant of ProjGrid accepting explicit per-view transform_matrix."""

    def execute(
        self,
        features_map: jt.Var,
        camera_angle_x: jt.Var,
        distance: jt.Var,
        mesh_scale: jt.Var,
        transform_matrix: Optional[jt.Var] = None,
        BHWC: bool = True,
    ) -> jt.Var:
        B = int(features_map.shape[0])
        grid_points = self.grid_points.unsqueeze(0).broadcast((B, int(self.grid_points.shape[0]), 3))
        grid_points = grid_points / mesh_scale.float32().reshape(B, 1, 1) / 2.0

        if transform_matrix is None:
            tmat = self.front_view_transform_matrix.unsqueeze(0).broadcast((B, 4, 4)).clone()
            tmat[:, 1, 3] = -distance.float32().reshape(B)
        else:
            tmat = transform_matrix

        image_points, _, _ = project_points_to_image_batch(
            grid_points, tmat, camera_angle_x, self.image_resolution
        )
        image_points_norm = (image_points + 0.5) / float(self.image_resolution) * 2.0 - 1.0

        if BHWC:
            features_map = features_map.permute(0, 3, 1, 2)
        x = sample_features(features_map, image_points_norm)
        return x.permute(0, 2, 1)


def compute_relative_calc_mat(
    transform_matrix: jt.Var,
    distance: jt.Var,
    front_view_transform_matrix: jt.Var,
) -> jt.Var:
    """
    Compute per-view projection matrix: calc_mat_i = F @ inv(C_0) @ C_i.
    """
    B, V = int(transform_matrix.shape[0]), int(transform_matrix.shape[1])
    F = front_view_transform_matrix.float32().unsqueeze(0).broadcast((B, 4, 4)).clone()
    F[:, 1, 3] = -distance[:, 0].float32()
    F = F.unsqueeze(1)  # [B, 1, 4, 4]

    C0 = transform_matrix[:, 0:1].float32()
    C0f = C0.broadcast((B, V, 4, 4)).reshape(B * V, 4, 4)
    Cif = transform_matrix.float32().reshape(B * V, 4, 4)
    Ff = F.broadcast((B, V, 4, 4)).reshape(B * V, 4, 4)

    rel = jt.bmm(_inv_matrix(C0f), Cif)
    calc = jt.bmm(Ff, rel)
    return calc.reshape(B, V, 4, 4)


# =============================================================================
# DINOv3 + Native Jittor NAF Feature Extractors
# =============================================================================

class DinoV3ProjFeatureExtractor(nn.Module):
    def __init__(
        self,
        model_name: str,
        image_size: int = 512,
        grid_resolution: int = 16,
        use_naf_upsample: bool = False,
        naf_target_size: Optional[Union[int, List[int]]] = None,
        shared_dino_model=None,
        shared_naf_model=None,
    ):
        super().__init__()
        self.model_name = model_name
        self.image_size = image_size
        self.grid_resolution = grid_resolution
        self.use_naf_upsample = use_naf_upsample
        if naf_target_size is None:
            self.naf_target_size = (128, 128)
        elif isinstance(naf_target_size, int):
            self.naf_target_size = (naf_target_size, naf_target_size)
        else:
            self.naf_target_size = tuple(naf_target_size)

        # Boundary bridge: load HuggingFace DINOv3ViTModel via jittor.compat
        ensure_torch_compat()
        if shared_dino_model is not None:
            self.model = shared_dino_model
        else:
            from transformers import DINOv3ViTModel
            self.model = DINOv3ViTModel.from_pretrained(model_name)
            self.model.eval()

        self.patch_size = self.model.config.patch_size
        self.patch_number = image_size // self.patch_size
        self.embed_dim = self.model.config.hidden_size

        self.proj_grid = ProjGrid(
            grid_resolution=grid_resolution,
            image_resolution=image_size,
        )
        self.naf_model = shared_naf_model
        self.proj_channels = self.embed_dim * 2 if use_naf_upsample else self.embed_dim

        self.register_buffer("_norm_mean", jt.array([0.485, 0.456, 0.406], dtype="float32").reshape(1, 3, 1, 1), persistent=False)
        self.register_buffer("_norm_std", jt.array([0.229, 0.224, 0.225], dtype="float32").reshape(1, 3, 1, 1), persistent=False)

    def _load_naf(self):
        if self.naf_model is None:
            self.naf_model = load_naf_pretrained()

    def to(self, device):
        self.model.to(device)
        self.proj_grid.to(device)
        self._norm_mean = self._norm_mean.to(device)
        self._norm_std = self._norm_std.to(device)
        if self.naf_model is not None:
            self.naf_model.to(device)
        return self

    def cuda(self):
        return self.to("cuda")

    def cpu(self):
        return self.to("cpu")

    def _normalize(self, img: jt.Var) -> jt.Var:
        return (img.float32() - self._norm_mean) / self._norm_std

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
    def execute(
        self,
        image: Union[jt.Var, List[Image.Image]],
        camera_angle_x: Optional[jt.Var] = None,
        distance: Optional[jt.Var] = None,
        mesh_scale: Optional[jt.Var] = None,
        transform_matrix: Optional[jt.Var] = None,
    ) -> Tuple[jt.Var, jt.Var]:
        if isinstance(image, jt.Var):
            assert image.ndim == 4, "Image tensor should be batched (B, C, H, W)"
        elif isinstance(image, list):
            assert all(isinstance(i, Image.Image) for i in image)
            imgs = [i.resize((self.image_size, self.image_size), Image.LANCZOS) for i in image]
            imgs = [np.array(i.convert("RGB"), dtype=np.float32) / 255.0 for i in imgs]
            image = jt.array(np.stack(imgs, axis=0)).permute(0, 3, 1, 2)
        else:
            raise ValueError(f"Unsupported type of image: {type(image)}")

        B = int(image.shape[0])
        image_for_naf = image.clone() if self.use_naf_upsample else None
        image_norm = self._normalize(image)

        z = self.extract_features(image_norm)
        z_clstoken = z[:, 0:1]
        num_reg = getattr(self.model.config, "num_register_tokens", 4)
        z_regtokens = z[:, 1 : 1 + num_reg]
        z_patchtokens = z[:, 1 + num_reg :]
        z_patchtokens_spatial = z_patchtokens.reshape(B, self.patch_number, self.patch_number, -1)

        if camera_angle_x is None or distance is None or mesh_scale is None:
            raise ValueError("camera_angle_x, distance, and mesh_scale must be provided")

        z_proj_lr = self.proj_grid(
            z_patchtokens_spatial, camera_angle_x, distance, mesh_scale, transform_matrix
        )

        if self.use_naf_upsample:
            self._load_naf()
            lr_features_bchw = z_patchtokens_spatial.permute(0, 3, 1, 2)
            hr_features = self.naf_model(image_for_naf, lr_features_bchw, self.naf_target_size)
            z_proj_hr = self.proj_grid(
                hr_features, camera_angle_x, distance, mesh_scale, transform_matrix, BHWC=False
            )
            z_proj = jt.concat([z_proj_lr, z_proj_hr], dim=-1)
        else:
            z_proj = z_proj_lr

        z_global = jt.concat([z_clstoken, z_regtokens], dim=1)
        return z_global, z_proj


class DinoV3ProjMultiViewFeatureExtractor(DinoV3ProjFeatureExtractor):
    def __init__(self, *args, multiview_fusion: str = "average", **kwargs):
        super().__init__(*args, **kwargs)
        assert multiview_fusion in ("average", "attention")
        self.multiview_fusion = multiview_fusion
        self.proj_grid = ProjGridMV(
            grid_resolution=self.grid_resolution,
            image_resolution=self.image_size,
        )

    def _project_single_view(
        self,
        z_patchtokens_spatial: jt.Var,
        image_for_naf: Optional[jt.Var],
        camera_angle_x_v: jt.Var,
        distance_v: jt.Var,
        mesh_scale_v: jt.Var,
        calc_mat_v: jt.Var,
    ) -> jt.Var:
        z_proj_lr = self.proj_grid(
            z_patchtokens_spatial, camera_angle_x_v, distance_v, mesh_scale_v, calc_mat_v
        )
        if self.use_naf_upsample:
            self._load_naf()
            lr_features_bchw = z_patchtokens_spatial.permute(0, 3, 1, 2)
            hr_features = self.naf_model(image_for_naf, lr_features_bchw, self.naf_target_size)
            z_proj_hr = self.proj_grid(
                hr_features, camera_angle_x_v, distance_v, mesh_scale_v, calc_mat_v, BHWC=False
            )
            return jt.concat([z_proj_lr, z_proj_hr], dim=-1)
        return z_proj_lr

    @jt.no_grad()
    def execute(
        self,
        image: jt.Var,
        camera_angle_x: Optional[jt.Var] = None,
        distance: Optional[jt.Var] = None,
        mesh_scale: Optional[jt.Var] = None,
        transform_matrix: Optional[jt.Var] = None,
    ) -> Tuple[jt.Var, jt.Var]:
        assert image.ndim == 5, f"Expected image [B,V,3,H,W], got {tuple(image.shape)}"
        B, V = int(image.shape[0]), int(image.shape[1])
        if camera_angle_x is None or distance is None or mesh_scale is None or transform_matrix is None:
            raise ValueError("camera_angle_x, distance, mesh_scale, transform_matrix must be provided")

        calc_mat = compute_relative_calc_mat(
            transform_matrix, distance, self.proj_grid.front_view_transform_matrix
        )

        img_flat = image.reshape(B * V, *image.shape[2:])
        image_for_naf = img_flat.clone() if self.use_naf_upsample else None
        img_norm = self._normalize(img_flat)

        z = self.extract_features(img_norm)
        z_clstoken = z[:, 0:1]
        num_reg = getattr(self.model.config, "num_register_tokens", 4)
        z_regtokens = z[:, 1 : 1 + num_reg]
        z_patchtokens = z[:, 1 + num_reg :]
        z_patchtokens_spatial = z_patchtokens.reshape(B * V, self.patch_number, self.patch_number, -1)

        camera_angle_x_flat = camera_angle_x.reshape(B * V)
        distance_flat = distance.reshape(B * V)
        mesh_scale_flat = mesh_scale.reshape(B, 1).broadcast((B, V)).reshape(B * V)
        calc_mat_flat = calc_mat.reshape(B * V, 4, 4)

        fuse_by_average = self.multiview_fusion == "average"
        z_proj_acc = None
        per_view_proj = [] if not fuse_by_average else None

        for v in range(V):
            idx = jt.arange(v, B * V, V, dtype="int32")
            img_naf_v = image_for_naf[idx] if self.use_naf_upsample else None
            z_view = self._project_single_view(
                z_patchtokens_spatial[idx],
                img_naf_v,
                camera_angle_x_flat[idx],
                distance_flat[idx],
                mesh_scale_flat[idx],
                calc_mat_flat[idx],
            )
            if fuse_by_average:
                z_proj_acc = z_view.contiguous() if z_proj_acc is None else (z_proj_acc + z_view)
                z_proj_acc.sync()
            else:
                per_view_proj.append(z_view)

        z_global_all = jt.concat([z_clstoken, z_regtokens], dim=1)
        z_global_all = z_global_all.reshape(B, V, int(z_global_all.shape[-2]), int(z_global_all.shape[-1]))

        if fuse_by_average:
            z_proj = z_proj_acc / float(V)
            z_global = z_global_all.mean(dim=1)
        else:
            z_proj = jt.stack(per_view_proj, dim=2)
            z_global = z_global_all.reshape(B, V * int(z_global_all.shape[2]), int(z_global_all.shape[3]))

        return z_global, z_proj
