"""
Pixal3D multi-view inference (Native Jittor 2.0): V posed views -> GLB.
"""

import os
import argparse
import json
import math
import numpy as np
from PIL import Image

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
os.environ.setdefault("ATTN_BACKEND", "flash_attn")
os.environ.setdefault("SPARSE_CONV_BACKEND", "jittor")

import jittor as jt
from pixal3d.pipelines import Pixal3DMVImageTo3DPipeline
from pixal3d.utils import o_voxel_jittor

# ============================================================================
# Constants & Defaults
# ============================================================================

MODEL_PATH = "TencentARC/Pixal3D"
CONFIG_FILE = "pipeline_mv.json"
DEFAULT_VIEWS_DIR = "assets/mv_images/example"

IMAGE_COND_CONFIGS = {
    "ss": {
        "model_name": "camenduru/dinov3-vitl16-pretrain-lvd1689m",
        "image_size": 512,
        "grid_resolution": 16,
        "multiview_fusion": "average",
    },
    "shape_512": {
        "model_name": "camenduru/dinov3-vitl16-pretrain-lvd1689m",
        "image_size": 512,
        "grid_resolution": 32,
        "use_naf_upsample": True,
        "naf_target_size": 512,
        "multiview_fusion": "average",
    },
    "shape_1024": {
        "model_name": "camenduru/dinov3-vitl16-pretrain-lvd1689m",
        "image_size": 1024,
        "grid_resolution": 64,
        "use_naf_upsample": True,
        "naf_target_size": 512,
        "multiview_fusion": "average",
    },
    "tex_1024": {
        "model_name": "camenduru/dinov3-vitl16-pretrain-lvd1689m",
        "image_size": 1024,
        "grid_resolution": 64,
        "use_naf_upsample": True,
        "naf_target_size": 1024,
        "multiview_fusion": "average",
    },
}

# ============================================================================
# Model Loading
# ============================================================================


def build_image_cond_model(config: dict, shared_dino_model=None, shared_naf_model=None):
    from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import (
        DinoV3ProjMultiViewFeatureExtractor,
    )
    model = DinoV3ProjMultiViewFeatureExtractor(
        **config,
        shared_dino_model=shared_dino_model,
        shared_naf_model=shared_naf_model,
    )
    model.eval()
    return model


def init_pipeline(model_path=MODEL_PATH, config_file=CONFIG_FILE, device="cuda", low_vram=False):
    if device == "cuda":
        jt.flags.use_cuda = 1

    print(f"[Pipeline] Loading from {model_path} ({config_file})...")
    pipeline = Pixal3DMVImageTo3DPipeline.from_pretrained(model_path, config_file)

    print("[ImageCond] Building DinoV3ProjMultiViewFeatureExtractor models (sharing DINOv3 + native Jittor NAF)...")
    with jt.flag_scope(use_cuda=0):
        ss_cond = build_image_cond_model(IMAGE_COND_CONFIGS["ss"])
        shared_dino = ss_cond.model
        from pixal3d.modules.naf import load_naf_pretrained
        shared_naf = load_naf_pretrained()

        pipeline.image_cond_model_ss = ss_cond
        pipeline.image_cond_model_shape_512 = build_image_cond_model(
            IMAGE_COND_CONFIGS["shape_512"], shared_dino_model=shared_dino, shared_naf_model=shared_naf
        )
        pipeline.image_cond_model_shape_1024 = build_image_cond_model(
            IMAGE_COND_CONFIGS["shape_1024"], shared_dino_model=shared_dino, shared_naf_model=shared_naf
        )
        pipeline.image_cond_model_tex_1024 = build_image_cond_model(
            IMAGE_COND_CONFIGS["tex_1024"], shared_dino_model=shared_dino, shared_naf_model=shared_naf
        )

    cond_attrs = [
        "image_cond_model_ss",
        "image_cond_model_shape_512",
        "image_cond_model_shape_1024",
        "image_cond_model_tex_1024",
    ]
    if low_vram:
        pipeline._device = device
        pipeline.low_vram = True
        print("[Pipeline] Low-VRAM mode enabled.")
    else:
        pipeline.low_vram = False
        pipeline.to(device)
        for attr in cond_attrs:
            getattr(pipeline, attr).to(device)
        print("[Pipeline] Standard mode (all models on GPU).")

    return pipeline


# ============================================================================
# View Loading
# ============================================================================


def make_rembg(pipeline):
    def rembg(image: Image.Image) -> Image.Image:
        rmbg = pipeline._ensure_rembg()
        if pipeline.low_vram:
            rmbg.to(pipeline.device)
        output = rmbg(image.convert("RGB"))
        if pipeline.low_vram:
            rmbg.cpu()
            jt.sync_all(True)
            jt.gc()
        return output
    return rembg


def load_rgba(path: str, rembg=None):
    image = Image.open(path)
    alpha = np.array(image.getchannel(3)) if image.mode == "RGBA" else None
    if alpha is not None and not np.all(alpha == 255):
        return image.convert("RGBA"), False
    if rembg is None:
        raise ValueError(f"{path} has no alpha channel and no matting model was given")
    return rembg(image).convert("RGBA"), True


def to_cond_tensor(image: Image.Image, image_size: int) -> jt.Var:
    image = image.resize((image_size, image_size), Image.Resampling.LANCZOS)
    alpha = np.array(image.getchannel(3), dtype=np.float32) / 255.0
    rgb = np.array(image.convert("RGB"), dtype=np.float32).transpose(2, 0, 1) / 255.0
    return jt.array(rgb * alpha[None, :, :], dtype="float32")


def load_views(views_dir: str, num_views: int = None, rembg=None, image_sizes=(512, 1024)) -> dict:
    with open(os.path.join(views_dir, "transforms.json")) as f:
        meta = json.load(f)
    frames = meta["frames"]
    if num_views is not None:
        if num_views > len(frames):
            raise ValueError(f"--num_views {num_views} > {len(frames)} views in {views_dir}")
        frames = frames[:num_views]

    def camera_angle_x_of(frame):
        for src in (frame, meta):
            if "camera_angle_x" in src:
                return float(src["camera_angle_x"])
        raise KeyError(f"'camera_angle_x' missing for {frame.get('file_path')}")

    tmat_np = np.array([fr["transform_matrix"] for fr in frames], dtype=np.float32)[None]
    cam_ang_np = np.array([camera_angle_x_of(fr) for fr in frames], dtype=np.float32)[None]
    cam_dist_np = np.linalg.norm(tmat_np[:, :, :3, 3], axis=-1).astype(np.float32)

    transform_matrix = jt.array(tmat_np, dtype="float32")
    camera_angle_x = jt.array(cam_ang_np, dtype="float32")
    camera_distance = jt.array(cam_dist_np, dtype="float32")

    paths = [os.path.join(views_dir, fr["file_path"]) for fr in frames]
    loaded = [load_rgba(p, rembg) for p in paths]
    rgba = [im for im, _ in loaded]
    matted = sum(was_matted for _, was_matted in loaded)
    if matted:
        print(f"[Rembg] matted {matted}/{len(paths)} view(s) that had no alpha channel")

    images = {
        size: jt.stack([to_cond_tensor(im, size) for im in rgba], dim=0).unsqueeze(0)
        for size in image_sizes
    }

    view_names = [fr.get("name", os.path.splitext(fr["file_path"])[0]) for fr in frames]
    mesh_scale = float(meta.get("mesh_scale", 1.0))
    print(f"[Views] V={len(frames)} ({', '.join(view_names)}) from {views_dir}")
    print(
        f"[Camera] fov={math.degrees(float(cam_ang_np[0, 0])):.2f}deg, "
        f"distance={float(cam_dist_np[0, 0]):.4f}, mesh_scale={mesh_scale:.4f}"
    )

    return {
        "images": images,
        "camera_angle_x": camera_angle_x,
        "camera_distance": camera_distance,
        "transform_matrix": transform_matrix,
        "mesh_scale": mesh_scale,
        "view_names": view_names,
    }


def check_main_view(views: dict, atol: float = 1e-4):
    from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import ProjGridMV
    F = ProjGridMV(grid_resolution=2, image_resolution=64).front_view_transform_matrix.numpy().copy()
    F[1, 3] = -float(views["camera_distance"].numpy()[0, 0])
    err = float(np.abs(views["transform_matrix"].numpy()[0, 0] - F).max())
    if err > atol:
        print(f"[Warning] main view (frame 0) is not the canonical front view (max deviation {err:.3e}).")
    else:
        print(f"[Camera] main view == canonical front view (max err {err:.1e})")


# ============================================================================
# Main Inference
# ============================================================================


def run_inference(
    views_dir: str,
    output_path: str,
    num_views: int = None,
    seed: int = 42,
    ss_guidance_strength: float = 7.5,
    ss_guidance_rescale: float = 0.7,
    ss_sampling_steps: int = 12,
    ss_rescale_t: float = 5.0,
    shape_slat_guidance_strength: float = 7.5,
    shape_slat_guidance_rescale: float = 0.5,
    shape_slat_sampling_steps: int = 12,
    shape_slat_rescale_t: float = 3.0,
    tex_slat_guidance_strength: float = 1.0,
    tex_slat_guidance_rescale: float = 0.0,
    tex_slat_sampling_steps: int = 12,
    tex_slat_rescale_t: float = 3.0,
    max_num_tokens: int = 49152,
    model_path: str = MODEL_PATH,
    config_file: str = CONFIG_FILE,
    low_vram: bool = False,
    resolution: int = -1,
    texture_size: int = 4096,
):
    jt.flags.use_cuda = 1
    pipeline = init_pipeline(model_path, config_file, low_vram=low_vram)

    print(f"[Inference] Loading views from: {views_dir}")
    views = load_views(views_dir, num_views, rembg=make_rembg(pipeline))
    check_main_view(views)

    print("[Inference] Running 3D generation pipeline (native Jittor 2.0, multi-view)...")
    jt.set_global_seed(seed)

    ss_sampler_override = {
        "steps": ss_sampling_steps,
        "guidance_strength": ss_guidance_strength,
        "guidance_rescale": ss_guidance_rescale,
        "rescale_t": ss_rescale_t,
    }
    shape_sampler_override = {
        "steps": shape_slat_sampling_steps,
        "guidance_strength": shape_slat_guidance_strength,
        "guidance_rescale": shape_slat_guidance_rescale,
        "rescale_t": shape_slat_rescale_t,
    }
    tex_sampler_override = {
        "steps": tex_slat_sampling_steps,
        "guidance_strength": tex_slat_guidance_strength,
        "guidance_rescale": tex_slat_guidance_rescale,
        "rescale_t": tex_slat_rescale_t,
    }

    pipeline_type = f"{resolution if resolution > 0 else (1024 if low_vram else 1536)}_cascade"
    print(f"[Inference] Using pipeline_type={pipeline_type}")
    mesh_list, (shape_slat, tex_slat, res) = pipeline.run_mv(
        views,
        seed=seed,
        sparse_structure_sampler_params=ss_sampler_override,
        shape_slat_sampler_params=shape_sampler_override,
        tex_slat_sampler_params=tex_sampler_override,
        return_latent=True,
        pipeline_type=pipeline_type,
        max_num_tokens=max_num_tokens,
    )

    mesh = mesh_list[0]

    print("[Inference] Extracting GLB...")
    glb = o_voxel_jittor.to_glb(
        vertices=mesh.vertices,
        faces=mesh.faces,
        attr_volume=mesh.attrs,
        coords=mesh.coords,
        attr_layout=pipeline.pbr_attr_layout,
        grid_size=res,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=1000000,
        texture_size=texture_size,
        remesh=True,
        remesh_band=1,
        remesh_project=0,
        use_tqdm=True,
    )

    rot = np.array([
        [-1,  0,  0,  0],
        [ 0,  0, -1,  0],
        [ 0, -1,  0,  0],
        [ 0,  0,  0,  1],
    ], dtype=np.float64)
    glb.apply_transform(rot)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    glb.export(output_path, extension_webp=True)
    print(f"[Done] GLB saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pixal3D Multi-View Inference (Native Jittor 2.0): posed views to GLB")
    parser.add_argument("--views_dir", type=str, default=DEFAULT_VIEWS_DIR)
    parser.add_argument("--output", type=str, default="./output_mv.glb")
    parser.add_argument("--num_views", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model_path", type=str, default=MODEL_PATH)
    parser.add_argument("--config_file", type=str, default=CONFIG_FILE)
    parser.add_argument("--low_vram", action="store_true")
    parser.add_argument("--resolution", type=int, default=-1)
    parser.add_argument("--texture_size", type=int, default=4096)

    args = parser.parse_args()
    run_inference(
        views_dir=args.views_dir,
        output_path=args.output,
        num_views=args.num_views,
        seed=args.seed,
        model_path=args.model_path,
        config_file=args.config_file,
        low_vram=args.low_vram,
        resolution=args.resolution,
        texture_size=args.texture_size,
    )
