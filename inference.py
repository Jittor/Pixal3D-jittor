import os
import argparse
import math
import time
import numpy as np
from PIL import Image

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
os.environ.setdefault("ATTN_BACKEND", "flash_attn")
os.environ.setdefault("SPARSE_CONV_BACKEND", "jittor")

import jittor as jt
from pixal3d.pipelines import Pixal3DImageTo3DPipeline
from pixal3d.utils import o_voxel_jittor
from pixal3d.utils.compat_bridge import ensure_torch_compat, to_compat_tensor, to_jittor

# ============================================================================
# Constants & Defaults
# ============================================================================

MOGE_MODEL_NAME = "microsoft/moge-2-vitl"
MODEL_PATH = "TencentARC/Pixal3D"

IMAGE_COND_CONFIGS = {
    "ss": {
        "model_name": "camenduru/dinov3-vitl16-pretrain-lvd1689m",
        "image_size": 512,
        "grid_resolution": 16,
    },
    "shape_512": {
        "model_name": "camenduru/dinov3-vitl16-pretrain-lvd1689m",
        "image_size": 512,
        "grid_resolution": 32,
        "use_naf_upsample": True,
        "naf_target_size": 512,
    },
    "shape_1024": {
        "model_name": "camenduru/dinov3-vitl16-pretrain-lvd1689m",
        "image_size": 1024,
        "grid_resolution": 64,
        "use_naf_upsample": True,
        "naf_target_size": 512,
    },
    "tex_1024": {
        "model_name": "camenduru/dinov3-vitl16-pretrain-lvd1689m",
        "image_size": 1024,
        "grid_resolution": 64,
        "use_naf_upsample": True,
        "naf_target_size": 1024,
    },
}

# ============================================================================
# Model Loading
# ============================================================================


def build_image_cond_model(config: dict, shared_dino_model=None, shared_naf_model=None):
    from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import DinoV3ProjFeatureExtractor
    model = DinoV3ProjFeatureExtractor(
        **config,
        shared_dino_model=shared_dino_model,
        shared_naf_model=shared_naf_model,
    )
    model.eval()
    return model


def load_moge_model(device="cuda", model_name=MOGE_MODEL_NAME):
    ensure_torch_compat()
    from moge.model.v2 import MoGeModel
    moge_model = MoGeModel.from_pretrained(model_name)
    moge_model = moge_model.to(device)
    moge_model.eval()
    return moge_model


def init_pipeline(model_path=MODEL_PATH, device="cuda", low_vram=False):
    if device == "cuda":
        jt.flags.use_cuda = 1

    print(f"[Pipeline] Loading from {model_path}...")
    pipeline = Pixal3DImageTo3DPipeline.from_pretrained(model_path)

    print("[ImageCond] Building DinoV3ProjFeatureExtractor models (sharing DINOv3 + native Jittor NAF)...")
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

    if low_vram:
        pipeline._device = device
        pipeline.low_vram = True
        print("[Pipeline] Low-VRAM mode enabled.")
    else:
        pipeline.low_vram = False
        pipeline.to(device)
        pipeline.image_cond_model_ss.to(device)
        pipeline.image_cond_model_shape_512.to(device)
        pipeline.image_cond_model_shape_1024.to(device)
        pipeline.image_cond_model_tex_1024.to(device)
        print("[Pipeline] Standard mode (all models on GPU).")

    return pipeline


# ============================================================================
# Camera Estimation
# ============================================================================


def compute_f_pixels(camera_angle_x: float, resolution: int) -> float:
    focal_length = 16.0 / math.tan(camera_angle_x / 2.0)
    return float(focal_length * resolution / 32.0)


def distance_from_fov(camera_angle_x, grid_point, target_point, mesh_scale, image_resolution):
    rotation_matrix = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    gp = np.asarray(grid_point, dtype=np.float32) @ rotation_matrix.T
    gp = gp / float(mesh_scale) / 2.0
    xw, yw, zw = float(gp[0]), float(gp[1]), float(gp[2])
    xt, yt = float(target_point[0]), float(target_point[1])
    f_pixels = compute_f_pixels(camera_angle_x, image_resolution)
    x_ndc = xt - image_resolution / 2.0
    distance_x = f_pixels * xw / x_ndc - yw
    return {"distance_from_x": float(distance_x), "f_pixels": float(f_pixels)}


def get_camera_params_wild_moge(
    image_path, moge_model, device="cuda", mesh_scale=1.0, extend_pixel=0, image_resolution=512
):
    ensure_torch_compat()
    pil_image = Image.open(image_path).convert("RGB")
    width, height = pil_image.size
    image_np = np.array(pil_image).astype(np.float32) / 255.0
    image_tensor = jt.array(image_np, dtype="float32").permute(2, 0, 1)
    if device == "cuda":
        image_tensor = image_tensor.cuda()
    with jt.no_grad():
        output = moge_model.infer(to_compat_tensor(image_tensor))
    intrinsics = to_jittor(output["intrinsics"]).squeeze().numpy()
    fx_normalized = float(intrinsics[0, 0])
    fx = fx_normalized * width
    camera_angle_x = 2.0 * math.atan(width / (2.0 * fx))

    distance = distance_from_fov(
        camera_angle_x,
        [-1.0, 0.0, 0.0],
        [0 - extend_pixel, image_resolution - 1 + extend_pixel],
        mesh_scale,
        image_resolution,
    )["distance_from_x"]
    return {"camera_angle_x": camera_angle_x, "distance": distance, "mesh_scale": mesh_scale}


# ============================================================================
# Main Inference
# ============================================================================


def run_inference(
    image_path: str,
    output_path: str,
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
    mesh_scale: float = 1.0,
    extend_pixel: int = 0,
    image_resolution: int = 512,
    max_num_tokens: int = 49152,
    model_path: str = MODEL_PATH,
    manual_fov: float = -1.0,
    low_vram: bool = False,
    resolution: int = -1,
    texture_size: int = 4096,
):
    jt.flags.use_cuda = 1
    pipeline = init_pipeline(model_path, low_vram=low_vram)

    print(f"[Inference] Processing image: {image_path}")
    img = Image.open(image_path)
    image_preprocessed = pipeline.preprocess_image(img)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    tmp_path = os.path.join(
        os.path.dirname(os.path.abspath(output_path)),
        f"_tmp_preprocessed_{int(time.time() * 1000)}.png",
    )
    image_preprocessed.save(tmp_path)

    if manual_fov > 0:
        camera_angle_x = float(manual_fov)
        distance = distance_from_fov(
            camera_angle_x,
            [-1.0, 0.0, 0.0],
            [0 - extend_pixel, image_resolution - 1 + extend_pixel],
            mesh_scale,
            image_resolution,
        )["distance_from_x"]
        camera_params = {"camera_angle_x": camera_angle_x, "distance": distance, "mesh_scale": mesh_scale}
        print(f"[Inference] Using manual FOV: {math.degrees(manual_fov):.2f} deg ({manual_fov:.4f} rad), distance={distance:.4f}")
    else:
        print("[MoGe-2] Loading model for camera estimation...")
        moge_model = load_moge_model(device="cuda")
        print("[Inference] Estimating camera parameters...")
        camera_params = get_camera_params_wild_moge(
            tmp_path,
            moge_model,
            device="cuda",
            mesh_scale=mesh_scale,
            extend_pixel=extend_pixel,
            image_resolution=image_resolution,
        )
        print(f"  camera_angle_x={camera_params['camera_angle_x']:.4f}, distance={camera_params['distance']:.4f}")
        moge_model.cpu()
        del moge_model
        jt.sync_all(True)
        jt.gc()
    os.remove(tmp_path)

    print("[Inference] Running 3D generation pipeline (native Jittor 2.0)...")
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
    mesh_list, (shape_slat, tex_slat, res) = pipeline.run(
        image_preprocessed,
        camera_params=camera_params,
        seed=seed,
        sparse_structure_sampler_params=ss_sampler_override,
        shape_slat_sampler_params=shape_sampler_override,
        tex_slat_sampler_params=tex_sampler_override,
        preprocess_image=False,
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
    parser = argparse.ArgumentParser(description="Pixal3D Inference (Native Jittor 2.0): Image to GLB")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--output", type=str, default="./output.glb", help="Output GLB file path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--fov", type=float, default=-1.0, help="Manual camera FOV in radians (e.g. 0.2)")
    parser.add_argument("--model_path", type=str, default=MODEL_PATH, help="Model path or HuggingFace repo")
    parser.add_argument("--low_vram", action="store_true", help="Enable low-VRAM mode (on-demand GPU loading)")
    parser.add_argument("--resolution", type=int, default=-1, help="Pipeline resolution (1024 or 1536)")
    parser.add_argument("--texture_size", type=int, default=4096, help="Baked PBR texture resolution")

    args = parser.parse_args()
    run_inference(
        image_path=args.image,
        output_path=args.output,
        seed=args.seed,
        manual_fov=args.fov,
        model_path=args.model_path,
        low_vram=args.low_vram,
        resolution=args.resolution,
        texture_size=args.texture_size,
    )
