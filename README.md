<div align="center">

# Pixal3D-Jittor: Pixel-Aligned 3D Generation from Images on Jittor 2.0

<h3>Native Jittor 2.0 Inference Implementation of Pixal3D (SIGGRAPH 2026)</h3>

<a href="https://github.com/TencentARC/Pixal3D"><img src="https://img.shields.io/badge/Upstream-TencentARC%2FPixal3D-333399.svg" height="22px"></a>
<a href="https://huggingface.co/TencentARC/Pixal3D"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Models-d96902.svg" height="22px"></a>
<a href="https://github.com/Jittor/jittor"><img src="https://img.shields.io/badge/Framework-Jittor%202.0-276cb4.svg" height="22px"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" height="22px"></a>

</div>

<div align="center">
    <img src="assets/teaser.png" alt="Teaser image of Pixal3D"/>
</div>

**Pixal3D-Jittor** is a native **Jittor 2.0** implementation of [Pixal3D](https://github.com/TencentARC/Pixal3D), preserving the exact directory and module structure of the upstream repository while rewriting all Pixal3D models, sparse 3D operators, attention layers, samplers, and post-processing pipelines in native Jittor (`jittor` / `jt.nn` / `jt.Module` / `jt.Var` / `jt.code` CUDA kernels).

## Highlights

- **100% Native Jittor 2.0 Core**:
  - **Models**: `SparseStructureFlowModel`, `SparseStructureDecoder`, `SLatFlowModel` / `ElasticSLatFlowModel`, `SparseUnetVaeDecoder`, `FlexiDualGridVaeDecoder`, and native `safetensors` BF16/FP16/FP32 weight loader (loads official `TencentARC/Pixal3D` checkpoints directly with 0 weight conversion).
  - **Native CUDA Sparse 3D Convolution** (`pixal3d/modules/sparse/conv/conv_jittor.py`): GPU open-addressing hash-table neighbor mapping + cuBLAS Tensor Core gather-GEMM-scatter matching FlexGEMM's exact weight layout `(Co, Kw, Kh, Kd, Ci)` — no `flex_gemm`, `spconv`, or `torchsparse` required.
  - **Native CUDA NAF Upsampler** (`pixal3d/modules/naf.py`): Native Jittor port of `valeoai/NAF` with a warp-parallel cross-scale 2D neighborhood attention CUDA kernel (`na2d_cross_scale`) loading the official `naf_release.pth` weights — no `natten` build required.
  - **Native FlashAttention-2 & SDPA** (`pixal3d/modules/attention/`, `pixal3d/modules/sparse/attention/`): Supports `flash_attn_jittor` (dense & varlen BF16/FP16) with seamless fallback to Jittor 2.0's built-in `jt.nn.scaled_dot_product_attention`.
  - **Native CUDA O-Voxel Mesh Extraction & GLB Baking** (`pixal3d/utils/o_voxel_jittor.py`): Native Jittor CUDA `flexible_dual_grid_to_mesh`, sparse 3D trilinear `grid_sample_3d`, and CUDA UV triangle rasterizer paired with `xatlas`, `fast_simplification`, and `trimesh` for PBR `.glb` export — no `o_voxel._C`, `cumesh`, or `nvdiffrast` required.
  - **Minimal `jittor.compat` Boundary**: Only external third-party pretrained model loaders (`transformers` for DINOv3 / BiRefNet and `moge` for MoGe-2 camera estimation) are bridged lazily via `pixal3d/utils/compat_bridge.py` using Jittor 2.0's `jittor-compat` shim (including a native Jittor CUDA/CPU `deform_conv2d` op for BiRefNet and CuPy-free `torch.inverse` fallback for MoGe-2 — no PyTorch installation required).

---

## Repository Structure

Matches the upstream `TencentARC/Pixal3D` layout:

```text
Pixal3D-jittor/
├── inference.py                     # Single-view image-to-3D GLB inference
├── inference_mv.py                  # Multi-view posed images-to-3D GLB inference
├── requirements.txt
├── assets/                          # Example single-view and multi-view inputs
└── pixal3d/
    ├── models/                      # Flow DiT models & Sparse UNet / FDG VAEs (native Jittor)
    ├── modules/
    │   ├── attention/               # Dense MultiHeadAttention, 3D RoPE, ProjectAttention
    │   ├── transformer/             # Modulated DiT blocks
    │   ├── sparse/                  # SparseTensor, native CUDA SparseConv3d, sparse attention/spatial
    │   └── naf.py                   # Native Jittor NAF with CUDA cross-scale NA2D
    ├── pipelines/                   # Pixal3D single-view & multi-view pipelines, FlowEuler samplers, BiRefNet
    ├── representations/             # Mesh, Voxel, MeshWithVoxel
    ├── trainers/                    # ProjGrid, ProjGridMV, DinoV3ProjFeatureExtractor(MV)
    └── utils/                       # Native safetensors loader, CUDA o_voxel/GLB baker, compat_bridge
```

---

## Installation

### 1. Install Jittor 2.0 & `jittor-compat` (without PyTorch)

```bash
# Install Jittor 2.0 (CUDA 12.x) and jittor-compat from https://github.com/Jittor/jittor
pip install -e /path/to/jittor
# Optionally install prebuilt FlashAttention-2 for Jittor (`flash_attn_jittor`) for faster 49k-token attention:
# pip install jittor_flash_attn_cu12-*.whl
```

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
# Install third-party pretrained model helpers with --no-deps (no PyTorch required; bridged via jittor.compat)
pip install --no-deps timm==1.0.22 kornia==0.8.2 kornia_rs
# Optional: MoGe-2 (`microsoft/moge-2-vitl`) for automatic camera FOV estimation in single-view inference
pip install --no-deps https://github.com/LDYang694/Storages/releases/download/20260430/utils3d-0.0.2-py3-none-any.whl
pip install --no-deps git+https://github.com/microsoft/MoGe.git
```

> **Note**: Make sure Jittor 2.0's `jittor.compat` torch shim is wired in your Python environment (included with Jittor 2.0 `compat/shim/resources`). You do **not** need to install PyTorch.

---

## Verified Results (Jittor 2.0 + RTX 4090 24 GB)

End-to-end inference was verified on **Jittor 2.0.0** (CUDA 12.8, `sm_89`, RTX 4090 24 GB, `--low_vram --resolution 1024 --texture_size 2048`, zero PyTorch installed):

| Mode | Input | Pipeline | Steady-State Diffusion (4 stages) | Output GLB | Mesh (Verts / Faces) | PBR Texture |
| --- | --- | --- | --- | --- | --- | --- |
| Single-View (`inference.py`) | `assets/images/0_img.png` | `1024_cascade` | SS + Shape 512 + HR 1024 + Tex 1024 | `18 MB` | `417,354` / `294,404` | `2048×2048` RGBA + MR |
| Multi-View (`inference_mv.py`) | `assets/mv_images/example` (4 views) | `1024_cascade` | `76s` (`3s` + `19s` + `41s` + `13s`) | `11 MB` | `225,485` / `199,998` | `2048×2048` RGBA + MR |

Component-level CUDA numerical verification:
- `flash_attn_jittor` dense & varlen FA2 (BF16) vs Jittor SDPA: max diff `1.56e-2`
- Native CUDA `SparseConv3d` (`conv_jittor.py`) vs brute-force 3D convolution: max diff `1.19e-7`
- Native CUDA `NAF` (`na2d_cross_scale`, 32→512, 1024 channels): `0.58s` steady-state
- Native CUDA `o_voxel_jittor` (`flexible_dual_grid_to_mesh` + `grid_sample_3d` + UV rasterizer): `<1s` UV rast, `4–6s` 2048² PBR baking
- All 7 official `TencentARC/Pixal3D` checkpoints (3,451 tensors) load directly via native `safetensors_utils.py` with 0 missing / 0 unexpected keys.

---

## Usage

### Single-View Inference

Generate a PBR textured `.glb` mesh from a single image (downloads official `TencentARC/Pixal3D` weights automatically from Hugging Face):

```bash
# Recommended for 24 GB GPUs (RTX 4090)
python inference.py --image assets/images/0_img.png --output ./output.glb --low_vram

# Specify resolution (1024 or 1536) and optional manual FOV (skips MoGe-2)
python inference.py --image assets/images/0_img.png --output ./output.glb --low_vram --resolution 1024
python inference.py --image assets/images/0_img.png --output ./output.glb --low_vram --fov 0.35

# Use Jittor's built-in SDPA if flash_attn_jittor is not installed
ATTN_BACKEND=sdpa python inference.py --image assets/images/0_img.png --output ./output.glb --low_vram
```

### Multi-View Inference

Generate a PBR textured `.glb` mesh from multiple posed views (`transforms.json` + RGBA/RGB images):

```bash
python inference_mv.py --views_dir assets/mv_images/example --output ./output_mv.glb --low_vram
```

---

### Unit Tests

Run lightweight unit tests for the native Jittor modules (CPU or CUDA):

```bash
python tests/test_native_modules.py
```

---

## Acknowledgements

Built upon [TencentARC/Pixal3D](https://github.com/TencentARC/Pixal3D), [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2), [valeoai/NAF](https://github.com/valeoai/NAF), and [Jittor 2.0](https://github.com/Jittor/jittor).

## Citation

```bibtex
@article{li2026pixal3d,
    title={Pixal3D: Pixel-Aligned 3D Generation from Images},
    author={Li, Dong-Yang and Zhao, Wang and Chen, Yuxin and Hu, Wenbo and Guo, Meng-Hao and Zhang, Fang-Lue and Shan, Ying and Hu, Shi-Min},
    journal={arXiv preprint arXiv:2605.10922},
    year={2026}
}
```

## License

Released under the [MIT License](LICENSE). See [NOTICE](NOTICE) for third-party component licenses.
