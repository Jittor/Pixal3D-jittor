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

- **100% Native Jittor 2.0 Repository Core**:
  - **Models**: `SparseStructureFlowModel`, `SparseStructureDecoder`, `SLatFlowModel` / `ElasticSLatFlowModel`, `SparseUnetVaeDecoder`, `FlexiDualGridVaeDecoder`, and native `safetensors` BF16/FP16/FP32 weight loader (loads official `TencentARC/Pixal3D` checkpoints directly with 0 weight conversion).
  - **Pluggable External 3D CUDA Extensions (via `jittor.compat`) + Zero-Build Native Jittor Fallbacks**:
    - **Sparse 3D Convolution**: Automatically uses upstream **`FlexGEMM`** (CUDA hashmap + Triton split-K Tensor Core GEMM via `conv_flex_gemm.py`) when installed on CUDA, with automatic fallback to our native Jittor CUDA `SparseConv3d` (`conv_jittor.py`, controllable via `SPARSE_CONV_BACKEND=flex_gemm|jittor`).
    - **O-Voxel Mesh Extraction & PBR GLB Baking**: Automatically uses upstream **`o_voxel` + `CuMesh` + `nvdiffrast` + `FlexGEMM`** (GPU dual-contour remeshing, BVH, UV unwrap, and rasterization via `o_voxel_backend.py`) when installed on CUDA, with automatic fallback to our zero-build native Jittor CUDA implementation (`o_voxel_jittor.py`, controllable via `PIXAL3D_OVOXEL_BACKEND=o_voxel|jittor`).
    - **NAF Upsampler** (`pixal3d/modules/naf.py`): Native Jittor port of `valeoai/NAF` with optional `natten` dispatch (`PIXAL3D_NAF_BACKEND=natten|jittor`) and fast warp-parallel native CUDA `na2d_cross_scale` (`0.58s` for 32→512, 1024ch).
    - **Attention**: Supports `flash_attn_jittor` (dense & varlen BF16/FP16) with seamless fallback to Jittor 2.0's built-in `jt.nn.scaled_dot_product_attention` (`ATTN_BACKEND=sdpa`).
  - **Isolated `jittor.compat` Boundary**: Only external third-party libraries (`transformers` for DINOv3 / BiRefNet, `moge` for MoGe-2, and optional 3D CUDA extensions `flex_gemm` / `o_voxel` / `cumesh` / `nvdiffrast`) cross the `jittor.compat` boundary via `pixal3d/utils/compat_bridge.py` (no PyTorch installation required).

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

### 3. Optional (Recommended): Build Upstream 3D CUDA Extensions via `jittor.compat`

With **Jittor 2.0 `master`** (`>= 6f741f022`, including merged [Jittor/jittor#18591](https://github.com/Jittor/jittor/pull/18591) and [Jittor/jittor#18592](https://github.com/Jittor/jittor/pull/18592)), all 4 upstream TRELLIS.2 / Pixal3D CUDA extensions compile and run unmodified without PyTorch (and `natten` 0.21 is automatically deployed by `jittor-torch-shim`). For full steady-state parity with PyTorch (including `-DNDEBUG` propagation for `CuMesh`/`xatlas`, dynamic-row cuBLASLt reuse, and NVRTC contiguous fusion), see pending [Jittor/jittor#18594](https://github.com/Jittor/jittor/pull/18594) (open, not yet merged into `master`):

```bash
pip install ninja pybind11 triton zstandard igraph

# Build each extension unmodified against Jittor 2.0's libtorch ABI shim:
JITTOR_TORCH_SHIM=1 pip install --no-build-isolation --no-deps git+https://github.com/NVlabs/nvdiffrast.git@v0.4.0
JITTOR_TORCH_SHIM=1 pip install --no-build-isolation --no-deps git+https://github.com/JeffreyXiang/CuMesh.git
JITTOR_TORCH_SHIM=1 pip install --no-build-isolation --no-deps git+https://github.com/JeffreyXiang/FlexGEMM.git
# o-voxel (from microsoft/TRELLIS.2/o-voxel with third_party/eigen submodule):
# JITTOR_TORCH_SHIM=1 pip install --no-build-isolation --no-deps /path/to/TRELLIS.2/o-voxel
```

If any of these extensions is not installed, Pixal3D-Jittor automatically falls back to its built-in native Jittor CUDA implementations (`conv_jittor.py`, `o_voxel_jittor.py`, `naf.py`). You can also override backends explicitly via `SPARSE_CONV_BACKEND=flex_gemm|jittor`, `PIXAL3D_OVOXEL_BACKEND=o_voxel|jittor`, `PIXAL3D_NAF_BACKEND=natten|jittor`, and `ATTN_BACKEND=flash_attn|sdpa`.

---

## Verified Results (1:1 RTX 4090 vs Real PyTorch 2.7.0+cu128)

All benchmarks below were measured on the **same RTX 4090 24 GB GPU** (`CUDA 12.8`, `sm_89`, `assets/images/0_img.png`, `1024_cascade`, `--low_vram`, `2048×2048` PBR GLB, upstream default **`ATTN_BACKEND=flash_attn`** via `flash_attn_jittor` on Jittor vs official `flash_attn 2.7.4` on PyTorch; zero PyTorch and zero CuPy installed in Jittor runs).

### 1:1 Numerical Parity vs Real PyTorch 2.7 (Frozen Identical Inputs)

| Module / Stage | Output Shape | Native `Pixal3D-jittor` vs PyTorch (`rel_L2` / `cos_sim`) | Unmodified Upstream (`JITTOR_TORCH_SHIM=1`) vs PyTorch (`rel_L2` / `cos_sim`) |
| --- | --- | --- | --- |
| **BiRefNet (`img_prep`)** | `[1038, 1038, 3]` | `0.0` / **`1.000000`** (bit-exact) | `0.0` / **`1.000000`** (bit-exact) |
| **DINOv3 Global** | `[1, 5, 1024]` | `7.68e-7` / **`1.000000`** | `8.01e-7` / **`1.000000`** |
| **DINOv3 + NAF (512×512)** | `[1, 32768, 2048]` | `1.50e-5` / **`1.000000`** | `1.50e-5` / **`1.000000`** |
| **SS Flow (1-step BF16 DiT)** | `[1, 8, 16, 16, 16]` | `1.61e-2` / **`0.999870`** | `1.59e-2` / **`0.999874`** |
| **SS Decoder (64³ 3D CNN)** | `[1, 1, 64, 64, 64]` | `1.29e-4` / **`1.000000`** | `1.30e-4` / **`1.000000`** |
| **Shape SLat Flow (512 tok BF16)** | `[512, 32]` | `1.35e-2` / **`0.999909`** | `1.48e-2` / **`0.999891`** |

### 1:1 Steady-State Speed Comparison (Mode A: Upstream 3D CUDA Extensions)

| Metric | Real PyTorch 2.7 (`flash_attn` + `natten 0.21`) | Jittor `master` (`6f741f022`) `Pixal3D-jittor` Native | Jittor + PR [#18594](https://github.com/Jittor/jittor/pull/18594)\* `Pixal3D-jittor` Native | Jittor + PR [#18594](https://github.com/Jittor/jittor/pull/18594)\* Unmodified Upstream (`compat`) |
| --- | ---: | ---: | ---: | ---: |
| **Pipeline Load** | `59.92 s` | `55.41 s` | **`50.98 s`** (`1.18×`) | `67.79–68.25 s` |
| **BiRefNet Rembg** | `0.58 s` | `0.65 s` | `0.66 s` | `0.64 s` |
| **DINOv3 + NAF 512** | `113.8 ms` | `3435.7 ms` | `3402.9 ms`† | **`106.5 ms`** (`1.07×`) |
| **SS Flow (1-step)** | `111.8 ms` | `143.0 ms` | `1435.2 ms`† | **`102.5 ms`** (`1.09×`) |
| **SS Decoder (64³)** | `9.6 ms` | `57.2 ms` | `59.2 ms` | `47.0 ms` (**`9.6 ms`** steady replay) |
| **SLat Flow (512 tok, 1-step)** | `52.8 ms` | `2463.5 ms` | **`49.1 ms`** (`1.08×`) | `88.8 ms` |
| **E2E Run 2 `pipeline.run` (4-stage diff + decode)** | `34.35 s` | `166.45 s` | **`58.75 s`** (`2.83×` vs `master`) | **`33.37–33.43 s`** (`1.03×` vs PT) |
| **Same-Mesh `to_glb` (3.92M verts, 2048 PBR, Run 2)** | `33.90 s` | — | **`33.93 s`** (`1.00×` vs PT) | **`32.42 s`** (`1.05×` vs PT) |

> \* [Jittor/jittor#18594](https://github.com/Jittor/jittor/pull/18594) (`f07f32a76`) is currently **open (unmerged)** and tested locally with `CuMesh` rebuilt using its `-DNDEBUG` fix.
> † Single-warmup microbenchmark numbers in native mode include first-call JIT compilation; in E2E Run 2, native Stage 1 (`SS`, 12 steps) runs in **`2 s`** (matching PyTorch), Stage 2 (`Shape SLat`) in `3 s`, Stage 3 (`HR 1024`) in `15 s`, and Stage 4 (`Texture SLat`) in **`6 s`** (faster than PyTorch's `7 s`).

### Mode A Multi-View Verification (`Jittor/jittor:master >= 6f741f022`)

| Mode | Input | Pipeline | Output GLB | Mesh (Verts / Faces) | PBR Texture |
| --- | --- | --- | --- | --- | --- |
| Single-View (`inference.py`) | `assets/images/0_img.png` | `1024_cascade` | `34 MB` | `679,849` / `973,156` | `2048×2048` RGBA + MR |
| Multi-View (`inference_mv.py`) | `assets/mv_images/example` (4 views) | `1024_cascade` | `32 MB` | `644,994` / `971,437` | `2048×2048` RGBA + MR |

### Mode B: Zero-Build Native Jittor Fallbacks (`conv_jittor + o_voxel_jittor + naf`, verified on `Jittor/jittor:master` `7b664cffd`)

| Mode | Input | Pipeline | Steady-State Diffusion (4 stages) | Output GLB | Mesh (Verts / Faces) | PBR Texture |
| --- | --- | --- | --- | --- | --- | --- |
| Single-View (`inference.py`) | `assets/images/0_img.png` | `1024_cascade` | SS + Shape 512 + HR 1024 + Tex 1024 | `18 MB` | `417,354` / `294,404` | `2048×2048` RGBA + MR |
| Multi-View (`inference_mv.py`) | `assets/mv_images/example` (4 views) | `1024_cascade` | `76s` (`3s` + `19s` + `41s` + `13s`) | `11 MB` | `225,485` / `199,998` | `2048×2048` RGBA + MR |

Additional component checks:
- `FlexGEMM` Triton `SubMConv3d` (FP16) vs brute-force: max diff `1.22e-3`; native `conv_jittor.py` (FP32): max diff `1.19e-7`
- Native CUDA `NAF` (`na2d_cross_scale`, 32→512, 1024 channels): `0.58s` steady-state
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
