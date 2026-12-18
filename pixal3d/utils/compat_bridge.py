"""
Isolated boundary bridge for third-party libraries (e.g., HuggingFace transformers,
MoGe) that require a PyTorch API surface.

All Pixal3D models, sparse ops, attention, sampling, and post-processing run on
native Jittor 2.0 (`jittor` / `jt.nn` / `jt.Var`). This helper activates
`jittor.compat` ONLY at the boundary where external libraries are imported.
"""

from __future__ import annotations

import os
import numpy as np
import jittor as jt

_COMPAT_ACTIVATED = False


def _pair(x):
    if isinstance(x, (tuple, list)):
        return int(x[0]), int(x[1])
    return int(x), int(x)


def _deform_conv2d_jittor(
    input,
    offset,
    weight,
    bias=None,
    stride=(1, 1),
    padding=(0, 0),
    dilation=(1, 1),
    mask=None,
):
    """Native Jittor 2.0 CUDA/CPU implementation of `torchvision.ops.deform_conv2d`."""
    x = to_jittor(input).float32().contiguous()
    off = to_jittor(offset).float32().contiguous()
    w = to_jittor(weight).float32().contiguous()
    orig_dtype = input.dtype

    N, C_in, H_in, W_in = [int(s) for s in x.shape]
    C_out, C_in_g, kH, kW = [int(s) for s in w.shape]
    H_out, W_out = int(off.shape[2]), int(off.shape[3])
    stride_h, stride_w = _pair(stride)
    pad_h, pad_w = _pair(padding)
    dil_h, dil_w = _pair(dilation)
    groups = C_in // C_in_g
    n_offset_grps = int(off.shape[1]) // (2 * kH * kW)

    use_mask = 1 if mask is not None else 0
    if mask is not None:
        m = to_jittor(mask).float32().contiguous()
    else:
        m = jt.ones((1,), dtype="float32")

    col = jt.code(
        shape=(N, C_in, kH, kW, H_out, W_out),
        dtype="float32",
        inputs=[x, off, m],
        cuda_header=r"""
        #include <cmath>
        __device__ __forceinline__ float dcn_bilinear(
            const float* __restrict__ im, int H, int W, float y, float x
        ) {
            if (y <= -1.0f || y >= static_cast<float>(H) || x <= -1.0f || x >= static_cast<float>(W)) {
                return 0.0f;
            }
            int y_low = static_cast<int>(floorf(y));
            int x_low = static_cast<int>(floorf(x));
            int y_high = y_low + 1;
            int x_high = x_low + 1;
            float ly = y - static_cast<float>(y_low);
            float lx = x - static_cast<float>(x_low);
            float hy = 1.0f - ly;
            float hx = 1.0f - lx;
            float v1 = (y_low >= 0 && x_low >= 0) ? im[y_low * W + x_low] : 0.0f;
            float v2 = (y_low >= 0 && x_high < W) ? im[y_low * W + x_high] : 0.0f;
            float v3 = (y_high < H && x_low >= 0) ? im[y_high * W + x_low] : 0.0f;
            float v4 = (y_high < H && x_high < W) ? im[y_high * W + x_high] : 0.0f;
            return hy * hx * v1 + hy * lx * v2 + ly * hx * v3 + ly * lx * v4;
        }
        __global__ void deform_im2col_kernel(
            const float* __restrict__ inp,
            const float* __restrict__ off,
            const float* __restrict__ msk,
            float* __restrict__ col,
            int N, int C_in, int H_in, int W_in,
            int kH, int kW, int H_out, int W_out,
            int pad_h, int pad_w, int stride_h, int stride_w,
            int dil_h, int dil_w, int n_offset_grps, int use_mask
        ) {
            size_t total = static_cast<size_t>(N) * C_in * kH * kW * H_out * W_out;
            size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= total) return;
            size_t tmp = idx;
            int ow = static_cast<int>(tmp % W_out); tmp /= W_out;
            int oh = static_cast<int>(tmp % H_out); tmp /= H_out;
            int j = static_cast<int>(tmp % kW); tmp /= kW;
            int i = static_cast<int>(tmp % kH); tmp /= kH;
            int c = static_cast<int>(tmp % C_in); tmp /= C_in;
            int n = static_cast<int>(tmp);

            int off_grp = (c * n_offset_grps) / C_in;
            int off_idx = (off_grp * kH + i) * kW + j;
            size_t hw_out = static_cast<size_t>(H_out) * W_out;
            size_t off_base = (static_cast<size_t>(n) * (2 * n_offset_grps * kH * kW) + 2 * off_idx) * hw_out
                              + static_cast<size_t>(oh) * W_out + ow;
            float dy = off[off_base];
            float dx = off[off_base + hw_out];
            float y = static_cast<float>(oh * stride_h - pad_h + i * dil_h) + dy;
            float x = static_cast<float>(ow * stride_w - pad_w + j * dil_w) + dx;

            const float* im_ptr = inp + (static_cast<size_t>(n) * C_in + c) * H_in * W_in;
            float val = dcn_bilinear(im_ptr, H_in, W_in, y, x);
            if (use_mask) {
                size_t m_idx = (static_cast<size_t>(n) * (n_offset_grps * kH * kW) + off_idx) * hw_out
                               + static_cast<size_t>(oh) * W_out + ow;
                val *= msk[m_idx];
            }
            col[idx] = val;
        }
        """,
        cuda_src=f"""
        size_t total = (size_t){N} * {C_in} * {kH} * {kW} * {H_out} * {W_out};
        if (total > 0) {{
            int threads = 256;
            size_t blocks = (total + threads - 1) / threads;
            deform_im2col_kernel<<<blocks, threads>>>(
                in0_p, in1_p, in2_p, out_p,
                {N}, {C_in}, {H_in}, {W_in},
                {kH}, {kW}, {H_out}, {W_out},
                {pad_h}, {pad_w}, {stride_h}, {stride_w},
                {dil_h}, {dil_w}, {n_offset_grps}, {use_mask}
            );
        }}
        """,
        cpu_src=f"""
        int N={N}, C_in={C_in}, H_in={H_in}, W_in={W_in};
        int kH={kH}, kW={kW}, H_out={H_out}, W_out={W_out};
        int pad_h={pad_h}, pad_w={pad_w}, stride_h={stride_h}, stride_w={stride_w};
        int dil_h={dil_h}, dil_w={dil_w}, n_offset_grps={n_offset_grps}, use_mask={use_mask};
        size_t hw_out = (size_t)H_out * W_out;
        auto bilin = [&](const float* im, float y, float x) -> float {{
            if (y <= -1.0f || y >= H_in || x <= -1.0f || x >= W_in) return 0.0f;
            int y0 = (int)floorf(y), x0 = (int)floorf(x);
            int y1 = y0 + 1, x1 = x0 + 1;
            float ly = y - y0, lx = x - x0, hy = 1.0f - ly, hx = 1.0f - lx;
            float v1 = (y0 >= 0 && x0 >= 0) ? im[y0 * W_in + x0] : 0.0f;
            float v2 = (y0 >= 0 && x1 < W_in) ? im[y0 * W_in + x1] : 0.0f;
            float v3 = (y1 < H_in && x0 >= 0) ? im[y1 * W_in + x0] : 0.0f;
            float v4 = (y1 < H_in && x1 < W_in) ? im[y1 * W_in + x1] : 0.0f;
            return hy * hx * v1 + hy * lx * v2 + ly * hx * v3 + ly * lx * v4;
        }};
        size_t idx = 0;
        for (int n = 0; n < N; ++n)
        for (int c = 0; c < C_in; ++c) {{
            const float* im_ptr = in0_p + ((size_t)n * C_in + c) * H_in * W_in;
            int off_grp = (c * n_offset_grps) / C_in;
            for (int i = 0; i < kH; ++i)
            for (int j = 0; j < kW; ++j) {{
                int off_idx = (off_grp * kH + i) * kW + j;
                size_t off_ch = ((size_t)n * (2 * n_offset_grps * kH * kW) + 2 * off_idx) * hw_out;
                size_t m_ch = ((size_t)n * (n_offset_grps * kH * kW) + off_idx) * hw_out;
                for (int oh = 0; oh < H_out; ++oh)
                for (int ow = 0; ow < W_out; ++ow) {{
                    size_t p = (size_t)oh * W_out + ow;
                    float y = (float)(oh * stride_h - pad_h + i * dil_h) + in1_p[off_ch + p];
                    float x = (float)(ow * stride_w - pad_w + j * dil_w) + in1_p[off_ch + hw_out + p];
                    float val = bilin(im_ptr, y, x);
                    if (use_mask) val *= in2_p[m_ch + p];
                    out_p[idx++] = val;
                }}
            }}
        }}
        """,
    )

    if groups == 1:
        col_2d = col.reshape(N, C_in * kH * kW, H_out * W_out)
        w_2d = w.reshape(C_out, C_in * kH * kW).unsqueeze(0)
        out = jt.matmul(w_2d, col_2d).reshape(N, C_out, H_out, W_out)
    else:
        col_g = col.reshape(N, groups, C_in_g * kH * kW, H_out * W_out)
        w_g = w.reshape(groups, C_out // groups, C_in_g * kH * kW).unsqueeze(0)
        out = jt.matmul(w_g, col_g).reshape(N, C_out, H_out, W_out)

    if bias is not None:
        out = out + to_jittor(bias).float32().reshape(1, C_out, 1, 1)

    return to_compat_tensor(out).to(orig_dtype)


def _install_torchvision_deform_conv2d():
    """Install native Jittor `deform_conv2d` on `torchvision.ops` if missing/stubbed."""
    try:
        import torchvision
        import torchvision.ops as tv_ops
        if not callable(getattr(tv_ops, "deform_conv2d", None)):
            tv_ops.deform_conv2d = _deform_conv2d_jittor
    except Exception:
        pass


def _install_cupy_free_inverse(torch_mod):
    """Fallback for `torch.inverse` / `torch.linalg.inv` on older Jittor builds without CuPy.

    Always calls Jittor's native `torch.inverse` (cuBLAS/cuSOLVER on Jittor 2.0 PR #18591+)
    first, and only falls back to host `np.linalg.inv` if an older build raises a CuPy error.
    """
    if os.environ.get("PIXAL3D_DISABLE_COMPAT_WORKAROUNDS", "0") == "1":
        return

    orig_inverse = getattr(torch_mod, "inverse", None)
    if orig_inverse is None:
        return

    def _safe_inv(x):
        try:
            return orig_inverse(x)
        except RuntimeError as exc:
            if "CuPy" not in str(exc):
                raise
            arr = to_jittor(x).float32().numpy()
            inv_arr = np.ascontiguousarray(np.linalg.inv(arr), dtype=np.float32)
            return torch_mod.as_tensor(inv_arr, device=x.device, dtype=x.dtype)

    torch_mod.inverse = _safe_inv
    if hasattr(torch_mod, "linalg") and hasattr(torch_mod.linalg, "inv"):
        torch_mod.linalg.inv = _safe_inv


def ensure_torch_compat():
    """Lazily activate Jittor 2.0's torch-compat shim for external libraries."""
    global _COMPAT_ACTIVATED
    if not _COMPAT_ACTIVATED:
        os.environ.setdefault("JITTOR_TORCH_SHIM", "1")
        import jittor.compat.shim.runtime as compat_runtime
        compat_runtime.activate(strict=False, verbose=False)
        _install_torchvision_deform_conv2d()
        import torch as _torch_mod
        _install_cupy_free_inverse(_torch_mod)
        _COMPAT_ACTIVATED = True
    import torch
    return torch


def to_jittor(x, dtype=None) -> jt.Var:
    """Zero-copy conversion from a compat tensor or array-like to a native jt.Var."""
    if type(x) is jt.Var:
        var = x
    elif isinstance(x, jt.Var):
        var = jt.Var(x)
    else:
        var = jt.array(x)
    if dtype is not None:
        var = var.cast(dtype)
    return var


def to_compat_tensor(x: jt.Var):
    """Wrap a native jt.Var as a torch.Tensor (subclass of jt.Var) for external libraries."""
    torch = ensure_torch_compat()
    return torch.as_tensor(x)
