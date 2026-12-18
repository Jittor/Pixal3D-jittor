"""
Native Jittor 2.0 CUDA Submanifold 3D Convolution (`conv_jittor`).

Matches FlexGEMM's exact weight layout `(Co, Kw, Kh, Kd, Ci)` and kernel offset
ordering `v = ix * (Kh * Kd) + iy * Kd + iz` so official Pixal3D / TRELLIS.2
checkpoints load directly with zero transposition or external C++ extensions.

Architecture:
  1. Cached per-scale GPU open-addressing hash map + neighbor map `[N, V]` (`int32`,
     `-1` for missing neighbors) built once via `jt.code` CUDA kernels.
  2. Memory-bounded chunked gather -> cuBLAS GEMM (`jt.matmul`) -> scatter-add
     over active kernel offsets, keeping peak scratch VRAM small even at 1024^3/1536^3.
"""

from __future__ import annotations

import math
import jittor as jt
from jittor import nn
from ..basic import SparseTensor
from . import config


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _build_subm_neighbor_map(
    coords: jt.Var,
    spatial_shape,
    kernel_size,
    dilation,
) -> jt.Var:
    """
    Build submanifold conv3d neighbor map `[N, V]` (`int32`, -1 if absent).
    coords: `[N, 4]` int32 (b, x, y, z).
    """
    coords = coords.int32().contiguous()
    N = int(coords.shape[0])
    W, H, D = int(spatial_shape[0]), int(spatial_shape[1]), int(spatial_shape[2])
    Kw, Kh, Kd = int(kernel_size[0]), int(kernel_size[1]), int(kernel_size[2])
    Dw, Dh, Dd = int(dilation[0]), int(dilation[1]), int(dilation[2])
    V = Kw * Kh * Kd
    cap = max(16, _next_pow2(int(max(1, N) * config.HASHMAP_RATIO)))

    # Step 1: Build GPU open-addressing hash map mapping packed (b, x, y, z) -> idx
    hm_keys, hm_vals = jt.code(
        shapes=[(cap,), (cap,)],
        dtypes=["int64", "int32"],
        inputs=[coords],
        cuda_header=r"""
        #include <cstdint>
        __device__ __forceinline__ uint64_t subm_hash64(uint64_t k) {
            k ^= k >> 33;
            k *= 0xff51afd7ed558ccdULL;
            k ^= k >> 33;
            k *= 0xc4ceb9fe1a85ec53ULL;
            k ^= k >> 33;
            return k;
        }
        __global__ void subm_init_hm_kernel(long long* keys, int* vals, int cap) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= cap) return;
            keys[i] = -1LL;
            vals[i] = -1;
        }
        __global__ void subm_insert_hm_kernel(
            const int* __restrict__ coords,
            long long* __restrict__ keys,
            int* __restrict__ vals,
            int N, long long W, long long H, long long D, uint64_t mask
        ) {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= N) return;
            long long b = coords[idx * 4 + 0];
            long long x = coords[idx * 4 + 1];
            long long y = coords[idx * 4 + 2];
            long long z = coords[idx * 4 + 3];
            long long key = ((b * W + x) * H + y) * D + z;
            uint64_t slot = subm_hash64(static_cast<uint64_t>(key)) & mask;
            while (true) {
                unsigned long long prev = atomicCAS(
                    reinterpret_cast<unsigned long long*>(&keys[slot]),
                    static_cast<unsigned long long>(-1LL),
                    static_cast<unsigned long long>(key)
                );
                if (prev == static_cast<unsigned long long>(-1LL) ||
                    prev == static_cast<unsigned long long>(key)) {
                    vals[slot] = idx;
                    return;
                }
                slot = (slot + 1) & mask;
            }
        }
        """,
        cuda_src=f"""
        int cap = {cap};
        int threads = 256;
        subm_init_hm_kernel<<<(cap + threads - 1) / threads, threads>>>(out0_p, out1_p, cap);
        int N = in0_shape0;
        if (N > 0) {{
            uint64_t mask = static_cast<uint64_t>({cap - 1});
            subm_insert_hm_kernel<<<(N + threads - 1) / threads, threads>>>(
                in0_p, out0_p, out1_p, N, {W}LL, {H}LL, {D}LL, mask
            );
        }}
        """,
        cpu_src=f"""
        int cap = {cap};
        for (int i = 0; i < cap; ++i) {{ out0_p[i] = -1LL; out1_p[i] = -1; }}
        int N = in0_shape0;
        int64_t W = {W}LL, H = {H}LL, D = {D}LL;
        uint64_t mask = static_cast<uint64_t>({cap - 1});
        for (int idx = 0; idx < N; ++idx) {{
            int64_t b = in0_p[idx * 4 + 0];
            int64_t x = in0_p[idx * 4 + 1];
            int64_t y = in0_p[idx * 4 + 2];
            int64_t z = in0_p[idx * 4 + 3];
            int64_t key = ((b * W + x) * H + y) * D + z;
            uint64_t k = static_cast<uint64_t>(key);
            k ^= k >> 33; k *= 0xff51afd7ed558ccdULL;
            k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL;
            k ^= k >> 33;
            uint64_t slot = k & mask;
            while (out0_p[slot] != -1LL && out0_p[slot] != key) slot = (slot + 1) & mask;
            out0_p[slot] = key;
            out1_p[slot] = idx;
        }}
        """,
    )

    # Step 2: Lookup all V offsets in parallel
    neighbor_map = jt.code(
        shape=(N, V),
        dtype="int32",
        inputs=[hm_keys, hm_vals, coords],
        cuda_header=r"""
        #include <cstdint>
        __device__ __forceinline__ uint64_t subm_hash64_l(uint64_t k) {
            k ^= k >> 33;
            k *= 0xff51afd7ed558ccdULL;
            k ^= k >> 33;
            k *= 0xc4ceb9fe1a85ec53ULL;
            k ^= k >> 33;
            return k;
        }
        __global__ void subm_lookup_nb_kernel(
            const long long* __restrict__ keys,
            const int* __restrict__ vals,
            const int* __restrict__ coords,
            int* __restrict__ nb,
            int N, long long W, long long H, long long D,
            int Kw, int Kh, int Kd, int Dw, int Dh, int Dd,
            uint64_t mask
        ) {
            int V = Kw * Kh * Kd;
            size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            size_t total = static_cast<size_t>(N) * V;
            if (tid >= total) return;
            int idx = static_cast<int>(tid / V);
            int v = static_cast<int>(tid % V);
            if (v == V / 2) {
                nb[tid] = idx;
                return;
            }
            int KhKd = Kh * Kd;
            int ox = v / KhKd - Kw / 2;
            int oy = (v / Kd) % Kh - Kh / 2;
            int oz = v % Kd - Kd / 2;

            long long b = coords[idx * 4 + 0];
            long long kx = coords[idx * 4 + 1] + static_cast<long long>(ox * Dw);
            long long ky = coords[idx * 4 + 2] + static_cast<long long>(oy * Dh);
            long long kz = coords[idx * 4 + 3] + static_cast<long long>(oz * Dd);
            if (kx < 0 || kx >= W || ky < 0 || ky >= H || kz < 0 || kz >= D) {
                nb[tid] = -1;
                return;
            }
            long long key = ((b * W + kx) * H + ky) * D + kz;
            uint64_t slot = subm_hash64_l(static_cast<uint64_t>(key)) & mask;
            while (true) {
                long long k = keys[slot];
                if (k == key) {
                    nb[tid] = vals[slot];
                    return;
                }
                if (k == -1LL) {
                    nb[tid] = -1;
                    return;
                }
                slot = (slot + 1) & mask;
            }
        }
        """,
        cuda_src=f"""
        int N = in2_shape0;
        size_t total = static_cast<size_t>(N) * {V};
        if (total > 0) {{
            int threads = 256;
            size_t blocks = (total + threads - 1) / threads;
            uint64_t mask = static_cast<uint64_t>({cap - 1});
            subm_lookup_nb_kernel<<<blocks, threads>>>(
                in0_p, in1_p, in2_p, out_p,
                N, {W}LL, {H}LL, {D}LL,
                {Kw}, {Kh}, {Kd}, {Dw}, {Dh}, {Dd}, mask
            );
        }}
        """,
        cpu_src=f"""
        int N = in2_shape0;
        int64_t W = {W}LL, H = {H}LL, D = {D}LL;
        int Kw = {Kw}, Kh = {Kh}, Kd = {Kd}, Dw = {Dw}, Dh = {Dh}, Dd = {Dd};
        int V = Kw * Kh * Kd;
        int KhKd = Kh * Kd;
        uint64_t mask = static_cast<uint64_t>({cap - 1});
        for (int idx = 0; idx < N; ++idx) {{
            int64_t b = in2_p[idx * 4 + 0];
            int64_t x0 = in2_p[idx * 4 + 1];
            int64_t y0 = in2_p[idx * 4 + 2];
            int64_t z0 = in2_p[idx * 4 + 3];
            for (int v = 0; v < V; ++v) {{
                size_t tid = (size_t)idx * V + v;
                if (v == V / 2) {{ out_p[tid] = idx; continue; }}
                int64_t kx = x0 + (v / KhKd - Kw / 2) * Dw;
                int64_t ky = y0 + ((v / Kd) % Kh - Kh / 2) * Dh;
                int64_t kz = z0 + (v % Kd - Kd / 2) * Dd;
                if (kx < 0 || kx >= W || ky < 0 || ky >= H || kz < 0 || kz >= D) {{
                    out_p[tid] = -1;
                    continue;
                }}
                int64_t key = ((b * W + kx) * H + ky) * D + kz;
                uint64_t hk = static_cast<uint64_t>(key);
                hk ^= hk >> 33; hk *= 0xff51afd7ed558ccdULL;
                hk ^= hk >> 33; hk *= 0xc4ceb9fe1a85ec53ULL;
                hk ^= hk >> 33;
                uint64_t slot = hk & mask;
                int32_t res = -1;
                while (true) {{
                    int64_t k = in0_p[slot];
                    if (k == key) {{ res = in1_p[slot]; break; }}
                    if (k == -1LL) break;
                    slot = (slot + 1) & mask;
                }}
                out_p[tid] = res;
            }}
        }}
        """,
    )
    return neighbor_map


def sparse_conv3d_init(
    self,
    in_channels: int,
    out_channels: int,
    kernel_size,
    stride=1,
    dilation=1,
    padding=None,
    bias: bool = True,
    indice_key=None,
):
    assert stride == 1 and padding is None, (
        "Native Jittor sparse_conv3d currently supports submanifold convolution (stride=1, padding=None)"
    )
    self.in_channels = in_channels
    self.out_channels = out_channels
    self.kernel_size = tuple(kernel_size) if isinstance(kernel_size, (list, tuple)) else (kernel_size,) * 3
    self.stride = tuple(stride) if isinstance(stride, (list, tuple)) else (stride,) * 3
    self.dilation = tuple(dilation) if isinstance(dilation, (list, tuple)) else (dilation,) * 3

    # FlexGEMM weight layout: (Co, Kw, Kh, Kd, Ci)
    Kw, Kh, Kd = self.kernel_size
    fan_in = in_channels * Kw * Kh * Kd
    bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
    self.weight = jt.init.uniform((out_channels, Kw, Kh, Kd, in_channels), dtype="float32", low=-bound, high=bound)
    if bias:
        self.bias = jt.init.uniform((out_channels,), dtype="float32", low=-bound, high=bound)
    else:
        self.bias = None


def sparse_conv3d_forward(self, x: SparseTensor) -> SparseTensor:
    Co, Kw, Kh, Kd, Ci = [int(s) for s in self.weight.shape]
    V = Kw * Kh * Kd
    center = V // 2

    neighbor_cache_key = f"SubMConv3d_neighbor_map_{Kw}x{Kh}x{Kd}_dilation{self.dilation}"
    cache = x.get_spatial_cache(neighbor_cache_key)
    if cache is None:
        nb_map = _build_subm_neighbor_map(
            x.coords, x.spatial_shape, self.kernel_size, self.dilation
        )
        # Pre-extract per-offset (out_idx, in_idx) pairs for fast reuse across all blocks at this scale!
        nb_map.sync()
        pairs = []
        for v in range(V):
            if v == center:
                pairs.append(None)
                continue
            nb_v = nb_map[:, v]
            out_idx = jt.nonzero(nb_v >= 0).squeeze(-1).int32()
            in_idx = nb_v[out_idx].int32()
            pairs.append((out_idx, in_idx))
        cache = pairs
        x.register_spatial_cache(neighbor_cache_key, cache)
    else:
        pairs = cache

    feats = x.feats
    w = self.weight.cast(feats.dtype)
    # Reshape weight to [V, Ci, Co] for fast cuBLAS matmul: feats[in_idx] @ w_v
    w_vci = w.reshape(Co, V, Ci).permute(1, 2, 0).contiguous()  # [V, Ci, Co]
    N = int(feats.shape[0])

    # Center offset (v == center): direct dense GEMM
    out = nn.matmul(feats, w_vci[center])
    if self.bias is not None:
        out = out + self.bias.cast(feats.dtype).unsqueeze(0)

    # Accumulate non-center active neighbor offsets in fp16/bf16/fp32
    # Process in chunks if an offset has huge M * max(Ci, Co) to bound peak VRAM
    max_elems = 48 * 1024 * 1024  # ~96 MB in fp16
    max_chunk = max(4096, max_elems // max(1, max(Ci, Co)))

    for v in range(V):
        if v == center:
            continue
        out_idx, in_idx = pairs[v]
        M = int(out_idx.shape[0])
        if M == 0:
            continue
        wv = w_vci[v]
        if M <= max_chunk:
            contrib = nn.matmul(feats[in_idx], wv)
            out[out_idx] = out[out_idx] + contrib
            if M * max(Ci, Co) > 4 * 1024 * 1024 and (v & 3) == 3:
                out.sync()
        else:
            for start in range(0, M, max_chunk):
                end = min(M, start + max_chunk)
                oi = out_idx[start:end]
                ii = in_idx[start:end]
                contrib = nn.matmul(feats[ii], wv)
                out[oi] = out[oi] + contrib
                out.sync()

    return x.replace(out)


def sparse_inverse_conv3d_init(self, *args, **kwargs):
    raise NotImplementedError("SparseInverseConv3d is not implemented in conv_jittor")


def sparse_inverse_conv3d_forward(self, x: SparseTensor) -> SparseTensor:
    raise NotImplementedError("SparseInverseConv3d is not implemented in conv_jittor")
