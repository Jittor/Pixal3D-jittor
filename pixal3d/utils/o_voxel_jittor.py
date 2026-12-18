"""
Native Jittor 2.0 CUDA implementation of O-Voxel mesh extraction, sparse 3D
trilinear attribute sampling, UV rasterization, and PBR GLB export.

Replaces PyTorch-only C++ extensions (`o_voxel._C`, `flex_gemm.ops.grid_sample`,
`nvdiffrast`, `cumesh`) with pure native Jittor CUDA kernels (`jt.code`) +
standard Python geometry tools (`xatlas`, `fast_simplification`, `trimesh`, `cv2`).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Union

import cv2
import numpy as np
import jittor as jt
from PIL import Image
from tqdm import tqdm
import trimesh
import trimesh.visual


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def build_voxel_hashmap_3d(
    coords: jt.Var,
    grid_size: Tuple[int, int, int],
    ratio: float = 2.0,
) -> Tuple[jt.Var, jt.Var]:
    """
    Build a GPU open-addressing hash map mapping packed 3D voxel coordinates
    (x, y, z) -> voxel index i in [0, N).
    Uses int64 keys with -1 sentinel for empty slots.
    """
    coords = coords.int32().contiguous()
    N = int(coords.shape[0])
    cap = max(16, _next_pow2(int(max(1, N) * ratio)))
    gx, gy, gz = int(grid_size[0]), int(grid_size[1]), int(grid_size[2])

    out_keys, out_vals = jt.code(
        shapes=[(cap,), (cap,)],
        dtypes=["int64", "int32"],
        inputs=[coords],
        cuda_header=r"""
        #include <cstdint>
        __device__ __forceinline__ uint64_t voxel_hash64(uint64_t k) {
            k ^= k >> 33;
            k *= 0xff51afd7ed558ccdULL;
            k ^= k >> 33;
            k *= 0xc4ceb9fe1a85ec53ULL;
            k ^= k >> 33;
            return k;
        }
        __global__ void init_voxel_hm_kernel(long long* keys, int* vals, int cap) {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= cap) return;
            keys[idx] = -1LL;
            vals[idx] = -1;
        }
        __global__ void build_voxel_hm_kernel(
            const int* __restrict__ coords,
            long long* __restrict__ keys,
            int* __restrict__ vals,
            int N, long long gy, long long gz, uint64_t mask
        ) {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= N) return;
            long long x = coords[idx * 3 + 0];
            long long y = coords[idx * 3 + 1];
            long long z = coords[idx * 3 + 2];
            long long key = (x * gy + y) * gz + z;
            uint64_t slot = voxel_hash64(static_cast<uint64_t>(key)) & mask;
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
        init_voxel_hm_kernel<<<(cap + threads - 1) / threads, threads>>>(out0_p, out1_p, cap);
        int N = in0_shape0;
        if (N > 0) {{
            int blocks = (N + threads - 1) / threads;
            uint64_t mask = static_cast<uint64_t>({cap - 1});
            build_voxel_hm_kernel<<<blocks, threads>>>(
                in0_p, out0_p, out1_p, N, {gy}LL, {gz}LL, mask
            );
        }}
        """,
        cpu_src=f"""
        int cap = {cap};
        for (int i = 0; i < cap; ++i) {{ out0_p[i] = -1LL; out1_p[i] = -1; }}
        int N = in0_shape0;
        int64_t gy = {gy}LL, gz = {gz}LL;
        uint64_t mask = static_cast<uint64_t>({cap - 1});
        for (int idx = 0; idx < N; ++idx) {{
            int64_t x = in0_p[idx * 3 + 0];
            int64_t y = in0_p[idx * 3 + 1];
            int64_t z = in0_p[idx * 3 + 2];
            int64_t key = (x * gy + y) * gz + z;
            uint64_t k = static_cast<uint64_t>(key);
            k ^= k >> 33; k *= 0xff51afd7ed558ccdULL;
            k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL;
            k ^= k >> 33;
            uint64_t slot = k & mask;
            while (out0_p[slot] != -1LL && out0_p[slot] != key) {{
                slot = (slot + 1) & mask;
            }}
            out0_p[slot] = key;
            out1_p[slot] = idx;
        }}
        """,
    )
    return out_keys, out_vals


def lookup_voxel_hashmap_3d(
    keys: jt.Var,
    vals: jt.Var,
    query_coords: jt.Var,
    grid_size: Tuple[int, int, int],
) -> jt.Var:
    """Look up query 3D coordinates (M, 3) in the GPU hash map. Returns int32 [M] (-1 if absent)."""
    query_coords = query_coords.int32().contiguous()
    M = int(query_coords.shape[0])
    cap = int(keys.shape[0])
    gx, gy, gz = int(grid_size[0]), int(grid_size[1]), int(grid_size[2])

    return jt.code(
        shape=(M,),
        dtype="int32",
        inputs=[keys, vals, query_coords],
        cuda_header=r"""
        #include <cstdint>
        __device__ __forceinline__ uint64_t voxel_hash64_l(uint64_t k) {
            k ^= k >> 33;
            k *= 0xff51afd7ed558ccdULL;
            k ^= k >> 33;
            k *= 0xc4ceb9fe1a85ec53ULL;
            k ^= k >> 33;
            return k;
        }
        __global__ void lookup_voxel_hm_kernel(
            const long long* __restrict__ keys,
            const int* __restrict__ vals,
            const int* __restrict__ qcoords,
            int* __restrict__ out,
            int M, long long gx, long long gy, long long gz, uint64_t mask
        ) {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= M) return;
            long long x = qcoords[idx * 3 + 0];
            long long y = qcoords[idx * 3 + 1];
            long long z = qcoords[idx * 3 + 2];
            if (x < 0 || x >= gx || y < 0 || y >= gy || z < 0 || z >= gz) {
                out[idx] = -1;
                return;
            }
            long long key = (x * gy + y) * gz + z;
            uint64_t slot = voxel_hash64_l(static_cast<uint64_t>(key)) & mask;
            while (true) {
                long long k = keys[slot];
                if (k == key) {
                    out[idx] = vals[slot];
                    return;
                }
                if (k == -1LL) {
                    out[idx] = -1;
                    return;
                }
                slot = (slot + 1) & mask;
            }
        }
        """,
        cuda_src=f"""
        int M = in2_shape0;
        if (M > 0) {{
            int threads = 256;
            int blocks = (M + threads - 1) / threads;
            uint64_t mask = static_cast<uint64_t>({cap - 1});
            lookup_voxel_hm_kernel<<<blocks, threads>>>(
                in0_p, in1_p, in2_p, out_p, M, {gx}LL, {gy}LL, {gz}LL, mask
            );
        }}
        """,
        cpu_src=f"""
        int M = in2_shape0;
        int64_t gx = {gx}LL, gy = {gy}LL, gz = {gz}LL;
        uint64_t mask = static_cast<uint64_t>({cap - 1});
        for (int idx = 0; idx < M; ++idx) {{
            int64_t x = in2_p[idx * 3 + 0];
            int64_t y = in2_p[idx * 3 + 1];
            int64_t z = in2_p[idx * 3 + 2];
            if (x < 0 || x >= gx || y < 0 || y >= gy || z < 0 || z >= gz) {{
                out_p[idx] = -1;
                continue;
            }}
            int64_t key = (x * gy + y) * gz + z;
            uint64_t hk = static_cast<uint64_t>(key);
            hk ^= hk >> 33; hk *= 0xff51afd7ed558ccdULL;
            hk ^= hk >> 33; hk *= 0xc4ceb9fe1a85ec53ULL;
            hk ^= hk >> 33;
            uint64_t slot = hk & mask;
            int32_t res = -1;
            while (true) {{
                int64_t k = in0_p[slot];
                if (k == key) {{ res = in1_p[slot]; break; }}
                if (k == -1LL) {{ break; }}
                slot = (slot + 1) & mask;
            }}
            out_p[idx] = res;
        }}
        """,
    )


def _normalize_aabb_and_grid(aabb, voxel_size=None, grid_size=None):
    aabb_np = np.asarray(aabb.numpy() if isinstance(aabb, jt.Var) else aabb, dtype=np.float32)
    assert aabb_np.shape == (2, 3), f"Expected aabb shape (2, 3), got {aabb_np.shape}"
    if voxel_size is not None:
        if isinstance(voxel_size, (int, float)):
            vs_np = np.array([voxel_size, voxel_size, voxel_size], dtype=np.float32)
        else:
            vs_np = np.asarray(voxel_size.numpy() if isinstance(voxel_size, jt.Var) else voxel_size, dtype=np.float32)
        gs_np = np.round((aabb_np[1] - aabb_np[0]) / vs_np).astype(np.int32)
    else:
        assert grid_size is not None, "Either voxel_size or grid_size must be provided"
        if isinstance(grid_size, int):
            gs_np = np.array([grid_size, grid_size, grid_size], dtype=np.int32)
        else:
            gs_np = np.asarray(grid_size.numpy() if isinstance(grid_size, jt.Var) else grid_size, dtype=np.int32)
        vs_np = (aabb_np[1] - aabb_np[0]) / gs_np.astype(np.float32)
    return aabb_np, vs_np, gs_np


def flexible_dual_grid_to_mesh(
    coords: jt.Var,
    dual_vertices: jt.Var,
    intersected_flag: jt.Var,
    split_weight: Optional[jt.Var],
    aabb,
    voxel_size=None,
    grid_size=None,
    train: bool = False,
) -> Tuple[jt.Var, jt.Var]:
    """
    Extract triangle mesh from flexible dual grid sparse voxels using native Jittor CUDA.
    Exact functional match to `o_voxel.convert.flexible_dual_grid_to_mesh`.
    """
    aabb_np, vs_np, gs_np = _normalize_aabb_and_grid(aabb, voxel_size, grid_size)
    aabb_jt = jt.array(aabb_np)
    vs_jt = jt.array(vs_np)
    gs_tuple = (int(gs_np[0]), int(gs_np[1]), int(gs_np[2]))

    coords = coords.int32()
    dual_vertices = dual_vertices.float32()
    N = int(dual_vertices.shape[0])

    # Build GPU hashmap for active voxels
    hm_keys, hm_vals = build_voxel_hashmap_3d(coords, gs_tuple, ratio=2.0)

    # Edge neighbor voxel offsets: (1, 3, 4, 3)
    edge_offsets = jt.array([
        [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],  # x-axis
        [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],  # y-axis
        [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],  # z-axis
    ], dtype="int32").unsqueeze(0)

    edge_neighbor_voxel = coords.reshape(N, 1, 1, 3) + edge_offsets  # (N, 3, 4, 3)
    mask_flat = intersected_flag.bool().reshape(-1)
    edge_flat = edge_neighbor_voxel.reshape(-1, 4, 3)
    active_edge_idx = jt.nonzero(mask_flat).squeeze(-1)
    M = int(active_edge_idx.shape[0])

    mesh_vertices = (coords.float32() + dual_vertices) * vs_jt.reshape(1, 3) + aabb_jt[0].reshape(1, 3)
    if M == 0:
        return mesh_vertices, jt.zeros((0, 3), dtype="int32")

    connected_voxel = edge_flat[active_edge_idx]  # (M, 4, 3)
    connected_indices = lookup_voxel_hashmap_3d(
        hm_keys, hm_vals, connected_voxel.reshape(-1, 3), gs_tuple
    ).reshape(M, 4)

    valid_mask = (connected_indices >= 0).all(dim=1)
    valid_quad_idx = jt.nonzero(valid_mask).squeeze(-1)
    L = int(valid_quad_idx.shape[0])
    if L == 0:
        return mesh_vertices, jt.zeros((0, 3), dtype="int32")

    quad_indices = connected_indices[valid_quad_idx].int32()  # (L, 4)

    quad_split_1 = jt.array([0, 1, 2, 0, 2, 3], dtype="int32")
    quad_split_2 = jt.array([0, 1, 3, 3, 1, 2], dtype="int32")

    if not train:
        if split_weight is None:
            t0 = quad_indices[:, quad_split_1]
            v0 = mesh_vertices[t0[:, 0]]
            v1 = mesh_vertices[t0[:, 1]]
            v2 = mesh_vertices[t0[:, 2]]
            v3 = mesh_vertices[t0[:, 5]]
            n0 = jt.cross(v1 - v0, v2 - v0, dim=1)
            n1 = jt.cross(v2 - v0, v3 - v0, dim=1)
            align0 = (n0 * n1).sum(dim=1, keepdims=True).abs()

            t1 = quad_indices[:, quad_split_2]
            u0 = mesh_vertices[t1[:, 0]]
            u1 = mesh_vertices[t1[:, 1]]
            u3 = mesh_vertices[t1[:, 2]]
            u2 = mesh_vertices[t1[:, 5]]
            m0 = jt.cross(u1 - u0, u3 - u0, dim=1)
            m1 = jt.cross(u1 - u3, u2 - u3, dim=1)
            align1 = (m0 * m1).sum(dim=1, keepdims=True).abs()

            mesh_triangles = jt.where(align0 > align1, t0, t1).reshape(-1, 3)
        else:
            sw = split_weight.float32().reshape(-1)
            sw_q = sw[quad_indices]  # (L, 4)
            sw_02 = (sw_q[:, 0] * sw_q[:, 2]).unsqueeze(1)
            sw_13 = (sw_q[:, 1] * sw_q[:, 3]).unsqueeze(1)
            mesh_triangles = jt.where(
                sw_02 > sw_13,
                quad_indices[:, quad_split_1],
                quad_indices[:, quad_split_2],
            ).reshape(-1, 3)
    else:
        assert split_weight is not None, "split_weight must be provided in training mode"
        quad_vs = mesh_vertices[quad_indices]
        mean_v02 = (quad_vs[:, 0] + quad_vs[:, 2]) * 0.5
        mean_v13 = (quad_vs[:, 1] + quad_vs[:, 3]) * 0.5
        sw = split_weight.float32().reshape(-1)[quad_indices]
        sw_02 = (sw[:, 0] * sw[:, 2]).unsqueeze(1)
        sw_13 = (sw[:, 1] * sw[:, 3]).unsqueeze(1)
        mid_vertices = (sw_02 * mean_v02 + sw_13 * mean_v13) / (sw_02 + sw_13 + 1e-8)
        mesh_vertices = jt.concat([mesh_vertices, mid_vertices], dim=0)
        quad_indices = jt.concat([quad_indices, jt.arange(N, N + L, dtype="int32").unsqueeze(1)], dim=1)
        quad_split_train = jt.array([0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4], dtype="int32")
        mesh_triangles = quad_indices[:, quad_split_train].reshape(-1, 3)

    return mesh_vertices, mesh_triangles


def grid_sample_3d(
    feats: jt.Var,
    coords: jt.Var,
    shape,
    grid: jt.Var,
    mode: str = "trilinear",
) -> jt.Var:
    """
    Native Jittor CUDA sparse 3D trilinear / nearest attribute sampling.

    Args:
        feats:  [L, C] float features on active voxels.
        coords: [L, 4] (batch, x, y, z) or [L, 3] (x, y, z) int32 coordinates.
        shape:  (B, C, Gx, Gy, Gz) spatial shape.
        grid:   [B, M, 3] float32 query coordinates in voxel-index units [0, G].
        mode:   'trilinear' or 'nearest'.

    Returns:
        [B, M, C] sampled float32 features.
    """
    feats = feats.float32().contiguous()
    if coords.shape[-1] == 4:
        coords_xyz = coords[:, 1:].int32().contiguous()
    else:
        coords_xyz = coords.int32().contiguous()

    gx, gy, gz = int(shape[-3]), int(shape[-2]), int(shape[-1])
    hm_keys, hm_vals = build_voxel_hashmap_3d(coords_xyz, (gx, gy, gz), ratio=2.0)

    grid = grid.float32().contiguous()
    B, M, _ = grid.shape
    C = int(feats.shape[1])
    cap = int(hm_keys.shape[0])
    is_trilinear = 1 if mode == "trilinear" else 0

    out = jt.code(
        shape=(B, M, C),
        dtype="float32",
        inputs=[hm_keys, hm_vals, feats, grid],
        cuda_header=r"""
        #include <cstdint>
        #include <cmath>
        __device__ __forceinline__ uint64_t voxel_hash64_gs(uint64_t k) {
            k ^= k >> 33;
            k *= 0xff51afd7ed558ccdULL;
            k ^= k >> 33;
            k *= 0xc4ceb9fe1a85ec53ULL;
            k ^= k >> 33;
            return k;
        }
        __device__ __forceinline__ int hm_lookup_gs(
            const long long* __restrict__ keys,
            const int* __restrict__ vals,
            long long x, long long y, long long z,
            long long gx, long long gy, long long gz,
            uint64_t mask
        ) {
            if (x < 0 || x >= gx || y < 0 || y >= gy || z < 0 || z >= gz) return -1;
            long long key = (x * gy + y) * gz + z;
            uint64_t slot = voxel_hash64_gs(static_cast<uint64_t>(key)) & mask;
            while (true) {
                long long k = keys[slot];
                if (k == key) return vals[slot];
                if (k == -1LL) return -1;
                slot = (slot + 1) & mask;
            }
        }
        __global__ void sparse_grid_sample_3d_kernel(
            const long long* __restrict__ keys,
            const int* __restrict__ vals,
            const float* __restrict__ feats,
            const float* __restrict__ grid,
            float* __restrict__ out,
            int total_q, int C,
            long long gx, long long gy, long long gz,
            uint64_t mask, int is_trilinear
        ) {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= total_q) return;

            float px = grid[idx * 3 + 0] - 0.5f;
            float py = grid[idx * 3 + 1] - 0.5f;
            float pz = grid[idx * 3 + 2] - 0.5f;

            float* dst = out + static_cast<size_t>(idx) * C;
            if (!is_trilinear) {
                int64_t ix = static_cast<int64_t>(llroundf(px));
                int64_t iy = static_cast<int64_t>(llroundf(py));
                int64_t iz = static_cast<int64_t>(llroundf(pz));
                int32_t vid = hm_lookup_gs(keys, vals, ix, iy, iz, gx, gy, gz, mask);
                if (vid >= 0) {
                    const float* src = feats + static_cast<size_t>(vid) * C;
                    for (int c = 0; c < C; ++c) dst[c] = src[c];
                } else {
                    for (int c = 0; c < C; ++c) dst[c] = 0.0f;
                }
                return;
            }

            int64_t x0 = static_cast<int64_t>(floorf(px));
            int64_t y0 = static_cast<int64_t>(floorf(py));
            int64_t z0 = static_cast<int64_t>(floorf(pz));
            float fx = px - static_cast<float>(x0);
            float fy = py - static_cast<float>(y0);
            float fz = pz - static_cast<float>(z0);

            int32_t vids[8];
            float ws[8];
            float w_sum = 0.0f;
            int cnt = 0;
            for (int dx = 0; dx <= 1; ++dx) {
                float wx = dx ? fx : (1.0f - fx);
                for (int dy = 0; dy <= 1; ++dy) {
                    float wxy = wx * (dy ? fy : (1.0f - fy));
                    for (int dz = 0; dz <= 1; ++dz) {
                        float w = wxy * (dz ? fz : (1.0f - fz));
                        int32_t vid = hm_lookup_gs(keys, vals, x0 + dx, y0 + dy, z0 + dz, gx, gy, gz, mask);
                        if (vid >= 0) {
                            vids[cnt] = vid;
                            ws[cnt] = w;
                            w_sum += w;
                            cnt++;
                        }
                    }
                }
            }

            // Fallback: search radius-2 neighborhood if simplified mesh drifted slightly off active shell
            if (cnt == 0) {
                int64_t cx = static_cast<int64_t>(llroundf(px));
                int64_t cy = static_cast<int64_t>(llroundf(py));
                int64_t cz = static_cast<int64_t>(llroundf(pz));
                float best_d2 = 1e30f;
                int32_t best_vid = -1;
                for (int dx = -2; dx <= 2; ++dx) {
                    for (int dy = -2; dy <= 2; ++dy) {
                        for (int dz = -2; dz <= 2; ++dz) {
                            int32_t vid = hm_lookup_gs(keys, vals, cx + dx, cy + dy, cz + dz, gx, gy, gz, mask);
                            if (vid >= 0) {
                                float ddx = (cx + dx) - px;
                                float ddy = (cy + dy) - py;
                                float ddz = (cz + dz) - pz;
                                float d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                                if (d2 < best_d2) {
                                    best_d2 = d2;
                                    best_vid = vid;
                                }
                            }
                        }
                    }
                }
                if (best_vid >= 0) {
                    const float* src = feats + static_cast<size_t>(best_vid) * C;
                    for (int c = 0; c < C; ++c) dst[c] = src[c];
                } else {
                    for (int c = 0; c < C; ++c) dst[c] = 0.0f;
                }
                return;
            }

            float inv_w = (w_sum > 1e-8f) ? (1.0f / w_sum) : (1.0f / static_cast<float>(cnt));
            bool use_uniform = (w_sum <= 1e-8f);
            for (int c = 0; c < C; ++c) {
                float acc = 0.0f;
                for (int k = 0; k < cnt; ++k) {
                    float wk = use_uniform ? inv_w : (ws[k] * inv_w);
                    acc += wk * feats[static_cast<size_t>(vids[k]) * C + c];
                }
                dst[c] = acc;
            }
        }
        """,
        cuda_src=f"""
        int total_q = in3_shape0 * in3_shape1;
        if (total_q > 0) {{
            int threads = 256;
            int blocks = (total_q + threads - 1) / threads;
            uint64_t mask = static_cast<uint64_t>({cap - 1});
            sparse_grid_sample_3d_kernel<<<blocks, threads>>>(
                in0_p, in1_p, in2_p, in3_p, out_p,
                total_q, {C}, {gx}LL, {gy}LL, {gz}LL, mask, {is_trilinear}
            );
        }}
        """,
        cpu_src=f"""
        int total_q = in3_shape0 * in3_shape1;
        int C = {C};
        int64_t gx = {gx}LL, gy = {gy}LL, gz = {gz}LL;
        uint64_t mask = static_cast<uint64_t>({cap - 1});
        auto hm_lookup = [&](int64_t x, int64_t y, int64_t z) -> int32_t {{
            if (x < 0 || x >= gx || y < 0 || y >= gy || z < 0 || z >= gz) return -1;
            int64_t key = (x * gy + y) * gz + z;
            uint64_t hk = static_cast<uint64_t>(key);
            hk ^= hk >> 33; hk *= 0xff51afd7ed558ccdULL;
            hk ^= hk >> 33; hk *= 0xc4ceb9fe1a85ec53ULL;
            hk ^= hk >> 33;
            uint64_t slot = hk & mask;
            while (true) {{
                int64_t k = in0_p[slot];
                if (k == key) return in1_p[slot];
                if (k == -1LL) return -1;
                slot = (slot + 1) & mask;
            }}
        }};
        for (int idx = 0; idx < total_q; ++idx) {{
            float px = in3_p[idx * 3 + 0] - 0.5f;
            float py = in3_p[idx * 3 + 1] - 0.5f;
            float pz = in3_p[idx * 3 + 2] - 0.5f;
            int64_t x0 = (int64_t)floorf(px), y0 = (int64_t)floorf(py), z0 = (int64_t)floorf(pz);
            float fx = px - x0, fy = py - y0, fz = pz - z0;
            int32_t vids[8]; float ws[8]; float w_sum = 0.0f; int cnt = 0;
            for (int dx = 0; dx <= 1; ++dx)
              for (int dy = 0; dy <= 1; ++dy)
                for (int dz = 0; dz <= 1; ++dz) {{
                    int32_t vid = hm_lookup(x0+dx, y0+dy, z0+dz);
                    if (vid >= 0) {{
                        float w = (dx?fx:1-fx)*(dy?fy:1-fy)*(dz?fz:1-fz);
                        vids[cnt] = vid; ws[cnt] = w; w_sum += w; cnt++;
                    }}
                }}
            float* dst = out_p + (size_t)idx * C;
            if (cnt == 0) {{
                for (int c = 0; c < C; ++c) dst[c] = 0.0f;
            }} else {{
                float inv_w = (w_sum > 1e-8f) ? (1.0f / w_sum) : (1.0f / cnt);
                for (int c = 0; c < C; ++c) {{
                    float acc = 0.0f;
                    for (int k = 0; k < cnt; ++k)
                        acc += ((w_sum > 1e-8f) ? ws[k] * inv_w : inv_w) * in2_p[(size_t)vids[k] * C + c];
                    dst[c] = acc;
                }}
            }}
        }}
        """,
    )
    return out


def rasterize_uv_to_pos(
    vertices: jt.Var,
    faces: jt.Var,
    uvs: jt.Var,
    texture_size: int,
) -> Tuple[jt.Var, jt.Var]:
    """
    Native Jittor CUDA UV triangle rasterizer.
    Rasterizes all mesh triangles in UV space [0, 1]^2 onto a (texture_size, texture_size)
    grid and interpolates 3D vertex positions at each covered texel.

    Returns:
        pos:  [H, W, 3] float32 interpolated 3D positions
        mask: [H, W] int32 (1 if covered, 0 otherwise)
    """
    vertices = vertices.float32().contiguous()
    faces = faces.int32().contiguous()
    uvs = uvs.float32().contiguous()
    H = W = int(texture_size)

    out_pos, out_mask = jt.code(
        shapes=[(H, W, 3), (H, W)],
        dtypes=["float32", "int32"],
        inputs=[vertices, faces, uvs],
        cuda_header=r"""
        #include <cmath>
        #include <cstdint>
        __global__ void uv_rasterize_kernel(
            const float* __restrict__ verts,
            const int* __restrict__ faces,
            const float* __restrict__ uvs,
            float* __restrict__ out_pos,
            int* __restrict__ out_mask,
            int num_faces, int H, int W
        ) {
            int f = blockIdx.x * blockDim.x + threadIdx.x;
            if (f >= num_faces) return;
            int i0 = faces[f * 3 + 0];
            int i1 = faces[f * 3 + 1];
            int i2 = faces[f * 3 + 2];

            float u0 = uvs[i0 * 2 + 0], v0 = uvs[i0 * 2 + 1];
            float u1 = uvs[i1 * 2 + 0], v1 = uvs[i1 * 2 + 1];
            float u2 = uvs[i2 * 2 + 0], v2 = uvs[i2 * 2 + 1];

            float area = (u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0);
            if (fabsf(area) < 1e-12f) return;
            float inv_area = 1.0f / area;

            float umin = fminf(u0, fminf(u1, u2));
            float umax = fmaxf(u0, fmaxf(u1, u2));
            float vmin = fminf(v0, fminf(v1, v2));
            float vmax = fmaxf(v0, fmaxf(v1, v2));

            int x0 = max(0, static_cast<int>(floorf(umin * W - 0.5f)));
            int x1 = min(W - 1, static_cast<int>(ceilf(umax * W - 0.5f)));
            int y0 = max(0, static_cast<int>(floorf(vmin * H - 0.5f)));
            int y1 = min(H - 1, static_cast<int>(ceilf(vmax * H - 0.5f)));

            float p0x = verts[i0 * 3 + 0], p0y = verts[i0 * 3 + 1], p0z = verts[i0 * 3 + 2];
            float p1x = verts[i1 * 3 + 0], p1y = verts[i1 * 3 + 1], p1z = verts[i1 * 3 + 2];
            float p2x = verts[i2 * 3 + 0], p2y = verts[i2 * 3 + 1], p2z = verts[i2 * 3 + 2];

            for (int py = y0; py <= y1; ++py) {
                float v = (static_cast<float>(py) + 0.5f) / static_cast<float>(H);
                for (int px = x0; px <= x1; ++px) {
                    float u = (static_cast<float>(px) + 0.5f) / static_cast<float>(W);
                    float w0 = ((u1 - u) * (v2 - v) - (v1 - v) * (u2 - u)) * inv_area;
                    float w1 = ((u2 - u) * (v0 - v) - (v2 - v) * (u0 - u)) * inv_area;
                    float w2 = 1.0f - w0 - w1;
                    if (w0 >= -1e-4f && w1 >= -1e-4f && w2 >= -1e-4f) {
                        int pix = py * W + px;
                        out_mask[pix] = 1;
                        out_pos[pix * 3 + 0] = w0 * p0x + w1 * p1x + w2 * p2x;
                        out_pos[pix * 3 + 1] = w0 * p0y + w1 * p1y + w2 * p2y;
                        out_pos[pix * 3 + 2] = w0 * p0z + w1 * p1z + w2 * p2z;
                    }
                }
            }
        }
        """,
        cuda_src=f"""
        cudaMemsetAsync(out0_p, 0, sizeof(float) * (size_t){H} * (size_t){W} * 3);
        cudaMemsetAsync(out1_p, 0, sizeof(int) * (size_t){H} * (size_t){W});
        int num_faces = in1_shape0;
        if (num_faces > 0) {{
            int threads = 256;
            int blocks = (num_faces + threads - 1) / threads;
            uv_rasterize_kernel<<<blocks, threads>>>(
                in0_p, in1_p, in2_p, out0_p, out1_p, num_faces, {H}, {W}
            );
        }}
        """,
        cpu_src=f"""
        std::memset(out0_p, 0, sizeof(float) * {H} * {W} * 3);
        std::memset(out1_p, 0, sizeof(int32_t) * {H} * {W});
        int num_faces = in1_shape0;
        int H = {H}, W = {W};
        for (int f = 0; f < num_faces; ++f) {{
            int i0 = in1_p[f*3+0], i1 = in1_p[f*3+1], i2 = in1_p[f*3+2];
            float u0 = in2_p[i0*2+0], v0 = in2_p[i0*2+1];
            float u1 = in2_p[i1*2+0], v1 = in2_p[i1*2+1];
            float u2 = in2_p[i2*2+0], v2 = in2_p[i2*2+1];
            float area = (u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0);
            if (fabsf(area) < 1e-12f) continue;
            float inv_area = 1.0f / area;
            int x0 = std::max(0, (int)floorf(std::min(u0, std::min(u1, u2)) * W - 0.5f));
            int x1 = std::min(W - 1, (int)ceilf(std::max(u0, std::max(u1, u2)) * W - 0.5f));
            int y0 = std::max(0, (int)floorf(std::min(v0, std::min(v1, v2)) * H - 0.5f));
            int y1 = std::min(H - 1, (int)ceilf(std::max(v0, std::max(v1, v2)) * H - 0.5f));
            for (int py = y0; py <= y1; ++py) {{
                float v = (py + 0.5f) / H;
                for (int px = x0; px <= x1; ++px) {{
                    float u = (px + 0.5f) / W;
                    float w0 = ((u1 - u) * (v2 - v) - (v1 - v) * (u2 - u)) * inv_area;
                    float w1 = ((u2 - u) * (v0 - v) - (v2 - v) * (u0 - u)) * inv_area;
                    float w2 = 1.0f - w0 - w1;
                    if (w0 >= -1e-4f && w1 >= -1e-4f && w2 >= -1e-4f) {{
                        int pix = py * W + px;
                        out1_p[pix] = 1;
                        for (int k = 0; k < 3; ++k)
                            out0_p[pix*3+k] = w0*in0_p[i0*3+k] + w1*in0_p[i1*3+k] + w2*in0_p[i2*3+k];
                    }}
                }}
            }}
        }}
        """,
    )
    return out_pos, out_mask


def _clean_and_simplify_mesh(
    vertices_np: np.ndarray,
    faces_np: np.ndarray,
    decimation_target: int,
    verbose: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Remove unused vertices, optionally simplify with fast_simplification."""
    # Compact only vertices referenced by faces
    if faces_np.shape[0] == 0:
        return vertices_np, faces_np

    used_v, inverse = np.unique(faces_np.reshape(-1), return_inverse=True)
    vertices_np = np.ascontiguousarray(vertices_np[used_v], dtype=np.float32)
    faces_np = np.ascontiguousarray(inverse.reshape(-1, 3), dtype=np.int32)

    # Simplify mesh if face count exceeds target (also keeps xatlas UV unwrap fast)
    max_faces_for_uv = min(int(decimation_target), 200000)
    if faces_np.shape[0] > max_faces_for_uv:
        try:
            import fast_simplification
            target_reduction = 1.0 - (max_faces_for_uv / float(faces_np.shape[0]))
            target_reduction = float(np.clip(target_reduction, 0.0, 0.99))
            v_simp, f_simp = fast_simplification.simplify(
                vertices_np, faces_np, target_reduction=target_reduction
            )
            if f_simp.shape[0] > 0:
                vertices_np = np.ascontiguousarray(v_simp, dtype=np.float32)
                faces_np = np.ascontiguousarray(f_simp, dtype=np.int32)
                if verbose:
                    print(f"Simplified mesh: {vertices_np.shape[0]} vertices, {faces_np.shape[0]} faces")
        except Exception as e:
            if verbose:
                print(f"[Warning] fast_simplification skipped ({e}); keeping full mesh")

    return vertices_np, faces_np


def to_glb(
    vertices: jt.Var,
    faces: jt.Var,
    attr_volume: jt.Var,
    coords: jt.Var,
    attr_layout: Dict[str, slice],
    aabb,
    voxel_size=None,
    grid_size=None,
    decimation_target: int = 1000000,
    texture_size: int = 2048,
    remesh: bool = False,
    remesh_band: float = 1,
    remesh_project: float = 0.9,
    mesh_cluster_threshold_cone_half_angle_rad: float = np.radians(90.0),
    mesh_cluster_refine_iterations: int = 0,
    mesh_cluster_global_iterations: int = 1,
    mesh_cluster_smooth_strength: int = 1,
    verbose: bool = False,
    use_tqdm: bool = False,
) -> trimesh.Trimesh:
    """
    Convert an extracted Flexible Dual Grid mesh + sparse PBR voxel attributes
    to a textured `trimesh.Trimesh` ready for `.export(..., extension_webp=True)`.
    """
    aabb_np, vs_np, gs_np = _normalize_aabb_and_grid(aabb, voxel_size, grid_size)
    aabb_jt = jt.array(aabb_np)
    vs_jt = jt.array(vs_np)

    pbar = tqdm(total=5, desc="Extracting GLB") if use_tqdm else None

    vertices_np = np.asarray(vertices.numpy() if isinstance(vertices, jt.Var) else vertices, dtype=np.float32)
    faces_np = np.asarray(faces.numpy() if isinstance(faces, jt.Var) else faces, dtype=np.int32)
    if verbose:
        print(f"Original mesh: {vertices_np.shape[0]} vertices, {faces_np.shape[0]} faces")

    # 1. Clean & simplify mesh
    if pbar:
        pbar.set_description("Cleaning & simplifying mesh")
    vertices_np, faces_np = _clean_and_simplify_mesh(
        vertices_np, faces_np, decimation_target=decimation_target, verbose=verbose
    )
    if pbar:
        pbar.update(1)

    # 2. UV unwrapping with xatlas
    if pbar:
        pbar.set_description("UV unwrapping (xatlas)")
    import xatlas
    vmapping, out_faces_np, out_uvs_np = xatlas.parametrize(vertices_np, faces_np)
    out_vertices_np = np.ascontiguousarray(vertices_np[vmapping], dtype=np.float32)
    out_faces_np = np.ascontiguousarray(out_faces_np, dtype=np.int32)
    out_uvs_np = np.ascontiguousarray(out_uvs_np, dtype=np.float32)

    # Compute smooth vertex normals
    tmp_mesh = trimesh.Trimesh(vertices=vertices_np, faces=faces_np, process=False)
    out_normals_np = np.ascontiguousarray(tmp_mesh.vertex_normals[vmapping], dtype=np.float32)
    if pbar:
        pbar.update(1)

    # 3. Rasterize UV space to 3D positions on GPU via native Jittor CUDA
    if pbar:
        pbar.set_description("Rasterizing UVs (CUDA)")
    out_vertices_jt = jt.array(out_vertices_np)
    out_faces_jt = jt.array(out_faces_np)
    out_uvs_jt = jt.array(out_uvs_np)
    pos_jt, mask_jt = rasterize_uv_to_pos(out_vertices_jt, out_faces_jt, out_uvs_jt, texture_size)
    if pbar:
        pbar.update(1)

    # 4. Sample PBR attributes from sparse voxel volume via native Jittor CUDA trilinear grid_sample_3d
    if pbar:
        pbar.set_description("Sampling PBR attributes (CUDA)")
    mask_flat = mask_jt.reshape(-1) > 0
    valid_idx = jt.nonzero(mask_flat).squeeze(-1)
    C_attr = int(attr_volume.shape[1])
    attrs_flat = jt.zeros((texture_size * texture_size, C_attr), dtype="float32")
    if int(valid_idx.shape[0]) > 0:
        valid_pos = pos_jt.reshape(-1, 3)[valid_idx]
        query_grid = ((valid_pos - aabb_jt[0].reshape(1, 3)) / vs_jt.reshape(1, 3)).unsqueeze(0)
        sampled = grid_sample_3d(
            attr_volume,
            coords,
            shape=(1, C_attr, int(gs_np[0]), int(gs_np[1]), int(gs_np[2])),
            grid=query_grid,
            mode="trilinear",
        )[0]
        attrs_flat[valid_idx] = sampled
    attrs_np = attrs_flat.reshape(texture_size, texture_size, C_attr).numpy()
    mask_np = (mask_jt.numpy() > 0)
    if pbar:
        pbar.update(1)

    # 5. Texture post-processing & PBR material construction
    if pbar:
        pbar.set_description("Finalizing GLB")
    base_color = np.clip(attrs_np[..., attr_layout["base_color"]] * 255.0, 0, 255).astype(np.uint8)
    metallic = np.clip(attrs_np[..., attr_layout["metallic"]] * 255.0, 0, 255).astype(np.uint8)
    roughness = np.clip(attrs_np[..., attr_layout["roughness"]] * 255.0, 0, 255).astype(np.uint8)
    alpha = np.clip(attrs_np[..., attr_layout["alpha"]] * 255.0, 0, 255).astype(np.uint8)
    alpha_mode = "OPAQUE"

    mask_inv = (~mask_np).astype(np.uint8)
    base_color = cv2.inpaint(base_color, mask_inv, 3, cv2.INPAINT_TELEA)
    metallic = cv2.inpaint(metallic, mask_inv, 1, cv2.INPAINT_TELEA)[..., None]
    roughness = cv2.inpaint(roughness, mask_inv, 1, cv2.INPAINT_TELEA)[..., None]
    alpha = cv2.inpaint(alpha, mask_inv, 1, cv2.INPAINT_TELEA)[..., None]

    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(np.concatenate([base_color, alpha], axis=-1)),
        baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
        metallicRoughnessTexture=Image.fromarray(
            np.concatenate([np.zeros_like(metallic), roughness, metallic], axis=-1)
        ),
        metallicFactor=1.0,
        roughnessFactor=1.0,
        alphaMode=alpha_mode,
        doubleSided=True if not remesh else False,
    )

    # Coordinate system conversion (matching upstream o_voxel.postprocess.to_glb)
    v_out = out_vertices_np.copy()
    n_out = out_normals_np.copy()
    uv_out = out_uvs_np.copy()
    v_out[:, 1], v_out[:, 2] = out_vertices_np[:, 2], -out_vertices_np[:, 1]
    n_out[:, 1], n_out[:, 2] = out_normals_np[:, 2], -out_normals_np[:, 1]
    uv_out[:, 1] = 1.0 - out_uvs_np[:, 1]

    textured_mesh = trimesh.Trimesh(
        vertices=v_out,
        faces=out_faces_np,
        vertex_normals=n_out,
        process=False,
        visual=trimesh.visual.TextureVisuals(uv=uv_out, material=material),
    )

    if pbar:
        pbar.update(1)
        pbar.close()

    return textured_mesh
