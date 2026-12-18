"""
Unified O-Voxel backend dispatcher for Pixal3D-Jittor.

Prefers the upstream `o_voxel` (+ `cumesh` + `nvdiffrast` + `flex_gemm`) CUDA
extensions compiled via Jittor 2.0's `jittor.compat` when installed on CUDA, and
falls back automatically to the zero-build native Jittor CUDA/CPU implementation
in `pixal3d.utils.o_voxel_jittor`.

Control explicitly via `PIXAL3D_OVOXEL_BACKEND=o_voxel|jittor|auto` (default `auto`).
"""

from __future__ import annotations

import importlib.util
import os
from typing import Dict, Optional, Tuple

import jittor as jt

from . import o_voxel_jittor
from .compat_bridge import ensure_torch_compat, to_compat_tensor, to_jittor

_OVOXEL_EXT = None
_OVOXEL_CHECKED = False


def _load_o_voxel_ext():
    global _OVOXEL_EXT, _OVOXEL_CHECKED
    if _OVOXEL_CHECKED:
        return _OVOXEL_EXT
    _OVOXEL_CHECKED = True

    pref = os.environ.get("PIXAL3D_OVOXEL_BACKEND", "auto").strip().lower()
    if pref == "jittor":
        return None

    has_pkgs = (
        importlib.util.find_spec("o_voxel") is not None
        and importlib.util.find_spec("cumesh") is not None
        and importlib.util.find_spec("nvdiffrast") is not None
    )
    if not has_pkgs:
        if pref == "o_voxel":
            raise ImportError(
                "PIXAL3D_OVOXEL_BACKEND=o_voxel requested, but `o_voxel`, `cumesh`, or `nvdiffrast` is not installed."
            )
        return None

    try:
        ensure_torch_compat()
        import o_voxel
        _OVOXEL_EXT = o_voxel
        print("[O-VOXEL] Using external CUDA backend: o_voxel + cumesh + nvdiffrast (via jittor.compat)")
    except Exception as exc:
        if pref == "o_voxel":
            raise
        print(f"[O-VOXEL] External o_voxel unavailable ({exc}); falling back to native o_voxel_jittor")
        _OVOXEL_EXT = None
    return _OVOXEL_EXT


def get_backend() -> str:
    if jt.flags.use_cuda and _load_o_voxel_ext() is not None:
        return "o_voxel"
    return "jittor"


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
    ext = _load_o_voxel_ext() if jt.flags.use_cuda else None
    if ext is not None:
        c_t = to_compat_tensor(coords.int32())
        dv_t = to_compat_tensor(dual_vertices.float32())
        inter_t = to_compat_tensor(intersected_flag.bool())
        sw_t = to_compat_tensor(split_weight.float32()) if split_weight is not None else None
        verts_t, faces_t = ext.convert.flexible_dual_grid_to_mesh(
            c_t, dv_t, inter_t, sw_t,
            aabb=aabb, voxel_size=voxel_size, grid_size=grid_size, train=train,
        )
        return to_jittor(verts_t), to_jittor(faces_t)

    return o_voxel_jittor.flexible_dual_grid_to_mesh(
        coords, dual_vertices, intersected_flag, split_weight,
        aabb=aabb, voxel_size=voxel_size, grid_size=grid_size, train=train,
    )


def grid_sample_3d(
    feats: jt.Var,
    coords: jt.Var,
    shape,
    grid: jt.Var,
    mode: str = "trilinear",
) -> jt.Var:
    if jt.flags.use_cuda and os.environ.get("PIXAL3D_OVOXEL_BACKEND", "auto").lower() != "jittor":
        if importlib.util.find_spec("flex_gemm") is not None:
            ensure_torch_compat()
            from flex_gemm.ops.grid_sample import grid_sample_3d as _fg_gs3d
            out_t = _fg_gs3d(
                to_compat_tensor(feats.float32()),
                to_compat_tensor(coords.int32()),
                tuple(int(s) for s in shape),
                to_compat_tensor(grid.float32()),
                mode=mode,
            )
            return to_jittor(out_t)
    return o_voxel_jittor.grid_sample_3d(feats, coords, shape, grid, mode=mode)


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
    mesh_cluster_threshold_cone_half_angle_rad: float = 1.5707963267948966,
    mesh_cluster_refine_iterations: int = 0,
    mesh_cluster_global_iterations: int = 1,
    mesh_cluster_smooth_strength: int = 1,
    verbose: bool = False,
    use_tqdm: bool = False,
):
    ext = _load_o_voxel_ext() if jt.flags.use_cuda else None
    if ext is not None:
        return ext.postprocess.to_glb(
            vertices=to_compat_tensor(vertices.float32()),
            faces=to_compat_tensor(faces.int32()),
            attr_volume=to_compat_tensor(attr_volume.float32()),
            coords=to_compat_tensor(coords.int32()),
            attr_layout=attr_layout,
            aabb=aabb,
            voxel_size=voxel_size,
            grid_size=grid_size,
            decimation_target=decimation_target,
            texture_size=texture_size,
            remesh=remesh,
            remesh_band=remesh_band,
            remesh_project=remesh_project,
            mesh_cluster_threshold_cone_half_angle_rad=mesh_cluster_threshold_cone_half_angle_rad,
            mesh_cluster_refine_iterations=mesh_cluster_refine_iterations,
            mesh_cluster_global_iterations=mesh_cluster_global_iterations,
            mesh_cluster_smooth_strength=mesh_cluster_smooth_strength,
            verbose=verbose,
            use_tqdm=use_tqdm,
        )

    return o_voxel_jittor.to_glb(
        vertices=vertices,
        faces=faces,
        attr_volume=attr_volume,
        coords=coords,
        attr_layout=attr_layout,
        aabb=aabb,
        voxel_size=voxel_size,
        grid_size=grid_size,
        decimation_target=decimation_target,
        texture_size=texture_size,
        remesh=remesh,
        remesh_band=remesh_band,
        remesh_project=remesh_project,
        mesh_cluster_threshold_cone_half_angle_rad=mesh_cluster_threshold_cone_half_angle_rad,
        mesh_cluster_refine_iterations=mesh_cluster_refine_iterations,
        mesh_cluster_global_iterations=mesh_cluster_global_iterations,
        mesh_cluster_smooth_strength=mesh_cluster_smooth_strength,
        verbose=verbose,
        use_tqdm=use_tqdm,
    )
