"""
Unit tests for native Jittor 2.0 Pixal3D modules:
  1. SparseTensor, VarLenTensor, SparseSpatial2Channel / SparseChannel2Spatial
  2. Native SparseConv3d correctness vs brute-force 3D reference
  3. 3D RoPE + ModulatedTransformerCrossBlock + ModulatedSparseTransformerCrossBlock
  4. ProjGrid, ProjGridMV, compute_relative_calc_mat
  5. Native NAF (na2d_cross_scale) forward pass
  6. Native o_voxel_jittor (FDG mesh extraction + sparse grid_sample_3d + UV rast + to_glb)
  7. Native deform_conv2d vs standard conv2d (zero offset, unit mask)
"""

import os
import sys
import tempfile

import numpy as np
import jittor as jt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def test_sparse_tensor_and_spatial():
    from pixal3d.modules import sparse as sp

    coords = jt.array([[0, 0, 0, 0], [0, 0, 0, 1], [0, 1, 0, 0], [1, 0, 1, 1], [1, 1, 1, 1]], dtype="int32")
    feats = jt.randn((5, 8), dtype="float32")
    st = sp.SparseTensor(feats=feats, coords=coords)
    assert st.shape == (2, 8)
    assert len(st.layout) == 2

    s2c = sp.SparseSpatial2Channel(2)
    st_down = s2c(st)
    assert int(st_down.feats.shape[1]) == 64

    st_down.clear_spatial_cache()
    c2s = sp.SparseChannel2Spatial(2)
    subdiv = st_down.replace(jt.ones((int(st_down.coords.shape[0]), 8), dtype="bool"))
    st_up = c2s(st_down, subdiv)
    assert int(st_up.feats.shape[1]) == 8
    assert int(st_up.coords.shape[0]) == int(st_down.coords.shape[0]) * 8


def test_sparse_conv3d_correctness():
    from pixal3d.modules import sparse as sp

    np.random.seed(42)
    pts = set()
    while len(pts) < 20:
        pts.add((0, np.random.randint(0, 4), np.random.randint(0, 4), np.random.randint(0, 4)))
    coords_np = np.array(sorted(pts), dtype=np.int32)
    feats_np = np.random.randn(20, 8).astype(np.float32)

    st = sp.SparseTensor(feats=jt.array(feats_np), coords=jt.array(coords_np))
    conv = sp.SparseConv3d(8, 12, 3, bias=True)
    y_sp = conv(st)
    y_sp.feats.sync()

    w_np = conv.weight.numpy()
    b_np = conv.bias.numpy()
    coord_to_idx = {(int(c[0]), int(c[1]), int(c[2]), int(c[3])): i for i, c in enumerate(coords_np)}
    ref = np.zeros((20, 12), dtype=np.float32)
    for i, (b, x0, y0, z0) in enumerate(coords_np):
        acc = b_np.copy()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    j = coord_to_idx.get((int(b), int(x0 + dx), int(y0 + dy), int(z0 + dz)), -1)
                    if j >= 0:
                        acc += feats_np[j] @ w_np[:, dx + 1, dy + 1, dz + 1, :].T
        ref[i] = acc

    diff = float(np.abs(y_sp.feats.numpy() - ref).max())
    assert diff < 1e-4, f"SparseConv3d max diff too high: {diff}"


def test_transformer_and_sparse_transformer_blocks():
    from pixal3d.modules.attention import RotaryPositionEmbedder
    from pixal3d.modules.transformer import ModulatedTransformerCrossBlock
    from pixal3d.modules import sparse as sp
    from pixal3d.modules.sparse.transformer import ModulatedSparseTransformerCrossBlock

    # Dense block (proj mode)
    rope = RotaryPositionEmbedder(32, 3)
    r = jt.arange(2, dtype="float32")
    coords_3d = jt.stack(jt.meshgrid(r, r, r), dim=-1).reshape(-1, 3)
    phases = rope(coords_3d)
    blk = ModulatedTransformerCrossBlock(
        channels=64, ctx_channels=32, num_heads=2, use_rope=True,
        share_mod=True, image_attn_mode="proj", proj_in_channels=32,
    )
    x = jt.randn((1, 8, 64), dtype="float32")
    mod = jt.randn((1, 6 * 64), dtype="float32")
    cond = (jt.randn((1, 5, 32), dtype="float32"), jt.randn((1, 8, 32), dtype="float32"))
    y = blk(x, mod, cond, phases)
    assert tuple(int(s) for s in y.shape) == (1, 8, 64)
    assert np.isfinite(y.numpy()).all()

    # Sparse block (proj mode)
    sblk = ModulatedSparseTransformerCrossBlock(
        channels=64, ctx_channels=32, num_heads=2, use_rope=True,
        share_mod=True, image_attn_mode="proj", proj_in_channels=32,
    )
    scoords = jt.array([[0, 0, 0, 0], [0, 0, 0, 1], [0, 1, 0, 0], [0, 1, 1, 1]], dtype="int32")
    sx = sp.SparseTensor(feats=jt.randn((4, 64), dtype="float32"), coords=scoords)
    sproj = sp.SparseTensor(feats=jt.randn((4, 32), dtype="float32"), coords=scoords)
    scond = (sp.VarLenTensor.from_tensor_list([jt.randn((5, 32), dtype="float32")]), sproj)
    sy = sblk(sx, mod, scond)
    assert tuple(int(s) for s in sy.feats.shape) == (4, 64)
    assert np.isfinite(sy.feats.numpy()).all()


def test_proj_grid():
    from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import (
        ProjGrid,
        ProjGridMV,
        compute_relative_calc_mat,
    )

    pg = ProjGrid(grid_resolution=4, image_resolution=32)
    fmap = jt.randn((1, 8, 8, 16), dtype="float32")
    out = pg(fmap, jt.array([0.85], dtype="float32"), jt.array([2.0], dtype="float32"), jt.array([1.0], dtype="float32"))
    assert tuple(int(s) for s in out.shape) == (1, 64, 16)
    assert np.isfinite(out.numpy()).all()

    pgmv = ProjGridMV(grid_resolution=4, image_resolution=32)
    tmat = pgmv.front_view_transform_matrix.unsqueeze(0).unsqueeze(0).broadcast((1, 2, 4, 4)).clone()
    calc = compute_relative_calc_mat(tmat, jt.array([[2.0, 2.0]], dtype="float32"), pgmv.front_view_transform_matrix)
    assert tuple(int(s) for s in calc.shape) == (1, 2, 4, 4)


def test_naf_forward():
    from pixal3d.modules.naf import NAF

    naf = NAF()
    naf.eval()
    img = jt.rand((1, 3, 32, 32), dtype="float32")
    lr = jt.randn((1, 16, 4, 4), dtype="float32")
    hr = naf(img, lr, (16, 16))
    assert tuple(int(s) for s in hr.shape) == (1, 16, 16, 16)
    assert np.isfinite(hr.numpy()).all()


def test_o_voxel_jittor():
    from pixal3d.utils import o_voxel_jittor

    shell = [
        [x0, y0, z0]
        for x0 in range(1, 5)
        for y0 in range(1, 5)
        for z0 in range(1, 5)
        if x0 in (1, 4) or y0 in (1, 4) or z0 in (1, 4)
    ]
    c_jt = jt.array(shell, dtype="int32")
    n = len(shell)
    verts, faces = o_voxel_jittor.flexible_dual_grid_to_mesh(
        c_jt,
        jt.full((n, 3), 0.5, dtype="float32"),
        jt.ones((n, 3), dtype="bool"),
        jt.ones((n, 1), dtype="float32"),
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        grid_size=8,
    )
    assert int(faces.shape[0]) > 0

    attrs = jt.full((n, 6), 0.6, dtype="float32")
    glb = o_voxel_jittor.to_glb(
        verts, faces, attrs, c_jt,
        attr_layout={"base_color": slice(0, 3), "metallic": slice(3, 4), "roughness": slice(4, 5), "alpha": slice(5, 6)},
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        grid_size=8, texture_size=128,
    )
    with tempfile.NamedTemporaryFile(suffix=".glb") as f:
        glb.export(f.name)
        assert os.path.getsize(f.name) > 1000


def test_deform_conv2d():
    from pixal3d.utils.compat_bridge import ensure_torch_compat

    torch = ensure_torch_compat()
    from torchvision.ops import deform_conv2d

    torch.manual_seed(0)
    x = torch.randn(1, 4, 8, 8)
    w = torch.randn(6, 4, 3, 3)
    b = torch.randn(6)
    off = torch.zeros(1, 2 * 9, 8, 8)
    msk = torch.ones(1, 9, 8, 8)
    y_dcn = deform_conv2d(x, off, w, b, stride=1, padding=1, mask=msk)
    y_ref = torch.nn.functional.conv2d(x, w, b, stride=1, padding=1)
    assert float((y_dcn - y_ref).abs().max().item()) < 1e-5


if __name__ == "__main__":
    for fn in [
        test_sparse_tensor_and_spatial,
        test_sparse_conv3d_correctness,
        test_transformer_and_sparse_transformer_blocks,
        test_proj_grid,
        test_naf_forward,
        test_o_voxel_jittor,
        test_deform_conv2d,
    ]:
        fn()
        print(f"[PASS] {fn.__name__}")
    print("ALL NATIVE MODULE UNIT TESTS PASSED!")
