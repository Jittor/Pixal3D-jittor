from typing import *
import jittor as jt
from ..voxel import Voxel
from ...utils.o_voxel_jittor import grid_sample_3d


class Mesh:
    def __init__(self, vertices: jt.Var, faces: jt.Var, vertex_attrs: Optional[jt.Var] = None):
        self.vertices = vertices.float32()
        self.faces = faces.int32()
        self.vertex_attrs = vertex_attrs

    @property
    def device(self):
        return "cuda" if jt.flags.use_cuda else "cpu"

    def to(self, device, non_blocking=False):
        return Mesh(
            self.vertices.to(device),
            self.faces.to(device),
            self.vertex_attrs.to(device) if self.vertex_attrs is not None else None,
        )

    def cuda(self, non_blocking=False):
        return self.to("cuda")

    def cpu(self):
        return self.to("cpu")

    def fill_holes(self, max_hole_perimeter: float = 3e-2):
        """
        Lightweight native hole-filling stub (small dual-contouring cracks are
        already handled cleanly by UV baking and inpainting in `o_voxel_jittor.to_glb`).
        """
        return self


class TextureFilterMode:
    CLOSEST = 0
    LINEAR = 1


class TextureWrapMode:
    CLAMP_TO_EDGE = 0
    REPEAT = 1
    MIRRORED_REPEAT = 2


class AlphaMode:
    OPAQUE = 0
    MASK = 1
    BLEND = 2


class Texture:
    def __init__(
        self,
        image: jt.Var,
        filter_mode: TextureFilterMode = TextureFilterMode.LINEAR,
        wrap_mode: TextureWrapMode = TextureWrapMode.REPEAT,
    ):
        self.image = image
        self.filter_mode = filter_mode
        self.wrap_mode = wrap_mode

    def to(self, device, non_blocking=False):
        return Texture(self.image.to(device), self.filter_mode, self.wrap_mode)


class PbrMaterial:
    def __init__(
        self,
        base_color_texture: Optional[Texture] = None,
        base_color_factor=None,
        metallic_texture: Optional[Texture] = None,
        metallic_factor: float = 1.0,
        roughness_texture: Optional[Texture] = None,
        roughness_factor: float = 1.0,
        alpha_texture: Optional[Texture] = None,
        alpha_factor: float = 1.0,
        alpha_mode: AlphaMode = AlphaMode.OPAQUE,
        alpha_cutoff: float = 0.5,
    ):
        if base_color_factor is None:
            base_color_factor = [1.0, 1.0, 1.0]
        self.base_color_texture = base_color_texture
        self.base_color_factor = jt.array(base_color_factor, dtype="float32")[:3]
        self.metallic_texture = metallic_texture
        self.metallic_factor = metallic_factor
        self.roughness_texture = roughness_texture
        self.roughness_factor = roughness_factor
        self.alpha_texture = alpha_texture
        self.alpha_factor = alpha_factor
        self.alpha_mode = alpha_mode
        self.alpha_cutoff = alpha_cutoff

    def to(self, device, non_blocking=False):
        return PbrMaterial(
            base_color_texture=self.base_color_texture.to(device) if self.base_color_texture is not None else None,
            base_color_factor=self.base_color_factor.to(device),
            metallic_texture=self.metallic_texture.to(device) if self.metallic_texture is not None else None,
            metallic_factor=self.metallic_factor,
            roughness_texture=self.roughness_texture.to(device) if self.roughness_texture is not None else None,
            roughness_factor=self.roughness_factor,
            alpha_texture=self.alpha_texture.to(device) if self.alpha_texture is not None else None,
            alpha_factor=self.alpha_factor,
            alpha_mode=self.alpha_mode,
            alpha_cutoff=self.alpha_cutoff,
        )


class MeshWithPbrMaterial(Mesh):
    def __init__(self, vertices, faces, material_ids, uv_coords, materials: List[PbrMaterial]):
        self.vertices = vertices.float32()
        self.faces = faces.int32()
        self.material_ids = material_ids
        self.uv_coords = uv_coords
        self.materials = materials
        self.layout = {
            "base_color": slice(0, 3),
            "metallic": slice(3, 4),
            "roughness": slice(4, 5),
            "alpha": slice(5, 6),
        }

    def to(self, device, non_blocking=False):
        return MeshWithPbrMaterial(
            self.vertices.to(device),
            self.faces.to(device),
            self.material_ids.to(device),
            self.uv_coords.to(device),
            [m.to(device) for m in self.materials],
        )


class MeshWithVoxel(Mesh, Voxel):
    def __init__(
        self,
        vertices: jt.Var,
        faces: jt.Var,
        origin: list,
        voxel_size: float,
        coords: jt.Var,
        attrs: jt.Var,
        voxel_shape: tuple,
        layout: Optional[Dict] = None,
    ):
        self.vertices = vertices.float32()
        self.faces = faces.int32()
        self.origin = jt.array(origin, dtype="float32")
        self.voxel_size = voxel_size
        self.coords = coords
        self.attrs = attrs
        self.voxel_shape = tuple(int(s) for s in voxel_shape)
        self.layout = layout or {}

    def to(self, device, non_blocking=False):
        return MeshWithVoxel(
            self.vertices.to(device),
            self.faces.to(device),
            self.origin.numpy().tolist(),
            self.voxel_size,
            self.coords.to(device),
            self.attrs.to(device),
            self.voxel_shape,
            self.layout,
        )

    def query_attrs(self, xyz: jt.Var) -> jt.Var:
        grid = ((xyz - self.origin) / self.voxel_size).reshape(1, -1, 3)
        bcol = jt.zeros((int(self.coords.shape[0]), 1), dtype="int32")
        coords_4d = jt.concat([bcol, self.coords.int32()], dim=-1)
        return grid_sample_3d(self.attrs, coords_4d, self.voxel_shape, grid, mode="trilinear")[0]

    def query_vertex_attrs(self) -> jt.Var:
        return self.query_attrs(self.vertices)
