from typing import Dict
import jittor as jt


class Voxel:
    def __init__(
        self,
        origin: list,
        voxel_size: float,
        coords: jt.Var = None,
        attrs: jt.Var = None,
        layout: Dict = None,
        device: str = "cuda",
    ):
        self.origin = jt.array(origin, dtype="float32")
        self.voxel_size = voxel_size
        self.coords = coords
        self.attrs = attrs
        self.layout = layout or {}
        self.device = device

    @property
    def position(self) -> jt.Var:
        return (self.coords.float32() + 0.5) * self.voxel_size + self.origin.unsqueeze(0)

    def split_attrs(self) -> Dict[str, jt.Var]:
        return {k: self.attrs[:, self.layout[k]] for k in self.layout}
