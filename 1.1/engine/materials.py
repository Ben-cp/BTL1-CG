from dataclasses import dataclass, field
from enum import IntEnum
import numpy as np

from libs.lighting import Material


class RenderMode(IntEnum):
    FLAT = 0
    VERTEX_COLOR = 1
    GOURAUD = 2
    PHONG = 3
    TEXTURE = 4
    LIT_TEXTURE = 5


@dataclass
class MaterialState:
    base_color: np.ndarray = field(default_factory=lambda: np.array([0.9, 0.75, 0.45], dtype=np.float32))
    material: Material = field(default_factory=lambda: Material(
        diffuse=(0.85, 0.82, 0.78),
        specular=(0.95, 0.95, 0.95),
        ambient=(0.20, 0.20, 0.20),
        shininess=5,
    ))
    render_mode: RenderMode = RenderMode.PHONG
    texture_image: np.ndarray | None = None
    double_sided: bool = False


@dataclass
class ViewerState:
    render_mode: RenderMode = RenderMode.PHONG
    wireframe: bool = False
    show_depth: bool = False
    active_camera: str = 'orbit'
    selected_group: str = '3d'
    selected_object: str = 'cube'
