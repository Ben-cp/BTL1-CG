from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from libs.lighting import Light, Material

LIGHT_DIRECTIONAL = 0
LIGHT_POINT = 1


@dataclass
class EngineLight:
    name: str
    light_type: int
    light: Light
    direction: np.ndarray = field(default_factory=lambda: np.array([0.0, -1.0, 0.0], dtype=np.float32))
    enabled: bool = True
    intensity: float = 1.0


class SceneLighting:
    MAX_LIGHTS = 4

    def __init__(self):
        self.lights = [
            EngineLight("Key Point", LIGHT_POINT, Light(diffuse=(1.0, 0.92, 0.82), specular=(1.0, 0.92, 0.82), ambient=(0.12, 0.10, 0.08), position=(3.5, 3.0, 2.0)), intensity=1.15),
            EngineLight("Fill Directional", LIGHT_DIRECTIONAL, Light(diffuse=(0.40, 0.55, 0.95), specular=(0.30, 0.45, 0.95), ambient=(0.05, 0.06, 0.10), position=(-1.0, 2.0, -1.0)), direction=np.array([0.55, -1.0, 0.35], dtype=np.float32), intensity=0.75),
            EngineLight("Accent Point", LIGHT_POINT, Light(diffuse=(0.65, 1.0, 0.72), specular=(0.65, 1.0, 0.72), ambient=(0.02, 0.03, 0.02), position=(-3.0, 1.8, 3.0)), intensity=0.55),
        ]
        self.global_ambient = np.array([0.14, 0.14, 0.16], dtype=np.float32)

    def toggle(self, index: int):
        if 0 <= index < len(self.lights):
            self.lights[index].enabled = not self.lights[index].enabled

    def upload(self, uma, material: Material):
        uma.upload_uniform_scalar1i(len(self.lights), "u_light_count")
        uma.upload_uniform_vector3fv(self.global_ambient, "u_global_ambient")
        uma.upload_uniform_vector3fv(material.diffuse.astype(np.float32), "u_material.diffuse")
        uma.upload_uniform_vector3fv(material.specular.astype(np.float32), "u_material.specular")
        uma.upload_uniform_vector3fv(material.ambient.astype(np.float32), "u_material.ambient")
        uma.upload_uniform_scalar1f(float(material.shininess), "u_material.shininess")
        for i in range(self.MAX_LIGHTS):
            enabled = 1 if i < len(self.lights) and self.lights[i].enabled else 0
            light_type = self.lights[i].light_type if i < len(self.lights) else LIGHT_POINT
            color = self.lights[i].light.diffuse * self.lights[i].intensity if i < len(self.lights) else np.zeros(3, dtype=np.float32)
            specular = self.lights[i].light.specular * self.lights[i].intensity if i < len(self.lights) else np.zeros(3, dtype=np.float32)
            ambient = self.lights[i].light.ambient if i < len(self.lights) else np.zeros(3, dtype=np.float32)
            position = self.lights[i].light.position if i < len(self.lights) else np.zeros(3, dtype=np.float32)
            direction = self.lights[i].direction if i < len(self.lights) else np.array([0.0, -1.0, 0.0], dtype=np.float32)
            uma.upload_uniform_scalar1i(enabled, f"u_lights[{i}].enabled")
            uma.upload_uniform_scalar1i(light_type, f"u_lights[{i}].light_type")
            uma.upload_uniform_vector3fv(np.asarray(color, dtype=np.float32), f"u_lights[{i}].diffuse")
            uma.upload_uniform_vector3fv(np.asarray(specular, dtype=np.float32), f"u_lights[{i}].specular")
            uma.upload_uniform_vector3fv(np.asarray(ambient, dtype=np.float32), f"u_lights[{i}].ambient")
            uma.upload_uniform_vector3fv(np.asarray(position, dtype=np.float32), f"u_lights[{i}].position")
            uma.upload_uniform_vector3fv(np.asarray(direction, dtype=np.float32), f"u_lights[{i}].direction")
