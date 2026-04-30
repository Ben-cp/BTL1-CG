from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Ray:
    origin: np.ndarray
    direction: np.ndarray

    def __post_init__(self) -> None:
        self.origin = np.asarray(self.origin, dtype=np.float32)
        direction = np.asarray(self.direction, dtype=np.float32)
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-8:
            raise ValueError('Ray direction cannot be zero.')
        self.direction = (direction / norm).astype(np.float32)

    def point_at(self, distance: float) -> np.ndarray:
        return (self.origin + self.direction * float(distance)).astype(np.float32)


def _unproject_clip_to_world(clip_point: np.ndarray, inv_projection: np.ndarray, inv_view: np.ndarray) -> np.ndarray:
    eye = inv_projection @ clip_point
    if abs(float(eye[3])) > 1e-8:
        eye = eye / eye[3]
    world = inv_view @ eye
    if abs(float(world[3])) > 1e-8:
        world = world / world[3]
    return world[:3].astype(np.float32)


def screen_to_world_ray(
    screen_x: float,
    screen_y: float,
    viewport_width: int,
    viewport_height: int,
    projection: np.ndarray,
    view: np.ndarray,
) -> Ray:
    width = max(int(viewport_width), 1)
    height = max(int(viewport_height), 1)
    ndc_x = (2.0 * float(screen_x) / width) - 1.0
    ndc_y = (2.0 * float(screen_y) / height) - 1.0

    inv_projection = np.linalg.inv(np.asarray(projection, dtype=np.float32))
    inv_view = np.linalg.inv(np.asarray(view, dtype=np.float32))

    near_world = _unproject_clip_to_world(np.array([ndc_x, ndc_y, -1.0, 1.0], dtype=np.float32), inv_projection, inv_view)
    far_world = _unproject_clip_to_world(np.array([ndc_x, ndc_y, 1.0, 1.0], dtype=np.float32), inv_projection, inv_view)
    return Ray(origin=near_world, direction=far_world - near_world)
