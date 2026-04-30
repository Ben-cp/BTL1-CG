from __future__ import annotations

import numpy as np

from .mesh import MeshData, regular_polygon, triangulate_fan


def triangle() -> MeshData:
    return triangulate_fan(regular_polygon(3, rotation_deg=90.0), color=(0.95, 0.55, 0.40))


def rectangle(width: float = 1.8, height: float = 1.1) -> MeshData:
    w = width * 0.5
    h = height * 0.5
    return triangulate_fan(np.array([[-w, -h], [w, -h], [w, h], [-w, h]], dtype=np.float32), color=(0.35, 0.82, 0.65))


def pentagon() -> MeshData:
    return triangulate_fan(regular_polygon(5, rotation_deg=90.0), color=(0.90, 0.73, 0.30))


def hexagon() -> MeshData:
    return triangulate_fan(regular_polygon(6, rotation_deg=30.0), color=(0.45, 0.74, 0.95))


def circle(segments: int = 48) -> MeshData:
    return triangulate_fan(regular_polygon(segments), color=(0.88, 0.45, 0.55))


def ellipse(rx: float = 1.2, ry: float = 0.75, segments: int = 48) -> MeshData:
    pts = regular_polygon(segments)
    pts[:, 0] *= rx
    pts[:, 1] *= ry
    return triangulate_fan(pts, color=(0.55, 0.60, 0.96))


def trapezoid(top: float = 0.9, bottom: float = 1.8, height: float = 1.2) -> MeshData:
    h = height * 0.5
    tb = top * 0.5
    bb = bottom * 0.5
    points = np.array([[-bb, -h], [bb, -h], [tb, h], [-tb, h]], dtype=np.float32)
    return triangulate_fan(points, color=(0.96, 0.68, 0.33))


def star() -> MeshData:
    angles = np.linspace(0.0, 2.0 * np.pi, 10, endpoint=False) + np.deg2rad(-90.0)
    radii = np.where(np.arange(10) % 2 == 0, 1.0, 0.42)
    pts = np.stack([np.cos(angles) * radii, np.sin(angles) * radii], axis=1).astype(np.float32)
    return triangulate_fan(pts, color=(0.98, 0.86, 0.32))


def arrow() -> MeshData:
    pts = np.array([
        [-1.05, -0.22], [0.10, -0.22], [0.10, -0.48], [1.05, 0.00],
        [0.10, 0.48], [0.10, 0.22], [-1.05, 0.22],
    ], dtype=np.float32)
    return triangulate_fan(pts, color=(0.35, 0.92, 0.72))


def shape_library() -> dict[str, callable]:
    return {
        "triangle": triangle,
        "rectangle": rectangle,
        "pentagon": pentagon,
        "hexagon": hexagon,
        "circle": circle,
        "ellipse": ellipse,
        "trapezoid": trapezoid,
        "star": star,
        "arrow": arrow,
    }
