from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class MeshData:
    positions: np.ndarray
    colors: np.ndarray | None = None
    normals: np.ndarray | None = None
    texcoords: np.ndarray | None = None
    indices: np.ndarray | None = None
    primitive: int | None = None

    def finalized(self) -> "MeshData":
        positions = np.asarray(self.positions, dtype=np.float32)
        count = positions.shape[0]
        colors = np.ones((count, 3), dtype=np.float32) if self.colors is None else np.asarray(self.colors, dtype=np.float32)
        normals = compute_vertex_normals(positions, self.indices) if self.normals is None else np.asarray(self.normals, dtype=np.float32)
        texcoords = np.zeros((count, 2), dtype=np.float32) if self.texcoords is None else np.asarray(self.texcoords, dtype=np.float32)
        indices = None if self.indices is None else np.asarray(self.indices, dtype=np.uint32)
        return MeshData(positions, colors, normals, texcoords, indices, self.primitive)


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    lengths[lengths == 0.0] = 1.0
    return (vectors / lengths).astype(np.float32)


def compute_vertex_normals(positions: np.ndarray, indices: np.ndarray | None) -> np.ndarray:
    normals = np.zeros_like(positions, dtype=np.float32)
    triangles = np.arange(len(positions), dtype=np.uint32).reshape(-1, 3) if indices is None else np.asarray(indices, dtype=np.uint32).reshape(-1, 3)
    for tri in triangles:
        p0, p1, p2 = positions[tri[0]], positions[tri[1]], positions[tri[2]]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(normal)
        if norm > 0.0:
            normal = normal / norm
        normals[tri] += normal.astype(np.float32)
    return normalize_rows(normals)


def regular_polygon(n_sides: int, radius: float = 1.0, rotation_deg: float = 0.0) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * np.pi, n_sides, endpoint=False) + np.deg2rad(rotation_deg)
    return np.stack([np.cos(angles) * radius, np.sin(angles) * radius], axis=1).astype(np.float32)


def triangulate_fan(points_2d: np.ndarray, color=(1.0, 1.0, 1.0)) -> MeshData:
    center = np.zeros((1, 2), dtype=np.float32)
    vertices_2d = np.vstack([center, points_2d.astype(np.float32)])
    positions = np.column_stack([vertices_2d, np.zeros(len(vertices_2d), dtype=np.float32)])
    min_xy = points_2d.min(axis=0)
    max_xy = points_2d.max(axis=0)
    denom = np.maximum(max_xy - min_xy, 1e-6)
    texcoords = (vertices_2d - min_xy) / denom
    colors = np.tile(np.asarray(color, dtype=np.float32), (len(positions), 1))
    normals = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (len(positions), 1))
    indices = []
    for i in range(1, len(vertices_2d)):
        nxt = 1 if i == len(vertices_2d) - 1 else i + 1
        indices.extend([0, i, nxt])
    return MeshData(positions, colors, normals, texcoords, np.asarray(indices, dtype=np.uint32))
