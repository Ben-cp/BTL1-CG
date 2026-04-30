from __future__ import annotations

import numpy as np

from .mesh import MeshData, normalize_rows
from .sphere import sphere_mesh


def _uv_from_xz(positions: np.ndarray) -> np.ndarray:
    mins = positions[:, [0, 2]].min(axis=0)
    maxs = positions[:, [0, 2]].max(axis=0)
    denom = np.maximum(maxs - mins, 1e-6)
    return ((positions[:, [0, 2]] - mins) / denom).astype(np.float32)


def cube(size: float = 1.6) -> MeshData:
    s = size * 0.5
    positions = []
    normals = []
    colors = []
    texcoords = []
    indices = []
    face_specs = [
        ([0, 0, 1], [[-s, -s, s], [s, -s, s], [s, s, s], [-s, s, s]]),
        ([0, 0, -1], [[s, -s, -s], [-s, -s, -s], [-s, s, -s], [s, s, -s]]),
        ([-1, 0, 0], [[-s, -s, -s], [-s, -s, s], [-s, s, s], [-s, s, -s]]),
        ([1, 0, 0], [[s, -s, s], [s, -s, -s], [s, s, -s], [s, s, s]]),
        ([0, 1, 0], [[-s, s, s], [s, s, s], [s, s, -s], [-s, s, -s]]),
        ([0, -1, 0], [[-s, -s, -s], [s, -s, -s], [s, -s, s], [-s, -s, s]]),
    ]
    palette = np.array([[0.95, 0.50, 0.42], [0.40, 0.75, 0.95], [0.55, 0.88, 0.55], [0.96, 0.82, 0.32], [0.82, 0.55, 0.94], [0.92, 0.60, 0.78]], dtype=np.float32)
    for face_id, (normal, verts) in enumerate(face_specs):
        start = len(positions)
        positions.extend(verts)
        normals.extend([normal] * 4)
        colors.extend([palette[face_id]] * 4)
        texcoords.extend([[0, 0], [1, 0], [1, 1], [0, 1]])
        indices.extend([start, start + 1, start + 2, start, start + 2, start + 3])
    return MeshData(np.asarray(positions, dtype=np.float32), np.asarray(colors, dtype=np.float32), np.asarray(normals, dtype=np.float32), np.asarray(texcoords, dtype=np.float32), np.asarray(indices, dtype=np.uint32))


def cylinder(radius: float = 0.8, height: float = 1.6, segments: int = 32) -> MeshData:
    positions, colors, normals, texcoords, indices = [], [], [], [], []
    h = height * 0.5
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    ring = np.stack([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)
    for y_sign, y_val, n in ((1.0, h, [0, 1, 0]), (-1.0, -h, [0, -1, 0])):
        center_index = len(positions)
        positions.append([0.0, y_val, 0.0])
        colors.append([0.85, 0.78, 0.35])
        normals.append(n)
        texcoords.append([0.5, 0.5])
        for pt in ring:
            positions.append([pt[0] * radius, y_val, pt[1] * radius])
            colors.append([0.85, 0.78, 0.35])
            normals.append(n)
            texcoords.append([0.5 + 0.5 * pt[0], 0.5 + 0.5 * pt[1]])
        for i in range(segments):
            a = center_index + 1 + i
            b = center_index + 1 + ((i + 1) % segments)
            indices.extend([center_index, b, a] if y_sign > 0 else [center_index, a, b])
    side_start = len(positions)
    for level, y_val in enumerate((-h, h)):
        for i, pt in enumerate(ring):
            positions.append([pt[0] * radius, y_val, pt[1] * radius])
            colors.append([0.35 + 0.5 * (i / segments), 0.65, 0.92 - 0.4 * level])
            normals.append([pt[0], 0.0, pt[1]])
            texcoords.append([i / segments, float(level)])
    for i in range(segments):
        a = side_start + i
        b = side_start + (i + 1) % segments
        c = side_start + segments + i
        d = side_start + segments + (i + 1) % segments
        indices.extend([a, c, b, b, c, d])
    return MeshData(np.asarray(positions, dtype=np.float32), np.asarray(colors, dtype=np.float32), normalize_rows(np.asarray(normals, dtype=np.float32)), np.asarray(texcoords, dtype=np.float32), np.asarray(indices, dtype=np.uint32))


def cone(radius: float = 0.85, height: float = 1.7, segments: int = 32) -> MeshData:
    return truncated_cone(radius_bottom=radius, radius_top=0.0, height=height, segments=segments)


def truncated_cone(radius_bottom: float = 0.95, radius_top: float = 0.45, height: float = 1.7, segments: int = 32) -> MeshData:
    positions, colors, texcoords, indices = [], [], [], []
    h = height * 0.5
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    base = np.stack([np.cos(angles) * radius_bottom, np.sin(angles) * radius_bottom], axis=1).astype(np.float32)
    top = np.stack([np.cos(angles) * radius_top, np.sin(angles) * radius_top], axis=1).astype(np.float32)
    for y_val, ring_pts, color in ((-h, base, [0.92, 0.62, 0.36]), (h, top, [0.96, 0.80, 0.52])):
        center = len(positions)
        positions.append([0.0, y_val, 0.0])
        colors.append(color)
        texcoords.append([0.5, 0.5])
        for pt in ring_pts:
            positions.append([pt[0], y_val, pt[1]])
            colors.append(color)
            texcoords.append([0.5 + 0.5 * pt[0] / max(radius_bottom, 1e-6), 0.5 + 0.5 * pt[1] / max(radius_bottom, 1e-6)])
        for i in range(segments):
            a = center + 1 + i
            b = center + 1 + ((i + 1) % segments)
            indices.extend([center, a, b] if y_val < 0 else [center, b, a])
    side_start = len(positions)
    for level, (y_val, ring_pts) in enumerate(((-h, base), (h, top))):
        for i, pt in enumerate(ring_pts):
            positions.append([pt[0], y_val, pt[1]])
            colors.append([0.55, 0.78 - 0.15 * level, 0.92])
            texcoords.append([i / segments, float(level)])
    for i in range(segments):
        a = side_start + i
        b = side_start + (i + 1) % segments
        c = side_start + segments + i
        d = side_start + segments + (i + 1) % segments
        indices.extend([a, c, b, b, c, d])
    return MeshData(np.asarray(positions, dtype=np.float32), np.asarray(colors, dtype=np.float32), None, np.asarray(texcoords, dtype=np.float32), np.asarray(indices, dtype=np.uint32)).finalized()


def tetrahedron(size: float = 1.8) -> MeshData:
    s = size * 0.5
    positions = np.array([[s, s, s], [-s, -s, s], [-s, s, -s], [s, -s, -s]], dtype=np.float32)
    colors = np.array([[0.95, 0.45, 0.42], [0.42, 0.82, 0.96], [0.95, 0.85, 0.35], [0.62, 0.52, 0.94]], dtype=np.float32)
    indices = np.array([0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2], dtype=np.uint32)
    return MeshData(positions, colors, None, _uv_from_xz(positions), indices).finalized()


def torus(major_radius: float = 1.2, minor_radius: float = 0.35, major_segments: int = 36, minor_segments: int = 24) -> MeshData:
    positions, colors, normals, texcoords = [], [], [], []
    for i in range(major_segments + 1):
        u = i / major_segments
        theta = 2.0 * np.pi * u
        ring_center = np.array([np.cos(theta) * major_radius, 0.0, np.sin(theta) * major_radius], dtype=np.float32)
        for j in range(minor_segments + 1):
            v = j / minor_segments
            phi = 2.0 * np.pi * v
            circle = np.array([np.cos(theta) * np.cos(phi), np.sin(phi), np.sin(theta) * np.cos(phi)], dtype=np.float32)
            positions.append(ring_center + circle * minor_radius)
            normals.append(circle)
            texcoords.append([u, v])
            colors.append([0.45 + 0.5 * np.cos(phi), 0.55 + 0.45 * np.sin(theta), 0.65 + 0.35 * np.sin(phi)])
    indices = []
    stride = minor_segments + 1
    for i in range(major_segments):
        for j in range(minor_segments):
            a = i * stride + j
            b = a + stride
            indices.extend([a, b, a + 1, a + 1, b, b + 1])
    return MeshData(np.asarray(positions, dtype=np.float32), np.asarray(colors, dtype=np.float32), normalize_rows(np.asarray(normals, dtype=np.float32)), np.asarray(texcoords, dtype=np.float32), np.asarray(indices, dtype=np.uint32))


def prism(sides: int = 6, radius: float = 0.85, height: float = 1.6) -> MeshData:
    return cylinder(radius=radius, height=height, segments=sides)


def sphere(method: str = "latlong") -> MeshData:
    return sphere_mesh(method=method, radius=1.0)


def shape_library() -> dict[str, callable]:
    return {
        "cube": cube,
        "sphere_latlong": lambda: sphere("latlong"),
        "sphere_cube": lambda: sphere("cube"),
        "sphere_icosphere": lambda: sphere("icosphere"),
        "cylinder": cylinder,
        "cone": cone,
        "truncated_cone": truncated_cone,
        "tetrahedron": tetrahedron,
        "torus": torus,
        "prism": lambda: prism(6),
    }
