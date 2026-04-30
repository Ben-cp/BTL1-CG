from __future__ import annotations

import numpy as np

from .mesh import MeshData, normalize_rows


def sphere_latlong(radius: float = 1.0, segments_u: int = 32, segments_v: int = 16) -> MeshData:
    positions = []
    colors = []
    normals = []
    texcoords = []
    for iy in range(segments_v + 1):
        v = iy / segments_v
        phi = np.pi * v
        for ix in range(segments_u + 1):
            u = ix / segments_u
            theta = 2.0 * np.pi * u
            x = np.sin(phi) * np.cos(theta)
            y = np.cos(phi)
            z = np.sin(phi) * np.sin(theta)
            positions.append([x * radius, y * radius, z * radius])
            normals.append([x, y, z])
            texcoords.append([u, 1.0 - v])
            colors.append([0.5 + 0.5 * x, 0.5 + 0.5 * y, 0.5 + 0.5 * z])
    indices = []
    stride = segments_u + 1
    for iy in range(segments_v):
        for ix in range(segments_u):
            a = iy * stride + ix
            b = a + stride
            indices.extend([a, b, a + 1, a + 1, b, b + 1])
    return MeshData(np.asarray(positions, dtype=np.float32), np.asarray(colors, dtype=np.float32), normalize_rows(np.asarray(normals, dtype=np.float32)), np.asarray(texcoords, dtype=np.float32), np.asarray(indices, dtype=np.uint32))


def sphere_cube_projection(radius: float = 1.0, resolution: int = 10) -> MeshData:
    axes = [
        (np.array([1, 0, 0], dtype=np.float32), np.array([0, 1, 0], dtype=np.float32), np.array([0, 0, -1], dtype=np.float32)),
        (np.array([-1, 0, 0], dtype=np.float32), np.array([0, 1, 0], dtype=np.float32), np.array([0, 0, 1], dtype=np.float32)),
        (np.array([0, 1, 0], dtype=np.float32), np.array([1, 0, 0], dtype=np.float32), np.array([0, 0, 1], dtype=np.float32)),
        (np.array([0, -1, 0], dtype=np.float32), np.array([1, 0, 0], dtype=np.float32), np.array([0, 0, -1], dtype=np.float32)),
        (np.array([0, 0, 1], dtype=np.float32), np.array([1, 0, 0], dtype=np.float32), np.array([0, 1, 0], dtype=np.float32)),
        (np.array([0, 0, -1], dtype=np.float32), np.array([-1, 0, 0], dtype=np.float32), np.array([0, 1, 0], dtype=np.float32)),
    ]
    positions = []
    normals = []
    colors = []
    texcoords = []
    indices = []
    offset = 0
    grid = np.linspace(-1.0, 1.0, resolution + 1, dtype=np.float32)

    for normal_axis, axis_u, axis_v in axes:
        for v in grid:
            for u in grid:
                point = normal_axis + axis_u * u + axis_v * v
                point = point / np.linalg.norm(point)
                positions.append(point * radius)
                normals.append(point)
                texcoords.append([(u + 1.0) * 0.5, (v + 1.0) * 0.5])
                colors.append(0.5 + 0.5 * point)

        winding_positive = np.dot(np.cross(axis_v, axis_u), normal_axis) > 0.0
        stride = resolution + 1
        for j in range(resolution):
            for i in range(resolution):
                a = offset + j * stride + i
                b = a + 1
                c = a + stride
                d = c + 1
                if winding_positive:
                    indices.extend([a, c, b, b, c, d])
                else:
                    indices.extend([a, b, c, b, d, c])
        offset += stride * stride

    return MeshData(
        np.asarray(positions, dtype=np.float32),
        np.asarray(colors, dtype=np.float32),
        normalize_rows(np.asarray(normals, dtype=np.float32)),
        np.asarray(texcoords, dtype=np.float32),
        np.asarray(indices, dtype=np.uint32),
    )


def sphere_icosphere(radius: float = 1.0, subdivisions: int = 5) -> MeshData:
    """Subdivide a regular tetrahedron, then normalize vertices onto the sphere."""
    positions = np.array([
        [1.0, 1.0, 1.0],
        [-1.0, -1.0, 1.0],
        [-1.0, 1.0, -1.0],
        [1.0, -1.0, -1.0],
    ], dtype=np.float64)
    positions /= np.linalg.norm(positions, axis=1, keepdims=True)

    faces = np.array([
        [0, 1, 2],
        [0, 3, 1],
        [0, 2, 3],
        [1, 3, 2],
    ], dtype=np.uint32)

    for _ in range(subdivisions):
        midpoint_cache = {}
        verts = positions.tolist()

        def midpoint(i0: int, i1: int) -> int:
            key = tuple(sorted((int(i0), int(i1))))
            if key in midpoint_cache:
                return midpoint_cache[key]
            mid = (positions[key[0]] + positions[key[1]]) * 0.5
            mid = mid / np.linalg.norm(mid)
            verts.append(mid.tolist())
            idx = len(verts) - 1
            midpoint_cache[key] = idx
            return idx

        new_faces = []
        for a, b, c in faces:
            ab = midpoint(a, b)
            bc = midpoint(b, c)
            ca = midpoint(c, a)
            new_faces.extend([
                [a, ab, ca],
                [ab, b, bc],
                [ca, bc, c],
                [ab, bc, ca],
            ])

        positions = np.asarray(verts, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.uint32)

    normals = normalize_rows(positions.astype(np.float32))
    u = 0.5 + np.arctan2(normals[:, 2], normals[:, 0]) / (2.0 * np.pi)
    v = 0.5 - np.arcsin(normals[:, 1]) / np.pi
    texcoords = np.stack([u, v], axis=1).astype(np.float32)
    colors = (0.5 + 0.5 * normals).astype(np.float32)
    return MeshData((normals * radius).astype(np.float32), colors, normals, texcoords, faces.reshape(-1))


def sphere_mesh(method: str = "latlong", radius: float = 1.0) -> MeshData:
    if method == "cube":
        return sphere_cube_projection(radius=radius)
    if method == "icosphere":
        return sphere_icosphere(radius=radius)
    return sphere_latlong(radius=radius)