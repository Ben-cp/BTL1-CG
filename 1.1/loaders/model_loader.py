from __future__ import annotations

import os
import numpy as np

from geometry.mesh import MeshData, compute_vertex_normals

try:
    import trimesh  # type: ignore
except Exception:
    trimesh = None


def _fallback_load_obj(path: str) -> MeshData:
    positions = []
    texcoords = []
    normals = []
    out_positions = []
    out_texcoords = []
    out_normals = []
    indices = []
    with open(path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if parts[0] == "v":
                positions.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == "vt":
                texcoords.append([float(parts[1]), float(parts[2])])
            elif parts[0] == "vn":
                normals.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == "f":
                face = [token.split("/") for token in parts[1:]]
                for idx in range(1, len(face) - 1):
                    for corner in (face[0], face[idx], face[idx + 1]):
                        v_idx = int(corner[0]) - 1
                        out_positions.append(positions[v_idx])
                        out_texcoords.append(texcoords[int(corner[1]) - 1] if len(corner) > 1 and corner[1] else [0.0, 0.0])
                        out_normals.append(normals[int(corner[2]) - 1] if len(corner) > 2 and corner[2] else [0.0, 1.0, 0.0])
                        indices.append(len(out_positions) - 1)
    positions_np = np.asarray(out_positions, dtype=np.float32)
    texcoords_np = np.asarray(out_texcoords, dtype=np.float32)
    normals_np = np.asarray(out_normals, dtype=np.float32)
    if np.allclose(normals_np, 0.0):
        normals_np = compute_vertex_normals(positions_np, np.asarray(indices, dtype=np.uint32))
    colors = 0.5 + 0.5 * (positions_np - positions_np.min(axis=0)) / np.maximum(np.ptp(positions_np, axis=0), 1e-6)
    return MeshData(positions_np, colors.astype(np.float32), normals_np, texcoords_np, np.asarray(indices, dtype=np.uint32))


def _fallback_load_ply(path: str) -> MeshData:
    with open(path, "r", encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    vertex_count = face_count = 0
    header_end = 0
    for i, line in enumerate(lines):
        if line.startswith("element vertex"):
            vertex_count = int(line.split()[-1])
        elif line.startswith("element face"):
            face_count = int(line.split()[-1])
        elif line == "end_header":
            header_end = i + 1
            break
    vertex_lines = lines[header_end:header_end + vertex_count]
    face_lines = lines[header_end + vertex_count:header_end + vertex_count + face_count]
    positions = []
    colors = []
    for line in vertex_lines:
        parts = line.split()
        positions.append([float(parts[0]), float(parts[1]), float(parts[2])])
        if len(parts) >= 6:
            colors.append([float(parts[3]) / 255.0, float(parts[4]) / 255.0, float(parts[5]) / 255.0])
    positions_np = np.asarray(positions, dtype=np.float32)
    colors_np = np.asarray(colors, dtype=np.float32) if colors else None
    indices = []
    for line in face_lines:
        parts = [int(v) for v in line.split()]
        face = parts[1:1 + parts[0]]
        for idx in range(1, len(face) - 1):
            indices.extend([face[0], face[idx], face[idx + 1]])
    indices_np = np.asarray(indices, dtype=np.uint32)
    normals_np = compute_vertex_normals(positions_np, indices_np)
    texcoords = np.zeros((len(positions_np), 2), dtype=np.float32)
    if colors_np is None:
        colors_np = 0.5 + 0.5 * (positions_np - positions_np.min(axis=0)) / np.maximum(np.ptp(positions_np, axis=0), 1e-6)
    return MeshData(positions_np, colors_np.astype(np.float32), normals_np, texcoords, indices_np)


def load_mesh(path: str) -> MeshData:
    ext = os.path.splitext(path)[1].lower()
    if trimesh is not None:
        mesh = trimesh.load(path, force="mesh")
        if hasattr(mesh, "dump"):
            mesh = mesh.dump(concatenate=True)
        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.uint32).reshape(-1)
        normals = np.asarray(mesh.vertex_normals, dtype=np.float32) if len(mesh.vertex_normals) else compute_vertex_normals(vertices, faces)
        texcoords = np.zeros((len(vertices), 2), dtype=np.float32)
        if getattr(mesh.visual, "uv", None) is not None and len(mesh.visual.uv) == len(vertices):
            texcoords = np.asarray(mesh.visual.uv, dtype=np.float32)
        if getattr(mesh.visual, "vertex_colors", None) is not None and len(mesh.visual.vertex_colors):
            colors = np.asarray(mesh.visual.vertex_colors[:, :3], dtype=np.float32) / 255.0
        else:
            colors = 0.5 + 0.5 * (vertices - vertices.min(axis=0)) / np.maximum(np.ptp(vertices, axis=0), 1e-6)
        return MeshData(vertices, colors.astype(np.float32), normals, texcoords, faces)
    if ext == ".obj":
        return _fallback_load_obj(path)
    if ext == ".ply":
        return _fallback_load_ply(path)
    raise ValueError(f"Unsupported mesh extension: {ext}")
