from __future__ import annotations

import os
import math
import numpy as np
import OpenGL.GL as GL
from PIL import Image

from libs.buffer import VAO, UManager
from libs.shader import Shader
from libs import transform as T

from geometry.mesh import MeshData
from .materials import MaterialState
from .raycast import Ray

try:
    import trimesh  # type: ignore
except Exception:
    trimesh = None


def make_checker_texture(size: int = 128) -> np.ndarray:
    image = np.zeros((size, size, 3), dtype=np.uint8)
    for y in range(size):
        for x in range(size):
            bit = ((x // 16) + (y // 16)) % 2
            image[y, x] = (235, 228, 190) if bit == 0 else (42, 72, 118)
    return image


def _compose_model_matrix(position: np.ndarray, rotation: np.ndarray, scaling: np.ndarray) -> np.ndarray:
    model = T.translate(position)
    model = model @ T.rotate((1, 0, 0), float(rotation[0]))
    model = model @ T.rotate((0, 1, 0), float(rotation[1]))
    model = model @ T.rotate((0, 0, 1), float(rotation[2]))
    model = model @ T.scale(scaling)
    return model.astype(np.float32)


def _decompose_model_matrix(model: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    matrix = np.asarray(model, dtype=np.float32)
    position = matrix[:3, 3].astype(np.float32)

    basis = matrix[:3, :3].astype(np.float64)
    scaling = np.linalg.norm(basis, axis=0).astype(np.float32)
    safe_scaling = np.where(scaling > 1e-8, scaling, 1.0)
    rotation_matrix = basis / safe_scaling

    det = np.linalg.det(rotation_matrix)
    if det < 0.0:
        scaling[0] *= -1.0
        rotation_matrix[:, 0] *= -1.0

    sy = float(np.clip(rotation_matrix[0, 2], -1.0, 1.0))
    ry = math.asin(sy)
    cy = math.cos(ry)
    if abs(cy) > 1e-6:
        rx = math.atan2(-rotation_matrix[1, 2], rotation_matrix[2, 2])
        rz = math.atan2(-rotation_matrix[0, 1], rotation_matrix[0, 0])
    else:
        rx = math.atan2(rotation_matrix[2, 1], rotation_matrix[1, 1])
        rz = 0.0

    rotation = np.degrees(np.array([rx, ry, rz], dtype=np.float64)).astype(np.float32)
    return position, rotation, scaling.astype(np.float32)


def _triangle_indices(mesh: MeshData) -> np.ndarray:
    if mesh.indices is None:
        return np.arange(len(mesh.positions), dtype=np.int64).reshape(-1, 3)
    return np.asarray(mesh.indices, dtype=np.int64).reshape(-1, 3)


class SceneObject:
    def __init__(self, name: str, mesh: MeshData, shader_dir: str, material: MaterialState | None = None,
                 object_type: str = 'file'):
        self.name = name
        self.object_type = object_type
        self.mesh = mesh.finalized()
        self.material_state = material or MaterialState()
        self._position = np.zeros(3, dtype=np.float32)
        self._rotation = np.zeros(3, dtype=np.float32)
        self._scaling = np.ones(3, dtype=np.float32)
        self._model_matrix = _compose_model_matrix(self._position, self._rotation, self._scaling)
        self.visible = True
        self.shader = Shader(os.path.join(shader_dir, 'unified.vert'), os.path.join(shader_dir, 'unified.frag'))
        self.depth_shader = Shader(os.path.join(shader_dir, 'depth_only.vert'), os.path.join(shader_dir, 'depth_only.frag'))
        self.uma = UManager(self.shader)
        self.depth_uma = UManager(self.depth_shader)
        self.vao = VAO()
        self.texture_id = None
        self._trimesh = self._build_pick_mesh()
        self._triangles = None if self._trimesh is not None else self.mesh.positions[_triangle_indices(self.mesh)]
        self._local_center = self._compute_local_center()

    @property
    def position(self) -> np.ndarray:
        return self._position.copy()

    @position.setter
    def position(self, value) -> None:
        self._position = np.asarray(value, dtype=np.float32)
        self._sync_model_from_components()

    @property
    def rotation(self) -> np.ndarray:
        return self._rotation.copy()

    @rotation.setter
    def rotation(self, value) -> None:
        self._rotation = np.asarray(value, dtype=np.float32)
        self._sync_model_from_components()

    @property
    def scaling(self) -> np.ndarray:
        return self._scaling.copy()

    @scaling.setter
    def scaling(self, value) -> None:
        self._scaling = np.asarray(value, dtype=np.float32)
        self._sync_model_from_components()

    @property
    def model_matrix(self) -> np.ndarray:
        return self._model_matrix.copy()

    def setup(self):
        self.vao.add_vbo(0, self.mesh.positions, ncomponents=3, stride=0, offset=None)
        self.vao.add_vbo(1, self.mesh.colors, ncomponents=3, stride=0, offset=None)
        self.vao.add_vbo(2, self.mesh.normals, ncomponents=3, stride=0, offset=None)
        self.vao.add_vbo(3, self.mesh.texcoords, ncomponents=2, stride=0, offset=None)
        if self.mesh.indices is not None:
            self.vao.add_ebo(self.mesh.indices)
        if self.material_state.texture_image is not None:
            self._upload_texture_image(self.material_state.texture_image)
        return self

    def _upload_texture_image(self, image: np.ndarray) -> None:
        image = np.asarray(image, dtype=np.uint8)
        if image.ndim != 3 or image.shape[2] not in (3, 4):
            raise ValueError('Texture image must have 3 (RGB) or 4 (RGBA) channels')
        internal_format = GL.GL_RGBA if image.shape[2] == 4 else GL.GL_RGB
        pixel_format = GL.GL_RGBA if image.shape[2] == 4 else GL.GL_RGB
        if self.texture_id is None:
            self.texture_id = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.texture_id)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_REPEAT)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_REPEAT)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexImage2D(
            GL.GL_TEXTURE_2D,
            0,
            internal_format,
            image.shape[1],
            image.shape[0],
            0,
            pixel_format,
            GL.GL_UNSIGNED_BYTE,
            image,
        )
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)

    def load_texture(self, image_path: str) -> None:
        with Image.open(image_path) as texture_image:
            flipped = texture_image.transpose(Image.FLIP_TOP_BOTTOM)
            image = np.asarray(flipped.convert('RGBA'), dtype=np.uint8)
        if self.texture_id is not None:
            GL.glDeleteTextures(1, [self.texture_id])
            self.texture_id = None
        self._upload_texture_image(image)

    def _sync_model_from_components(self) -> None:
        self._model_matrix = _compose_model_matrix(self._position, self._rotation, self._scaling)

    def set_model_matrix(self, model: np.ndarray) -> None:
        self._model_matrix = np.asarray(model, dtype=np.float32)
        self._position, self._rotation, self._scaling = _decompose_model_matrix(self._model_matrix)

    def translate_world(self, delta_world: np.ndarray) -> None:
        transform = T.translate(np.asarray(delta_world, dtype=np.float32))
        self.set_model_matrix(transform @ self._model_matrix)

    def rotate_about_world_center(self, axis_world: tuple[float, float, float], angle_deg: float) -> None:
        center = self.world_center()
        rotation = T.translate(center) @ T.rotate(axis_world, float(angle_deg)) @ T.translate(-center)
        self.set_model_matrix(rotation @ self._model_matrix)

    def scale_uniform_about_center(self, factor: float) -> None:
        scale = max(float(factor), 0.05)
        center = self.world_center()
        transform = T.translate(center) @ T.scale(scale, scale, scale) @ T.translate(-center)
        self.set_model_matrix(transform @ self._model_matrix)

    def world_center(self) -> np.ndarray:
        local_center_h = np.append(self._local_center, 1.0).astype(np.float32)
        center = self._model_matrix @ local_center_h
        return center[:3].astype(np.float32)

    def _compute_local_center(self) -> np.ndarray:
        if self._trimesh is not None:
            return np.asarray(self._trimesh.bounding_box.centroid, dtype=np.float32)
        bounds_min = self.mesh.positions.min(axis=0)
        bounds_max = self.mesh.positions.max(axis=0)
        return ((bounds_min + bounds_max) * 0.5).astype(np.float32)

    def depth_range_hint(self, view: np.ndarray):
        model = self.model_matrix
        positions_h = np.concatenate([self.mesh.positions, np.ones((len(self.mesh.positions), 1), dtype=np.float32)], axis=1)
        world = positions_h @ model.T
        view_space = world @ view.T
        depths = -view_space[:, 2]
        depths = depths[np.isfinite(depths)]
        if depths.size == 0:
            return 0.1, 10.0
        depth_min = max(0.05, float(depths.min()))
        depth_max = max(depth_min + 1e-3, float(depths.max()))
        span = max(depth_max - depth_min, 0.25)
        margin = max(0.05, span * 0.12)
        return max(0.05, depth_min - margin), depth_max + margin

    def draw(self, projection, view, camera_pos, lighting, viewer_state, is_selected=False):
        if not self.visible:
            return
        GL.glUseProgram(self.shader.render_idx)
        self._set_culling()
        model = self.model_matrix
        self.uma.upload_uniform_matrix4fv(projection, 'projection', True)
        self.uma.upload_uniform_matrix4fv(view, 'view', True)
        self.uma.upload_uniform_matrix4fv(model, 'model', True)
        self.uma.upload_uniform_vector3fv(np.asarray(camera_pos, dtype=np.float32), 'u_camera_pos')
        self.uma.upload_uniform_vector3fv(self.material_state.base_color.astype(np.float32), 'u_base_color')
        self.uma.upload_uniform_scalar1i(int(viewer_state.render_mode), 'u_render_mode')
        self.uma.upload_uniform_scalar1i(1 if self.texture_id is not None else 0, 'u_use_texture')
        self.uma.upload_uniform_scalar1f(0.35 if is_selected else 0.0, 'u_highlight_mix')
        self.uma.upload_uniform_vector3fv(np.array([1.0, 0.86, 0.25], dtype=np.float32), 'u_highlight_color')
        lighting.upload(self.uma, self.material_state.material)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.texture_id if self.texture_id is not None else 0)
        self.uma.upload_uniform_scalar1i(0, 'u_texture')
        self.vao.activate()
        if self.mesh.indices is not None:
            GL.glDrawElements(GL.GL_TRIANGLES, int(self.mesh.indices.size), GL.GL_UNSIGNED_INT, None)
        else:
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, len(self.mesh.positions))
        self.vao.deactivate()
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)

    def draw_depth(self, projection, view, depth_near, depth_far):
        if not self.visible:
            return
        GL.glUseProgram(self.depth_shader.render_idx)
        model = self.model_matrix
        self.depth_uma.upload_uniform_matrix4fv(projection, 'projection', True)
        self.depth_uma.upload_uniform_matrix4fv(view, 'view', True)
        self.depth_uma.upload_uniform_matrix4fv(model, 'model', True)
        self.depth_uma.upload_uniform_scalar1f(float(depth_near), 'u_depth_near')
        self.depth_uma.upload_uniform_scalar1f(float(depth_far), 'u_depth_far')
        self.vao.activate()
        if self.mesh.indices is not None:
            GL.glDrawElements(GL.GL_TRIANGLES, int(self.mesh.indices.size), GL.GL_UNSIGNED_INT, None)
        else:
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, len(self.mesh.positions))
        self.vao.deactivate()

    def intersect_ray(self, ray: Ray) -> tuple[float, np.ndarray] | None:
        if not self.visible:
            return None

        inv_model = np.linalg.inv(self._model_matrix)
        local_origin_h = inv_model @ np.append(ray.origin, 1.0)
        local_dir_h = inv_model @ np.append(ray.direction, 0.0)
        local_origin = local_origin_h[:3].astype(np.float32)
        local_dir = local_dir_h[:3].astype(np.float32)
        local_dir_norm = float(np.linalg.norm(local_dir))
        if local_dir_norm <= 1e-8:
            return None
        local_dir = (local_dir / local_dir_norm).astype(np.float32)

        local_hit = self._intersect_local(local_origin, local_dir)
        if local_hit is None:
            return None

        world_hit = (self._model_matrix @ np.append(local_hit, 1.0))[:3].astype(np.float32)
        distance = float(np.dot(world_hit - ray.origin, ray.direction))
        if distance < 0.0:
            return None
        return distance, world_hit

    def _intersect_local(self, local_origin: np.ndarray, local_dir: np.ndarray) -> np.ndarray | None:
        if self._trimesh is not None:
            try:
                locations, _, _ = self._trimesh.ray.intersects_location(
                    ray_origins=local_origin.reshape(1, 3),
                    ray_directions=local_dir.reshape(1, 3),
                    multiple_hits=True,
                )
                if len(locations):
                    distances = np.dot(locations - local_origin, local_dir)
                    positive = distances >= 0.0
                    if np.any(positive):
                        idx = int(np.argmin(distances[positive]))
                        return np.asarray(locations[positive][idx], dtype=np.float32)
            except Exception:
                pass
        return self._fallback_intersect_local(local_origin, local_dir)

    def _fallback_intersect_local(self, local_origin: np.ndarray, local_dir: np.ndarray) -> np.ndarray | None:
        if self._triangles is None or len(self._triangles) == 0:
            return None
        best_t = None
        best_hit = None
        eps = 1e-7
        for triangle in self._triangles:
            v0, v1, v2 = triangle
            edge1 = v1 - v0
            edge2 = v2 - v0
            pvec = np.cross(local_dir, edge2)
            det = float(np.dot(edge1, pvec))
            if abs(det) < eps:
                continue
            inv_det = 1.0 / det
            tvec = local_origin - v0
            u = float(np.dot(tvec, pvec) * inv_det)
            if u < 0.0 or u > 1.0:
                continue
            qvec = np.cross(tvec, edge1)
            v = float(np.dot(local_dir, qvec) * inv_det)
            if v < 0.0 or u + v > 1.0:
                continue
            t = float(np.dot(edge2, qvec) * inv_det)
            if t < eps:
                continue
            if best_t is None or t < best_t:
                best_t = t
                best_hit = local_origin + local_dir * t
        if best_hit is None:
            return None
        return best_hit.astype(np.float32)

    def _build_pick_mesh(self):
        if trimesh is None:
            return None
        faces = _triangle_indices(self.mesh)
        try:
            return trimesh.Trimesh(vertices=self.mesh.positions, faces=faces, process=False)
        except Exception:
            return None

    def cleanup(self):
        if self.texture_id is not None:
            try:
                GL.glDeleteTextures(1, [self.texture_id])
            except Exception:
                pass
            self.texture_id = None
        if self.vao is not None:
            try:
                GL.glDeleteVertexArrays(1, [self.vao.vao])
                for vbo in getattr(self.vao, 'vbos', []):
                    GL.glDeleteBuffers(1, [vbo])
                if getattr(self.vao, 'ebo', None) is not None:
                    GL.glDeleteBuffers(1, [self.vao.ebo])
                self.vao.vao = 0
            except Exception:
                pass
            self.vao = None

    def _set_culling(self):
        if self.material_state.double_sided:
            GL.glDisable(GL.GL_CULL_FACE)
        else:
            GL.glEnable(GL.GL_CULL_FACE)
            GL.glCullFace(GL.GL_BACK)


RenderObject = SceneObject
