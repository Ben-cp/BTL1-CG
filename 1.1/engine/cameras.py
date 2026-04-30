from __future__ import annotations

import math
import numpy as np
import glfw

from libs import transform as T
from libs.transform import Trackball


class OrbitCamera:
    def __init__(self):
        self.trackball = Trackball(yaw=20.0, pitch=-15.0, roll=0.0, distance=7.0)

    def view_matrix(self):
        return self.trackball.view_matrix()

    def projection_matrix(self, size):
        return self.trackball.projection_matrix(size)

    def clip_planes(self) -> tuple[float, float]:
        z_range = np.array([0.1, 100.0], dtype=np.float32) * float(self.trackball.distance)
        near = max(float(z_range[0]), 0.05)
        far = max(float(z_range[1]), near + 1e-3)
        return near, far

    def handle_mouse_drag(self, old, new, win_size, button):
        if button == glfw.MOUSE_BUTTON_LEFT:
            self.trackball.drag(old, new, win_size)
        elif button == glfw.MOUSE_BUTTON_RIGHT:
            self.trackball.pan(old, new)

    def handle_scroll(self, delta_y, win_h):
        self.trackball.zoom(delta_y, win_h)

    def world_position(self) -> np.ndarray:
        inv_view = np.linalg.inv(self.view_matrix())
        return inv_view[:3, 3].astype(np.float32)


class FreeCamera:
    def __init__(self):
        self.position = np.array([2.5, 1.8, 4.8], dtype=np.float32)
        self.yaw = -120.0
        self.pitch = -15.0
        self.near = 0.1
        self.far = 150.0
        self.move_speed = 3.6
        self.look_sensitivity = 0.18
        self._front = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        self._up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        self._right = np.cross(self._front, self._up).astype(np.float32)
        self._update_vectors()

    def _update_vectors(self):
        yaw_r = math.radians(self.yaw)
        pitch_r = math.radians(self.pitch)
        front = np.array([math.cos(yaw_r) * math.cos(pitch_r), math.sin(pitch_r), math.sin(yaw_r) * math.cos(pitch_r)], dtype=np.float32)
        front /= np.linalg.norm(front)
        self._front = front
        self._right = np.cross(self._front, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        self._right /= np.linalg.norm(self._right)
        self._up = np.cross(self._right, self._front)
        self._up /= np.linalg.norm(self._up)

    def update(self, win, dt):
        velocity = self.move_speed * dt
        if glfw.get_key(win, glfw.KEY_LEFT_SHIFT) == glfw.PRESS:
            velocity *= 2.0
        if glfw.get_key(win, glfw.KEY_W) == glfw.PRESS:
            self.position += self._front * velocity
        if glfw.get_key(win, glfw.KEY_S) == glfw.PRESS:
            self.position -= self._front * velocity
        if glfw.get_key(win, glfw.KEY_A) == glfw.PRESS:
            self.position -= self._right * velocity
        if glfw.get_key(win, glfw.KEY_D) == glfw.PRESS:
            self.position += self._right * velocity
        if glfw.get_key(win, glfw.KEY_E) == glfw.PRESS:
            self.position += self._up * velocity
        if glfw.get_key(win, glfw.KEY_C) == glfw.PRESS:
            self.position -= self._up * velocity

    def handle_mouse_drag(self, old, new, win_size, button):
        if button == glfw.MOUSE_BUTTON_LEFT:
            dx = new[0] - old[0]
            dy = new[1] - old[1]
            self.yaw += dx * self.look_sensitivity
            self.pitch += dy * self.look_sensitivity
            self.pitch = float(np.clip(self.pitch, -89.0, 89.0))
            self._update_vectors()
        elif button == glfw.MOUSE_BUTTON_RIGHT:
            dx = new[0] - old[0]
            dy = new[1] - old[1]
            self.position += (-self._right * dx + self._up * dy) * 0.01

    def handle_scroll(self, delta_y, win_h):
        self.position += self._front * float(delta_y) * 0.25

    def view_matrix(self):
        return T.lookat(self.position, self.position + self._front, self._up)

    def projection_matrix(self, size):
        return T.perspective(45.0, size[0] / max(size[1], 1), self.near, self.far)

    def clip_planes(self) -> tuple[float, float]:
        return float(self.near), float(self.far)

    def world_position(self) -> np.ndarray:
        return self.position.astype(np.float32)