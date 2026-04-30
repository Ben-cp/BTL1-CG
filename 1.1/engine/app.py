from __future__ import annotations

import os
import sys
import time
import numpy as np
import OpenGL.GL as GL
import glfw
from tkinter import filedialog

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(ROOT)
for path in (ROOT, PARENT):
    if path not in sys.path:
        sys.path.insert(0, path)

from .cameras import OrbitCamera, FreeCamera
from .fbo import DepthFramebuffer
from .gui import GuiController
from .lights import SceneLighting
from .materials import RenderMode, ViewerState
from .raycast import screen_to_world_ray
from .scene import (
    build_empty_scene,
    make_primitive_object,
    build_surface_object,
    load_render_object,
    DEFAULT_SURFACE_EXPRESSION,
)
from .scene_editor import SceneEditor


class DemoApp:
    TRANSLATE_PIXELS_TO_WORLD = 0.0025
    ROTATE_DEGREES_PER_PIXEL = 0.35
    SCALE_STEP = 0.08
    CLICK_DISTANCE_THRESHOLD = 4.0

    def __init__(self, width: int = 1360, height: int = 820):
        if not glfw.init():
            raise RuntimeError('GLFW could not be initialised.')
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, GL.GL_TRUE)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.DOUBLEBUFFER, True)
        glfw.window_hint(glfw.DEPTH_BITS, 24)
        self.win = glfw.create_window(width, height, 'BTL P1.1 - Scene Editor', None, None)
        if not self.win:
            glfw.terminate()
            raise RuntimeError('Failed to create GLFW window.')
        glfw.make_context_current(self.win)
        glfw.swap_interval(1)
        self.shader_dir = os.path.join(ROOT, 'shaders')
        self.asset_dir = os.path.join(ROOT, 'assets')
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LESS)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glClearColor(0.0, 0.0, 0.0, 1.0)
        self.viewer_state = ViewerState()

        self.scene_editor: SceneEditor = build_empty_scene()

        self.lighting = SceneLighting()
        self.gui = GuiController(self.win, self.lighting, self.viewer_state)
        self.gui.bind_ctrl_handlers(self._on_ctrl_press, self._on_ctrl_release)
        self.orbit_camera = OrbitCamera()
        self.free_camera = FreeCamera()
        self.mouse_pos = (0.0, 0.0)
        self.mouse_press_pos: dict[int, tuple[float, float]] = {}
        self.gui_capture_mouse = False
        self.gui_capture_keyboard = False
        self.ctrl_held = False
        self.last_time = time.perf_counter()
        win_size = glfw.get_window_size(self.win)
        self.depth_fbo = DepthFramebuffer(self.shader_dir, win_size[0], win_size[1])
        glfw.set_key_callback(self.win, self.on_key)
        glfw.set_cursor_pos_callback(self.win, self.on_mouse_move)
        glfw.set_mouse_button_callback(self.win, self.on_mouse_click)
        glfw.set_scroll_callback(self.win, self.on_scroll)
        print('OpenGL', GL.glGetString(GL.GL_VERSION).decode(),
              '| GLSL', GL.glGetString(GL.GL_SHADING_LANGUAGE_VERSION).decode(),
              '| Renderer', GL.glGetString(GL.GL_RENDERER).decode())

    @property
    def active_camera(self):
        return self.free_camera if self.viewer_state.active_camera == 'free' else self.orbit_camera

    @property
    def secondary_camera(self):
        return self.orbit_camera if self.viewer_state.active_camera == 'free' else self.free_camera

    def _handle_add_primitive_request(self):
        req = self.gui.consume_add_primitive_request()
        if req is None:
            return
        category = req.get('category', '')
        name = req.get('name', '')
        expression = req.get('expression', DEFAULT_SURFACE_EXPRESSION) or DEFAULT_SURFACE_EXPRESSION
        try:
            if category == 'surface':
                surf_idx = self.scene_editor.find_surface()
                new_surf = build_surface_object(self.shader_dir, expression)
                if surf_idx is not None:
                    old = self.scene_editor.objects[surf_idx]
                    old.cleanup()
                    self.scene_editor.objects[surf_idx] = new_surf
                    self.scene_editor.selected_index = surf_idx
                    self.gui.set_status(f'Object Added: Surface updated ({expression})')
                else:
                    self.scene_editor.add(new_surf)
                    self.gui.set_status(f'Object Added: Surface ({expression})')
            else:
                obj = make_primitive_object(self.shader_dir, category, name, expression)
                self.scene_editor.add(obj)
                self.gui.set_status(f'Object Added: {obj.name}')
        except ValueError as exc:
            self.gui.set_status(f'Error: {exc}')
        except Exception as exc:
            self.gui.set_status(f'Error: Unexpected add failure ({exc})')

    def _handle_load_requests(self):
        paths = self.gui.consume_load_requests()
        for path in paths:
            basename = os.path.basename(path)
            try:
                obj = load_render_object(self.shader_dir, path)
                self.scene_editor.add(obj)
                self.gui.set_status(f'Object Added: {basename}')
            except Exception as exc:
                self.gui.set_status(f'Error: Cannot load {basename} ({exc})')

    def _handle_delete_request(self):
        if not self.gui.consume_delete_request():
            return
        selected = self.scene_editor.get_selected()
        if selected is None:
            self.gui.set_status('Error: No object selected to delete')
            return
        name = selected.name
        self.scene_editor.remove_selected()
        if self.scene_editor.get_selected() is None:
            self.gui.clear_transform_display()
        self.gui.set_status(f'Ready - Deleted: {name}')

    def _handle_texture_load_request(self):
        if not self.gui.consume_texture_load_request():
            return
        selected = self.scene_editor.get_selected()
        if selected is None:
            self.gui.set_status('Error: No object selected - select an object before loading a texture')
            return
        path = filedialog.askopenfilename(
            parent=self.gui.root,
            title='Select texture image',
            filetypes=[
                ('Image files', '*.png *.jpg *.jpeg'),
                ('PNG files', '*.png'),
                ('JPEG files', '*.jpg *.jpeg'),
                ('All files', '*.*'),
            ],
        )
        if not path:
            return
        basename = os.path.basename(path)
        try:
            selected.load_texture(path)
            self.gui.set_status(f'Ready - Texture applied to {selected.name}: {basename}')
        except Exception as exc:
            self.gui.set_status(f'Error: Cannot load texture {basename} ({exc})')

    def _handle_toggle_visible_request(self):
        if not self.gui.consume_toggle_visible_request():
            return
        selected = self.scene_editor.get_selected()
        if selected is None:
            self.gui.set_status('Error: No object selected')
            return
        selected.visible = not selected.visible
        state = 'shown' if selected.visible else 'hidden'
        self.gui.set_status(f'Ready - {selected.name} {state}')

    def _handle_transform_request(self):
        req = self.gui.consume_transform_request()
        if req is None:
            return

        if req.get('action') == 'select':
            self.scene_editor.set_selected(req.get('index'))
            selected = self.scene_editor.get_selected()
            if selected is not None:
                self.gui.update_transform_display(selected.position, selected.rotation, selected.scaling)
                self.gui.set_status(f'Selected: {selected.name}')
            else:
                self.gui.clear_transform_display()
                self.gui.set_status('Ready')
            return

        if req.get('action') != 'set':
            return
        selected = self.scene_editor.get_selected()
        if selected is None:
            self.gui.set_status('Error: No object selected - select an object in the Scene Objects list first')
            return
        kind = req['kind']
        values = np.asarray(req['values'], dtype=np.float32)
        if kind == 'T':
            selected.position = values
            label = 'Move'
        elif kind == 'R':
            selected.rotation = values
            label = 'Rotate'
        elif kind == 'S':
            selected.scaling = values
            label = 'Scale'
        else:
            self.gui.set_status(f"Error: Unknown transform '{kind}'")
            return
        self.gui.set_status(f'Ready - {label} applied to {selected.name}')

    def _on_ctrl_press(self):
        self.ctrl_held = True

    def _on_ctrl_release(self):
        self.ctrl_held = False
        selected = self.scene_editor.get_selected()
        if selected is not None:
            self.gui.set_status(f'Selected: {selected.name}')

    def _is_ctrl_key(self, key: int) -> bool:
        return key in (glfw.KEY_LEFT_CONTROL, glfw.KEY_RIGHT_CONTROL)

    def _local_transform_enabled(self) -> bool:
        return self.ctrl_held and self.scene_editor.get_selected() is not None

    def _camera_distance_to_selected(self, selected) -> float:
        camera_pos = self.active_camera.world_position()
        return max(float(np.linalg.norm(camera_pos - selected.world_center())), 1.0)

    def _pick_object_at(self, mouse_pos: tuple[float, float]) -> None:
        width, height = glfw.get_window_size(self.win)
        projection = self.active_camera.projection_matrix((width, height))
        view = self.active_camera.view_matrix()
        ray = screen_to_world_ray(mouse_pos[0], mouse_pos[1], width, height, projection, view)

        best_index = None
        best_distance = None
        for index, obj in enumerate(self.scene_editor.objects):
            hit = obj.intersect_ray(ray)
            if hit is None:
                continue
            distance, _ = hit
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_index = index

        self.scene_editor.set_selected(best_index)
        selected = self.scene_editor.get_selected()
        if selected is None:
            self.gui.clear_transform_display()
            self.gui.set_status('Ready')
            return
        self.gui.update_transform_display(selected.position, selected.rotation, selected.scaling)
        self.gui.set_status(f'Selected: {selected.name}')

    def on_key(self, _win, key, _scancode, action, _mods):
        if self._is_ctrl_key(key):
            if action == glfw.RELEASE:
                self._on_ctrl_release()
            elif action in (glfw.PRESS, glfw.REPEAT):
                self._on_ctrl_press()
            return

        if action not in (glfw.PRESS, glfw.REPEAT):
            return
        if key in (glfw.KEY_ESCAPE, glfw.KEY_Q):
            glfw.set_window_should_close(self.win, True)
            return
        if self.gui_capture_keyboard:
            return
        if key == glfw.KEY_TAB:
            self.viewer_state.active_camera = 'free' if self.viewer_state.active_camera == 'orbit' else 'orbit'
            self.gui.set_status(f'Ready - Active camera: {self.viewer_state.active_camera}')
        elif key == glfw.KEY_F:
            self.viewer_state.wireframe = not self.viewer_state.wireframe
        elif key == glfw.KEY_G:
            self.viewer_state.show_depth = not self.viewer_state.show_depth
        elif key == glfw.KEY_M:
            modes = list(RenderMode)
            idx = modes.index(self.viewer_state.render_mode)
            self.viewer_state.render_mode = modes[(idx + 1) % len(modes)]
        elif glfw.KEY_1 <= key <= glfw.KEY_4:
            self.lighting.toggle(key - glfw.KEY_1)
        elif key == glfw.KEY_DELETE:
            selected = self.scene_editor.get_selected()
            if selected is not None:
                name = selected.name
                self.scene_editor.remove_selected()
                if self.scene_editor.get_selected() is None:
                    self.gui.clear_transform_display()
                self.gui.set_status(f'Ready - Deleted: {name}')

    def on_mouse_click(self, win, button, action, _mods):
        cursor_x, cursor_y = glfw.get_cursor_pos(win)
        current_pos = (cursor_x, glfw.get_window_size(win)[1] - cursor_y)
        self.mouse_pos = current_pos
        if self.gui_capture_mouse:
            return

        if action == glfw.PRESS:
            self.mouse_press_pos[button] = current_pos
            return

        if action != glfw.RELEASE:
            return

        press_pos = self.mouse_press_pos.pop(button, current_pos)
        if button != glfw.MOUSE_BUTTON_LEFT:
            return
        move_distance = float(np.linalg.norm(np.asarray(current_pos) - np.asarray(press_pos)))
        if move_distance <= self.CLICK_DISTANCE_THRESHOLD:
            self._pick_object_at(current_pos)

    def on_mouse_move(self, win, xpos, ypos):
        new_pos = (xpos, glfw.get_window_size(win)[1] - ypos)
        old = self.mouse_pos
        self.mouse_pos = new_pos
        if self.gui_capture_mouse:
            return

        selected = self.scene_editor.get_selected()
        if self._local_transform_enabled() and selected is not None:
            dx = new_pos[0] - old[0]
            dy = new_pos[1] - old[1]
            win_size = glfw.get_window_size(win)
            distance_scale = self._camera_distance_to_selected(selected) * self.TRANSLATE_PIXELS_TO_WORLD
            transformed = False
            if glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
                delta_world = np.array([dx * distance_scale, dy * distance_scale, 0.0], dtype=np.float32)
                if np.linalg.norm(delta_world) > 0.0:
                    selected.translate_world(delta_world)
                    transformed = True
            if glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS:
                if abs(dx) > 0.0:
                    selected.rotate_about_world_center((0.0, 1.0, 0.0), dx * self.ROTATE_DEGREES_PER_PIXEL)
                    transformed = True
                if abs(dy) > 0.0:
                    selected.rotate_about_world_center((1.0, 0.0, 0.0), -dy * self.ROTATE_DEGREES_PER_PIXEL)
                    transformed = True
            if transformed:
                self.gui.update_transform_display(selected.position, selected.rotation, selected.scaling)
                self.gui.set_status(f'Transforming: {selected.name} (World Space)')
                return

        if glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            self.active_camera.handle_mouse_drag(old, new_pos, glfw.get_window_size(win), glfw.MOUSE_BUTTON_LEFT)
        if glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS:
            self.active_camera.handle_mouse_drag(old, new_pos, glfw.get_window_size(win), glfw.MOUSE_BUTTON_RIGHT)

    def on_scroll(self, win, _dx, dy):
        if self.gui_capture_mouse:
            return
        selected = self.scene_editor.get_selected()
        if self._local_transform_enabled() and selected is not None:
            factor = max(0.05, 1.0 + float(dy) * self.SCALE_STEP)
            selected.scale_uniform_about_center(factor)
            self.gui.update_transform_display(selected.position, selected.rotation, selected.scaling)
            self.gui.set_status(f'Transforming: {selected.name} (World Space)')
            return
        self.active_camera.handle_scroll(dy, glfw.get_window_size(win)[1])

    def _depth_display_range(self, view):
        ranges = [obj.depth_range_hint(view) for obj in self.scene_editor.objects if obj.visible]
        if not ranges:
            clip_near, clip_far = self.active_camera.clip_planes()
            return clip_near, min(clip_far, clip_near + 10.0)

        depth_min = min(r[0] for r in ranges)
        depth_max = max(r[1] for r in ranges)
        clip_near, clip_far = self.active_camera.clip_planes()
        depth_min = max(clip_near, float(depth_min))
        depth_max = min(clip_far, float(depth_max))
        depth_max = max(depth_max, depth_min + 1e-3)
        return depth_min, depth_max

    def _draw_scene(self, projection, view, camera_pos, use_depth_pass=False, depth_range=(0.1, 10.0)):
        GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE if self.viewer_state.wireframe else GL.GL_FILL)
        selected = self.scene_editor.get_selected()
        for obj in self.scene_editor.objects:
            if use_depth_pass:
                obj.draw_depth(projection, view, depth_range[0], depth_range[1])
            else:
                obj.draw(projection, view, camera_pos, self.lighting, self.viewer_state, is_selected=obj is selected)
        GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)

    def _render_depth_pass(self, width, height):
        self.depth_fbo.resize(width, height)
        self.depth_fbo.begin()
        projection = self.active_camera.projection_matrix((width, height))
        view = self.active_camera.view_matrix()
        camera_pos = self.active_camera.world_position()
        self._draw_scene(projection, view, camera_pos, use_depth_pass=True)
        self.depth_fbo.end(width, height)

    def _render_picture_in_picture(self, width, height):
        pip_w = width // 4
        pip_h = height // 4
        x = width - pip_w - 24
        y = 24
        GL.glViewport(x, y, pip_w, pip_h)
        GL.glEnable(GL.GL_SCISSOR_TEST)
        GL.glScissor(x, y, pip_w, pip_h)
        GL.glClearColor(0.02, 0.02, 0.03, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glDisable(GL.GL_SCISSOR_TEST)
        projection = self.secondary_camera.projection_matrix((pip_w, pip_h))
        view = self.secondary_camera.view_matrix()
        self._draw_scene(projection, view, self.secondary_camera.world_position(), use_depth_pass=False)

    def _render_rgb_view(self, width, height):
        GL.glViewport(0, 0, width, height)
        GL.glClearColor(0.0, 0.0, 0.0, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        projection = self.active_camera.projection_matrix((width, height))
        view = self.active_camera.view_matrix()
        self._draw_scene(projection, view, self.active_camera.world_position(), use_depth_pass=False)
        self._render_picture_in_picture(width, height)

    def run(self):
        self.gui.clear_transform_display()
        while not glfw.window_should_close(self.win):
            now = time.perf_counter()
            dt = min(now - self.last_time, 0.05)
            self.last_time = now

            self._handle_add_primitive_request()
            self._handle_load_requests()
            self._handle_delete_request()
            self._handle_toggle_visible_request()
            self._handle_texture_load_request()
            self._handle_transform_request()

            selected = self.scene_editor.get_selected()
            if selected is not None:
                self.gui.update_transform_display(selected.position, selected.rotation, selected.scaling)
            else:
                self.gui.clear_transform_display()

            self.free_camera.update(self.win, dt)

            width, height = glfw.get_window_size(self.win)
            self._render_depth_pass(width, height)
            if self.viewer_state.show_depth:
                GL.glViewport(0, 0, width, height)
                GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
                view = self.active_camera.view_matrix()
                depth_min, depth_max = self._depth_display_range(view)
                clip_near, clip_far = self.active_camera.clip_planes()
                self.depth_fbo.draw_to_screen(clip_near, clip_far, depth_min, depth_max)
            else:
                self._render_rgb_view(width, height)

            self.gui.refresh_scene_tree(
                self.scene_editor.display_names(),
                self.scene_editor.selected_index,
            )

            gui_result = self.gui.update()
            self.gui_capture_mouse = gui_result.wants_capture_mouse
            self.gui_capture_keyboard = gui_result.wants_capture_keyboard
            glfw.swap_buffers(self.win)
            glfw.poll_events()

        self.scene_editor.clear()
        self.gui.shutdown()
        glfw.terminate()
