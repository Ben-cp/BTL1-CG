"""
main.py — SGD Visualiser (v3: constant-velocity + deque motion controller).

Motion architecture
-------------------
Each agent maintains:
  pos_queue   : deque of rendered-space waypoints (pre-computed optimizer steps)
  cur_target  : the waypoint currently being travelled to
  visual_pos  : the rendered position drawn this frame (moves at constant V)

Per frame:
  1. While len(queue) < BUFFER_SIZE and opt not converged: step optimizer,
     push new waypoint onto queue.  Runs N times if needed (pre-fill on start).
  2. direction = normalize(cur_target - visual_pos)
     step_dist  = V * dt  (constant velocity)
  3. Move visual_pos by min(step_dist, remaining_dist) along direction.
     If step_dist >= remaining_dist (arrived):
       → snap to cur_target
       → seamlessly pop next from queue as new cur_target (no pause!)
       → apply any remaining step_dist toward new cur_target
  4. Rolling: update_roll(old_v, new_v, n_substeps=1) for per-frame delta.
  5. Agent drawn at visual_pos via draw_rendered().

GUI slider "Anim Speed (V)": 1..100 → V = 0.05..5.0 world-units/sec.
"""

import os
import sys
from collections import deque

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import glfw
import numpy as np
import OpenGL.GL as GL

import libs.transform as T
from libs.camera import Camera

from functions import (FUNCTIONS, FUNCTION_NAMES, compute_y_range, log_y)
from optimizer  import BatchGD, SGD, MiniBatchSGD, MomentumGD, NesterovGD, Adam
from scene      import (WireframeSurface, ContourPlot, GridRenderer,
                        TrajectoryRenderer, ProjectedTrajectoryRenderer,
                        AgentSphere, ProjectionLine, StartMarker)
from gui        import ControlPanel


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WIN_W, WIN_H   = 1000, 900
CONTOUR_OFFSET = 0.08
BUFFER_SIZE    = 20     # how many steps to pre-compute ahead
FREE_CAM_SPEED = 6.0


# ---------------------------------------------------------------------------
# Camera helper
# ---------------------------------------------------------------------------

def _top_down_camera():
    return Camera.place(
        T.vec(0.0, 14.0, 0.001),
        T.vec(0.0, 0.0, 0.0),
        T.vec(0.0, 0.0, -1.0))


class FreeCamera:
    def __init__(self, eye=(8.0, 6.5, 8.0), yaw_deg=-135.0, pitch_deg=-28.0,
                 fov_deg=35.0):
        self.default_eye = np.array(eye, dtype=np.float32)
        self.default_yaw = float(yaw_deg)
        self.default_pitch = float(pitch_deg)
        self.default_fov = float(fov_deg)
        self.reset()

    def reset(self):
        self.eye = self.default_eye.copy()
        self.yaw = self.default_yaw
        self.pitch = self.default_pitch
        self.fov = self.default_fov

    def projection_matrix(self, winsize):
        aspect = winsize[0] / max(winsize[1], 1)
        return T.perspective(self.fov, aspect, 0.1, 100.0).astype(np.float32)

    def view_matrix(self):
        forward = self.forward()
        target = self.eye + forward
        return T.lookat(self.eye, target, T.vec(0.0, 1.0, 0.0)).astype(np.float32)

    def forward(self):
        yaw = np.radians(self.yaw)
        pitch = np.radians(self.pitch)
        return np.array([
            np.cos(pitch) * np.cos(yaw),
            np.sin(pitch),
            np.cos(pitch) * np.sin(yaw),
        ], dtype=np.float32)

    def right(self):
        forward = self.forward()
        right = np.cross(forward, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        norm = np.linalg.norm(right)
        return right / max(norm, 1e-8)

    def up(self):
        right = self.right()
        forward = self.forward()
        up = np.cross(right, forward)
        norm = np.linalg.norm(up)
        return up / max(norm, 1e-8)

    def move(self, direction, amount):
        self.eye = self.eye + direction * amount

    def look(self, delta_x, delta_y, sensitivity=0.15):
        self.yaw += float(delta_x) * sensitivity
        self.pitch -= float(delta_y) * sensitivity
        self.pitch = float(np.clip(self.pitch, -89.0, 89.0))

    def zoom(self, delta, sensitivity=2.0):
        self.fov -= float(delta) * sensitivity
        self.fov = float(np.clip(self.fov, 15.0, 75.0))

    def set_pose(self, eye, forward):
        eye = np.asarray(eye, dtype=np.float32)
        forward = np.asarray(forward, dtype=np.float32)
        norm = float(np.linalg.norm(forward))
        if norm < 1e-8:
            return
        forward = forward / norm
        self.eye = eye
        self.yaw = float(np.degrees(np.arctan2(forward[2], forward[0])))
        self.pitch = float(np.degrees(np.arcsin(np.clip(forward[1], -1.0, 1.0))))


# ---------------------------------------------------------------------------
# Ray-cast: screen pixel → (X, Z) on Y = y_plane
# ---------------------------------------------------------------------------

def _ray_cast_y_plane(px, py, win_w, win_h, projection, view, y_plane=0.0):
    ndc_x = (2.0 * px / win_w) - 1.0
    ndc_y = (2.0 * py / win_h) - 1.0
    inv_proj = np.linalg.inv(projection.astype(np.float64))
    inv_view = np.linalg.inv(view.astype(np.float64))

    def to_world(ndc):
        vs = inv_proj @ ndc; vs /= vs[3]
        w  = inv_view @ vs;  w  /= w[3]
        return w[:3]

    ro = to_world(np.array([ndc_x, ndc_y, -1.0, 1.0]))
    re = to_world(np.array([ndc_x, ndc_y,  1.0, 1.0]))
    rd = re - ro; rd /= (np.linalg.norm(rd) + 1e-15)
    if abs(rd[1]) < 1e-9:
        return None
    t   = (y_plane - ro[1]) / rd[1]
    hit = ro + t * rd
    return float(hit[0]), float(hit[2])


# ---------------------------------------------------------------------------
# Simulation controller
# ---------------------------------------------------------------------------

class Simulation:
    OPT_CLASSES = [BatchGD, SGD, MiniBatchSGD, MomentumGD, NesterovGD, Adam]
    OPT_LABELS  = [cls.LABEL for cls in OPT_CLASSES]
    OPT_COLORS  = [cls.COLOR for cls in OPT_CLASSES]

    def __init__(self, fn_config, state):
        self.fn_config = fn_config
        self._state    = state
        self.x0 = 0.0
        self.z0 = 0.0
        self._opts = []
        self._build(fn_config)

    def _build(self, fn_config):
        s = self._state
        self.fn_config = fn_config
        common = dict(x0=self.x0, z0=self.z0,
                      learning_rate=s.learning_rate,
                      fn_config=fn_config,
                      max_steps=int(s.max_steps))
        self._opts = [
            BatchGD(**common),
            SGD(**common, noise_scale=s.noise_scale),
            MiniBatchSGD(**common, batch_size=max(1, int(s.batch_size)),
                         noise_scale=s.noise_scale),
            MomentumGD(**common, momentum=s.momentum),
            NesterovGD(**common, momentum=s.momentum),
            Adam(**common, beta1=s.beta1, beta2=s.beta2, epsilon=s.epsilon),
        ]

    def reset(self, fn_config=None, x0=None, z0=None):
        if x0 is not None: self.x0 = float(x0)
        if z0 is not None: self.z0 = float(z0)
        self._build(fn_config or self.fn_config)

    @property
    def opts(self):
        return self._opts


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _compute_floor(fn_config):
    y_raw_min, _ = compute_y_range(fn_config["fn"],
                                   fn_config["x_range"],
                                   fn_config["z_range"])
    return float(log_y(y_raw_min)) - CONTOUR_OFFSET


def _make_render_pos(raw_pos):
    x, y_raw, z = raw_pos
    return np.array([x, float(log_y(y_raw)), z], dtype=np.float64)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # ---- Tkinter (main thread — no daemon thread) ----
    panel = ControlPanel(FUNCTION_NAMES, Simulation.OPT_LABELS)
    panel.build()

    # ---- GLFW ----
    if not glfw.init():
        raise RuntimeError("GLFW could not initialise.")
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, GL.GL_TRUE)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.RESIZABLE, False)
    glfw.window_hint(glfw.DEPTH_BITS, 16)
    glfw.window_hint(glfw.DOUBLEBUFFER, True)

    win = glfw.create_window(WIN_W, WIN_H, "SGD Optimiser Visualiser", None, None)
    glfw.make_context_current(win)
    print("OpenGL", GL.glGetString(GL.GL_VERSION).decode(),
          "| GLSL",  GL.glGetString(GL.GL_SHADING_LANGUAGE_VERSION).decode())

    GL.glClearColor(0.06, 0.06, 0.10, 1.0)
    GL.glEnable(GL.GL_DEPTH_TEST)
    GL.glDepthFunc(GL.GL_LESS)
    GL.glEnable(GL.GL_BLEND)
    GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)

    # ---- Initial scene ----
    fn_config      = FUNCTIONS[FUNCTION_NAMES[0]]
    y_floor_render = _compute_floor(fn_config)

    surface    = WireframeSurface()
    contour    = ContourPlot()
    grid       = GridRenderer()
    surface.build(fn_config)
    contour.build(fn_config, y_floor_render)
    grid.build(fn_config["x_range"], fn_config["z_range"], y_floor_render)

    sim        = Simulation(fn_config, panel.state)
    agents     = [AgentSphere(c).setup()                           for c in Simulation.OPT_COLORS]
    trajs      = [TrajectoryRenderer(c)                            for c in Simulation.OPT_COLORS]
    proj_trajs = [ProjectedTrajectoryRenderer(c, y_floor_render)   for c in Simulation.OPT_COLORS]
    proj_lines = [ProjectionLine(c, y_floor_render)                for c in Simulation.OPT_COLORS]
    marker     = StartMarker(y_floor_render)

    # ---- Camera + state ----
    trackball  = _top_down_camera()
    free_cam   = FreeCamera()
    mouse_pos  = [0.0, 0.0]
    key_down   = set()
    _running   = [False]
    _click_mode= [True]
    _start_set = [False]
    _view_mode = [1]   # 1 = PiP (default)  |  2 = Split  |  3 = Contour Only

    # ---- Per-agent motion state ----
    # visual_pos : rendered-space position drawn each frame
    # cur_target : rendered-space waypoint currently travelling toward
    # pos_queue  : deque of upcoming rendered-space waypoints
    def _init_motion_state():
        vp, ct, pq = [], [], []
        for opt in sim.opts:
            rp = _make_render_pos(opt.current_position())
            vp.append(rp.copy())
            ct.append(rp.copy())
            pq.append(deque())
        return vp, ct, pq

    visual_pos, cur_target, pos_queues = _init_motion_state()

    # ---- Scene rebuild helper ----
    def _rebuild(fc):
        nonlocal y_floor_render, fn_config
        fn_config      = fc
        y_floor_render = _compute_floor(fc)
        surface.build(fc)
        contour.build(fc, y_floor_render)
        grid.build(fc["x_range"], fc["z_range"], y_floor_render)
        marker.y_floor_render = y_floor_render + 0.02
        for p  in proj_lines:  p.y_floor_render  = y_floor_render
        for pt in proj_trajs:  pt.y_floor_render  = y_floor_render

    def _reset_to_start_selection_view():
        nonlocal trackball
        trackball = _top_down_camera()
        free_cam.reset()
        key_down.clear()

    # ---- GLFW callbacks ----
    def on_key(_win, key, _sc, action, _mods):
        move_keys = {
            glfw.KEY_W, glfw.KEY_A, glfw.KEY_S,
            glfw.KEY_D, glfw.KEY_E, glfw.KEY_C,
        }
        if action == glfw.PRESS:
            if key in move_keys:
                key_down.add(key)
        elif action == glfw.RELEASE:
            key_down.discard(key)

        if action in (glfw.PRESS, glfw.REPEAT):
            if key in (glfw.KEY_ESCAPE, glfw.KEY_Q):
                glfw.set_window_should_close(_win, True)
            if key == glfw.KEY_M and action == glfw.PRESS:
                _view_mode[0] = (_view_mode[0] % 3) + 1   # 1→2→3→1
                mode_names = {1: "PiP", 2: "Split", 3: "Contour Only"}
                panel.set_status(f"View mode: {mode_names[_view_mode[0]]} (press M to toggle)")

    def on_mouse_move(_win, xpos, ypos):
        old_screen = (mouse_pos[0], mouse_pos[1])
        old_world = (mouse_pos[0], glfw.get_window_size(_win)[1] - mouse_pos[1])
        mouse_pos[0] = xpos
        mouse_pos[1] = ypos
        new_world = (mouse_pos[0], glfw.get_window_size(_win)[1] - mouse_pos[1])
        if glfw.get_mouse_button(_win, glfw.MOUSE_BUTTON_LEFT) and _click_mode[0]:
            trackball.drag(old_world, new_world, glfw.get_window_size(_win))
        elif glfw.get_mouse_button(_win, glfw.MOUSE_BUTTON_LEFT) and not _click_mode[0]:
            dx = mouse_pos[0] - old_screen[0]
            dy = mouse_pos[1] - old_screen[1]
            free_cam.look(dx, dy)
        if glfw.get_mouse_button(_win, glfw.MOUSE_BUTTON_RIGHT) and _click_mode[0]:
            trackball.pan(old_world, new_world)

    def on_scroll(_win, _dx, dy):
        if _click_mode[0]:
            trackball.zoom(dy, glfw.get_window_size(_win)[1])
        else:
            free_cam.zoom(dy)

    def on_mouse_button(_win, button, action, _mods):
        if button == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS:
            if _click_mode[0]:
                ws   = glfw.get_window_size(_win)
                proj = trackball.projection_matrix(ws)
                view = trackball.view_matrix()
                hit  = _ray_cast_y_plane(
                    mouse_pos[0], mouse_pos[1], ws[0], ws[1],
                    proj, view, y_plane=y_floor_render)
                if hit is not None:
                    hx, hz = hit
                    xr, zr = fn_config["x_range"], fn_config["z_range"]
                    hx = float(np.clip(hx, xr[0], xr[1]))
                    hz = float(np.clip(hz, zr[0], zr[1]))
                    sim.x0, sim.z0 = hx, hz
                    marker.set_position(hx, hz)
                    _start_set[0] = True
                    panel.set_status(f"Start: ({hx:.2f}, {hz:.2f})  →  Press Start")

    glfw.set_key_callback(win, on_key)
    glfw.set_cursor_pos_callback(win, on_mouse_move)
    glfw.set_scroll_callback(win, on_scroll)
    glfw.set_mouse_button_callback(win, on_mouse_button)

    prev_time  = glfw.get_time()

    # ---- Render loop ----
    while not glfw.window_should_close(win):

        # Compute delta-time (capped at 100ms to prevent huge jumps after stalls)
        now = glfw.get_time()
        dt  = min(now - prev_time, 0.1)
        prev_time = now

        # 1. Pump Tkinter
        panel.update()
        state = panel.state

        # 2. GUI signals
        if state.func_changed:
            panel.clear_func_changed()
            _rebuild(FUNCTIONS[state.function_name])
            sim.reset(fn_config=fn_config, x0=sim.x0, z0=sim.z0)
            vp, ct, pq       = _init_motion_state()
            visual_pos[:]    = vp
            cur_target[:]    = ct
            pos_queues[:]    = pq
            _running[0] = _start_set[0] = False
            _click_mode[0] = True
            marker.hide()
            for t in trajs:       t._n_verts = 0
            for pt in proj_trajs: pt._n_verts = 0
            for a in agents:      a.reset_rotation()
            _reset_to_start_selection_view()
            panel.set_status("Function changed. Click to set start position.")

        if state.reset_requested:
            panel.clear_reset()
            _running[0] = _start_set[0] = False
            _click_mode[0] = True
            marker.hide()
            sim.reset(x0=sim.x0, z0=sim.z0)
            vp, ct, pq       = _init_motion_state()
            visual_pos[:]    = vp
            cur_target[:]    = ct
            pos_queues[:]    = pq
            for t in trajs:       t._n_verts = 0
            for pt in proj_trajs: pt._n_verts = 0
            for a in agents:      a.reset_rotation()
            _reset_to_start_selection_view()
            panel.set_status("Reset. Click on viewport to set start position.")

        if state.start_requested:
            panel.clear_start()
            if _start_set[0]:
                if _click_mode[0]:
                    sim.reset(x0=sim.x0, z0=sim.z0, fn_config=fn_config)
                    vp, ct, pq       = _init_motion_state()
                    visual_pos[:]    = vp
                    cur_target[:]    = ct
                    pos_queues[:]    = pq
                    for a in agents: a.reset_rotation()
                _running[0]    = True
                _click_mode[0] = False
                key_down.clear()
            else:
                panel.set_status("Click on the viewport first to set start position.")

        if state.stop_requested:
            panel.clear_stop()
            _running[0] = False

        if not _click_mode[0]:
            move_dir = np.zeros(3, dtype=np.float32)
            if glfw.KEY_W in key_down:
                move_dir += free_cam.forward()
            if glfw.KEY_S in key_down:
                move_dir -= free_cam.forward()
            if glfw.KEY_D in key_down:
                move_dir += free_cam.right()
            if glfw.KEY_A in key_down:
                move_dir -= free_cam.right()
            if glfw.KEY_E in key_down:
                move_dir += np.array([0.0, 1.0, 0.0], dtype=np.float32)
            if glfw.KEY_C in key_down:
                move_dir -= np.array([0.0, 1.0, 0.0], dtype=np.float32)

            move_norm = float(np.linalg.norm(move_dir))
            if move_norm > 1e-8:
                free_cam.move(move_dir / move_norm, FREE_CAM_SPEED * dt)

        # 3. Constant-velocity motion + rolling
        if _running[0]:
            # V = world-units/sec.  Slider 1..100 → V 0.05..5.0
            V        = float(state.sim_speed) * 0.05
            all_done = True

            for i, (opt, label) in enumerate(zip(sim.opts, Simulation.OPT_LABELS)):
                if not state.enabled.get(label, True):
                    continue

                # –– Fill the lookahead buffer ––
                while len(pos_queues[i]) < BUFFER_SIZE and not opt.converged():
                    opt.step()
                    pos_queues[i].append(
                        _make_render_pos(opt.current_position()))

                # If there is anything left (queue OR not yet at cur_target):
                remaining = float(np.linalg.norm(cur_target[i] - visual_pos[i]))
                if remaining > 0 or pos_queues[i]:
                    all_done = False

                # –– Move at constant velocity ––
                budget = V * dt         # how far we can travel this frame

                while budget > 1e-9:
                    diff = cur_target[i] - visual_pos[i]
                    dist = float(np.linalg.norm(diff))

                    if dist < 1e-6:
                        # Already at target: pop next waypoint
                        if pos_queues[i]:
                            cur_target[i] = pos_queues[i].popleft()
                        else:
                            break   # no more waypoints yet
                    else:
                        direction  = diff / dist
                        step_taken = min(budget, dist)
                        old_v      = visual_pos[i].copy()
                        visual_pos[i] = old_v + direction * step_taken

                        # Rolling from this frame's actual delta
                        agents[i].update_roll(
                            tuple(old_v), tuple(visual_pos[i]), n_substeps=1)

                        budget -= step_taken
                        if step_taken >= dist:
                            # Arrived — snap and try next waypoint
                            visual_pos[i] = cur_target[i].copy()
                            if pos_queues[i]:
                                cur_target[i] = pos_queues[i].popleft()
                            else:
                                break
                        else:
                            break   # still travelling toward cur_target

            if all_done and all(opt.converged()
                                for opt, label in zip(sim.opts, Simulation.OPT_LABELS)
                                if state.enabled.get(label, True)):
                _running[0] = False
                panel.set_status("All active optimizers converged!")

        # 4. Update trajectory renderers from optimizer history
        for i, (opt, label) in enumerate(zip(sim.opts, Simulation.OPT_LABELS)):
            if state.enabled.get(label, True):
                trajs[i].update(opt.history)
                proj_trajs[i].update(opt.history)

        # ── Ortho projection helper for 2-D contour view ──────────────────
        def _ortho_camera_for_fn(vp_w, vp_h):
            xlo, xhi = fn_config["x_range"]
            zlo, zhi = fn_config["z_range"]
            span_x = float(xhi - xlo)
            span_z = float(zhi - zlo)
            cx = float((xlo + xhi) * 0.5)
            cz = float((zlo + zhi) * 0.5)

            half_x = max(span_x * 0.5, 1e-3)
            half_z = max(span_z * 0.5, 1e-3)
            aspect = vp_w / max(vp_h, 1)
            if half_x / half_z < aspect:
                half_x = half_z * aspect
            else:
                half_z = half_x / max(aspect, 1e-8)

            pad = 1.05
            half_x *= pad
            half_z *= pad

            eye_y = max(10.0, abs(y_floor_render) + 10.0)
            projection = T.ortho(
                -half_x, half_x,
                -half_z, half_z,
                -eye_y, eye_y).astype(np.float32)
            view = T.lookat(
                np.array([cx, eye_y, cz], dtype=np.float32),
                np.array([cx, 0.0, cz], dtype=np.float32),
                np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
            return projection, view

        def _clear_viewport(x, y, w, h, clear_color=None):
            GL.glViewport(x, y, w, h)
            GL.glScissor(x, y, w, h)
            GL.glEnable(GL.GL_SCISSOR_TEST)
            if clear_color is not None:
                GL.glClearColor(*clear_color)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
            if clear_color is not None:
                GL.glClearColor(0.06, 0.06, 0.10, 1.0)
            GL.glDisable(GL.GL_SCISSOR_TEST)

        # ── 3-D perspective view ───────────────────────────────────────────
        def _draw_3d_view(vp_w, vp_h):
            active_camera = trackball if _click_mode[0] else free_cam
            view3d = active_camera.view_matrix()
            proj3d = active_camera.projection_matrix((vp_w, vp_h))

            # Surface — semi-transparent, thin wireframe
            GL.glDepthMask(GL.GL_FALSE)
            try:
                GL.glLineWidth(0.5)
            except Exception:
                pass
            surface.draw(proj3d, view3d, alpha=0.30)
            try:
                GL.glLineWidth(1.0)
            except Exception:
                pass
            GL.glDepthMask(GL.GL_TRUE)

            # 3-D surface-hugging trajectories — thick, neon-bright
            try:
                GL.glLineWidth(3.0)
            except Exception:
                pass
            for i, (opt, label) in enumerate(zip(sim.opts, Simulation.OPT_LABELS)):
                if not state.enabled.get(label, True):
                    continue
                trajs[i].draw(proj3d, view3d)
            try:
                GL.glLineWidth(1.0)
            except Exception:
                pass

            # Agents stay visually dominant over the ghost surface.
            for i, (opt, label) in enumerate(zip(sim.opts, Simulation.OPT_LABELS)):
                if not state.enabled.get(label, True):
                    continue
                agents[i].draw_rendered(proj3d, view3d, visual_pos[i])

        # ── 2-D orthographic contour view ──────────────────────────────────
        def _draw_2d_view(vp_w, vp_h):
            ortho, top_down_view = _ortho_camera_for_fn(vp_w, vp_h)

            GL.glDisable(GL.GL_DEPTH_TEST)
            try:
                GL.glLineWidth(2.5)
            except Exception:
                pass
            contour.draw(ortho, top_down_view, alpha=1.0)
            try:
                GL.glLineWidth(3.0)
            except Exception:
                pass
            for i, (opt, label) in enumerate(zip(sim.opts, Simulation.OPT_LABELS)):
                if not state.enabled.get(label, True):
                    continue
                proj_trajs[i].draw(ortho, top_down_view)
            try:
                GL.glLineWidth(1.0)
            except Exception:
                pass
            GL.glEnable(GL.GL_DEPTH_TEST)

        # 5. Draw
        def display():
            W, H = glfw.get_window_size(win)

            if _view_mode[0] == 3:
                # ── Contour Only (100%) ─────────────────────────────
                _clear_viewport(0, 0, W, H,
                                clear_color=(0.08, 0.08, 0.14, 1.0))
                _draw_2d_view(W, H)
            elif _view_mode[0] == 2:
                half = W // 2
                _clear_viewport(0, 0, half, H)
                _draw_3d_view(half, H)

                _clear_viewport(half, 0, W - half, H)
                _draw_2d_view(W - half, H)
            else:
                _clear_viewport(0, 0, W, H)
                _draw_3d_view(W, H)

                pip_w = max(W // 4, 120)
                pip_h = max(H // 4, 120)
                pip_x = W - pip_w - 10
                pip_y = 10
                _clear_viewport(
                    pip_x, pip_y, pip_w, pip_h,
                    clear_color=(0.08, 0.08, 0.14, 1.0))
                _draw_2d_view(pip_w, pip_h)
                GL.glViewport(0, 0, W, H)

        display()

        glfw.swap_buffers(win)
        glfw.poll_events()

    glfw.terminate()


if __name__ == "__main__":
    main()
