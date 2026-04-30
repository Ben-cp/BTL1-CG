"""
scene.py — OpenGL rendering components for the SGD Visualiser (v2).

Height mapping (THE LAW — never violate this):
    Y_raw    = f(X, Z)              raw function value
    Y_render = log_y(Y_raw)         = log1p(|Y_raw|) — compressed for display

Every rendered vertex that represents a point on or above the surface MUST
go through log_y() before being passed to the GPU.

Components
----------
  WireframeSurface         : height-field mesh, GL_LINE, log-scaled Y
  ContourPlot              : iso-contours on base plane (matplotlib + GL_LINES)
  GridRenderer             : dynamic base-plane grid (no text)
  TrajectoryRenderer       : per-algorithm path — HUGS the 3D surface
  ProjectedTrajectoryRenderer : flat projection of path onto the base plane
  AgentSphere              : icosphere at (x, log_y(y)+RADIUS, z)
  ProjectionLine           : vertical line from sphere bottom to base plane
  StartMarker              : crosshair on base plane at click position
"""

import os
import sys
import numpy as np
import OpenGL.GL as GL

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from libs.shader import Shader
from libs.buffer import VAO, UManager
import libs.transform as T
from functions import log_y

_FLAT_VERT = os.path.join(_HERE, 'flat.vert')
_FLAT_FRAG = os.path.join(_HERE, 'flat.frag')
_CI_VERT   = os.path.join(_HERE, 'color_interp.vert')
_CI_FRAG   = os.path.join(_HERE, 'color_interp.frag')

_IDENTITY  = T.identity()

TRAJ_LIFT  = 0.015   # push trajectory verts just above the surface mesh
PROJ_LIFT  = 0.02    # push projected trajectory above the base plane


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

def _height_color(y_render, y_min, y_max):
    """Blue → Green → Red ramp based on log-scaled height."""
    t = ((y_render - y_min) / max(y_max - y_min, 1e-8)).astype(np.float32)
    t = np.clip(t, 0.0, 1.0)
    r = np.clip(2.0 * t - 1.0,              0.0, 1.0)
    g = np.clip(1.0 - 2.0 * np.abs(t-0.5), 0.0, 1.0)
    b = np.clip(1.0 - 2.0 * t,              0.0, 1.0)
    return np.stack([r, g, b], axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------
# Icosphere geometry (cached at module level)
# ---------------------------------------------------------------------------

_SPHERE_VERTS, _SPHERE_FACES = None, None

def _icosphere(subdivisions=2):
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    verts = np.array([
        [-1,  phi, 0], [ 1,  phi, 0], [-1, -phi, 0], [ 1, -phi, 0],
        [ 0, -1,  phi], [ 0,  1,  phi], [ 0, -1, -phi], [ 0,  1, -phi],
        [ phi, 0, -1], [ phi, 0,  1], [-phi, 0, -1], [-phi, 0,  1],
    ], dtype=np.float64)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)

    faces = np.array([
        [0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],
        [1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],
        [3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],
        [4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1],
    ], dtype=np.int32)

    cache = {}
    verts_buf = [verts]

    def midpoint(a, b):
        key = (min(a, b), max(a, b))
        if key in cache:
            return cache[key]
        mid = (verts_buf[0][a] + verts_buf[0][b]) * 0.5
        mid /= np.linalg.norm(mid)
        verts_buf[0] = np.vstack([verts_buf[0], mid])
        idx = len(verts_buf[0]) - 1
        cache[key] = idx
        return idx

    for _ in range(subdivisions):
        new_faces = []
        for tri in faces:
            a, b, c = tri
            ab, bc, ca = midpoint(a,b), midpoint(b,c), midpoint(c,a)
            new_faces += [[a,ab,ca],[b,bc,ab],[c,ca,bc],[ab,bc,ca]]
        faces = np.array(new_faces, dtype=np.int32)

    return verts_buf[0].astype(np.float32), faces.astype(np.uint32)


def _get_sphere():
    global _SPHERE_VERTS, _SPHERE_FACES
    if _SPHERE_VERTS is None:
        _SPHERE_VERTS, _SPHERE_FACES = _icosphere(subdivisions=2)
    return _SPHERE_VERTS, _SPHERE_FACES


# ---------------------------------------------------------------------------
# WireframeSurface
# ---------------------------------------------------------------------------

class WireframeSurface:
    """
    Height-field drawn in wireframe (GL_LINE) mode.
    Vertex Y = log_y(f(X,Z)) — log-scaled to avoid Rosenbrock spike.
    Colour ramp based on log-scaled height.
    """

    def __init__(self):
        self._shader  = None
        self._uma     = None
        self._vao     = None
        self._n_verts = 0
        self._built   = False

    def build(self, fn_config: dict):
        fn         = fn_config["fn"]
        x_range    = fn_config["x_range"]
        z_range    = fn_config["z_range"]
        resolution = fn_config["resolution"]

        xs = np.linspace(x_range[0], x_range[1], resolution, dtype=np.float32)
        zs = np.linspace(z_range[0], z_range[1], resolution, dtype=np.float32)
        X, Z = np.meshgrid(xs, zs)
        Y_raw    = fn(X, Z).astype(np.float64)
        Y_render = log_y(Y_raw).astype(np.float32)

        y_min, y_max = float(Y_render.min()), float(Y_render.max())

        rows, cols = resolution, resolution
        I, J = np.meshgrid(np.arange(rows-1), np.arange(cols-1), indexing='ij')
        I, J = I.flatten(), J.flatten()

        def _pos(r, c):
            return np.stack([X[r,c], Y_render[r,c], Z[r,c]], axis=-1)

        P00,P10,P01,P11 = _pos(I,J),_pos(I+1,J),_pos(I,J+1),_pos(I+1,J+1)
        tri_verts = np.stack([P00,P10,P01, P10,P11,P01], axis=1)
        vertices  = tri_verts.reshape(-1, 3).astype(np.float32)
        colors    = _height_color(vertices[:,1], y_min, y_max)

        self._n_verts = len(vertices)

        if self._shader is None:
            self._shader = Shader(_CI_VERT, _CI_FRAG)
            self._uma    = UManager(self._shader)

        self._vao = VAO()
        self._vao.add_vbo(0, vertices, ncomponents=3, stride=0, offset=None)
        self._vao.add_vbo(1, colors,   ncomponents=3, stride=0, offset=None)
        self._built = True

    def draw(self, projection, view, alpha: float = 1.0):
        if not self._built:
            return
        GL.glUseProgram(self._shader.render_idx)
        self._uma.upload_uniform_matrix4fv(projection, 'projection', True)
        self._uma.upload_uniform_matrix4fv(view,       'modelview',  True)
        self._uma.upload_uniform_scalar1f(alpha, 'alpha')
        GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE)
        self._vao.activate()
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, self._n_verts)
        self._vao.deactivate()
        GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)


# ---------------------------------------------------------------------------
# ContourPlot
# ---------------------------------------------------------------------------

class ContourPlot:
    """
    2-D iso-contours projected onto the base plane Y = y_floor_render.
    Contour levels are computed from the RAW function (more meaningful).
    Vertices are projected to y_floor_render (log-scaled base plane).
    """

    def __init__(self):
        self._shader  = None
        self._uma     = None
        self._vao     = None
        self._n_verts = 0
        self._built   = False

    def build(self, fn_config: dict, y_floor_render: float, n_levels: int = 15):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fn      = fn_config["fn"]
        x_range = fn_config["x_range"]
        z_range = fn_config["z_range"]

        resolution = 150
        xs = np.linspace(x_range[0], x_range[1], resolution)
        zs = np.linspace(z_range[0], z_range[1], resolution)
        X, Z = np.meshgrid(xs, zs)
        Y    = fn(X, Z)

        y_min, y_max = float(np.nanmin(Y)), float(np.nanmax(Y))
        levels = np.linspace(y_min, y_max, n_levels + 2)[1:-1]

        fig, ax = plt.subplots()
        cs = ax.contour(X, Z, Y, levels=levels)
        plt.close(fig)

        segments = []
        for level_segs in cs.allsegs:
            for seg in level_segs:
                if len(seg) < 2:
                    continue
                for i in range(len(seg) - 1):
                    x0, z0 = float(seg[i,   0]), float(seg[i,   1])
                    x1, z1 = float(seg[i+1, 0]), float(seg[i+1, 1])
                    segments += [x0, y_floor_render, z0,
                                 x1, y_floor_render, z1]

        if not segments:
            self._built = False
            return

        vertices = np.array(segments, dtype=np.float32).reshape(-1, 3)
        self._n_verts = len(vertices)

        if self._shader is None:
            self._shader = Shader(_FLAT_VERT, _FLAT_FRAG)
            self._uma    = UManager(self._shader)

        self._vao = VAO()
        self._vao.add_vbo(0, vertices, ncomponents=3, stride=0, offset=None)
        self._built = True

    def draw(self, projection, view, alpha: float = 1.0, color=None):
        if not self._built:
            return
        projection = np.asarray(projection, dtype=np.float32)
        view       = np.asarray(view,       dtype=np.float32)
        if color is None:
            color = np.array([0.65, 0.65, 0.9], dtype=np.float32)
        else:
            color = np.asarray(color, dtype=np.float32)
        GL.glUseProgram(self._shader.render_idx)
        self._uma.upload_uniform_matrix4fv(projection, 'projection', True)
        self._uma.upload_uniform_matrix4fv(view,       'modelview',  True)
        self._uma.upload_uniform_matrix4fv(_IDENTITY,  'model',      True)
        self._uma.upload_uniform_vector3fv(color, 'color')
        self._uma.upload_uniform_scalar1f(alpha, 'alpha')
        self._vao.activate()
        GL.glDrawArrays(GL.GL_LINES, 0, self._n_verts)
        self._vao.deactivate()


# ---------------------------------------------------------------------------
# GridRenderer
# ---------------------------------------------------------------------------

class GridRenderer:
    """
    Uniform grid drawn on the base plane Y = y_floor_render.
    Step size adapts to the domain span so ~n_lines appear on each axis.
    No text labels are rendered — viewport stays clean.
    """

    def __init__(self):
        self._shader  = None
        self._uma     = None
        self._vao     = None
        self._n_verts = 0
        self._built   = False

    @staticmethod
    def _nice_step(span, target_lines):
        """Round step to a visually clean value (1,2,2.5,5 × 10^k)."""
        raw = span / max(target_lines, 1)
        mag = 10 ** np.floor(np.log10(raw)) if raw > 0 else 1.0
        options = [mag, 2*mag, 2.5*mag, 5*mag, 10*mag]
        return min(options, key=lambda s: abs(span/s - target_lines))

    def build(self, x_range, z_range, y_floor_render: float, n_lines: int = 10):
        xlo, xhi = x_range
        zlo, zhi = z_range
        x_step = self._nice_step(xhi - xlo, n_lines)
        z_step = self._nice_step(zhi - zlo, n_lines)

        y = float(y_floor_render)
        segments = []

        # Lines parallel to Z-axis
        x = np.floor(xlo / x_step) * x_step
        while x <= xhi + 1e-9:
            segments += [x, y, zlo, x, y, zhi]
            x += x_step

        # Lines parallel to X-axis
        z = np.floor(zlo / z_step) * z_step
        while z <= zhi + 1e-9:
            segments += [xlo, y, z, xhi, y, z]
            z += z_step

        vertices = np.array(segments, dtype=np.float32).reshape(-1, 3)
        self._n_verts = len(vertices)

        if self._shader is None:
            self._shader = Shader(_FLAT_VERT, _FLAT_FRAG)
            self._uma    = UManager(self._shader)

        self._vao = VAO()
        self._vao.add_vbo(0, vertices, ncomponents=3, stride=0, offset=None)
        self._built = True

    def draw(self, projection, view, alpha: float = 1.0):
        if not self._built:
            return
        GL.glUseProgram(self._shader.render_idx)
        self._uma.upload_uniform_matrix4fv(projection, 'projection', True)
        self._uma.upload_uniform_matrix4fv(view,       'modelview',  True)
        self._uma.upload_uniform_matrix4fv(_IDENTITY,  'model',      True)
        self._uma.upload_uniform_vector3fv(
            np.array([0.3, 0.3, 0.4], dtype=np.float32), 'color')
        self._uma.upload_uniform_scalar1f(alpha, 'alpha')
        self._vao.activate()
        GL.glDrawArrays(GL.GL_LINES, 0, self._n_verts)
        self._vao.deactivate()


# ---------------------------------------------------------------------------
# TrajectoryRenderer  — HUGS THE 3D SURFACE
# ---------------------------------------------------------------------------

class TrajectoryRenderer:
    """
    Draws the optimisation path for one algorithm as a polyline that HUGS
    the 3D log-scaled surface.

    Each point (x, y_raw, z) from history is rendered at:
        (x, log_y(y_raw) + TRAJ_LIFT, z)

    TRAJ_LIFT is a tiny offset to avoid Z-fighting with the wireframe mesh.
    """

    def __init__(self, color: tuple):
        self.color        = np.array(color, dtype=np.float32)
        self._shader      = None
        self._uma         = None
        self._vao_id      = None
        self._vbo_id      = None
        self._n_verts     = 0
        self._setup_done  = False

    def _ensure_setup(self):
        if self._setup_done:
            return
        self._shader = Shader(_FLAT_VERT, _FLAT_FRAG)
        self._uma    = UManager(self._shader)
        self._vao_id = GL.glGenVertexArrays(1)
        self._vbo_id = GL.glGenBuffers(1)
        GL.glBindVertexArray(self._vao_id)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_id)
        GL.glBufferData(GL.GL_ARRAY_BUFFER,
                        np.zeros((0,3), dtype=np.float32),
                        GL.GL_DYNAMIC_DRAW)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, False, 0, None)
        GL.glEnableVertexAttribArray(0)
        GL.glBindVertexArray(0)
        self._setup_done = True

    def update(self, history: list):
        """Upload path. Each (x, y_raw, z) → (x, log_y(y_raw)+TRAJ_LIFT, z)."""
        self._ensure_setup()
        if len(history) < 2:
            self._n_verts = 0
            return
        pts = np.array(
            [[x, float(log_y(y_raw)) + TRAJ_LIFT, z] for x, y_raw, z in history],
            dtype=np.float32)
        verts = np.empty((2*(len(pts)-1), 3), dtype=np.float32)
        verts[0::2] = pts[:-1]
        verts[1::2] = pts[1:]
        self._n_verts = len(verts)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_id)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, verts, GL.GL_DYNAMIC_DRAW)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)

    def draw(self, projection, view):
        self._ensure_setup()
        if self._n_verts < 2:
            return
        GL.glUseProgram(self._shader.render_idx)
        self._uma.upload_uniform_matrix4fv(projection, 'projection', True)
        self._uma.upload_uniform_matrix4fv(view,       'modelview',  True)
        self._uma.upload_uniform_matrix4fv(_IDENTITY,  'model',      True)
        self._uma.upload_uniform_vector3fv(self.color, 'color')
        self._uma.upload_uniform_scalar1f(1.0, 'alpha')
        GL.glBindVertexArray(self._vao_id)
        GL.glDrawArrays(GL.GL_LINES, 0, self._n_verts)
        GL.glBindVertexArray(0)


# ---------------------------------------------------------------------------
# ProjectedTrajectoryRenderer — FLAT ON THE BASE PLANE
# ---------------------------------------------------------------------------

class ProjectedTrajectoryRenderer:
    """
    Draws the same path projected flat onto the base plane:
        (x, y_floor_render + PROJ_LIFT, z)

    Provides a 2-D "shadow" that matches the contour plot, making it easy
    to read which region of the loss landscape the algorithm traversed.
    """

    def __init__(self, color: tuple, y_floor_render: float):
        self.color           = np.array(color, dtype=np.float32) * 0.75
        self.y_floor_render  = float(y_floor_render)
        self._shader         = None
        self._uma            = None
        self._vao_id         = None
        self._vbo_id         = None
        self._n_verts        = 0
        self._setup_done     = False

    def _ensure_setup(self):
        if self._setup_done:
            return
        self._shader = Shader(_FLAT_VERT, _FLAT_FRAG)
        self._uma    = UManager(self._shader)
        self._vao_id = GL.glGenVertexArrays(1)
        self._vbo_id = GL.glGenBuffers(1)
        GL.glBindVertexArray(self._vao_id)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_id)
        GL.glBufferData(GL.GL_ARRAY_BUFFER,
                        np.zeros((0,3), dtype=np.float32),
                        GL.GL_DYNAMIC_DRAW)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, False, 0, None)
        GL.glEnableVertexAttribArray(0)
        GL.glBindVertexArray(0)
        self._setup_done = True

    def update(self, history: list):
        """Upload base-plane projection of path."""
        self._ensure_setup()
        if len(history) < 2:
            self._n_verts = 0
            return
        y = self.y_floor_render + PROJ_LIFT
        pts = np.array([[x, y, z] for x, _yr, z in history], dtype=np.float32)
        verts = np.empty((2*(len(pts)-1), 3), dtype=np.float32)
        verts[0::2] = pts[:-1]
        verts[1::2] = pts[1:]
        self._n_verts = len(verts)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_id)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, verts, GL.GL_DYNAMIC_DRAW)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)

    def draw(self, projection, view):
        self._ensure_setup()
        if self._n_verts < 2:
            return
        GL.glUseProgram(self._shader.render_idx)
        self._uma.upload_uniform_matrix4fv(projection, 'projection', True)
        self._uma.upload_uniform_matrix4fv(view,       'modelview',  True)
        self._uma.upload_uniform_matrix4fv(_IDENTITY,  'model',      True)
        self._uma.upload_uniform_vector3fv(self.color, 'color')
        self._uma.upload_uniform_scalar1f(1.0, 'alpha')
        GL.glBindVertexArray(self._vao_id)
        GL.glDrawArrays(GL.GL_LINES, 0, self._n_verts)
        GL.glBindVertexArray(0)


# ---------------------------------------------------------------------------
# AgentSphere
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Lat/lon sphere geometry + axis-angle rotation helper
# ---------------------------------------------------------------------------

def _sphere_latlon_lines(n_lat=8, n_lon=12, n_pts=40):
    """
    Generate a unit sphere as GL_LINES lat/lon grid.
    Returns (verts, n_lat_verts) where n_lat_verts is the number of vertices
    for latitude rings alone, so the caller can draw the two groups separately.
    """
    lat_verts, lon_verts = [], []

    # Latitude circles (constant elevation phi) — drawn dim
    for i in range(1, n_lat + 1):
        phi = np.pi * i / (n_lat + 1) - np.pi / 2
        cp, sp = np.cos(phi), np.sin(phi)
        thetas = np.linspace(0, 2 * np.pi, n_pts + 1)
        pts = [(np.cos(t) * cp, sp, np.sin(t) * cp) for t in thetas]
        for j in range(n_pts):
            lat_verts += list(pts[j]) + list(pts[j + 1])

    # Longitude meridians (constant azimuth theta) — drawn bright
    for i in range(n_lon):
        theta = 2 * np.pi * i / n_lon
        ct, st = np.cos(theta), np.sin(theta)
        phis = np.linspace(-np.pi / 2, np.pi / 2, n_pts + 1)
        pts = [(ct * np.cos(p), np.sin(p), st * np.cos(p)) for p in phis]
        for j in range(n_pts):
            lon_verts += list(pts[j]) + list(pts[j + 1])

    lat_arr = np.array(lat_verts, dtype=np.float32).reshape(-1, 3)
    lon_arr = np.array(lon_verts, dtype=np.float32).reshape(-1, 3)
    return np.vstack([lat_arr, lon_arr]), len(lat_arr)


def _axis_angle_mat(axis: np.ndarray, angle: float) -> np.ndarray:
    """
    Rodrigues' rotation formula → 4×4 float32 matrix.
    axis must be a unit vector (3,).
    """
    c, s = float(np.cos(angle)), float(np.sin(angle))
    t = 1.0 - c
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    return np.array([
        [t*x*x + c,     t*x*y - s*z,  t*x*z + s*y,  0],
        [t*x*y + s*z,   t*y*y + c,    t*y*z - s*x,  0],
        [t*x*z - s*y,   t*y*z + s*x,  t*z*z + c,    0],
        [0,             0,            0,             1],
    ], dtype=np.float32)


# ---------------------------------------------------------------------------
# AgentSphere  (rolling without slipping)
# ---------------------------------------------------------------------------

class AgentSphere:
    """
    Lat/lon wireframe sphere that rolls without slipping.

    Position: centre at (x, log_y(y_raw) + RADIUS, z).
    Model matrix: Translation @ self.rotation_matrix @ Scale(RADIUS)

    The cumulative rotation_matrix is updated by update_roll() each time
    the optimizer takes a step, using axis-angle integration sub-divided
    into n_substeps for numerical accuracy on large gradient steps.
    """
    RADIUS = 0.10

    def __init__(self, color: tuple):
        self.color           = np.array(color, dtype=np.float32)
        self.rotation_matrix = np.eye(4, dtype=np.float32)   # cumulative rotation
        self._shader         = None
        self._uma            = None
        self._vao_id         = None
        self._vbo_id         = None
        self._n_verts        = 0
        self._built          = False

    def setup(self):
        """Upload lat/lon grid geometry once."""
        verts, self._n_lat_verts = _sphere_latlon_lines(n_lat=8, n_lon=12, n_pts=40)
        self._n_verts = len(verts)

        self._shader = Shader(_FLAT_VERT, _FLAT_FRAG)
        self._uma    = UManager(self._shader)
        self._vao_id = GL.glGenVertexArrays(1)
        self._vbo_id = GL.glGenBuffers(1)
        GL.glBindVertexArray(self._vao_id)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_id)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, verts, GL.GL_STATIC_DRAW)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, False, 0, None)
        GL.glEnableVertexAttribArray(0)
        GL.glBindVertexArray(0)
        self._built = True
        return self

    # ------------------------------------------------------------------
    # Rolling physics
    # ------------------------------------------------------------------

    def reset_rotation(self):
        """Reset cumulative rotation to identity (call on simulation reset)."""
        self.rotation_matrix = np.eye(4, dtype=np.float32)

    def update_roll(self, old_rendered: tuple, new_rendered: tuple,
                    n_substeps: int = 8):
        """
        Accumulate a 'rolling without slipping' rotation.

        Parameters
        ----------
        old_rendered : (x, y_render, z)  — rendered-space position before step
        new_rendered : (x, y_render, z)  — rendered-space position after step
        n_substeps   : divide the arc into this many incremental rotations
                       for numerical accuracy on large gradient steps.

        Physics
        -------
        Displacement : d  = P_new - P_old  (in rendered space)
        Distance     : S  = |d|
        Angle/substep: Δθ = (S / n_substeps) / RADIUS
        Axis         : a  = d × (0,1,0)  = (-dz, 0, dx)  — perpendicular to
                            horizontal motion,  lying in the xz plane.
        Each substep : R_new = R_sub(a, Δθ) @ R_old   (left-multiply)
        """
        d = np.array(new_rendered, dtype=np.float64) - np.array(old_rendered, dtype=np.float64)
        dist = float(np.linalg.norm(d))
        if dist < 1e-9:
            return

        dx, _dy, dz = float(d[0]), float(d[1]), float(d[2])
        # Rolling axis: d × Y_up = (dx,dy,dz) × (0,1,0) = (-dz, 0, dx)
        axis = np.array([-dz, 0.0, dx], dtype=np.float64)
        axis_norm = float(np.linalg.norm(axis))
        if axis_norm < 1e-9:
            return   # purely vertical motion — no rolling
        axis /= axis_norm

        angle_sub = (dist / n_substeps) / self.RADIUS
        dR = _axis_angle_mat(axis, angle_sub).astype(np.float32)

        # Apply n_substeps incremental rotations
        for _ in range(n_substeps):
            self.rotation_matrix = dR @ self.rotation_matrix

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _draw_model(self, projection, view, model):
        """Internal: upload uniforms and draw lat (dim) + lon (bright) lines."""
        GL.glUseProgram(self._shader.render_idx)
        self._uma.upload_uniform_matrix4fv(projection, 'projection', True)
        self._uma.upload_uniform_matrix4fv(view,       'modelview',  True)
        self._uma.upload_uniform_matrix4fv(model,      'model',      True)
        self._uma.upload_uniform_scalar1f(1.0, 'alpha')
        GL.glBindVertexArray(self._vao_id)
        # Latitude rings — dim (60% colour)
        dim_color = (self.color * 0.55).astype(np.float32)
        self._uma.upload_uniform_vector3fv(dim_color, 'color')
        GL.glDrawArrays(GL.GL_LINES, 0, self._n_lat_verts)
        # Longitude meridians — bright (mix colour + white)
        bright_color = np.clip(self.color * 0.6 + 0.4, 0.0, 1.0).astype(np.float32)
        self._uma.upload_uniform_vector3fv(bright_color, 'color')
        GL.glDrawArrays(GL.GL_LINES, self._n_lat_verts,
                        self._n_verts - self._n_lat_verts)
        GL.glBindVertexArray(0)

    def draw(self, projection, view, position):
        """
        position = (x, y_raw, z)  — raw optimizer position.
        Model : T(x, log_y(y)+R, z) @ R_mat @ S(R)
        """
        if not self._built:
            return
        x, y_raw, z = float(position[0]), float(position[1]), float(position[2])
        y_r  = float(log_y(y_raw)) + self.RADIUS
        model = (
            T.translate(x, y_r, z).astype(np.float32)
            @ self.rotation_matrix
            @ T.scale(self.RADIUS).astype(np.float32)
        )
        self._draw_model(projection, view, model)

    def draw_rendered(self, projection, view, render_pos):
        """
        render_pos = (x, y_render, z) — already log-scaled.
        Model : T(x, y_render+R, z) @ R_mat @ S(R)
        """
        if not self._built:
            return
        x, y_r, z = float(render_pos[0]), float(render_pos[1]), float(render_pos[2])
        model = (
            T.translate(x, y_r + self.RADIUS, z).astype(np.float32)
            @ self.rotation_matrix
            @ T.scale(self.RADIUS).astype(np.float32)
        )
        self._draw_model(projection, view, model)


# ---------------------------------------------------------------------------
# ProjectionLine
# ---------------------------------------------------------------------------

class ProjectionLine:
    """
    Vertical dashed line from sphere bottom to base plane.
    Top  : (x, log_y(y_raw) + RADIUS, z)   ← bottom edge of sphere
    Bottom: (x, y_floor_render, z)
    """

    def __init__(self, color: tuple, y_floor_render: float):
        self.color          = np.array(color, dtype=np.float32) * 0.55
        self.y_floor_render = float(y_floor_render)
        self._shader        = None
        self._uma           = None
        self._vao_id        = None
        self._vbo_id        = None
        self._setup_done    = False

    def _ensure_setup(self):
        if self._setup_done:
            return
        self._shader = Shader(_FLAT_VERT, _FLAT_FRAG)
        self._uma    = UManager(self._shader)
        self._vao_id = GL.glGenVertexArrays(1)
        self._vbo_id = GL.glGenBuffers(1)
        GL.glBindVertexArray(self._vao_id)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_id)
        dummy = np.zeros((2,3), dtype=np.float32)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, dummy, GL.GL_DYNAMIC_DRAW)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, False, 0, None)
        GL.glEnableVertexAttribArray(0)
        GL.glBindVertexArray(0)
        self._setup_done = True

    def draw(self, projection, view, position):
        self._ensure_setup()
        x, y_raw, z = float(position[0]), float(position[1]), float(position[2])
        y_top = float(log_y(y_raw)) + AgentSphere.RADIUS
        verts = np.array([
            [x, y_top,              z],
            [x, self.y_floor_render, z],
        ], dtype=np.float32)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_id)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, verts, GL.GL_DYNAMIC_DRAW)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
        GL.glUseProgram(self._shader.render_idx)
        self._uma.upload_uniform_matrix4fv(projection, 'projection', True)
        self._uma.upload_uniform_matrix4fv(view,       'modelview',  True)
        self._uma.upload_uniform_matrix4fv(_IDENTITY,  'model',      True)
        self._uma.upload_uniform_vector3fv(self.color, 'color')
        self._uma.upload_uniform_scalar1f(1.0, 'alpha')
        GL.glBindVertexArray(self._vao_id)
        GL.glDrawArrays(GL.GL_LINES, 0, 2)
        GL.glBindVertexArray(0)

    def draw_rendered(self, projection, view, render_pos):
        """
        Draw projection line from render_pos = (x, y_render, z) to base plane.
        Top at (x, y_render + RADIUS, z), bottom at (x, y_floor_render, z).
        """
        self._ensure_setup()
        x, y_r, z = float(render_pos[0]), float(render_pos[1]), float(render_pos[2])
        y_top = y_r + AgentSphere.RADIUS
        verts = np.array([
            [x, y_top,               z],
            [x, self.y_floor_render,  z],
        ], dtype=np.float32)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_id)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, verts, GL.GL_DYNAMIC_DRAW)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
        GL.glUseProgram(self._shader.render_idx)
        self._uma.upload_uniform_matrix4fv(projection, 'projection', True)
        self._uma.upload_uniform_matrix4fv(view,       'modelview',  True)
        self._uma.upload_uniform_matrix4fv(_IDENTITY,  'model',      True)
        self._uma.upload_uniform_vector3fv(self.color, 'color')
        self._uma.upload_uniform_scalar1f(1.0, 'alpha')
        GL.glBindVertexArray(self._vao_id)
        GL.glDrawArrays(GL.GL_LINES, 0, 2)
        GL.glBindVertexArray(0)


# ---------------------------------------------------------------------------
# StartMarker
# ---------------------------------------------------------------------------

class StartMarker:
    """
    Yellow crosshair on the base plane showing the click-to-set start position.
    """
    SIZE = 0.22

    def __init__(self, y_floor_render: float):
        self.y_floor_render = float(y_floor_render) + PROJ_LIFT
        self._shader        = None
        self._uma           = None
        self._vao_id        = None
        self._vbo_id        = None
        self._visible       = False
        self._pos           = (0.0, 0.0)
        self._setup_done    = False

    def _ensure_setup(self):
        if self._setup_done:
            return
        self._shader = Shader(_FLAT_VERT, _FLAT_FRAG)
        self._uma    = UManager(self._shader)
        self._vao_id = GL.glGenVertexArrays(1)
        self._vbo_id = GL.glGenBuffers(1)
        GL.glBindVertexArray(self._vao_id)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_id)
        dummy = np.zeros((4,3), dtype=np.float32)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, dummy, GL.GL_DYNAMIC_DRAW)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, False, 0, None)
        GL.glEnableVertexAttribArray(0)
        GL.glBindVertexArray(0)
        self._setup_done = True

    def set_position(self, x: float, z: float):
        self._pos, self._visible = (float(x), float(z)), True

    def hide(self):
        self._visible = False

    def draw(self, projection, view):
        if not self._visible:
            return
        self._ensure_setup()
        x, z = self._pos
        y, s = self.y_floor_render, self.SIZE
        verts = np.array([
            [x-s, y, z], [x+s, y, z],
            [x,   y, z-s], [x, y, z+s],
        ], dtype=np.float32)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_id)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, verts, GL.GL_DYNAMIC_DRAW)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
        GL.glUseProgram(self._shader.render_idx)
        self._uma.upload_uniform_matrix4fv(projection, 'projection', True)
        self._uma.upload_uniform_matrix4fv(view,       'modelview',  True)
        self._uma.upload_uniform_matrix4fv(_IDENTITY,  'model',      True)
        self._uma.upload_uniform_vector3fv(
            np.array([1.0, 0.95, 0.2], dtype=np.float32), 'color')
        self._uma.upload_uniform_scalar1f(1.0, 'alpha')
        GL.glBindVertexArray(self._vao_id)
        GL.glDrawArrays(GL.GL_LINES, 0, 4)
        GL.glBindVertexArray(0)
