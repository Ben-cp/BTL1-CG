import sys
import os

# Add parent directory to path to import libs
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from libs.shader import Shader
from libs.buffer import VAO, UManager
from libs.lighting import LightingManager
import numpy as np
import OpenGL.GL as GL
import glfw


# ---------------------------------------------------------------------------
# Loss function and its analytical derivative
# ---------------------------------------------------------------------------

def loss_fn(x, z):
    """
    3-D loss surface used for visualisation.

    f(x, z) = sin(x) + cos(z) + 0.1 * (x² + z²)

    The quadratic bowl (0.1·r²) prevents the surface from being unbounded
    while sin/cos introduce local ripples that create many saddle-points and
    local minima — a realistic toy landscape for gradient-descent demos.
    """
    return np.sin(x) + np.cos(z) + 0.1 * (x ** 2 + z ** 2)


def loss_gradient(x, z):
    """
    Analytical partial derivatives of loss_fn.

    ∂f/∂x = cos(x) + 0.2·x
    ∂f/∂z = −sin(z) + 0.2·z
    """
    dfdx = np.cos(x) + 0.2 * x
    dfdz = -np.sin(z) + 0.2 * z
    return dfdx, dfdz


def surface_normal(x, z):
    """
    Analytical unit normal to the height-field y = f(x, z).

    The surface can be written as the zero-level set of
        F(x, y, z) = y − f(x, z) = 0
    whose gradient is
        ∇F = (−∂f/∂x,  1,  −∂f/∂z)

    This gradient already points in the +y direction (upward), making it the
    outward/front-face normal for a surface that opens upward.

    Returns:
        (nx, ny, nz) — arrays of the same shape as x, z.
    """
    dfdx, dfdz = loss_gradient(x, z)
    nx = -dfdx
    ny = np.ones_like(x, dtype=np.float32)
    nz = -dfdz
    length = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
    return (nx / length).astype(np.float32), \
           (ny / length).astype(np.float32), \
           (nz / length).astype(np.float32)


# ---------------------------------------------------------------------------
# Color-mapping: height → cool-warm colour ramp (blue → green → red)
# ---------------------------------------------------------------------------

def height_to_color(y_flat, y_min, y_max):
    """
    Map scalar height values to RGB colours using a blue→green→red ramp.

    t = 0  (lowest)  → blue  (0, 0, 1)
    t = 0.5 (middle) → green (0, 1, 0)
    t = 1.0 (highest) → red  (1, 0, 0)

    Args:
        y_flat : 1-D float array of height values
        y_min, y_max : global extremes of the surface for normalisation

    Returns:
        (N, 3) float32 RGB array
    """
    t = ((y_flat - y_min) / (y_max - y_min + 1e-8)).astype(np.float32)
    r = np.clip(2.0 * t - 1.0, 0.0, 1.0)              # rises from t=0.5 to 1.0
    g = np.clip(1.0 - 2.0 * np.abs(t - 0.5), 0.0, 1.0) # peaks at t=0.5
    b = np.clip(1.0 - 2.0 * t, 0.0, 1.0)               # falls from t=0
    return np.stack([r, g, b], axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------
# Surface class
# ---------------------------------------------------------------------------

class Surface:
    """
    Renderable 3-D loss surface for the gradient-descent visualiser.

    The surface is defined by the parametric height field
        y = f(x, z) = sin(x) + cos(z) + 0.1·(x² + z²)
    over a regular (resolution × resolution) grid.

    Vertex layout (matches the shader attribute locations used in ball/):
        location 0 → position  (vec3)
        location 1 → color     (vec3)   — height-mapped colour
        location 2 → normal    (vec3)   — analytical surface normal

    Usage
    -----
        surf = Surface("./phong.vert", "./phong.frag").setup()
        # inside render loop:
        surf.draw(projection, view, model)
    """

    def __init__(self,
                 vert_shader: str,
                 frag_shader: str,
                 x_range: tuple = (-4.0, 4.0),
                 z_range: tuple = (-4.0, 4.0),
                 resolution: int = 80):
        """
        Args:
            vert_shader  : path to the GLSL vertex shader source file
            frag_shader  : path to the GLSL fragment shader source file
            x_range      : (min, max) extent along the x-axis
            z_range      : (min, max) extent along the z-axis
            resolution   : number of sample points along each axis;
                           the grid has resolution² vertices and
                           2·(resolution−1)² triangles
        """
        self.vert_shader = vert_shader
        self.frag_shader = frag_shader

        # ------------------------------------------------------------------
        # 1.  Build the regular (x, z) grid and evaluate the surface
        # ------------------------------------------------------------------
        xs = np.linspace(x_range[0], x_range[1], resolution, dtype=np.float32)
        zs = np.linspace(z_range[0], z_range[1], resolution, dtype=np.float32)

        # X[i, j] = xs[j]  (x varies along columns)
        # Z[i, j] = zs[i]  (z varies along rows)
        X, Z = np.meshgrid(xs, zs)
        Y = loss_fn(X, Z).astype(np.float32)

        # Analytical normals over the full grid
        NX, NY, NZ = surface_normal(X, Z)

        y_min, y_max = float(Y.min()), float(Y.max())

        # ------------------------------------------------------------------
        # 2.  Tessellate grid quads into GL_TRIANGLES (vectorised)
        #
        #   For each quad at grid indices (i, j):
        #       P00 = (X[i,  j  ], Y[i,  j  ], Z[i,  j  ])
        #       P10 = (X[i+1,j  ], Y[i+1,j  ], Z[i+1,j  ])
        #       P01 = (X[i,  j+1], Y[i,  j+1], Z[i,  j+1])
        #       P11 = (X[i+1,j+1], Y[i+1,j+1], Z[i+1,j+1])
        #
        #   CCW winding (viewed from above) giving upward-facing normals:
        #       Triangle 1:  P00 → P10 → P01
        #       Triangle 2:  P10 → P11 → P01
        # ------------------------------------------------------------------
        rows, cols = resolution, resolution
        I, J = np.meshgrid(np.arange(rows - 1),
                           np.arange(cols - 1),
                           indexing='ij')       # shape (rows-1, cols-1)
        I = I.flatten()                         # (n_quads,)
        J = J.flatten()

        def _pos(r, c):
            """Return (n_quads, 3) position array for grid corner (r, c)."""
            return np.stack([X[r, c], Y[r, c], Z[r, c]], axis=-1)

        def _nrm(r, c):
            """Return (n_quads, 3) normal array for grid corner (r, c)."""
            return np.stack([NX[r, c], NY[r, c], NZ[r, c]], axis=-1)

        P00, P10, P01, P11 = _pos(I, J), _pos(I+1, J), _pos(I, J+1), _pos(I+1, J+1)
        N00, N10, N01, N11 = _nrm(I, J), _nrm(I+1, J), _nrm(I, J+1), _nrm(I+1, J+1)

        # Interleave the two triangles per quad: (n_quads, 6, 3)
        tri_verts   = np.stack([P00, P10, P01, P10, P11, P01], axis=1)
        tri_normals = np.stack([N00, N10, N01, N10, N11, N01], axis=1)

        # Flatten to (n_verts, 3)
        self.vertices = tri_verts.reshape(-1, 3).astype(np.float32)
        self.normals  = tri_normals.reshape(-1, 3).astype(np.float32)

        # Height-based colour for every vertex
        self.colors = height_to_color(self.vertices[:, 1], y_min, y_max)

        self.n_verts = len(self.vertices)  # == (rows-1)*(cols-1)*6

        print(f"[Surface] grid {resolution}×{resolution}, "
              f"{self.n_verts} vertices ({self.n_verts // 3} triangles), "
              f"y ∈ [{y_min:.3f}, {y_max:.3f}]")

        # ------------------------------------------------------------------
        # 3.  Create GPU objects (no GL calls yet — must wait for context)
        # ------------------------------------------------------------------
        self.vao     = VAO()
        self.shader  = Shader(vert_shader, frag_shader)
        self.uma     = UManager(self.shader)
        self.lighting = LightingManager(self.uma)

    # ------------------------------------------------------------------
    # Public interface (mirrors Ball.setup / Ball.draw)
    # ------------------------------------------------------------------

    def setup(self):
        """
        Upload geometry to the GPU.

        Binds:
          - attribute 0 → positions
          - attribute 1 → height-mapped colours
          - attribute 2 → analytical normals  (only for Gouraud / Phong)

        Returns self so callers can chain:  ``Surface(...).setup()``
        """
        self.vao.add_vbo(0, self.vertices, ncomponents=3, stride=0, offset=None)
        self.vao.add_vbo(1, self.colors,   ncomponents=3, stride=0, offset=None)

        # Upload normals when the shader actually uses them
        shader_name = (self.vert_shader + self.frag_shader).lower()
        if 'gouraud' in shader_name or 'phong' in shader_name:
            self.vao.add_vbo(2, self.normals, ncomponents=3, stride=0, offset=None)

        return self

    def draw(self, projection, view, model):
        """
        Render the surface.

        Args:
            projection : 4×4 float32 projection matrix
            view       : 4×4 float32 view / model-view matrix
            model      : unused (kept for API parity with Ball); pass None
        """
        GL.glUseProgram(self.shader.render_idx)

        # Upload transformation matrices
        self.uma.upload_uniform_matrix4fv(projection, 'projection', True)
        self.uma.upload_uniform_matrix4fv(view,       'modelview',  True)

        # Upload lighting uniforms when required by the shader
        shader_name = (self.vert_shader + self.frag_shader).lower()
        if 'gouraud' in shader_name:
            self.lighting.setup_gouraud()
        elif 'phong' in shader_name:
            self.lighting.setup_phong(mode=1)

        self.vao.activate()
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, self.n_verts)

    def key_handler(self, key):
        """Keyboard hook — extend in subclasses as needed."""
        pass
