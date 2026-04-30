import OpenGL.GL as GL
import glfw
import numpy as np
from itertools import cycle
import sys
import os

# Add parent directory to path to import libs
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)
# Add current directory to path to import local modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from libs.transform import Trackball
from surface import Surface


# ------------  Viewer class & window management  ----------------------------

class Viewer:
    """GLFW viewer window with a classic init + render-loop structure."""

    def __init__(self, width=900, height=900):
        self.fill_modes = cycle([GL.GL_LINE, GL.GL_POINT, GL.GL_FILL])

        # OpenGL 3.3 core profile
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, GL.GL_TRUE)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.RESIZABLE, False)
        glfw.window_hint(glfw.DEPTH_BITS, 16)
        glfw.window_hint(glfw.DOUBLEBUFFER, True)
        self.win = glfw.create_window(width, height,
                                      'Gradient Descent — Loss Surface', None, None)

        glfw.make_context_current(self.win)

        # Trackball camera
        self.trackball = Trackball()
        self.mouse = (0, 0)

        # Event callbacks
        glfw.set_key_callback(self.win,        self.on_key)
        glfw.set_cursor_pos_callback(self.win, self.on_mouse_move)
        glfw.set_scroll_callback(self.win,     self.on_scroll)

        print('OpenGL', GL.glGetString(GL.GL_VERSION).decode() + ', GLSL',
              GL.glGetString(GL.GL_SHADING_LANGUAGE_VERSION).decode() +
              ', Renderer', GL.glGetString(GL.GL_RENDERER).decode())

        # Render state
        GL.glClearColor(0.12, 0.12, 0.15, 1.0)   # dark background
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LESS)

        self.drawables = []

    def run(self):
        """Main render loop."""
        while not glfw.window_should_close(self.win):
            GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)

            win_size   = glfw.get_window_size(self.win)
            view       = self.trackball.view_matrix()
            projection = self.trackball.projection_matrix(win_size)

            for drawable in self.drawables:
                drawable.draw(projection, view, None)

            glfw.swap_buffers(self.win)
            glfw.poll_events()

    def add(self, *drawables):
        """Add drawable objects to the scene."""
        self.drawables.extend(drawables)

    def on_key(self, _win, key, _scancode, action, _mods):
        """'Q' / Escape to quit; 'W' to cycle wire-frame modes."""
        if action in (glfw.PRESS, glfw.REPEAT):
            if key in (glfw.KEY_ESCAPE, glfw.KEY_Q):
                glfw.set_window_should_close(self.win, True)
            if key == glfw.KEY_W:
                GL.glPolygonMode(GL.GL_FRONT_AND_BACK, next(self.fill_modes))
            for drawable in self.drawables:
                if hasattr(drawable, 'key_handler'):
                    drawable.key_handler(key)

    def on_mouse_move(self, win, xpos, ypos):
        """Left-drag → rotate; right-drag → pan."""
        old = self.mouse
        self.mouse = (xpos, glfw.get_window_size(win)[1] - ypos)
        if glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_LEFT):
            self.trackball.drag(old, self.mouse, glfw.get_window_size(win))
        if glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_RIGHT):
            self.trackball.pan(old, self.mouse)

    def on_scroll(self, win, _deltax, deltay):
        """Scroll → zoom."""
        self.trackball.zoom(deltay, glfw.get_window_size(win)[1])


# -------------- main program and scene setup --------------------------------

def main():
    """Create window, build the loss surface, then start rendering."""
    if not glfw.init():
        raise RuntimeError("GLFW could not be initialised.")

    viewer = Viewer()

    # Shader paths are relative to this file's directory
    here = os.path.dirname(os.path.abspath(__file__))

    # -----------------------------------------------------------------------
    # Choose a shader by uncommenting the line you want:
    #
    #   color_interp — simple height-colour interpolation (no lighting)
    #   phong        — per-fragment Phong shading   (requires normals)
    #   gouraud      — per-vertex  Gouraud shading  (requires normals)
    # -----------------------------------------------------------------------
    surface = Surface(
        vert_shader=os.path.join(here, "phong.vert"),
        frag_shader=os.path.join(here, "phong.frag"),
        x_range=(-4.0, 4.0),
        z_range=(-4.0, 4.0),
        resolution=80,
    ).setup()

    # surface = Surface(
    #     vert_shader=os.path.join(here, "color_interp.vert"),
    #     frag_shader=os.path.join(here, "color_interp.frag"),
    # ).setup()

    # surface = Surface(
    #     vert_shader=os.path.join(here, "gouraud.vert"),
    #     frag_shader=os.path.join(here, "gouraud.frag"),
    # ).setup()

    viewer.add(surface)
    viewer.run()
    glfw.terminate()


if __name__ == '__main__':
    main()
