from __future__ import annotations

import os
import OpenGL.GL as GL

from libs.shader import Shader
from libs.buffer import UManager


class DepthFramebuffer:
    def __init__(self, shader_dir: str, width: int, height: int):
        self.shader = Shader(os.path.join(shader_dir, 'screen.vert'), os.path.join(shader_dir, 'depth_visualizer.frag'))
        self.uma = UManager(self.shader)
        self.width = width
        self.height = height
        self.fbo = None
        self.depth_tex = None
        self.color_tex = None
        self.screen_vao = GL.glGenVertexArrays(1)
        self._setup()

    def _setup(self):
        self.fbo = GL.glGenFramebuffers(1)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)

        self.color_tex = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.color_tex)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_R32F, self.width, self.height, 0, GL.GL_RED, GL.GL_FLOAT, None)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self.color_tex, 0)

        self.depth_tex = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.depth_tex)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_DEPTH_COMPONENT24, self.width, self.height, 0, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT, None)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_COMPARE_MODE, GL.GL_NONE)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_TEXTURE_2D, self.depth_tex, 0)

        GL.glDrawBuffers(1, [GL.GL_COLOR_ATTACHMENT0])
        status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
        if status != GL.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError(f'Depth framebuffer is incomplete: 0x{status:04X}')

        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)

    def resize(self, width: int, height: int):
        if width == self.width and height == self.height:
            return
        self.width = width
        self.height = height
        GL.glDeleteTextures([self.color_tex, self.depth_tex])
        GL.glDeleteFramebuffers(1, [self.fbo])
        self._setup()

    def begin(self):
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
        GL.glViewport(0, 0, self.width, self.height)
        GL.glClearColor(0.0, 0.0, 0.0, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)

    def end(self, win_width: int, win_height: int):
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        GL.glViewport(0, 0, win_width, win_height)

    def draw_to_screen(self, clip_near: float, clip_far: float, depth_min: float, depth_max: float, color_mode: int = 1):
        GL.glUseProgram(self.shader.render_idx)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.depth_tex)
        self.uma.upload_uniform_scalar1i(0, 'depthTexture')
        self.uma.upload_uniform_scalar1f(float(clip_near), 'u_near')
        self.uma.upload_uniform_scalar1f(float(clip_far), 'u_far')
        self.uma.upload_uniform_scalar1f(float(depth_min), 'u_depth_min')
        self.uma.upload_uniform_scalar1f(float(depth_max), 'u_depth_max')
        self.uma.upload_uniform_scalar1i(int(color_mode), 'u_color_mode')
        GL.glBindVertexArray(self.screen_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
        GL.glBindVertexArray(0)
        GL.glEnable(GL.GL_DEPTH_TEST)