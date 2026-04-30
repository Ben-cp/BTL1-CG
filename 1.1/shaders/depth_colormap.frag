#version 330 core
in vec2 v_uv;
out vec4 FragColor;
uniform sampler2D u_depth_tex;
uniform sampler1D u_colormap;
void main() {
    float depth01 = clamp(texture(u_depth_tex, v_uv).r, 0.0, 1.0);
    vec3 color = texture(u_colormap, 1.0 - depth01).rgb;
    FragColor = vec4(color, 1.0);
}