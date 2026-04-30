#version 330 core
layout(location = 0) in vec3 a_position;

uniform mat4 projection;
uniform mat4 view;
uniform mat4 model;

out float v_view_depth;

void main() {
    vec4 view_pos = view * model * vec4(a_position, 1.0);
    v_view_depth = -view_pos.z;
    gl_Position = projection * view_pos;
}