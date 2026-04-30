#version 330 core

// Attribute locations must match surface.py add_vbo() calls:
//   0 → position, 1 → color
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 color;

uniform mat4 projection, modelview;

out vec3 colorInterp;

void main() {
    colorInterp = color;
    gl_Position = projection * modelview * vec4(position, 1.0);
}
