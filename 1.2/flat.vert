#version 330 core

layout(location = 0) in vec3 position;

uniform mat4 projection;
uniform mat4 modelview;
uniform mat4 model;

void main() {
    gl_Position = projection * modelview * model * vec4(position, 1.0);
}
