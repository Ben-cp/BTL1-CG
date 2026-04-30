#version 330 core

in vec3 colorInterp;   // per-vertex lit colour (interpolated across face)

out vec4 fragColor;

void main() {
    fragColor = vec4(colorInterp, 1.0);
}
