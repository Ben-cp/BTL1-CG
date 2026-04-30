#version 330 core

in vec3 colorInterp;

uniform float alpha;

out vec4 out_color;

void main() {
    out_color = vec4(colorInterp, alpha);
}
