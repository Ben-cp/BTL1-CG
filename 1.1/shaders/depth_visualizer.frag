#version 330 core

in vec2 v_uv;
out vec4 FragColor;

uniform sampler2D depthTexture;
uniform float u_near;
uniform float u_far;
uniform float u_depth_min;
uniform float u_depth_max;
uniform int u_color_mode;

vec3 magma(float t) {
    vec3 c0 = vec3(0.001, 0.000, 0.014);
    vec3 c1 = vec3(0.316, 0.071, 0.485);
    vec3 c2 = vec3(0.716, 0.215, 0.475);
    vec3 c3 = vec3(0.987, 0.536, 0.382);
    vec3 c4 = vec3(0.987, 0.991, 0.749);

    if (t < 0.25) {
        return mix(c0, c1, t / 0.25);
    }
    if (t < 0.50) {
        return mix(c1, c2, (t - 0.25) / 0.25);
    }
    if (t < 0.75) {
        return mix(c2, c3, (t - 0.50) / 0.25);
    }
    return mix(c3, c4, (t - 0.75) / 0.25);
}

void main() {
    float depth = texture(depthTexture, v_uv).r;
    if (depth >= 0.999999) {
        FragColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    float z_ndc = depth * 2.0 - 1.0;
    float z_linear = (2.0 * u_near * u_far) / (u_far + u_near - z_ndc * (u_far - u_near));
    float range_span = max(u_depth_max - u_depth_min, 1e-5);
    float normalizedDepth = clamp((z_linear - u_depth_min) / range_span, 0.0, 1.0);
    float nearWhiteness = 1.0 - normalizedDepth;

    vec3 color = (u_color_mode == 0)
        ? vec3(nearWhiteness)
        : magma(nearWhiteness);

    FragColor = vec4(color, 1.0);
}