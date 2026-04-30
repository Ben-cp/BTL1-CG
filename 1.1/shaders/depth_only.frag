#version 330 core

in float v_view_depth;
layout(location = 0) out float FragDepthNormalized;

uniform float u_depth_near;
uniform float u_depth_far;

void main() {
    float t = clamp((v_view_depth - u_depth_near) / max(u_depth_far - u_depth_near, 1e-5), 0.0, 1.0);
    t = pow(t, 0.75);
    FragDepthNormalized = t;
}