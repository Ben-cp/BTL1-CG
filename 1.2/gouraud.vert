#version 330 core

// Attribute locations must match surface.py add_vbo() calls:
//   0 → position, 1 → color, 2 → analytical normal
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 color;
layout(location = 2) in vec3 normal;

uniform mat4 projection, modelview;

// Lighting / material uniforms — uploaded by LightingManager
uniform mat3 K_materials;
uniform mat3 I_light;
uniform float shininess;
uniform vec3 light_pos;

out vec3 colorInterp;   // lit colour passed to the fragment stage

void main() {
    vec4 vertPos4 = modelview * vec4(position, 1.0);
    vec3 vertPos  = vec3(vertPos4) / vertPos4.w;

    // Transform analytical normal into view space
    mat4 normal_matrix = transpose(inverse(modelview));
    vec3 N = normalize(vec3(normal_matrix * vec4(normal, 0.0)));

    // Per-vertex Phong lighting evaluation
    vec3 L = normalize(light_pos - vertPos);
    vec3 R = reflect(-L, N);
    vec3 V = normalize(-vertPos);

    float specAngle = max(dot(R, V), 0.0);
    float specular  = pow(specAngle, shininess);

    vec3 g = vec3(max(dot(L, N), 0.0), specular, 1.0);

    // Blend lighting with vertex colour
    vec3 lit = 0.5 * matrixCompMult(K_materials, I_light) * g + 0.5 * color;
    colorInterp = lit;

    gl_Position = projection * vertPos4;
}
