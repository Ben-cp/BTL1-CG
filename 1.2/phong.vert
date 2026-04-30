#version 330 core

// Attribute locations must match surface.py add_vbo() calls:
//   0 → position, 1 → color, 2 → analytical normal
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 color;
layout(location = 2) in vec3 normal;

uniform mat4 projection, modelview;

out vec3 normal_interp;   // normal in view space, for Phong in fragment shader
out vec3 vertPos;         // vertex position in view space
out vec3 colorInterp;

void main() {
    colorInterp = color;

    vec4 vertPos4 = modelview * vec4(position, 1.0);
    vertPos = vec3(vertPos4) / vertPos4.w;

    // Transform the analytical normal into view space.
    // Using transpose(inverse(modelview)) keeps normals correct under
    // non-uniform or non-orthogonal modelview transforms.
    mat4 normal_matrix = transpose(inverse(modelview));
    normal_interp = normalize(vec3(normal_matrix * vec4(normal, 0.0)));

    gl_Position = projection * vertPos4;
}
