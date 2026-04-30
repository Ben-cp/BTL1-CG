#version 330 core

precision mediump float;

in vec3 normal_interp;   // surface normal in view space (interpolated)
in vec3 vertPos;         // vertex position in view space (interpolated)
in vec3 colorInterp;     // height-mapped colour (interpolated)

// Lighting / material uniforms — uploaded by LightingManager
uniform mat3 K_materials;   // material colours  (rows: diffuse, specular, ambient)
uniform mat3 I_light;       // light intensities  (rows: diffuse, specular, ambient)
uniform int  mode;          // shading mode selector (passed to setup_phong)
uniform float shininess;    // specular exponent
uniform vec3 light_pos;     // light position in view space

out vec4 fragColor;

void main() {
    vec3 N = normalize(normal_interp);
    vec3 L = normalize(light_pos - vertPos);
    vec3 R = reflect(-L, N);          // reflected light direction
    vec3 V = normalize(-vertPos);     // direction toward viewer (at origin in view space)

    float specAngle = max(dot(R, V), 0.0);
    float specular  = pow(specAngle, shininess);

    // g = (diffuse_factor, specular_factor, ambient_factor)
    vec3 g = vec3(max(dot(L, N), 0.0), specular, 1.0);

    // Blend physics-based colour with the height-mapped vertex colour
    vec3 rgb = 0.5 * matrixCompMult(K_materials, I_light) * g + 0.5 * colorInterp;

    fragColor = vec4(rgb, 1.0);
}
