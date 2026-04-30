#version 330 core
layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_color;
layout(location = 2) in vec3 a_normal;
layout(location = 3) in vec2 aTexCoord;

uniform mat4 projection;
uniform mat4 view;
uniform mat4 model;
uniform vec3 u_camera_pos;

struct MaterialInfo {
    vec3 diffuse;
    vec3 specular;
    vec3 ambient;
    float shininess;
};

struct LightInfo {
    int enabled;
    int light_type;
    vec3 diffuse;
    vec3 specular;
    vec3 ambient;
    vec3 position;
    vec3 direction;
};

uniform MaterialInfo u_material;
uniform int u_light_count;
uniform LightInfo u_lights[4];
uniform vec3 u_global_ambient;

out vec3 v_color;
out vec3 v_normal;
out vec3 v_world_pos;
out vec2 vTexCoord;
out vec3 v_gouraud;

vec3 compute_light(vec3 normal, vec3 world_pos, vec3 albedo) {
    vec3 N = normalize(normal);
    vec3 V = normalize(u_camera_pos - world_pos);
    vec3 lighting = albedo * u_global_ambient * u_material.ambient;
    for (int i = 0; i < u_light_count && i < 4; ++i) {
        if (u_lights[i].enabled == 0) {
            continue;
        }
        vec3 L = normalize(u_lights[i].light_type == 0 ? -u_lights[i].direction : (u_lights[i].position - world_pos));
        float diff = max(dot(N, L), 0.0);
        vec3 diffuse = diff * albedo * u_lights[i].diffuse * u_material.diffuse;
        vec3 H = normalize(L + V);
        float spec = pow(max(dot(N, H), 0.0), u_material.shininess);
        vec3 specular = spec * u_lights[i].specular * u_material.specular;
        vec3 ambient = u_lights[i].ambient * albedo * u_material.ambient;
        lighting += diffuse + specular + ambient;
    }
    return lighting;
}

void main() {
    vec4 world = model * vec4(a_position, 1.0);
    mat3 normal_matrix = mat3(transpose(inverse(model)));
    v_world_pos = world.xyz;
    v_normal = normalize(normal_matrix * a_normal);
    v_color = a_color;
    vTexCoord = aTexCoord;
    v_gouraud = compute_light(v_normal, v_world_pos, a_color);
    gl_Position = projection * view * world;
}
