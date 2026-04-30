#version 330 core
in vec3 v_color;
in vec3 v_normal;
in vec3 v_world_pos;
in vec2 vTexCoord;
in vec3 v_gouraud;
out vec4 FragColor;

uniform sampler2D u_texture;
uniform bool u_use_texture;
uniform int u_render_mode;
uniform vec3 u_base_color;
uniform vec3 u_camera_pos;
uniform vec3 u_global_ambient;
uniform float u_highlight_mix;
uniform vec3 u_highlight_color;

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

vec3 sample_albedo() {
    vec3 texturedVertexColor = v_color * texture(u_texture, vTexCoord).rgb;
    if (u_render_mode == 0) {
        return u_base_color;
    }
    if (u_render_mode == 1 || u_render_mode == 2 || u_render_mode == 3) {
        return mix(u_base_color, v_color, 0.85);
    }
    if (u_render_mode == 4) {
        return u_use_texture ? texturedVertexColor : u_base_color;
    }
    return u_use_texture ? texturedVertexColor : mix(u_base_color, v_color, 0.65);
}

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
    vec3 albedo = sample_albedo();
    vec3 color = albedo;
    if (u_render_mode == 2) {
        color = v_gouraud;
    } else if (u_render_mode == 3 || u_render_mode == 5) {
        color = compute_light(v_normal, v_world_pos, albedo);
    }
    color = mix(color, u_highlight_color, clamp(u_highlight_mix, 0.0, 1.0));
    FragColor = vec4(color, 1.0);
}
