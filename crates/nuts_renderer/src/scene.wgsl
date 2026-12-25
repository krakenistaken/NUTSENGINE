// Cook-Torrance GGX PBR scene shader with up to 16 lights, tangent-space normal
// mapping, emission and legacy-compatible unlit materials. Albedo textures are
// sRGB; normal maps are linear Rgba8Unorm.

const MAX_LIGHTS: u32 = 16u;
const PI: f32 = 3.14159265359;

struct Light {
    // xyz = world position, w = kind (0 = directional, 1 = point, 2 = spot)
    pos_kind: vec4<f32>,
    // xyz = propagation direction, w = range
    dir_range: vec4<f32>,
    // rgb = color, w = intensity
    color_intensity: vec4<f32>,
    // x = cos(inner), y = cos(outer)
    spot_params: vec4<f32>,
};

struct SceneUniforms {
    view_proj: mat4x4<f32>,
    // Three texel-snapped cascade matrices; unused entries are identity.
    cascade_view_proj: array<mat4x4<f32>, 3>,
    inverse_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    ambient: vec4<f32>,
    // rgb sky zenith, w = procedural skybox enabled
    env_sky: vec4<f32>,
    // rgb sky horizon, w = sun disk size
    env_horizon: vec4<f32>,
    // rgb ground horizon, w = ambient intensity
    env_ground: vec4<f32>,
    // rgb fog color, w = fog enabled
    env_fog: vec4<f32>,
    // x = fog density, y = reflection intensity, z = normal bias, w = shadow distance
    env_params: vec4<f32>,
    // x = IBL enabled, y = shadow filter, z = reserved
    env_params2: vec4<f32>,
    // xyz = direction toward the sun
    env_sun: vec4<f32>,
    // xyz = normalized camera forward (used for cascade depth).
    camera_forward: vec4<f32>,
    // x = shadows enabled, y = texel size, z = depth bias, w = normal bias
    shadow_params: vec4<f32>,
    // xyz = cascade split distances, w = active cascade count
    cascade_splits: vec4<f32>,
    // x = blend fraction, y = debug cascade tint, z = shadow distance, w = resolution
    cascade_params: vec4<f32>,
    light_count: u32,
    _padding0: u32,
    _padding1: u32,
    _padding2: u32,
    lights: array<Light, MAX_LIGHTS>,
};

@group(0) @binding(0) var<uniform> scene: SceneUniforms;
@group(0) @binding(1) var t_albedo: texture_2d<f32>;
@group(0) @binding(2) var s_albedo: sampler;
@group(0) @binding(3) var t_normal: texture_2d<f32>;
@group(0) @binding(4) var s_normal: sampler;
@group(1) @binding(0) var t_shadow: texture_depth_2d_array;
@group(1) @binding(1) var s_shadow: sampler_comparison;

const MAX_BONES: u32 = 128u;
struct BonePalette {
    matrices: array<mat4x4<f32>, 128>,
};
@group(2) @binding(0) var<uniform> bone_palette: BonePalette;

struct TerrainLayers {
    layer_tints: array<vec4<f32>, 4>,
    // x = roughness, y = metallic, z = normal strength, w = uv scale
    layer_params: array<vec4<f32>, 4>,
    // bit 0 = has albedo texture, bit 1 = has normal texture
    layer_flags: vec4<u32>,
};
@group(3) @binding(0) var<uniform> terrain_layers: TerrainLayers;
@group(3) @binding(1) var layer0_albedo: texture_2d<f32>;
@group(3) @binding(2) var layer1_albedo: texture_2d<f32>;
@group(3) @binding(3) var layer2_albedo: texture_2d<f32>;
@group(3) @binding(4) var layer3_albedo: texture_2d<f32>;
@group(3) @binding(5) var layer0_normal: texture_2d<f32>;
@group(3) @binding(6) var layer1_normal: texture_2d<f32>;
@group(3) @binding(7) var layer2_normal: texture_2d<f32>;
@group(3) @binding(8) var layer3_normal: texture_2d<f32>;
@group(3) @binding(9) var terrain_sampler: sampler;

// Buffer slot 0: retained local-space mesh geometry.
struct MeshVertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec3<f32>,
    @location(3) uv: vec2<f32>,
};

struct TerrainVertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(15) layer_weights: vec4<f32>,
};

struct SkinnedMeshVertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(13) joint_indices: vec4<u32>,
    @location(14) joint_weights: vec4<f32>,
};

// Buffer slot 1: one transform and material set per hardware instance.
struct InstanceInput {
    @location(4) model_col0: vec4<f32>,
    @location(5) model_col1: vec4<f32>,
    @location(6) model_col2: vec4<f32>,
    @location(7) model_col3: vec4<f32>,
    @location(8) base_color: vec4<f32>,
    // unlit, metallic, smoothness, normal_strength
    @location(9) material_params: vec4<f32>,
    // reflectance, alpha_cutoff, receive_shadows, reserved
    @location(10) extra_params: vec4<f32>,
    @location(11) emission: vec4<f32>,
    // u0, v0, u1, v1
    @location(12) uv_rect: vec4<f32>,
};

// Legacy editor/helper geometry (grid, outlines, colliders, billboards) uses
// a compact full material vertex layout and the `vs_line` entry point.
struct LineVertexInput {
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) normal: vec3<f32>,
    @location(3) tangent: vec3<f32>,
    @location(4) uv: vec2<f32>,
    @location(5) unlit: f32,
    @location(6) metallic: f32,
    @location(7) smoothness: f32,
    @location(8) reflectance: f32,
    @location(9) alpha_cutoff: f32,
    @location(10) normal_strength: f32,
    @location(11) emission: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) world_pos: vec3<f32>,
    @location(4) world_tangent: vec3<f32>,
    // unlit, metallic, smoothness, reflectance
    @location(5) @interpolate(flat) material_params: vec4<f32>,
    // alpha_cutoff, normal_strength, unused, unused
    @location(6) @interpolate(flat) material_params2: vec4<f32>,
    @location(7) @interpolate(flat) emission: vec3<f32>,
};

struct SkyVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct TerrainVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) world_tangent: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) layer_weights: vec4<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) vertex_index: u32) -> SkyVertexOutput {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var uvs = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0),
    );
    var output: SkyVertexOutput;
    output.clip_position = vec4<f32>(positions[vertex_index], 1.0, 1.0);
    output.uv = uvs[vertex_index];
    return output;
}

@fragment
fn fs_sky(input: SkyVertexOutput) -> @location(0) vec4<f32> {
    let ndc = vec2<f32>(input.uv.x * 2.0 - 1.0, 1.0 - input.uv.y * 2.0);
    let near = scene.inverse_view_proj * vec4<f32>(ndc, 0.0, 1.0);
    let far = scene.inverse_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    let direction = normalize(far.xyz / far.w - near.xyz / near.w);
    return vec4<f32>(environment_color(direction, 0.0), 1.0);
}


@vertex
fn vs_main(input: MeshVertexInput, instance: InstanceInput) -> VertexOutput {
    let model = mat4x4<f32>(
        instance.model_col0,
        instance.model_col1,
        instance.model_col2,
        instance.model_col3,
    );
    let world_position = model * vec4<f32>(input.position, 1.0);

    var output: VertexOutput;
    output.clip_position = scene.view_proj * world_position;
    output.color = instance.base_color;
    output.normal = normalize((model * vec4<f32>(input.normal, 0.0)).xyz);
    output.uv = instance.uv_rect.xy
        + input.uv * (instance.uv_rect.zw - instance.uv_rect.xy);
    output.world_pos = world_position.xyz;
    output.world_tangent = normalize((model * vec4<f32>(input.tangent, 0.0)).xyz);
    output.material_params = vec4<f32>(
        instance.material_params.x,
        instance.material_params.y,
        instance.material_params.z,
        instance.extra_params.x,
    );
    output.material_params2 = vec4<f32>(
        instance.extra_params.y,
        instance.material_params.w,
        instance.extra_params.z,
        0.0,
    );
    output.emission = instance.emission.xyz;
    return output;
}

@vertex
fn vs_terrain(input: TerrainVertexInput, instance: InstanceInput) -> TerrainVertexOutput {
    let model = mat4x4<f32>(
        instance.model_col0,
        instance.model_col1,
        instance.model_col2,
        instance.model_col3,
    );
    let world_position = model * vec4<f32>(input.position, 1.0);
    var output: TerrainVertexOutput;
    output.clip_position = scene.view_proj * world_position;
    output.world_pos = world_position.xyz;
    output.normal = normalize((model * vec4<f32>(input.normal, 0.0)).xyz);
    output.world_tangent = normalize((model * vec4<f32>(input.tangent, 0.0)).xyz);
    output.uv = input.uv;
    output.layer_weights = input.layer_weights;
    return output;
}

@vertex
fn vs_skinned_main(input: SkinnedMeshVertexInput, instance: InstanceInput) -> VertexOutput {
    let model = mat4x4<f32>(
        instance.model_col0,
        instance.model_col1,
        instance.model_col2,
        instance.model_col3,
    );
    let i0 = min(input.joint_indices.x, MAX_BONES - 1u);
    let i1 = min(input.joint_indices.y, MAX_BONES - 1u);
    let i2 = min(input.joint_indices.z, MAX_BONES - 1u);
    let i3 = min(input.joint_indices.w, MAX_BONES - 1u);
    let skin_mat =
        bone_palette.matrices[i0] * input.joint_weights.x +
        bone_palette.matrices[i1] * input.joint_weights.y +
        bone_palette.matrices[i2] * input.joint_weights.z +
        bone_palette.matrices[i3] * input.joint_weights.w;
    let world_mat = model * skin_mat;
    let world_position = world_mat * vec4<f32>(input.position, 1.0);

    var output: VertexOutput;
    output.clip_position = scene.view_proj * world_position;
    output.color = instance.base_color;
    output.normal = normalize((world_mat * vec4<f32>(input.normal, 0.0)).xyz);
    output.uv = instance.uv_rect.xy
        + input.uv * (instance.uv_rect.zw - instance.uv_rect.xy);
    output.world_pos = world_position.xyz;
    output.world_tangent = normalize((world_mat * vec4<f32>(input.tangent, 0.0)).xyz);
    output.material_params = vec4<f32>(
        instance.material_params.x,
        instance.material_params.y,
        instance.material_params.z,
        instance.extra_params.x,
    );
    output.material_params2 = vec4<f32>(
        instance.extra_params.y,
        instance.material_params.w,
        instance.extra_params.z,
        0.0,
    );
    output.emission = instance.emission.xyz;
    return output;
}

@vertex
fn vs_line(input: LineVertexInput) -> VertexOutput {
    var output: VertexOutput;
    output.clip_position = scene.view_proj * vec4<f32>(input.position, 1.0);
    output.color = input.color;
    output.normal = input.normal;
    output.uv = input.uv;
    output.world_pos = input.position;
    output.world_tangent = input.tangent;
    output.material_params = vec4<f32>(
        input.unlit,
        input.metallic,
        input.smoothness,
        input.reflectance,
    );
    output.material_params2 = vec4<f32>(
        input.alpha_cutoff,
        input.normal_strength,
        0.0,
        0.0,
    );
    output.emission = input.emission;
    return output;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let albedo = input.color * textureSample(t_albedo, s_albedo, input.uv);
    if (albedo.a < input.material_params2.x) {
        discard;
    }

    if (input.material_params.x > 0.5) {
        return vec4<f32>(albedo.rgb + input.emission, albedo.a);
    }

    var n_geom = input.normal;
    if (length(n_geom) < 0.0001) {
        n_geom = vec3<f32>(0.0, 1.0, 0.0);
    } else {
        n_geom = normalize(n_geom);
    }
    var tangent = input.world_tangent - n_geom * dot(input.world_tangent, n_geom);
    let tangent_length = length(tangent);
    if (tangent_length < 0.0001) {
        let hint = select(
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(1.0, 0.0, 0.0),
            abs(n_geom.y) > 0.9,
        );
        tangent = normalize(cross(n_geom, hint));
    } else {
        tangent = tangent / tangent_length;
    }
    let bitangent = cross(n_geom, tangent);

    // Phase 11/12 normal mapping: keep N_geom for shadow bias and use the
    // perturbed N for all lighting, IBL and environment reflections.
    let normal_sample = textureSample(t_normal, s_normal, input.uv).rgb;
    var n_tan = normal_sample * 2.0 - vec3<f32>(1.0, 1.0, 1.0);
    n_tan = normalize(vec3<f32>(
        n_tan.x * input.material_params2.y,
        n_tan.y * input.material_params2.y,
        max(n_tan.z, 0.001),
    ));
    let normal = normalize(tangent * n_tan.x + bitangent * n_tan.y + n_geom * n_tan.z);

    let metallic = clamp(input.material_params.y, 0.0, 1.0);
    let smoothness = clamp(input.material_params.z, 0.0, 1.0);
    let reflectance = clamp(input.material_params.w, 0.0, 1.0);
    let roughness = clamp(1.0 - smoothness, 0.05, 1.0);
    let alpha_r = roughness * roughness;
    let alpha_r2 = alpha_r * alpha_r;
    let view = normalize(scene.camera_pos.xyz - input.world_pos);
    let sun_direction = normalize(scene.env_sun.xyz);

    let view_z = max(
        dot(input.world_pos - scene.camera_pos.xyz, scene.camera_forward.xyz),
        0.0,
    );
    let active_cascades = u32(scene.cascade_splits.w + 0.5);
    let cascade = cascade_for_depth(view_z, active_cascades);
    var directional_shadow = 1.0;
    if (scene.shadow_params.x > 0.5) {
        directional_shadow = sample_cascade(
            cascade,
            input.world_pos,
            n_geom,
            sun_direction,
            view_z,
        );
        if (cascade + 1u < active_cascades) {
            let range_start = cascade_range_start(cascade);
            let range_end = cascade_range_end(cascade);
            let blend_width = (range_end - range_start) * scene.cascade_params.x;
            if (blend_width > 0.0001 && view_z > range_end - blend_width) {
                let t = smoothstep(range_end - blend_width, range_end, view_z);
                directional_shadow = mix(
                    directional_shadow,
                    sample_cascade(
                        cascade + 1u,
                        input.world_pos,
                        n_geom,
                        sun_direction,
                        view_z,
                    ),
                    t,
                );
            }
        }
        let fade_start = scene.cascade_params.z * 0.85;
        let fade = smoothstep(
            fade_start,
            scene.cascade_params.z,
            distance(scene.camera_pos.xyz, input.world_pos),
        );
        directional_shadow = mix(directional_shadow, 1.0, fade);
    }

    let NdotV = max(dot(normal, view), 0.0001);
    let dielectric_f0 = vec3<f32>(0.16 * reflectance * reflectance);
    let F0 = mix(dielectric_f0, albedo.rgb, metallic);

    var light_total = vec3<f32>(0.0);

    for (var index: u32 = 0u; index < scene.light_count; index = index + 1u) {
        let light = scene.lights[index];
        let kind = light.pos_kind.w;
        var direction_to_light = vec3<f32>(0.0, 1.0, 0.0);
        var attenuation = 1.0;

        if (kind < 0.5) {
            direction_to_light = normalize(-light.dir_range.xyz);
            attenuation = directional_shadow;
        } else {
            let to_light = light.pos_kind.xyz - input.world_pos;
            let distance = length(to_light);
            direction_to_light = to_light / max(distance, 0.0001);

            let range = max(light.dir_range.w, 0.001);
            let ratio = clamp(distance / range, 0.0, 1.0);
            let window = 1.0 - ratio * ratio * ratio * ratio;
            attenuation = (window * window) / (1.0 + 1.5 * ratio * ratio);

            if (kind > 1.5) {
                let cos_theta = dot(-direction_to_light, normalize(light.dir_range.xyz));
                let denominator = max(light.spot_params.x - light.spot_params.y, 0.0001);
                let spot = clamp(
                    (cos_theta - light.spot_params.y) / denominator,
                    0.0,
                    1.0,
                );
                attenuation = attenuation * spot * spot;
            }
        }

        let NdotL = max(dot(normal, direction_to_light), 0.0);
        if (NdotL <= 0.0) {
            continue;
        }
        let half_vector = normalize(direction_to_light + view);
        let NdotH = max(dot(normal, half_vector), 0.0);
        let VdotH = max(dot(view, half_vector), 0.0);

        let denominator = NdotH * NdotH * (alpha_r2 - 1.0) + 1.0;
        let distribution = alpha_r2 / (PI * denominator * denominator);
        let k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
        let g_light = NdotL / (NdotL * (1.0 - k) + k);
        let g_view = NdotV / (NdotV * (1.0 - k) + k);
        let geometry = g_light * g_view;
        let fresnel = F0
            + (vec3<f32>(1.0) - F0) * pow(1.0 - VdotH, 5.0);
        let specular_brdf = distribution * geometry * fresnel
            / max(4.0 * NdotL * NdotV, 0.0001);

        // The diffuse BRDF divides by PI; scaling the authored light intensity
        // by PI keeps the editor's 1.2 sunlight visually equivalent to earlier
        // non-physical builds while preserving the GGX energy terms.
        let radiance = light.color_intensity.rgb
            * light.color_intensity.w
            * attenuation
            * PI;
        let diffuse_weight = (vec3<f32>(1.0) - fresnel) * (1.0 - metallic);
        light_total += (diffuse_weight * albedo.rgb / PI + specular_brdf)
            * radiance
            * NdotL;
    }

    let ambient_scale = scene.env_ground.w;
    let sky_ambient = scene.env_sky.rgb * ambient_scale;
    let ground_ambient = scene.env_ground.rgb * ambient_scale;
    let hemisphere = mix(ground_ambient, sky_ambient, normal.y * 0.5 + 0.5);
    var ambient = albedo.rgb * hemisphere * (1.0 - metallic);

    if (scene.env_params2.x > 0.5) {
        let reflection = reflect(-view, normal);
        let environment = environment_color(reflection, roughness);
        let env_brdf = environment_brdf(roughness, NdotV);
        let cavity = clamp(dot(normal, n_geom), 0.35, 1.0);
        let specular_environment = environment
            * (F0 * env_brdf.x + env_brdf.y)
            * scene.env_params.y
            * cavity;
        ambient += specular_environment;
    }

    var shaded = ambient + light_total + input.emission;

    // Debug cascade visualization keeps the authored lighting readable while
    // making near/mid/far transitions obvious during tuning.
    if (scene.cascade_params.y > 0.5) {
        let tint = debug_cascade_tint(cascade);
        shaded = mix(shaded, shaded * tint * 1.25 + tint * 0.04, 0.28);
    }

    if (scene.env_fog.w > 0.5) {
        let fog_distance = distance(scene.camera_pos.xyz, input.world_pos);
        let fog = 1.0 - exp(-scene.env_params.x * fog_distance);
        shaded = mix(shaded, scene.env_fog.rgb, clamp(fog, 0.0, 1.0));
    }

    return vec4<f32>(shaded, albedo.a);
}

fn sample_triplanar_albedo(
    tex: texture_2d<f32>,
    samp: sampler,
    world_pos: vec3<f32>,
    blend_w: vec3<f32>,
    uv_scale: f32,
) -> vec3<f32> {
    let scale = max(uv_scale, 0.001);
    let x = textureSample(tex, samp, world_pos.zy * scale).rgb;
    let y = textureSample(tex, samp, world_pos.xz * scale).rgb;
    let z = textureSample(tex, samp, world_pos.xy * scale).rgb;
    return x * blend_w.x + y * blend_w.y + z * blend_w.z;
}

fn sample_triplanar_normal(
    tex: texture_2d<f32>,
    samp: sampler,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    blend_w: vec3<f32>,
    uv_scale: f32,
    normal_strength: f32,
) -> vec3<f32> {
    let scale = max(uv_scale, 0.001);
    let strength = clamp(normal_strength, 0.0, 3.0);
    let tangent_scale = vec2<f32>(strength, strength);
    let ts_x = (textureSample(tex, samp, world_pos.zy * scale).xyz * 2.0 - 1.0)
        * vec3<f32>(tangent_scale, 1.0);
    let ts_y = (textureSample(tex, samp, world_pos.xz * scale).xyz * 2.0 - 1.0)
        * vec3<f32>(tangent_scale, 1.0);
    let ts_z = (textureSample(tex, samp, world_pos.xy * scale).xyz * 2.0 - 1.0)
        * vec3<f32>(tangent_scale, 1.0);
    // Whiteout blending in world space, then swizzle each projection.
    let n_x = vec3<f32>(ts_x.x + geom_n.z, ts_x.y + geom_n.y, abs(ts_x.z) * geom_n.x);
    let n_y = vec3<f32>(ts_y.x + geom_n.x, ts_y.y + geom_n.z, abs(ts_y.z) * geom_n.y);
    let n_z = vec3<f32>(ts_z.x + geom_n.x, ts_z.y + geom_n.y, abs(ts_z.z) * geom_n.z);
    let blended = n_x.zyx * blend_w.x + n_y.xzy * blend_w.y + n_z.xyz * blend_w.z;
    let mapped = normalize(blended + geom_n * 0.0001);
    return normalize(mix(geom_n, mapped, clamp(strength, 0.0, 1.0)));
}

@fragment
fn fs_terrain(input: TerrainVertexOutput) -> @location(0) vec4<f32> {
    var world_n = input.normal;
    if (length(world_n) < 0.0001) {
        world_n = vec3<f32>(0.0, 1.0, 0.0);
    } else {
        world_n = normalize(world_n);
    }

    let raw_weights = max(input.layer_weights, vec4<f32>(0.0));
    let weight_sum = max(raw_weights.x + raw_weights.y + raw_weights.z + raw_weights.w, 0.0001);
    let weights = raw_weights / weight_sum;

    // Triplanar axis weights from the geometric world normal.
    let tri_raw = pow(abs(world_n), vec3<f32>(4.0));
    let tri_sum = max(tri_raw.x + tri_raw.y + tri_raw.z, 0.0001);
    let tri = tri_raw / tri_sum;

    var albedo_rgb = vec3<f32>(0.0);
    var roughness = 0.0;
    var metallic = 0.0;
    var blended_n = vec3<f32>(0.0);

    // Each layer samples only its own albedo, normal, tint, params and UV
    // scale. Empty slots are bound to 1x1 white / flat-normal fallbacks.
    if (weights.x > 0.001) {
        let a0 = sample_triplanar_albedo(
            layer0_albedo, terrain_sampler, input.world_pos, tri, terrain_layers.layer_params[0].w,
        ) * terrain_layers.layer_tints[0].rgb;
        let n0 = sample_triplanar_normal(
            layer0_normal, terrain_sampler, input.world_pos, world_n, tri,
            terrain_layers.layer_params[0].w, terrain_layers.layer_params[0].z,
        );
        albedo_rgb += a0 * weights.x;
        roughness += terrain_layers.layer_params[0].x * weights.x;
        metallic += terrain_layers.layer_params[0].y * weights.x;
        blended_n += n0 * weights.x;
    }
    if (weights.y > 0.001) {
        let a1 = sample_triplanar_albedo(
            layer1_albedo, terrain_sampler, input.world_pos, tri, terrain_layers.layer_params[1].w,
        ) * terrain_layers.layer_tints[1].rgb;
        let n1 = sample_triplanar_normal(
            layer1_normal, terrain_sampler, input.world_pos, world_n, tri,
            terrain_layers.layer_params[1].w, terrain_layers.layer_params[1].z,
        );
        albedo_rgb += a1 * weights.y;
        roughness += terrain_layers.layer_params[1].x * weights.y;
        metallic += terrain_layers.layer_params[1].y * weights.y;
        blended_n += n1 * weights.y;
    }
    if (weights.z > 0.001) {
        let a2 = sample_triplanar_albedo(
            layer2_albedo, terrain_sampler, input.world_pos, tri, terrain_layers.layer_params[2].w,
        ) * terrain_layers.layer_tints[2].rgb;
        let n2 = sample_triplanar_normal(
            layer2_normal, terrain_sampler, input.world_pos, world_n, tri,
            terrain_layers.layer_params[2].w, terrain_layers.layer_params[2].z,
        );
        albedo_rgb += a2 * weights.z;
        roughness += terrain_layers.layer_params[2].x * weights.z;
        metallic += terrain_layers.layer_params[2].y * weights.z;
        blended_n += n2 * weights.z;
    }
    if (weights.w > 0.001) {
        let a3 = sample_triplanar_albedo(
            layer3_albedo, terrain_sampler, input.world_pos, tri, terrain_layers.layer_params[3].w,
        ) * terrain_layers.layer_tints[3].rgb;
        let n3 = sample_triplanar_normal(
            layer3_normal, terrain_sampler, input.world_pos, world_n, tri,
            terrain_layers.layer_params[3].w, terrain_layers.layer_params[3].z,
        );
        albedo_rgb += a3 * weights.w;
        roughness += terrain_layers.layer_params[3].x * weights.w;
        metallic += terrain_layers.layer_params[3].y * weights.w;
        blended_n += n3 * weights.w;
    }

    var normal = world_n;
    if (length(blended_n) > 0.0001) {
        normal = normalize(blended_n);
    }
    roughness = clamp(roughness, 0.05, 1.0);
    metallic = clamp(metallic, 0.0, 1.0);

    let view = normalize(scene.camera_pos.xyz - input.world_pos);
    let sun_direction = normalize(scene.env_sun.xyz);
    let view_z = max(dot(input.world_pos - scene.camera_pos.xyz, scene.camera_forward.xyz), 0.0);
    let active_cascades = u32(scene.cascade_splits.w + 0.5);
    let cascade = cascade_for_depth(view_z, active_cascades);
    var directional_shadow = 1.0;
    if (scene.shadow_params.x > 0.5) {
        directional_shadow = sample_cascade(cascade, input.world_pos, world_n, sun_direction, view_z);
        let fade_start = scene.cascade_params.z * 0.85;
        let fade = smoothstep(fade_start, scene.cascade_params.z, distance(scene.camera_pos.xyz, input.world_pos));
        directional_shadow = mix(directional_shadow, 1.0, fade);
    }

    let NdotV = max(dot(normal, view), 0.0001);
    let F0 = mix(vec3<f32>(0.04), albedo_rgb, metallic);
    var light_total = vec3<f32>(0.0);
    for (var index: u32 = 0u; index < scene.light_count; index = index + 1u) {
        let light = scene.lights[index];
        let kind = light.pos_kind.w;
        var direction_to_light = vec3<f32>(0.0, 1.0, 0.0);
        var attenuation = 1.0;
        if (kind < 0.5) {
            direction_to_light = normalize(-light.dir_range.xyz);
            attenuation = directional_shadow;
        } else {
            let to_light = light.pos_kind.xyz - input.world_pos;
            let distance_to_light = length(to_light);
            direction_to_light = to_light / max(distance_to_light, 0.0001);
            let range = max(light.dir_range.w, 0.001);
            let ratio = clamp(distance_to_light / range, 0.0, 1.0);
            let window = 1.0 - ratio * ratio * ratio * ratio;
            attenuation = (window * window) / (1.0 + 1.5 * ratio * ratio);
        }
        let NdotL = max(dot(normal, direction_to_light), 0.0);
        if (NdotL <= 0.0) {
            continue;
        }
        let half_vector = normalize(direction_to_light + view);
        let NdotH = max(dot(normal, half_vector), 0.0);
        let shininess = mix(12.0, 256.0, 1.0 - roughness);
        let specular = pow(NdotH, shininess) * (1.0 - roughness) * 0.35;
        let diffuse = albedo_rgb * (1.0 - metallic) / PI;
        let radiance = light.color_intensity.rgb * light.color_intensity.w * attenuation * PI;
        light_total += (diffuse + F0 * specular) * radiance * NdotL;
    }

    let ambient_scale = scene.env_ground.w;
    let sky_ambient = scene.env_sky.rgb * ambient_scale;
    let ground_ambient = scene.env_ground.rgb * ambient_scale;
    let hemisphere = mix(ground_ambient, sky_ambient, normal.y * 0.5 + 0.5);
    var shaded = albedo_rgb * hemisphere * (1.0 - metallic) + light_total;
    if (scene.env_params2.x > 0.5) {
        let reflection = reflect(-view, normal);
        let environment = environment_color(reflection, roughness);
        let env_brdf = environment_brdf(roughness, NdotV);
        shaded += environment * (F0 * env_brdf.x + env_brdf.y) * scene.env_params.y;
    }
    if (scene.env_fog.w > 0.5) {
        let fog_distance = distance(scene.camera_pos.xyz, input.world_pos);
        let fog = 1.0 - exp(-scene.env_params.x * fog_distance);
        shaded = mix(shaded, scene.env_fog.rgb, clamp(fog, 0.0, 1.0));
    }
    return vec4<f32>(shaded, 1.0);
}

fn shadow_visibility(
    uv: vec2<f32>,
    depth: f32,
    filter_mode: u32,
    texel: f32,
    layer: u32,
) -> f32 {
    let array_index = i32(layer);
    if (filter_mode == 0u) {
        return textureSampleCompareLevel(t_shadow, s_shadow, uv, array_index, depth);
    }
    if (filter_mode == 1u) {
        var poisson = array<vec2<f32>, 4>(
            vec2<f32>(-0.326, -0.406),
            vec2<f32>(-0.840, -0.074),
            vec2<f32>(0.326, 0.406),
            vec2<f32>(0.840, 0.074),
        );
        let rotation = fract(sin(dot(uv, vec2<f32>(12.9898, 78.233))) * 43758.5453)
            * 6.2831853;
        let cosine = cos(rotation);
        let sine = sin(rotation);
        var visibility = 0.0;
        for (var index: u32 = 0u; index < 4u; index = index + 1u) {
            let offset = poisson[index];
            let rotated = vec2<f32>(
                offset.x * cosine - offset.y * sine,
                offset.x * sine + offset.y * cosine,
            );
            visibility += textureSampleCompareLevel(
                t_shadow,
                s_shadow,
                uv + rotated * texel,
                array_index,
                depth,
            );
        }
        return visibility / 4.0;
    }
    var visibility = 0.0;
    for (var y: i32 = -1; y <= 1; y = y + 1) {
        for (var x: i32 = -1; x <= 1; x = x + 1) {
            visibility += textureSampleCompareLevel(
                t_shadow,
                s_shadow,
                uv + vec2<f32>(f32(x), f32(y)) * texel,
                array_index,
                depth,
            );
        }
    }
    return visibility / 9.0;
}

fn cascade_for_depth(view_z: f32, active_count: u32) -> u32 {
    if (active_count <= 1u) {
        return 0u;
    }
    if (view_z > scene.cascade_splits.y && active_count > 2u) {
        return 2u;
    }
    if (view_z > scene.cascade_splits.x) {
        return 1u;
    }
    return 0u;
}

fn cascade_range_start(index: u32) -> f32 {
    if (index == 1u) {
        return scene.cascade_splits.x;
    }
    if (index == 2u) {
        return scene.cascade_splits.y;
    }
    return 0.0;
}

fn cascade_range_end(index: u32) -> f32 {
    if (index == 0u) {
        return scene.cascade_splits.x;
    }
    if (index == 1u) {
        return scene.cascade_splits.y;
    }
    return scene.cascade_splits.z;
}

fn sample_cascade(
    layer: u32,
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    sun_direction: vec3<f32>,
    view_z: f32,
) -> f32 {
    let cascade_scale = 1.0 + f32(layer) * 2.0;
    let depth_bias = scene.shadow_params.z * cascade_scale;
    let texel_world = scene.shadow_params.y * max(view_z, 1.0) * 2.0;
    let normal_offset = scene.shadow_params.w * cascade_scale
        * (1.0 - max(dot(normal, sun_direction), 0.0))
        + texel_world * 0.35;
    let biased = world_pos + normal * normal_offset;
    let light_clip = scene.cascade_view_proj[layer] * vec4<f32>(biased, 1.0);
    if (light_clip.w <= 0.0) {
        return 1.0;
    }
    let ndc = light_clip.xyz / light_clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0
        || ndc.z <= 0.0 || ndc.z >= 1.0)
    {
        return 1.0;
    }
    return shadow_visibility(
        uv,
        ndc.z - depth_bias,
        u32(scene.env_params2.y + 0.5),
        scene.shadow_params.y,
        layer,
    );
}

fn debug_cascade_tint(index: u32) -> vec3<f32> {
    if (index == 0u) {
        return vec3<f32>(0.30, 1.0, 0.35);
    }
    if (index == 1u) {
        return vec3<f32>(1.0, 0.85, 0.25);
    }
    return vec3<f32>(0.30, 0.55, 1.0);
}

fn environment_color(direction: vec3<f32>, roughness: f32) -> vec3<f32> {
    if (scene.env_sky.w < 0.5) {
        return scene.env_ground.rgb;
    }
    let sky_t = pow(clamp(direction.y, 0.0, 1.0), 0.55);
    let ground_t = pow(clamp(-direction.y, 0.0, 1.0), 0.7);
    let sky = mix(scene.env_horizon.rgb, scene.env_sky.rgb, sky_t);
    let ground = mix(scene.env_horizon.rgb, scene.env_ground.rgb, ground_t);
    var color = select(ground, sky, direction.y >= 0.0);
    let sun = normalize(scene.env_sun.xyz);
    let sun_size = clamp(scene.env_horizon.w, 0.001, 1.0);
    let sun_sharpness = mix(4096.0, 12.0, sqrt(sun_size));
    let sun_lobe = pow(max(dot(direction, sun), 0.0), sun_sharpness);
    color += vec3<f32>(1.0, 0.9, 0.72) * sun_lobe * (2.0 - roughness);
    return mix(color, scene.env_horizon.rgb, clamp(roughness, 0.0, 1.0) * 0.55);
}

fn environment_brdf(roughness: f32, NdotV: f32) -> vec2<f32> {
    // Karis 2014 environment BRDF approximation.
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = roughness * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * NdotV)) * r.x + r.y;
    return vec2<f32>(-1.04, 1.04) * a004 + r.zw;
}

// Particles keep their soft alpha edges: no cutout, no lighting.
@fragment
fn fs_particle(input: VertexOutput) -> @location(0) vec4<f32> {
    return input.color * textureSample(t_albedo, s_albedo, input.uv);
}
