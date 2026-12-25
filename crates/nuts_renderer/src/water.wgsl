//! Depth-aware Gerstner-style water with refraction, sky reflection and foam.

struct WaterUniforms {
    view_proj: mat4x4<f32>,
    inverse_view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    camera_pos: vec4<f32>,
    shallow_color: vec4<f32>,
    deep_color: vec4<f32>,
    foam_color: vec4<f32>,
    // xyz = direction toward the sun, w = sun intensity
    sun_direction: vec4<f32>,
    sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>,
    ground_horizon: vec4<f32>,
    // x = amplitude, y = frequency, z = speed, w = time
    params0: vec4<f32>,
    // x = ripple strength, y = depth absorption, z = foam depth, w = reflection
    params1: vec4<f32>,
    // x = refraction, y = smoothness, z = sun size, w = unused
    params2: vec4<f32>,
    // xy = viewport pixel size, zw = 1 / viewport size
    screen: vec4<f32>,
};

@group(0) @binding(0) var<uniform> water: WaterUniforms;
@group(1) @binding(0) var t_refraction: texture_2d<f32>;
@group(1) @binding(1) var s_refraction: sampler;
@group(1) @binding(2) var t_scene_depth: texture_depth_2d;

const WAVE_DIRECTIONS = array<vec2<f32>, 4>(
    vec2<f32>(0.8, 0.6),
    vec2<f32>(-0.6, 0.8),
    vec2<f32>(0.2, -0.97979596),
    vec2<f32>(-0.94, -0.34285788),
);
const WAVE_AMPLITUDES = array<f32, 4>(0.50, 0.25, 0.15, 0.10);
const WAVE_FREQUENCIES = array<f32, 4>(1.0, 1.7, 2.6, 4.1);
const WAVE_SPEEDS = array<f32, 4>(1.0, 1.35, 1.8, 2.2);
const WAVE_PHASES = array<f32, 4>(0.0, 1.3, 2.1, 4.2);

struct WaterVertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec3<f32>,
    @location(3) uv: vec2<f32>,
};

struct WaterVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) local_pos: vec2<f32>,
    @location(3) wave_height: f32,
};

fn wave_phase(index: u32, local_x: f32, local_z: f32) -> f32 {
    let dir = WAVE_DIRECTIONS[index];
    return (dir.x * local_x + dir.y * local_z)
        * water.params0.y
        * WAVE_FREQUENCIES[index]
        + water.params0.w * water.params0.z * WAVE_SPEEDS[index]
        + WAVE_PHASES[index];
}

@vertex
fn vs_water(input: WaterVertexInput) -> WaterVertexOutput {
    var local = input.position;
    var height = 0.0;
    var slope_x = 0.0;
    var slope_z = 0.0;
    for (var index: u32 = 0u; index < 4u; index = index + 1u) {
        let dir = WAVE_DIRECTIONS[index];
        let phase = wave_phase(index, local.x, local.z);
        let amplitude = water.params0.x * WAVE_AMPLITUDES[index];
        let frequency = water.params0.y * WAVE_FREQUENCIES[index];
        height += sin(phase) * amplitude;
        slope_x += cos(phase) * amplitude * dir.x * frequency;
        slope_z += cos(phase) * amplitude * dir.y * frequency;
        // A small horizontal Gerstner displacement gives crests their lean.
        local.x += cos(phase) * amplitude * dir.x * 0.18;
        local.z += cos(phase) * amplitude * dir.y * 0.18;
    }
    local.y += height;
    let world = water.model * vec4<f32>(local, 1.0);
    let world_normal = normalize(
        (water.model * vec4<f32>(normalize(vec3<f32>(-slope_x, 1.0, -slope_z)), 0.0)).xyz,
    );

    var output: WaterVertexOutput;
    output.clip_position = water.view_proj * world;
    output.world_pos = world.xyz;
    output.normal = world_normal;
    output.local_pos = input.position.xz;
    output.wave_height = height;
    return output;
}

fn environment_color(direction: vec3<f32>, roughness: f32) -> vec3<f32> {
    let sky_t = pow(clamp(direction.y, 0.0, 1.0), 0.55);
    let ground_t = pow(clamp(-direction.y, 0.0, 1.0), 0.7);
    let sky = mix(water.sky_horizon.rgb, water.sky_zenith.rgb, sky_t);
    let ground = mix(water.sky_horizon.rgb, water.ground_horizon.rgb, ground_t);
    var color = select(ground, sky, direction.y >= 0.0);
    let sun = normalize(water.sun_direction.xyz);
    let sun_size = clamp(water.params2.z, 0.001, 1.0);
    let sharpness = mix(4096.0, 16.0, sqrt(sun_size));
    let lobe = pow(max(dot(direction, sun), 0.0), sharpness);
    color += vec3<f32>(1.0, 0.92, 0.75) * lobe * (2.0 - roughness);
    return mix(color, water.sky_horizon.rgb, roughness * 0.45);
}

fn reconstruct_distance(screen_uv: vec2<f32>, depth: f32) -> f32 {
    let ndc = vec2<f32>(screen_uv.x * 2.0 - 1.0, 1.0 - screen_uv.y * 2.0);
    let clip = water.inverse_view_proj * vec4<f32>(ndc, depth, 1.0);
    if (clip.w <= 0.00001) {
        return 100000.0;
    }
    return distance(clip.xyz / clip.w, water.camera_pos.xyz);
}

@fragment
fn fs_water(input: WaterVertexOutput) -> @location(0) vec4<f32> {
    let time = water.params0.w;
    let p = input.world_pos.xz;
    var wave_normal = normalize(input.normal);
    let ripple = water.params1.x;
    if (ripple > 0.0001) {
        let ripple_a = vec2<f32>(
            sin(dot(p, vec2<f32>(0.17, 0.23)) + time * 1.7),
            cos(dot(p, vec2<f32>(0.19, -0.13)) - time * 1.3),
        );
        let ripple_b = vec2<f32>(
            cos(dot(p, vec2<f32>(-0.31, 0.11)) + time * 2.2),
            sin(dot(p, vec2<f32>(0.07, 0.29)) - time * 2.7),
        );
        wave_normal = normalize(
            wave_normal
                + vec3<f32>(ripple_a.x + ripple_b.x, 0.0, ripple_a.y + ripple_b.y)
                    * ripple * 0.11,
        );
    }

    let view = normalize(water.camera_pos.xyz - input.world_pos);
    let sun = normalize(water.sun_direction.xyz);
    let NdotV = max(dot(wave_normal, view), 0.0001);
    let fresnel = 0.02 + 0.98 * pow(1.0 - NdotV, 5.0);

    let screen_uv = input.clip_position.xy * water.screen.zw;
    let scene_depth = textureLoad(t_scene_depth, vec2<i32>(input.clip_position.xy), 0);
    let scene_distance = reconstruct_distance(screen_uv, scene_depth);
    let water_distance = distance(input.world_pos, water.camera_pos.xyz);
    let depth_difference = max(scene_distance - water_distance, 0.0);

    let distortion = wave_normal.xz * water.params2.x
        * clamp(depth_difference * 0.45, 0.0, 1.0)
        * 46.0 * water.screen.zw;
    let refracted_uv = clamp(
        screen_uv + distortion,
        vec2<f32>(0.001),
        vec2<f32>(0.999),
    );
    let refracted_depth = textureLoad(
        t_scene_depth,
        vec2<i32>(refracted_uv * water.screen.xy),
        0,
    );
    let refracted_distance = reconstruct_distance(refracted_uv, refracted_depth);
    let refraction_valid = refracted_distance > water_distance + 0.005;
    let base_color = textureSample(t_refraction, s_refraction, screen_uv).rgb;
    let refracted_color = textureSample(t_refraction, s_refraction, refracted_uv).rgb;
    let transmitted = select(base_color, refracted_color, refraction_valid);

    let absorption = 1.0 - exp(-depth_difference * water.params1.y);
    let body_color = mix(water.shallow_color.rgb, water.deep_color.rgb, absorption);
    var color = mix(transmitted * body_color * 2.0, body_color, absorption * 0.72);

    let reflection_dir = reflect(-view, wave_normal);
    let reflection = environment_color(reflection_dir, 1.0 - water.params2.y);
    color = mix(
        color,
        reflection,
        clamp(fresnel * water.params1.w, 0.0, 0.92),
    );

    let half_vector = normalize(sun + view);
    let NdotH = max(dot(wave_normal, half_vector), 0.0);
    let specular_power = mix(512.0, 4096.0, water.params2.y);
    let sun_glint = pow(NdotH, specular_power)
        * water.params2.y * 10.0
        + pow(NdotH, 96.0) * 0.35;
    color += vec3<f32>(1.0, 0.93, 0.78)
        * sun_glint
        * water.sun_direction.w;

    let foam_band = 1.0 - smoothstep(0.0, max(water.params1.z, 0.001), depth_difference);
    let foam_noise = 0.5
        + 0.5 * sin(p.x * 2.7 + p.y * 1.4 + time * 1.3)
            * cos(p.y * 3.1 - p.x * 0.8 - time * 1.1);
    let foam = smoothstep(0.58, 0.92, foam_band * 0.75 + foam_noise * 0.35);
    color = mix(color, water.foam_color.rgb, foam * 0.85);

    let edge_alpha = smoothstep(0.0, 0.06, depth_difference);
    let body_alpha = mix(water.shallow_color.w, water.deep_color.w, absorption);
    let alpha = clamp(body_alpha * edge_alpha + foam * 0.65, 0.0, 1.0);
    return vec4<f32>(max(color, vec3<f32>(0.0)), alpha);
}
