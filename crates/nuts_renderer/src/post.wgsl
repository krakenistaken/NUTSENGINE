struct PostUniforms {
    exposure: vec4<f32>,
    bloom: vec4<f32>,
    color: vec4<f32>,
    effects: vec4<f32>,
    time: vec4<f32>,
    vignette_color: vec4<f32>,
    environment: vec4<f32>,
};

@group(0) @binding(0) var t_hdr: texture_2d<f32>;
@group(0) @binding(1) var s_hdr: sampler;
@group(0) @binding(2) var<uniform> post: PostUniforms;
@group(0) @binding(3) var t_bloom: texture_2d<f32>;
@group(0) @binding(4) var s_bloom: sampler;

struct PostVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_post(@builtin(vertex_index) vertex_index: u32) -> PostVertexOutput {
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
    var output: PostVertexOutput;
    output.clip_position = vec4<f32>(positions[vertex_index], 0.0, 1.0);
    output.uv = uvs[vertex_index];
    return output;
}

fn aces_tonemap(color: vec3<f32>) -> vec3<f32> {
    // Narkowicz 2015 ACES approximation.
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp(
        (color * (a * color + b)) / (color * (c * color + d) + e),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
}

fn tonemap_color(color: vec3<f32>, mode: u32) -> vec3<f32> {
    if (mode == 0u) {
        return clamp(color, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    if (mode == 1u) {
        return clamp(color / (color + vec3<f32>(1.0)), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    return aces_tonemap(color);
}

fn hash12(position: vec2<f32>) -> f32 {
    var p = fract(position * vec2<f32>(0.1031, 0.1030));
    p += dot(p, p.yx + 33.33);
    return fract((p.x + p.y) * p.x);
}

@fragment
fn fs_post(input: PostVertexOutput) -> @location(0) vec4<f32> {
    let base = textureSample(t_hdr, s_hdr, input.uv);
    var scene = base.rgb;

    if (post.effects.x > 0.5) {
        let direction = input.uv - vec2<f32>(0.5);
        let offset = direction * post.effects.y * 0.02;
        scene.r = textureSample(t_hdr, s_hdr, input.uv + offset).r;
        scene.b = textureSample(t_hdr, s_hdr, input.uv - offset).b;
    }

    let bloom = textureSample(t_bloom, s_bloom, input.uv).rgb;
    scene += bloom * post.exposure.z * post.exposure.y;
    scene *= post.exposure.x;

    var color = tonemap_color(scene, u32(post.environment.x));

    // Environment contrast/saturation, followed by optional post-volume
    // grading. Defaults keep the previous ACES look.
    let env_luminance = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
    color = mix(vec3<f32>(env_luminance), color, post.environment.z);
    color = (color - vec3<f32>(0.5)) * post.environment.y + vec3<f32>(0.5);

    if (post.effects.z > 0.5) {
        let noise = hash12(
            input.uv * vec2<f32>(1920.0, 1080.0) + post.time.x * vec2<f32>(17.0, 31.0),
        );
        color += (noise - 0.5) * post.effects.w;
    }

    let luminance = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
    color = mix(vec3<f32>(luminance), color, post.color.y);
    color = (color - vec3<f32>(0.5)) * post.color.z + vec3<f32>(0.5);
    color *= post.color.w;

    let edge = smoothstep(
        1.0 - post.color.x,
        1.0,
        length(input.uv - vec2<f32>(0.5)) * 1.4142,
    );
    if (post.bloom.z > 0.5) {
        color = mix(color, post.vignette_color.rgb, edge * post.bloom.w);
    }

    return vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), base.a);
}
