//! Mobile-friendly dual-filter HDR bloom.
//!
//! Prefilter -> progressive 5-tap downsample -> 9-tap tent upsample. The
//! upsample passes use additive blending, producing a wide, stable glow with
//! far fewer texture fetches than a separable Gaussian chain.

struct BloomUniforms {
    // x = threshold, y = soft knee, z = upsample radius, w = unused
    params: vec4<f32>,
    // xy = source texel size, zw = reserved
    texel: vec4<f32>,
};

@group(0) @binding(0) var t_source: texture_2d<f32>;
@group(0) @binding(1) var s_source: sampler;
@group(0) @binding(2) var<uniform> bloom: BloomUniforms;

struct FullscreenVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_bloom(@builtin(vertex_index) vertex_index: u32) -> FullscreenVertexOutput {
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
    var output: FullscreenVertexOutput;
    output.clip_position = vec4<f32>(positions[vertex_index], 0.0, 1.0);
    output.uv = uvs[vertex_index];
    return output;
}

fn luminance(color: vec3<f32>) -> f32 {
    return dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn soft_threshold(brightness: f32, threshold: f32, knee_width: f32) -> f32 {
    let knee = max(knee_width, 0.0001);
    let soft = clamp(brightness - threshold + knee, 0.0, 2.0 * knee);
    return max(soft * soft / (4.0 * knee), brightness - threshold)
        / max(brightness, 0.0001);
}

@fragment
fn fs_prefilter(input: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let texel = bloom.texel.xy;
    let a = textureSample(t_source, s_source, input.uv + vec2<f32>(-1.0, -1.0) * texel).rgb;
    let b = textureSample(t_source, s_source, input.uv + vec2<f32>(1.0, -1.0) * texel).rgb;
    let c = textureSample(t_source, s_source, input.uv + vec2<f32>(-1.0, 1.0) * texel).rgb;
    let d = textureSample(t_source, s_source, input.uv + vec2<f32>(1.0, 1.0) * texel).rgb;
    // Karis average: down-weight very bright isolated pixels (fireflies).
    let wa = 1.0 / (1.0 + luminance(a));
    let wb = 1.0 / (1.0 + luminance(b));
    let wc = 1.0 / (1.0 + luminance(c));
    let wd = 1.0 / (1.0 + luminance(d));
    let weight_sum = max(wa + wb + wc + wd, 0.0001);
    let color = (a * wa + b * wb + c * wc + d * wd) / weight_sum;
    let contribution = soft_threshold(
        luminance(color),
        bloom.params.x,
        bloom.params.y,
    );
    return vec4<f32>(max(color * contribution, vec3<f32>(0.0)), 1.0);
}

@fragment
fn fs_downsample(input: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let texel = bloom.texel.xy;
    let center = textureSample(t_source, s_source, input.uv).rgb * 0.5;
    let a = textureSample(
        t_source,
        s_source,
        input.uv + vec2<f32>(-1.0, -1.0) * texel,
    ).rgb;
    let b = textureSample(
        t_source,
        s_source,
        input.uv + vec2<f32>(1.0, -1.0) * texel,
    ).rgb;
    let c = textureSample(
        t_source,
        s_source,
        input.uv + vec2<f32>(-1.0, 1.0) * texel,
    ).rgb;
    let d = textureSample(
        t_source,
        s_source,
        input.uv + vec2<f32>(1.0, 1.0) * texel,
    ).rgb;
    let color = center + (a + b + c + d) * 0.125;
    return vec4<f32>(color, 1.0);
}

@fragment
fn fs_upsample(input: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let radius = max(bloom.params.z, 0.25);
    let texel = bloom.texel.xy * radius;
    let a = textureSample(
        t_source,
        s_source,
        input.uv + vec2<f32>(-1.0, -1.0) * texel,
    ).rgb;
    let b = textureSample(t_source, s_source, input.uv + vec2<f32>(0.0, -1.0) * texel).rgb;
    let c = textureSample(
        t_source,
        s_source,
        input.uv + vec2<f32>(1.0, -1.0) * texel,
    ).rgb;
    let d = textureSample(t_source, s_source, input.uv + vec2<f32>(-1.0, 0.0) * texel).rgb;
    let e = textureSample(t_source, s_source, input.uv).rgb;
    let f = textureSample(t_source, s_source, input.uv + vec2<f32>(1.0, 0.0) * texel).rgb;
    let g = textureSample(
        t_source,
        s_source,
        input.uv + vec2<f32>(-1.0, 1.0) * texel,
    ).rgb;
    let h = textureSample(t_source, s_source, input.uv + vec2<f32>(0.0, 1.0) * texel).rgb;
    let i = textureSample(
        t_source,
        s_source,
        input.uv + vec2<f32>(1.0, 1.0) * texel,
    ).rgb;
    let color = (a + c + g + i) * 0.0625
        + (b + d + f + h) * 0.125
        + e * 0.25;
    return vec4<f32>(color, 1.0);
}
