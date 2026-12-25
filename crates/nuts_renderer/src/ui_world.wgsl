struct UiWorldUniforms {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> scene: UiWorldUniforms;
@group(0) @binding(1) var t_ui: texture_2d<f32>;
@group(0) @binding(2) var s_ui: sampler;

struct UiWorldVertexInput {
    @location(0) position: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
};

struct UiWorldVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_ui_world(input: UiWorldVertexInput) -> UiWorldVertexOutput {
    var output: UiWorldVertexOutput;
    output.clip_position = scene.view_proj * vec4<f32>(input.position, 1.0);
    output.uv = input.uv;
    output.color = input.color;
    return output;
}

@fragment
fn fs_ui_world(input: UiWorldVertexOutput) -> @location(0) vec4<f32> {
    return input.color * textureSample(t_ui, s_ui, input.uv);
}
