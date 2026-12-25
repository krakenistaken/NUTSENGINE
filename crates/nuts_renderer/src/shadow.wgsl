struct ShadowUniforms {
    light_view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> shadow: ShadowUniforms;

const MAX_BONES: u32 = 128u;
struct BonePalette {
    matrices: array<mat4x4<f32>, 128>,
};
@group(1) @binding(0) var<uniform> bone_palette: BonePalette;

struct MeshVertexInput {
    @location(0) position: vec3<f32>,
};

struct SkinnedMeshVertexInput {
    @location(0) position: vec3<f32>,
    @location(13) joint_indices: vec4<u32>,
    @location(14) joint_weights: vec4<f32>,
};

struct InstanceInput {
    @location(4) model_col0: vec4<f32>,
    @location(5) model_col1: vec4<f32>,
    @location(6) model_col2: vec4<f32>,
    @location(7) model_col3: vec4<f32>,
};

@vertex
fn vs_shadow(input: MeshVertexInput, instance: InstanceInput) -> @builtin(position) vec4<f32> {
    let model = mat4x4<f32>(
        instance.model_col0,
        instance.model_col1,
        instance.model_col2,
        instance.model_col3,
    );
    return shadow.light_view_proj * model * vec4<f32>(input.position, 1.0);
}

@vertex
fn vs_shadow_skinned_main(
    input: SkinnedMeshVertexInput,
    instance: InstanceInput,
) -> @builtin(position) vec4<f32> {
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
    return shadow.light_view_proj * model * skin_mat * vec4<f32>(input.position, 1.0);
}
