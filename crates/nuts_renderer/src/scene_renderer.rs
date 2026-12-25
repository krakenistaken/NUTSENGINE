use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
#[cfg(test)]
use glam::Mat3;
#[cfg(test)]
use glam::Vec4;
use glam::{Mat4, Quat, Vec2, Vec3};
use nuts_core::{
    compute_csm_splits, compute_stabilized_cascade_matrix, load_character_cached, CharacterAsset,
    Collider, ColliderShape, EmitterShape, EntityId, Frustum, LightKind, MaterialAsset, MeshAsset,
    MeshColliderGeometry, ParticleRenderMode, PostProcessSettings, PrimitiveKind, RenderSettings,
    ResolvedLight, ResolvedUiElement, Scene, ShadingModel, TerrainComponent, TerrainComponentRef,
    TextAlignment, UiImage, UiImageType, UiInteractionState, UiRect, UiSlider, UiText, UiToggle,
    WaterComponent, WorldTransform, MAX_BONES, MAX_SHADOW_CASCADES,
};
use wgpu::util::DeviceExt;

use crate::lights::LightGizmoItem;
use crate::particles::{
    CameraBasis, EmitterWireframe, ParticleRenderBatch, RenderedParticle, EMITTER_WIREFRAME_COLOR,
};
use crate::ui_font::UiFontAtlas;

const SHADER_SOURCE: &str = include_str!("scene.wgsl");
const SHADOW_SHADER_SOURCE: &str = include_str!("shadow.wgsl");
const POST_SHADER_SOURCE: &str = include_str!("post.wgsl");
const BLOOM_SHADER_SOURCE: &str = include_str!("bloom.wgsl");
const WATER_SHADER_SOURCE: &str = include_str!("water.wgsl");
const UI_SHADER_SOURCE: &str = include_str!("ui.wgsl");
const UI_WORLD_SHADER_SOURCE: &str = include_str!("ui_world.wgsl");
const SHADOW_MAP_SIZE: u32 = 2048;
const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const SELECTION_COLOR: [f32; 4] = [1.0, 0.55, 0.12, 1.0];
/// Wireframe color of the selected solid collider.
pub const COLLIDER_COLOR: [f32; 4] = [0.30, 0.92, 0.42, 1.0];
/// Wireframe color of the selected trigger collider.
pub const COLLIDER_TRIGGER_COLOR: [f32; 4] = [0.24, 0.90, 0.82, 1.0];
/// Brighter green used while the collider is being edited.
pub const COLLIDER_EDIT_COLOR: [f32; 4] = [0.50, 1.0, 0.58, 1.0];
/// Softer green for unselected colliders.
pub const COLLIDER_UNSELECTED_COLOR: [f32; 4] = [0.18, 0.62, 0.28, 0.85];
/// Outward inflation that keeps wireframes outside the rendered surface.
pub const COLLIDER_WIRE_OFFSET: f32 = 0.004;
/// Dense mesh previews are stride-sampled above this many unique edges.
pub const MAX_MESH_COLLIDER_EDGES: usize = 25_000;

/// Line segments per great circle when drawing a wireframe sphere.
const SPHERE_RING_SEGMENTS: usize = 48;
/// Line segments per capsule equator ring.
const CAPSULE_RING_SEGMENTS: usize = 36;
/// Line segments per capsule hemisphere dome arc.
const CAPSULE_DOME_SEGMENTS: usize = 24;

/// Albedo textures are sampled as sRGB so authored colors display correctly.
pub const ALBEDO_TEXTURE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
/// Normal maps must stay linear: a flat `[128, 128, 255]` normal cannot be
/// gamma-distorted by sRGB decoding.
pub const NORMAL_TEXTURE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// One-pixel flat normal map used when an item has no normal-map path.
pub const FLAT_NORMAL_RGBA: [u8; 4] = [128, 128, 255, 255];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    position: [f32; 3],
    color: [f32; 4],
    normal: [f32; 3],
    /// World-space tangent aligned with increasing U.
    tangent: [f32; 3],
    uv: [f32; 2],
    /// `1.0` skips lighting in the fragment shader (sprites and helpers).
    unlit: f32,
    /// Cook-Torrance metallic factor.
    metallic: f32,
    /// Perceptual smoothness (`0.0..=1.0`).
    smoothness: f32,
    /// Dielectric reflectance (`0.0..=1.0`).
    reflectance: f32,
    /// Fragment alpha discard threshold.
    alpha_cutoff: f32,
    /// Normal-map perturbation multiplier.
    normal_strength: f32,
    /// Linear emission color (already multiplied by emission intensity).
    emission: [f32; 3],
}

/// Buffer slot 0 vertex for the retained local-space mesh cache.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuMeshVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub tangent: [f32; 3],
    pub uv: [f32; 2],
}

/// One screen-space UI vertex. Positions are already in NDC.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct UiVertex {
    pub position: [f32; 2],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct UiWorldVertex {
    position: [f32; 3],
    uv: [f32; 2],
    color: [f32; 4],
}

/// Buffer slot 1 instance data uploaded once per frame.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuInstance {
    pub model_col0: [f32; 4],
    pub model_col1: [f32; 4],
    pub model_col2: [f32; 4],
    pub model_col3: [f32; 4],
    pub base_color: [f32; 4],
    pub material_params: [f32; 4],
    pub extra_params: [f32; 4],
    pub emission: [f32; 4],
    pub uv_rect: [f32; 4],
}

/// Buffer slot 0 vertex for dynamic-mesh terrain triangles. The extra layer
/// weights feed four-layer triplanar shading in `scene.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuTerrainVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub tangent: [f32; 3],
    pub uv: [f32; 2],
    pub layer_weights: [f32; 4],
}

/// Per-terrain four-layer material constants uploaded once per frame.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct GpuTerrainLayers {
    layer_tints: [[f32; 4]; 4],
    /// x = roughness, y = metallic, z = normal strength, w = uv scale.
    layer_params: [[f32; 4]; 4],
    /// Bit 0 = has an albedo texture, bit 1 = has a normal map.
    layer_flags: [u32; 4],
}

/// Where one terrain albedo slot gets its texture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TerrainAlbedoSlot {
    Texture(String),
    WhiteFallback,
}

/// Where one terrain normal slot gets its texture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TerrainNormalSlot {
    Texture(String),
    FlatNormalFallback,
}

/// Fully resolved four-slot terrain binding description.
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainLayerBindingDescriptor {
    pub albedo_slots: [TerrainAlbedoSlot; 4],
    pub normal_slots: [TerrainNormalSlot; 4],
    uniforms: GpuTerrainLayers,
}

/// One terrain mesh converted to the exact vertex/index streams uploaded to the
/// dedicated terrain pipeline.
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainPackedMesh {
    pub vertices: Vec<GpuTerrainVertex>,
    pub indices: Vec<u32>,
}

/// Convert a terrain component into GPU-ready vertices and indices.
///
/// This is the single conversion point between
/// [`TerrainComponent::mesh_data`] and [`GpuTerrainVertex`], so painted
/// `layer_weights` can never be dropped between the CPU mesh and the GPU vertex
/// buffer. Vertices not referenced by a live triangle are removed.
pub fn pack_terrain_mesh(terrain: &TerrainComponent) -> Option<TerrainPackedMesh> {
    let data = terrain.mesh_data();
    if data.indices.is_empty() {
        return None;
    }
    let mut remap = vec![u32::MAX; data.vertices.len()];
    let mut vertices = Vec::with_capacity(data.vertices.len());
    let mut indices = Vec::with_capacity(data.indices.len());
    for index in data.indices {
        let Some(vertex) = data.vertices.get(index as usize) else {
            continue;
        };
        let old_index = index as usize;
        let next_index = if remap[old_index] == u32::MAX {
            let new_index = vertices.len() as u32;
            remap[old_index] = new_index;
            vertices.push(GpuTerrainVertex {
                position: vertex.position.to_array(),
                normal: vertex.normal.to_array(),
                tangent: vertex.tangent.to_array(),
                uv: vertex.uv.to_array(),
                layer_weights: vertex.material_weights,
            });
            new_index
        } else {
            remap[old_index]
        };
        indices.push(next_index);
    }
    if indices.is_empty() {
        return None;
    }
    Some(TerrainPackedMesh { vertices, indices })
}

/// Cached per-entity terrain layer bind group.
struct TerrainLayerGpu {
    _buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    signature: u64,
}

/// Retained dynamic vertex/index pair for one terrain entity.
struct TerrainGpuMesh {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    vertex_capacity: usize,
    index_capacity: usize,
    index_count: u32,
    aabb_min: Vec3,
    aabb_max: Vec3,
    bounding_radius: f32,
    revision: u64,
}

impl TerrainGpuMesh {
    fn center(&self) -> Vec3 {
        (self.aabb_min + self.aabb_max) * 0.5
    }
}

/// Retained local-space vertex/index buffers for one mesh.
pub struct GpuMesh {
    pub vertex_buffer: wgpu::Buffer,
    pub index_buffer: wgpu::Buffer,
    pub index_count: u32,
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
    pub bounding_radius: f32,
}

impl GpuMesh {
    pub fn center(&self) -> Vec3 {
        (self.aabb_min + self.aabb_max) * 0.5
    }
}

impl TerrainGpuMesh {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entity_id: u64,
        vertices: &[GpuTerrainVertex],
        indices: &[u32],
        revision: u64,
    ) -> Self {
        let vertex_capacity = vertices.len().max(1).next_power_of_two();
        let index_capacity = indices.len().max(1).next_power_of_two();
        let vertex_buffer = create_dynamic_buffer(
            device,
            "nuts-terrain-vertices",
            std::mem::size_of::<GpuTerrainVertex>() * vertex_capacity,
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        );
        let index_buffer = create_dynamic_buffer(
            device,
            "nuts-terrain-indices",
            std::mem::size_of::<u32>() * index_capacity,
            wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
        );
        let mut mesh = Self {
            vertex_buffer,
            index_buffer,
            vertex_capacity,
            index_capacity,
            index_count: indices.len() as u32,
            aabb_min: Vec3::ZERO,
            aabb_max: Vec3::ZERO,
            bounding_radius: 0.0,
            revision,
        };
        queue.write_buffer(&mesh.vertex_buffer, 0, bytemuck::cast_slice(vertices));
        queue.write_buffer(&mesh.index_buffer, 0, bytemuck::cast_slice(indices));
        mesh.update_bounds(vertices);
        let _ = entity_id;
        mesh
    }

    fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        vertices: &[GpuTerrainVertex],
        indices: &[u32],
        revision: u64,
    ) {
        let required_vertices = vertices.len().max(1);
        if required_vertices > self.vertex_capacity {
            self.vertex_capacity = required_vertices.next_power_of_two();
            self.vertex_buffer = create_dynamic_buffer(
                device,
                "nuts-terrain-vertices",
                std::mem::size_of::<GpuTerrainVertex>() * self.vertex_capacity,
                wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            );
        }
        let required_indices = indices.len().max(1);
        if required_indices > self.index_capacity {
            self.index_capacity = required_indices.next_power_of_two();
            self.index_buffer = create_dynamic_buffer(
                device,
                "nuts-terrain-indices",
                std::mem::size_of::<u32>() * self.index_capacity,
                wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            );
        }
        queue.write_buffer(&self.vertex_buffer, 0, bytemuck::cast_slice(vertices));
        queue.write_buffer(&self.index_buffer, 0, bytemuck::cast_slice(indices));
        self.index_count = indices.len() as u32;
        self.revision = revision;
        self.update_bounds(vertices);
    }

    fn update_bounds(&mut self, vertices: &[GpuTerrainVertex]) {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for vertex in vertices {
            let position = Vec3::from_array(vertex.position);
            if position.is_finite() {
                min = min.min(position);
                max = max.max(position);
            }
        }
        if min.is_finite() && max.is_finite() {
            self.aabb_min = min;
            self.aabb_max = max;
            self.bounding_radius = (max - min).length() * 0.5;
        } else {
            self.aabb_min = Vec3::ZERO;
            self.aabb_max = Vec3::ZERO;
            self.bounding_radius = 0.0;
        }
    }
}

fn create_dynamic_buffer(
    device: &wgpu::Device,
    label: &str,
    size: usize,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(4) as wgpu::BufferAddress,
        usage,
        mapped_at_creation: false,
    })
}

fn terrain_layers_uniform(terrain: &TerrainComponent) -> GpuTerrainLayers {
    let mut uniform = GpuTerrainLayers {
        layer_tints: [[1.0; 4]; 4],
        layer_params: [[0.75, 0.0, 1.0, 0.25]; 4],
        layer_flags: [0; 4],
    };
    for index in 0..4 {
        let Some(layer) = terrain.layers.get(index) else {
            continue;
        };
        uniform.layer_tints[index] = layer.tint_color;
        uniform.layer_params[index] = [
            layer.roughness,
            layer.metallic,
            layer.normal_strength,
            layer.uv_scale,
        ];
        let mut flags = 0u32;
        if !layer.texture_path.trim().is_empty() {
            flags |= 1;
        }
        if layer
            .normal_map_path
            .as_deref()
            .is_some_and(|path| !path.trim().is_empty())
        {
            flags |= 2;
        }
        uniform.layer_flags[index] = flags;
    }
    uniform
}

/// Resolve each of the four terrain albedo/normal slots independently.
///
/// Missing or empty layer paths deliberately fall back per slot. In particular
/// an untextured Layer 1 must never inherit Layer 0's texture.
pub fn terrain_layer_binding_descriptor(
    terrain: &TerrainComponent,
) -> TerrainLayerBindingDescriptor {
    let mut albedo_slots = std::array::from_fn(|_| TerrainAlbedoSlot::WhiteFallback);
    let mut normal_slots = std::array::from_fn(|_| TerrainNormalSlot::FlatNormalFallback);
    for index in 0..4 {
        let Some(layer) = terrain.layers.get(index) else {
            continue;
        };
        let albedo = layer.texture_path.trim();
        if !albedo.is_empty() {
            albedo_slots[index] = TerrainAlbedoSlot::Texture(albedo.to_owned());
        }
        if let Some(normal) = layer
            .normal_map_path
            .as_deref()
            .map(str::trim)
            .filter(|path| !path.is_empty())
        {
            normal_slots[index] = TerrainNormalSlot::Texture(normal.to_owned());
        }
    }
    TerrainLayerBindingDescriptor {
        albedo_slots,
        normal_slots,
        uniforms: terrain_layers_uniform(terrain),
    }
}

/// Hash every input that can change the four-slot terrain bind group.
fn terrain_layer_signature(
    terrain: &TerrainComponent,
    descriptor: &TerrainLayerBindingDescriptor,
) -> u64 {
    let mut hasher = DefaultHasher::new();
    terrain.revision.hash(&mut hasher);
    for slot in &descriptor.albedo_slots {
        match slot {
            TerrainAlbedoSlot::Texture(path) => {
                0u8.hash(&mut hasher);
                path.hash(&mut hasher);
            }
            TerrainAlbedoSlot::WhiteFallback => 1u8.hash(&mut hasher),
        }
    }
    for slot in &descriptor.normal_slots {
        match slot {
            TerrainNormalSlot::Texture(path) => {
                0u8.hash(&mut hasher);
                path.hash(&mut hasher);
            }
            TerrainNormalSlot::FlatNormalFallback => 1u8.hash(&mut hasher),
        }
    }
    for value in descriptor
        .uniforms
        .layer_tints
        .iter()
        .flatten()
        .chain(descriptor.uniforms.layer_params.iter().flatten())
    {
        value.to_bits().hash(&mut hasher);
    }
    descriptor.uniforms.layer_flags.hash(&mut hasher);
    hasher.finish()
}

struct TerrainMeshDraw {
    bind_group: wgpu::BindGroup,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    layer_bind_group: wgpu::BindGroup,
    instance_index: u32,
}

struct TerrainShadowDraw {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    instance_start: u32,
    instance_count: u32,
}

/// Per-frame renderer counters shown in the editor viewport.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RenderStats {
    pub draw_calls: u32,
    pub total_instances: u32,
    pub culled_instances: u32,
    pub shadow_draw_calls: u32,
    pub transparent_draw_calls: u32,
    pub triangles: u32,
}

/// Stable mesh identity used by instanced batch grouping.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum MeshId {
    Primitive(u8),
    Obj(String),
}

impl MeshId {
    fn primitive(primitive: PrimitiveKind) -> Self {
        Self::Primitive(match primitive {
            PrimitiveKind::Cube => 0,
            PrimitiveKind::Plane => 1,
            PrimitiveKind::SpriteQuad => 2,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct InstanceBatchKey {
    mesh: MeshId,
    albedo_key: Option<String>,
    normal_map_key: Option<String>,
    cast_shadows: bool,
    transparent: bool,
    double_sided: bool,
}

struct InstanceRecord {
    key: InstanceBatchKey,
    instance: GpuInstance,
    depth: f32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct InstanceBatch {
    key: InstanceBatchKey,
    instance_start: u32,
    instance_end: u32,
}

impl InstanceBatch {
    fn instance_count(&self) -> u32 {
        self.instance_end.saturating_sub(self.instance_start)
    }
}

struct InstanceBatchDraw {
    bind_group: wgpu::BindGroup,
    gpu_mesh: Arc<GpuMesh>,
    instance_start: u32,
    instance_count: u32,
    transparent: bool,
    double_sided: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum UiTextureKey {
    Solid,
    Font,
    Image(String),
}

struct UiBatch {
    key: UiTextureKey,
    vertices: Vec<UiVertex>,
}

struct UiBatchDraw {
    bind_group: wgpu::BindGroup,
    buffer: wgpu::Buffer,
    vertex_count: u32,
}

struct UiWorldBatch {
    key: UiTextureKey,
    vertices: Vec<UiWorldVertex>,
}

/// Maximum number of scene lights uploaded in one frame.
pub const MAX_LIGHTS: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuLight {
    pos_kind: [f32; 4],
    dir_range: [f32; 4],
    color_intensity: [f32; 4],
    spot_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SceneUniforms {
    view_proj: [[f32; 4]; 4],
    cascade_view_proj: [[[f32; 4]; 4]; MAX_SHADOW_CASCADES],
    inverse_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    ambient: [f32; 4],
    env_sky: [f32; 4],
    env_horizon: [f32; 4],
    env_ground: [f32; 4],
    env_fog: [f32; 4],
    env_params: [f32; 4],
    env_params2: [f32; 4],
    env_sun: [f32; 4],
    camera_forward: [f32; 4],
    shadow_params: [f32; 4],
    cascade_splits: [f32; 4],
    cascade_params: [f32; 4],
    light_count: u32,
    _padding: [u32; 3],
    lights: [GpuLight; MAX_LIGHTS],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShadowUniforms {
    light_view_proj: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PostUniforms {
    exposure: [f32; 4],
    bloom: [f32; 4],
    color: [f32; 4],
    effects: [f32; 4],
    time: [f32; 4],
    vignette_color: [f32; 4],
    environment: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BloomUniforms {
    params: [f32; 4],
    texel: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WaterUniforms {
    view_proj: [[f32; 4]; 4],
    inverse_view_proj: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    shallow_color: [f32; 4],
    deep_color: [f32; 4],
    foam_color: [f32; 4],
    sun_direction: [f32; 4],
    sky_zenith: [f32; 4],
    sky_horizon: [f32; 4],
    ground_horizon: [f32; 4],
    params0: [f32; 4],
    params1: [f32; 4],
    params2: [f32; 4],
    screen: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuSkinnedVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub tangent: [f32; 3],
    pub uv: [f32; 2],
    pub joint_indices: [u32; 4],
    pub joint_weights: [f32; 4],
}

pub struct GpuSkinnedMesh {
    pub vertex_buffer: wgpu::Buffer,
    pub index_buffer: wgpu::Buffer,
    pub index_count: u32,
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
    pub bounding_radius: f32,
}

/// Full interleaved vertex layout for `GpuSkinnedVertex`. Both the visible and
/// shadow skinned pipelines must use this exact layout: skipping normal/tangent/
/// UV attributes when declaring a partial layout shifts the joint attributes to
/// the wrong byte offsets, producing corrupted (often gigantic) shadow geometry.
const SKINNED_MESH_ATTRIBUTES: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![
    0 => Float32x3,
    1 => Float32x3,
    2 => Float32x3,
    3 => Float32x2,
    13 => Uint32x4,
    14 => Float32x4
];

struct SkinnedPalette {
    bone_palette_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    instance_buffer: wgpu::Buffer,
}

struct ShadowBatchDraw {
    gpu_mesh: Arc<GpuMesh>,
    instance_start: u32,
    instance_count: u32,
}

struct SkinnedShadowDraw {
    mesh: Arc<GpuSkinnedMesh>,
    palette: Arc<SkinnedPalette>,
    double_sided: bool,
}

struct SkinnedDraw {
    mesh: Arc<GpuSkinnedMesh>,
    palette: Arc<SkinnedPalette>,
    material_bind_group: wgpu::BindGroup,
    index_count: u32,
    transparent: bool,
    double_sided: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct BoneGizmoLine {
    pub start: Vec3,
    pub end: Vec3,
    pub selected: bool,
}

const EMPTY_GPU_LIGHT: GpuLight = GpuLight {
    pos_kind: [0.0; 4],
    dir_range: [0.0, 1.0, 0.0, 0.0],
    color_intensity: [0.0; 4],
    spot_params: [0.0; 4],
};

/// A dynamic-mesh terrain submitted for one frame.
#[derive(Debug)]
pub struct TerrainDraw<'a> {
    pub entity_id: EntityId,
    pub world_matrix: Mat4,
    pub terrain: TerrainComponentRef<'a>,
    /// Editor-only triangle wireframe toggle for this submitted terrain.
    pub show_wireframe: bool,
}

/// Gather every active terrain entity for rendering.
///
/// The editor and the standalone player both call this function instead of
/// duplicating the hecs query, so both always submit the same component
/// revision and world transform to [`SceneRenderer`]. `allow_wireframe` lets
/// the player force editor overlays off while preserving the per-terrain
/// toggle in the editor.
pub fn collect_terrain_draws<'a>(scene: &'a Scene, allow_wireframe: bool) -> Vec<TerrainDraw<'a>> {
    let world = scene.world();
    let mut draws = Vec::new();
    for id in scene.entity_ids() {
        if !scene.is_entity_active(id) {
            continue;
        }
        let Some(entity) = scene.find_by_id(id) else {
            continue;
        };
        let Some(terrain) = TerrainComponentRef::from_world(world, entity) else {
            continue;
        };
        let Ok(world_transform) = world.get::<&WorldTransform>(entity) else {
            continue;
        };
        draws.push(TerrainDraw {
            entity_id: id,
            world_matrix: world_transform.0,
            show_wireframe: allow_wireframe && terrain.show_wireframe,
            terrain,
        });
    }
    draws.sort_by_key(|draw| draw.entity_id);
    draws
}

/// Build the neutral generic instance that carries a terrain's transform into
/// the shared instance buffer.
///
/// Terrain albedo, normals and material parameters come exclusively from the
/// dedicated four-layer bind group (group 3), so this generic material must
/// stay white and untextured. Otherwise Layer 0 would tint every terrain
/// surface regardless of the painted layer weights.
pub fn terrain_generic_material(world_matrix: Mat4) -> RenderItem {
    RenderItem::new(world_matrix, PrimitiveKind::Cube, [1.0; 4])
}

/// One animated water surface submitted for a frame.
#[derive(Debug, Clone, Copy)]
pub struct WaterDraw {
    pub entity_id: EntityId,
    pub world_matrix: Mat4,
    pub water: WaterComponent,
}

struct BloomResources {
    size: (u32, u32),
    mips: Vec<(wgpu::Texture, wgpu::TextureView)>,
    prefilter_bind_group: wgpu::BindGroup,
    prefilter_uniform: wgpu::Buffer,
    downsample: Vec<(wgpu::BindGroup, wgpu::Buffer)>,
    upsample: Vec<(wgpu::BindGroup, wgpu::Buffer)>,
}

/// One drawable entity submitted to the scene renderer for a frame.
#[derive(Debug, Clone)]
pub struct RenderItem {
    pub world_matrix: Mat4,
    pub primitive: PrimitiveKind,
    pub color: [f32; 4],
    /// Image path relative to the working directory; `None` uses the renderer's
    /// opaque white fallback texture.
    pub texture_path: Option<String>,
    /// `[u_min, v_min, u_max, v_max]` region of the texture used by this item.
    pub uv_rect: [f32; 4],
    /// Skip lighting so sprites keep their authored colors.
    pub unlit: bool,
    /// Cook-Torrance metallic factor (`0.0..=1.0`).
    pub metallic: f32,
    /// Perceptual smoothness (`0.0..=1.0`).
    pub smoothness: f32,
    /// Dielectric reflectance (`0.0..=1.0`).
    pub reflectance: f32,
    /// Fragment alpha discard threshold.
    pub alpha_cutoff: f32,
    /// Linear emission color (color * intensity).
    pub emission: [f32; 3],
    /// Optional tangent-space normal map.
    pub normal_map_path: Option<String>,
    /// Normal-map perturbation multiplier (`0.0..=3.0`).
    pub normal_strength: f32,
    /// Optional Wavefront `.obj` mesh; `None` (or a failed load) renders
    /// [`Self::primitive`].
    pub mesh_path: Option<String>,
    pub selected: bool,
    pub transparent: bool,
    pub double_sided: bool,
    pub character_path: Option<String>,
    pub character_asset: Option<Arc<CharacterAsset>>,
    pub character_id: Option<u64>,
    pub skin_matrices: Option<Arc<Vec<Mat4>>>,
}

impl RenderItem {
    /// Untextured item with the primitive's default shading mode.
    pub fn new(world_matrix: Mat4, primitive: PrimitiveKind, color: [f32; 4]) -> Self {
        Self {
            world_matrix,
            primitive,
            color,
            texture_path: None,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            unlit: primitive == PrimitiveKind::SpriteQuad,
            metallic: 0.0,
            smoothness: 0.5,
            reflectance: 0.5,
            alpha_cutoff: 0.0,
            emission: [0.0; 3],
            normal_map_path: None,
            normal_strength: 1.0,
            mesh_path: None,
            selected: false,
            transparent: false,
            double_sided: false,
            character_path: None,
            character_asset: None,
            character_id: None,
            skin_matrices: None,
        }
    }

    /// Build a draw item from a resolved `.nutmat` material.
    pub fn from_material(
        world_matrix: Mat4,
        primitive: PrimitiveKind,
        material: &MaterialAsset,
    ) -> Self {
        let material = material.clone().clamped();
        let uv_rect = material.uv_rect();
        let texture_path = material.albedo_texture.clone();
        let normal_map_path = material.normal_map.clone();
        Self {
            world_matrix,
            primitive,
            color: material.base_color,
            texture_path,
            uv_rect,
            unlit: material.shading_model == ShadingModel::Unlit,
            metallic: material.metallic,
            smoothness: material.smoothness,
            reflectance: material.reflectance,
            alpha_cutoff: material.alpha_mode.cutoff(),
            emission: if material.emission_enabled {
                [
                    material.emission_color[0] * material.emission_intensity,
                    material.emission_color[1] * material.emission_intensity,
                    material.emission_color[2] * material.emission_intensity,
                ]
            } else {
                [0.0; 3]
            },
            normal_map_path,
            normal_strength: material.normal_strength,
            mesh_path: None,
            selected: false,
            transparent: material.alpha_mode.is_transparent(),
            double_sided: material.double_sided,
            character_path: None,
            character_asset: None,
            character_id: None,
            skin_matrices: None,
        }
    }

    pub fn with_texture(mut self, path: Option<String>) -> Self {
        self.texture_path = path;
        self
    }

    pub fn with_uv_rect(mut self, uv_rect: [f32; 4]) -> Self {
        self.uv_rect = uv_rect;
        self
    }

    pub fn with_unlit(mut self, unlit: bool) -> Self {
        self.unlit = unlit;
        self
    }

    /// Set the Blinn-Phong material parameters.
    pub fn with_material(mut self, specular: f32, roughness: f32) -> Self {
        // Compatibility mapping for callers that predate `.nutmat` materials.
        self.reflectance = specular.clamp(0.0, 1.0);
        self.smoothness = (1.0 - roughness).clamp(0.0, 1.0);
        self
    }

    /// Set the PBR metallic/smoothness/reflectance parameters.
    pub fn with_pbr(mut self, metallic: f32, smoothness: f32, reflectance: f32) -> Self {
        self.metallic = metallic.clamp(0.0, 1.0);
        self.smoothness = smoothness.clamp(0.0, 1.0);
        self.reflectance = reflectance.clamp(0.0, 1.0);
        self
    }

    /// Set the fragment alpha threshold.
    pub fn with_alpha_cutoff(mut self, cutoff: f32) -> Self {
        self.alpha_cutoff = cutoff.clamp(0.0, 1.0);
        self
    }

    /// Set linear emission (already multiplied by intensity).
    pub fn with_emission(mut self, emission: [f32; 3]) -> Self {
        self.emission = emission;
        self
    }

    /// Attach a tangent-space normal map.
    pub fn with_normal_map(mut self, path: Option<String>) -> Self {
        self.normal_map_path = path.filter(|value| !value.trim().is_empty());
        self
    }

    /// Set the normal-map perturbation multiplier.
    pub fn with_normal_strength(mut self, strength: f32) -> Self {
        self.normal_strength = strength.clamp(0.0, 3.0);
        self
    }

    /// Render a Wavefront `.obj` model instead of the primitive.
    pub fn with_mesh(mut self, path: Option<String>) -> Self {
        self.mesh_path = path;
        self
    }
}

/// One collider volume drawn as a green wireframe while collider overlays are on.
#[derive(Debug, Clone)]
pub struct ColliderWireframe {
    pub world_matrix: Mat4,
    pub collider: Collider,
    /// True when this collider belongs to the current editor selection.
    pub selected: bool,
    /// True while the Inspector's `Edit Collider` mode is active.
    pub editing: bool,
    /// Resolved triangle geometry for `ColliderShape::Mesh`.
    pub mesh_collider: Option<Arc<MeshColliderGeometry>>,
}

impl ColliderWireframe {
    /// Wireframe color for this entry, tinted by selection/trigger/edit state.
    pub fn color(&self) -> [f32; 4] {
        if self.selected && self.editing {
            COLLIDER_EDIT_COLOR
        } else if self.selected && self.collider.is_trigger {
            COLLIDER_TRIGGER_COLOR
        } else if self.selected {
            COLLIDER_COLOR
        } else {
            COLLIDER_UNSELECTED_COLOR
        }
    }
}

/// Resolved UI submitted as a world-space board in the 3D scene.
#[derive(Debug, Clone)]
pub struct WorldUiCanvas {
    pub canvas_id: EntityId,
    pub world_matrix: Mat4,
    pub reference_size: Vec2,
    pub elements: Vec<ResolvedUiElement>,
    pub show_frame: bool,
}

const fn vertex(
    position: [f32; 3],
    color: [f32; 4],
    normal: [f32; 3],
    uv: [f32; 2],
    unlit: f32,
) -> Vertex {
    Vertex {
        position,
        color,
        normal,
        tangent: [1.0, 0.0, 0.0],
        uv,
        unlit,
        metallic: 0.0,
        smoothness: 0.5,
        reflectance: 0.5,
        alpha_cutoff: 0.0,
        normal_strength: 1.0,
        emission: [0.0; 3],
    }
}

/// Six vertices for one quad: `p0..p3` sampled at UVs (0,0), (1,0), (1,1), (0,1).
const fn quad(
    normal: [f32; 3],
    color: [f32; 4],
    unlit: f32,
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
) -> [Vertex; 6] {
    [
        vertex(p0, color, normal, [0.0, 0.0], unlit),
        vertex(p1, color, normal, [1.0, 0.0], unlit),
        vertex(p2, color, normal, [1.0, 1.0], unlit),
        vertex(p0, color, normal, [0.0, 0.0], unlit),
        vertex(p2, color, normal, [1.0, 1.0], unlit),
        vertex(p3, color, normal, [0.0, 1.0], unlit),
    ]
}

/// Cube with per-face normals, per-face UVs and near-white face tints so the
/// directional light does the shading instead of baked-in vertex colors.
const fn cube_vertices() -> [Vertex; 36] {
    const TOP: [f32; 4] = [1.00, 1.00, 1.00, 1.0];
    const BOTTOM: [f32; 4] = [0.72, 0.72, 0.74, 1.0];
    const FRONT: [f32; 4] = [0.93, 0.93, 0.95, 1.0];
    const BACK: [f32; 4] = [0.84, 0.84, 0.87, 1.0];
    const RIGHT: [f32; 4] = [0.97, 0.97, 0.99, 1.0];
    const LEFT: [f32; 4] = [0.86, 0.86, 0.89, 1.0];

    // The +Y face comes first: existing tests read `vertices[0]` as the top.
    let faces = [
        quad(
            [0.0, 1.0, 0.0],
            TOP,
            0.0,
            [-0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
        ),
        quad(
            [0.0, -1.0, 0.0],
            BOTTOM,
            0.0,
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, -0.5, 0.5],
            [-0.5, -0.5, 0.5],
        ),
        quad(
            [0.0, 0.0, 1.0],
            FRONT,
            0.0,
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ),
        quad(
            [0.0, 0.0, -1.0],
            BACK,
            0.0,
            [0.5, -0.5, -0.5],
            [-0.5, -0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [0.5, 0.5, -0.5],
        ),
        quad(
            [1.0, 0.0, 0.0],
            RIGHT,
            0.0,
            [0.5, -0.5, 0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [0.5, 0.5, 0.5],
        ),
        quad(
            [-1.0, 0.0, 0.0],
            LEFT,
            0.0,
            [-0.5, -0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [-0.5, 0.5, 0.5],
            [-0.5, 0.5, -0.5],
        ),
    ];

    let mut vertices = [faces[0][0]; 36];
    let mut face = 0;
    while face < 6 {
        let mut corner = 0;
        while corner < 6 {
            vertices[face * 6 + corner] = faces[face][corner];
            corner += 1;
        }
        face += 1;
    }
    vertices
}

const CUBE_VERTICES: [Vertex; 36] = cube_vertices();

const PLANE_VERTICES: [Vertex; 6] = quad(
    [0.0, 1.0, 0.0],
    [1.0, 1.0, 1.0, 1.0],
    0.0,
    [-0.5, 0.0, -0.5],
    [0.5, 0.0, -0.5],
    [0.5, 0.0, 0.5],
    [-0.5, 0.0, 0.5],
);

const SPRITE_VERTICES: [Vertex; 6] = quad(
    [0.0, 0.0, 1.0],
    [1.0, 1.0, 1.0, 1.0],
    0.0,
    [-0.5, -0.5, 0.0],
    [0.5, -0.5, 0.0],
    [0.5, 0.5, 0.0],
    [-0.5, 0.5, 0.0],
);

const CUBE_EDGES: [(usize, usize); 12] = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];

/// A texture uploaded to the GPU together with its view.
struct TextureEntry {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
}

/// Draws entity geometry, the editor grid, selection outlines and colliders.
pub struct SceneRenderer {
    triangle_pipeline: wgpu::RenderPipeline,
    terrain_pipeline: wgpu::RenderPipeline,
    terrain_shadow_pipeline: wgpu::RenderPipeline,
    terrain_layer_layout: wgpu::BindGroupLayout,
    triangle_double_sided_pipeline: wgpu::RenderPipeline,
    transparent_pipeline: wgpu::RenderPipeline,
    transparent_double_sided_pipeline: wgpu::RenderPipeline,
    skinned_pipeline: wgpu::RenderPipeline,
    skinned_double_sided_pipeline: wgpu::RenderPipeline,
    skinned_transparent_pipeline: wgpu::RenderPipeline,
    skinned_transparent_double_sided_pipeline: wgpu::RenderPipeline,
    shadow_pipeline: wgpu::RenderPipeline,
    skinned_shadow_pipeline: wgpu::RenderPipeline,
    skinned_shadow_double_sided_pipeline: wgpu::RenderPipeline,
    bone_palette_layout: wgpu::BindGroupLayout,
    shadow_sampling_bind_group: wgpu::BindGroup,
    shadow_bind_group_layout: wgpu::BindGroupLayout,
    shadow_sampler: wgpu::Sampler,
    shadow_uniform_bind_groups: [wgpu::BindGroup; MAX_SHADOW_CASCADES],
    shadow_uniform_buffers: [wgpu::Buffer; MAX_SHADOW_CASCADES],
    shadow_texture: wgpu::Texture,
    shadow_array_view: wgpu::TextureView,
    shadow_cascade_views: [wgpu::TextureView; MAX_SHADOW_CASCADES],
    current_shadow_resolution: u32,
    post_pipeline: wgpu::RenderPipeline,
    post_bind_group_layout: wgpu::BindGroupLayout,
    post_bind_group: Option<wgpu::BindGroup>,
    post_uniform_buffer: wgpu::Buffer,
    post_sampler: wgpu::Sampler,
    bloom_prefilter_pipeline: wgpu::RenderPipeline,
    bloom_downsample_pipeline: wgpu::RenderPipeline,
    bloom_upsample_pipeline: wgpu::RenderPipeline,
    bloom_bind_group_layout: wgpu::BindGroupLayout,
    bloom_resources: Option<BloomResources>,
    hdr_texture: Option<wgpu::Texture>,
    hdr_view: Option<wgpu::TextureView>,
    hdr_size: (u32, u32),
    scene_depth_texture: Option<wgpu::Texture>,
    scene_depth_view: Option<wgpu::TextureView>,
    scene_depth_size: (u32, u32),
    water_pipeline: wgpu::RenderPipeline,
    water_uniform_layout: wgpu::BindGroupLayout,
    water_texture_layout: wgpu::BindGroupLayout,
    water_entity_bind_groups: HashMap<u64, (wgpu::Buffer, wgpu::BindGroup)>,
    water_meshes: HashMap<(u32, u64, u64), Arc<GpuMesh>>,
    water_snapshot_color: Option<(wgpu::Texture, wgpu::TextureView)>,
    water_snapshot_depth: Option<(wgpu::Texture, wgpu::TextureView)>,
    water_snapshot_bind_group: Option<wgpu::BindGroup>,
    water_snapshot_size: (u32, u32),
    render_settings: RenderSettings,
    post_process: PostProcessSettings,
    post_frame: u64,
    overlay_grid_pipeline: wgpu::RenderPipeline,
    overlay_selection_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    particle_alpha_pipeline: wgpu::RenderPipeline,
    particle_additive_pipeline: wgpu::RenderPipeline,
    ui_pipeline: wgpu::RenderPipeline,
    ui_bind_group_layout: wgpu::BindGroupLayout,
    ui_bind_groups: HashMap<UiTextureKey, wgpu::BindGroup>,
    ui_world_pipeline: wgpu::RenderPipeline,
    ui_world_bind_group_layout: wgpu::BindGroupLayout,
    ui_world_bind_groups: HashMap<UiTextureKey, wgpu::BindGroup>,
    font_view: wgpu::TextureView,
    bind_group_layout: wgpu::BindGroupLayout,
    uniform_buffer: wgpu::Buffer,
    default_bind_group: wgpu::BindGroup,
    white_view: wgpu::TextureView,
    flat_normal_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    textures: HashMap<String, TextureEntry>,
    normal_textures: HashMap<String, TextureEntry>,
    missing_textures: HashSet<String>,
    missing_normal_textures: HashSet<String>,
    bind_groups: HashMap<(Option<String>, Option<String>), wgpu::BindGroup>,
    /// Parsed OBJ meshes, cached so each file is read once per session.
    meshes: HashMap<String, Option<Arc<MeshAsset>>>,
    /// Retained local-space GPU meshes for built-in primitives.
    primitive_meshes: [Arc<GpuMesh>; 3],
    /// Retained local-space GPU meshes for imported `.obj` files.
    gpu_meshes: HashMap<String, Option<Arc<GpuMesh>>>,
    /// Rest-pose skinned meshes keyed by `.nutchar` path.
    skinned_meshes: HashMap<String, Arc<GpuSkinnedMesh>>,
    /// Per-character palette/instance buffers keyed by entity id.
    skinned_palettes: HashMap<u64, Arc<SkinnedPalette>>,
    terrain_meshes: HashMap<u64, TerrainGpuMesh>,
    terrain_layer_cache: HashMap<u64, TerrainLayerGpu>,
    terrain_wireframe_cache: HashMap<u64, (u64, Vec<[Vec3; 2]>)>,
    instance_buffer: wgpu::Buffer,
    instance_capacity: usize,
    last_stats: RenderStats,
    grid_vertex_buffer: wgpu::Buffer,
    grid_vertex_count: u32,
    debug_lines: Vec<nuts_core::DebugLine>,
}

impl SceneRenderer {
    /// Name of the WGSL source compiled by the scene renderer.
    pub const SHADER_PATH: &'static str = "scene.wgsl";

    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nuts-scene-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SOURCE.into()),
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nuts-scene-camera-uniform"),
            size: std::mem::size_of::<SceneUniforms>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nuts-scene-bind-group-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let bone_palette_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("nuts-bone-palette-layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("nuts-scene-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });

        let shadow_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("nuts-shadow-bind-group-layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                        count: None,
                    },
                ],
            });
        let (shadow_texture, shadow_array_view, shadow_cascade_views) =
            create_shadow_target(device, SHADOW_MAP_SIZE);
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("nuts-shadow-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            // The shader performs each selectable PCF kernel explicitly. Nearest
            // filtering keeps Hard at exactly one tap instead of hidden
            // hardware bilinear PCF.
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let shadow_uniform_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("nuts-shadow-uniform-layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
        let shadow_uniform_buffers = std::array::from_fn(|_| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nuts-shadow-cascade-uniform"),
                size: std::mem::size_of::<ShadowUniforms>() as wgpu::BufferAddress,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let shadow_uniform_bind_groups = std::array::from_fn(|index| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("nuts-shadow-cascade-uniform-bind-group"),
                layout: &shadow_uniform_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: shadow_uniform_buffers[index].as_entire_binding(),
                }],
            })
        });
        let shadow_sampling_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nuts-shadow-sampling-bind-group"),
            layout: &shadow_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&shadow_array_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
            ],
        });

        let white_view = create_texture_view(
            device,
            queue,
            "nuts-scene-white-texture",
            1,
            1,
            ALBEDO_TEXTURE_FORMAT,
            &[255, 255, 255, 255],
        );
        let flat_normal_view = create_texture_view(
            device,
            queue,
            "nuts-scene-flat-normal-texture",
            1,
            1,
            NORMAL_TEXTURE_FORMAT,
            &FLAT_NORMAL_RGBA,
        );
        let default_bind_group = create_bind_group(
            device,
            &bind_group_layout,
            &uniform_buffer,
            &white_view,
            &sampler,
            &flat_normal_view,
            &sampler,
        );

        let terrain_layer_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("nuts-terrain-layer-layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 8,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 9,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nuts-scene-pipeline-layout"),
            bind_group_layouts: &[Some(&bind_group_layout), Some(&shadow_bind_group_layout)],
            immediate_size: 0,
        });

        let terrain_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("nuts-terrain-pipeline-layout"),
                bind_group_layouts: &[
                    Some(&bind_group_layout),
                    Some(&shadow_bind_group_layout),
                    None,
                    Some(&terrain_layer_layout),
                ],
                immediate_size: 0,
            });
        let terrain_pipeline = create_terrain_pipeline(
            device,
            &terrain_pipeline_layout,
            &shader,
            HDR_FORMAT,
            depth_format,
        );

        let triangle_pipeline = create_instanced_pipeline(
            device,
            &pipeline_layout,
            &shader,
            HDR_FORMAT,
            depth_format,
            "nuts-scene-instanced-triangle-pipeline",
            wgpu::PrimitiveTopology::TriangleList,
            true,
            wgpu::CompareFunction::Less,
            wgpu::BlendState::REPLACE,
            Some(wgpu::Face::Back),
            "fs_main",
        );
        let triangle_double_sided_pipeline = create_instanced_pipeline(
            device,
            &pipeline_layout,
            &shader,
            HDR_FORMAT,
            depth_format,
            "nuts-scene-instanced-double-sided-pipeline",
            wgpu::PrimitiveTopology::TriangleList,
            true,
            wgpu::CompareFunction::Less,
            wgpu::BlendState::REPLACE,
            None,
            "fs_main",
        );
        let transparent_pipeline = create_instanced_pipeline(
            device,
            &pipeline_layout,
            &shader,
            HDR_FORMAT,
            depth_format,
            "nuts-scene-transparent-pipeline",
            wgpu::PrimitiveTopology::TriangleList,
            false,
            wgpu::CompareFunction::LessEqual,
            wgpu::BlendState::ALPHA_BLENDING,
            Some(wgpu::Face::Back),
            "fs_main",
        );
        let transparent_double_sided_pipeline = create_instanced_pipeline(
            device,
            &pipeline_layout,
            &shader,
            HDR_FORMAT,
            depth_format,
            "nuts-scene-transparent-double-sided-pipeline",
            wgpu::PrimitiveTopology::TriangleList,
            false,
            wgpu::CompareFunction::LessEqual,
            wgpu::BlendState::ALPHA_BLENDING,
            None,
            "fs_main",
        );

        let skinned_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("nuts-skinned-pipeline-layout"),
                bind_group_layouts: &[
                    Some(&bind_group_layout),
                    Some(&shadow_bind_group_layout),
                    Some(&bone_palette_layout),
                ],
                immediate_size: 0,
            });
        let skinned_pipeline = create_skinned_instanced_pipeline(
            device,
            &skinned_pipeline_layout,
            &shader,
            HDR_FORMAT,
            depth_format,
            "nuts-scene-skinned-triangle-pipeline",
            wgpu::PrimitiveTopology::TriangleList,
            true,
            wgpu::CompareFunction::Less,
            wgpu::BlendState::REPLACE,
            Some(wgpu::Face::Back),
            "fs_main",
        );
        let skinned_double_sided_pipeline = create_skinned_instanced_pipeline(
            device,
            &skinned_pipeline_layout,
            &shader,
            HDR_FORMAT,
            depth_format,
            "nuts-scene-skinned-double-sided-pipeline",
            wgpu::PrimitiveTopology::TriangleList,
            true,
            wgpu::CompareFunction::Less,
            wgpu::BlendState::REPLACE,
            None,
            "fs_main",
        );
        let skinned_transparent_pipeline = create_skinned_instanced_pipeline(
            device,
            &skinned_pipeline_layout,
            &shader,
            HDR_FORMAT,
            depth_format,
            "nuts-scene-skinned-transparent-pipeline",
            wgpu::PrimitiveTopology::TriangleList,
            false,
            wgpu::CompareFunction::LessEqual,
            wgpu::BlendState::ALPHA_BLENDING,
            Some(wgpu::Face::Back),
            "fs_main",
        );
        let skinned_transparent_double_sided_pipeline = create_skinned_instanced_pipeline(
            device,
            &skinned_pipeline_layout,
            &shader,
            HDR_FORMAT,
            depth_format,
            "nuts-scene-skinned-transparent-double-sided-pipeline",
            wgpu::PrimitiveTopology::TriangleList,
            false,
            wgpu::CompareFunction::LessEqual,
            wgpu::BlendState::ALPHA_BLENDING,
            None,
            "fs_main",
        );

        let shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nuts-shadow-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADOW_SHADER_SOURCE.into()),
        });
        let shadow_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("nuts-shadow-pipeline-layout"),
                bind_group_layouts: &[Some(&shadow_uniform_layout)],
                immediate_size: 0,
            });
        let shadow_pipeline = create_shadow_pipeline(
            device,
            &shadow_pipeline_layout,
            &shadow_shader,
            depth_format,
        );
        let terrain_shadow_pipeline = create_terrain_shadow_pipeline(
            device,
            &shadow_pipeline_layout,
            &shadow_shader,
            depth_format,
        );
        let skinned_shadow_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("nuts-skinned-shadow-pipeline-layout"),
                bind_group_layouts: &[Some(&shadow_uniform_layout), Some(&bone_palette_layout)],
                immediate_size: 0,
            });
        let skinned_shadow_pipeline = create_skinned_shadow_pipeline(
            device,
            &skinned_shadow_pipeline_layout,
            &shadow_shader,
            depth_format,
            false,
        );
        let skinned_shadow_double_sided_pipeline = create_skinned_shadow_pipeline(
            device,
            &skinned_shadow_pipeline_layout,
            &shadow_shader,
            depth_format,
            true,
        );

        // Editor helpers are drawn directly onto the LDR target after the HDR
        // resolve so they never bloom and stay crisp at any exposure.
        let overlay_grid_pipeline = create_line_pipeline(
            device,
            &pipeline_layout,
            &shader,
            color_format,
            depth_format,
            "nuts-scene-overlay-grid-pipeline",
            wgpu::PrimitiveTopology::LineList,
            false,
            wgpu::CompareFunction::LessEqual,
            wgpu::BlendState::REPLACE,
            "fs_main",
        );
        let overlay_selection_pipeline = create_line_pipeline(
            device,
            &pipeline_layout,
            &shader,
            color_format,
            depth_format,
            "nuts-scene-overlay-selection-pipeline",
            wgpu::PrimitiveTopology::LineList,
            false,
            wgpu::CompareFunction::Always,
            wgpu::BlendState::REPLACE,
            "fs_main",
        );

        let sky_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nuts-scene-sky-pipeline-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let sky_pipeline = create_sky_pipeline(
            device,
            &sky_pipeline_layout,
            &shader,
            HDR_FORMAT,
            depth_format,
        );

        let particle_alpha_pipeline = create_line_pipeline(
            device,
            &pipeline_layout,
            &shader,
            HDR_FORMAT,
            depth_format,
            "nuts-scene-particle-alpha-pipeline",
            wgpu::PrimitiveTopology::TriangleList,
            false,
            wgpu::CompareFunction::LessEqual,
            wgpu::BlendState::ALPHA_BLENDING,
            "fs_particle",
        );

        let additive_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let particle_additive_pipeline = create_line_pipeline(
            device,
            &pipeline_layout,
            &shader,
            HDR_FORMAT,
            depth_format,
            "nuts-scene-particle-additive-pipeline",
            wgpu::PrimitiveTopology::TriangleList,
            false,
            wgpu::CompareFunction::LessEqual,
            additive_blend,
            "fs_particle",
        );

        let ui_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nuts-ui-shader"),
            source: wgpu::ShaderSource::Wgsl(UI_SHADER_SOURCE.into()),
        });
        let ui_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("nuts-ui-bind-group-layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
        let ui_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nuts-ui-pipeline-layout"),
            bind_group_layouts: &[Some(&ui_bind_group_layout)],
            immediate_size: 0,
        });
        let ui_pipeline = create_ui_pipeline(
            device,
            &ui_pipeline_layout,
            &ui_shader,
            color_format,
            "nuts-ui-pipeline",
        );
        let ui_world_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nuts-ui-world-shader"),
            source: wgpu::ShaderSource::Wgsl(UI_WORLD_SHADER_SOURCE.into()),
        });
        let ui_world_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("nuts-ui-world-bind-group-layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
        let ui_world_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("nuts-ui-world-pipeline-layout"),
                bind_group_layouts: &[Some(&ui_world_bind_group_layout)],
                immediate_size: 0,
            });
        let ui_world_pipeline = create_ui_world_pipeline(
            device,
            &ui_world_pipeline_layout,
            &ui_world_shader,
            color_format,
            depth_format,
            "nuts-ui-world-pipeline",
        );

        let post_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nuts-post-shader"),
            source: wgpu::ShaderSource::Wgsl(POST_SHADER_SOURCE.into()),
        });
        let post_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("nuts-post-bind-group-layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
        let post_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nuts-post-pipeline-layout"),
            bind_group_layouts: &[Some(&post_bind_group_layout)],
            immediate_size: 0,
        });
        let post_pipeline = create_post_pipeline(
            device,
            &post_pipeline_layout,
            &post_shader,
            color_format,
            "nuts-post-pipeline",
        );
        let post_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("nuts-post-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let post_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nuts-post-uniform"),
            size: std::mem::size_of::<PostUniforms>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bloom_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nuts-bloom-shader"),
            source: wgpu::ShaderSource::Wgsl(BLOOM_SHADER_SOURCE.into()),
        });
        let bloom_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("nuts-bloom-bind-group-layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let bloom_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("nuts-bloom-pipeline-layout"),
                bind_group_layouts: &[Some(&bloom_bind_group_layout)],
                immediate_size: 0,
            });
        let bloom_prefilter_pipeline = create_fullscreen_effect_pipeline(
            device,
            &bloom_pipeline_layout,
            &bloom_shader,
            HDR_FORMAT,
            "nuts-bloom-prefilter-pipeline",
            "vs_bloom",
            "fs_prefilter",
        );
        let bloom_downsample_pipeline = create_fullscreen_effect_pipeline(
            device,
            &bloom_pipeline_layout,
            &bloom_shader,
            HDR_FORMAT,
            "nuts-bloom-downsample-pipeline",
            "vs_bloom",
            "fs_downsample",
        );
        let bloom_upsample_pipeline =
            create_upsample_pipeline(device, &bloom_pipeline_layout, &bloom_shader, HDR_FORMAT);

        let water_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nuts-water-shader"),
            source: wgpu::ShaderSource::Wgsl(WATER_SHADER_SOURCE.into()),
        });
        let water_uniform_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("nuts-water-uniform-layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
        let water_texture_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("nuts-water-texture-layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });
        let water_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("nuts-water-pipeline-layout"),
                bind_group_layouts: &[Some(&water_uniform_layout), Some(&water_texture_layout)],
                immediate_size: 0,
            });
        let water_pipeline = create_water_pipeline(
            device,
            &water_pipeline_layout,
            &water_shader,
            HDR_FORMAT,
            depth_format,
        );
        let font_atlas = UiFontAtlas::generate();
        let font_view = create_texture_view(
            device,
            queue,
            "nuts-ui-ascii-font-atlas",
            font_atlas.width,
            font_atlas.height,
            wgpu::TextureFormat::Rgba8Unorm,
            &font_atlas.pixels,
        );

        let grid_vertices = build_grid();
        let grid_vertex_count = grid_vertices.len() as u32;
        let grid_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nuts-scene-grid-vertices"),
            contents: bytemuck::cast_slice(&grid_vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });

        let primitive_meshes = create_primitive_gpu_meshes(device);
        let instance_capacity = 256;
        let instance_buffer = create_instance_buffer(device, instance_capacity);

        Self {
            triangle_pipeline,
            terrain_pipeline,
            terrain_shadow_pipeline,
            terrain_layer_layout,
            triangle_double_sided_pipeline,
            transparent_pipeline,
            transparent_double_sided_pipeline,
            skinned_pipeline,
            skinned_double_sided_pipeline,
            skinned_transparent_pipeline,
            skinned_transparent_double_sided_pipeline,
            shadow_pipeline,
            skinned_shadow_pipeline,
            skinned_shadow_double_sided_pipeline,
            bone_palette_layout,
            shadow_sampling_bind_group,
            shadow_bind_group_layout,
            shadow_sampler,
            shadow_uniform_bind_groups,
            shadow_uniform_buffers,
            shadow_texture,
            shadow_array_view,
            shadow_cascade_views,
            current_shadow_resolution: SHADOW_MAP_SIZE,
            post_pipeline,
            post_bind_group_layout,
            post_bind_group: None,
            post_uniform_buffer,
            post_sampler,
            bloom_prefilter_pipeline,
            bloom_downsample_pipeline,
            bloom_upsample_pipeline,
            bloom_bind_group_layout,
            bloom_resources: None,
            hdr_texture: None,
            hdr_view: None,
            hdr_size: (0, 0),
            scene_depth_texture: None,
            scene_depth_view: None,
            scene_depth_size: (0, 0),
            water_pipeline,
            water_uniform_layout,
            water_texture_layout,
            water_entity_bind_groups: HashMap::new(),
            water_meshes: HashMap::new(),
            water_snapshot_color: None,
            water_snapshot_depth: None,
            water_snapshot_bind_group: None,
            water_snapshot_size: (0, 0),
            render_settings: RenderSettings::default(),
            post_process: PostProcessSettings::default(),
            post_frame: 0,
            overlay_grid_pipeline,
            overlay_selection_pipeline,
            sky_pipeline,
            particle_alpha_pipeline,
            particle_additive_pipeline,
            ui_pipeline,
            ui_bind_group_layout,
            ui_bind_groups: HashMap::new(),
            ui_world_pipeline,
            ui_world_bind_group_layout,
            ui_world_bind_groups: HashMap::new(),
            font_view,
            bind_group_layout,
            uniform_buffer,
            default_bind_group,
            white_view,
            flat_normal_view,
            sampler,
            textures: HashMap::new(),
            normal_textures: HashMap::new(),
            missing_textures: HashSet::new(),
            missing_normal_textures: HashSet::new(),
            bind_groups: HashMap::new(),
            meshes: HashMap::new(),
            primitive_meshes,
            gpu_meshes: HashMap::new(),
            skinned_meshes: HashMap::new(),
            skinned_palettes: HashMap::new(),
            terrain_meshes: HashMap::new(),
            terrain_layer_cache: HashMap::new(),
            terrain_wireframe_cache: HashMap::new(),
            instance_buffer,
            instance_capacity,
            last_stats: RenderStats::default(),
            grid_vertex_buffer,
            grid_vertex_count,
            debug_lines: Vec::new(),
        }
    }

    /// Replace the world-space debug lines emitted by runtime scripts.
    pub fn set_debug_lines(&mut self, lines: Vec<nuts_core::DebugLine>) {
        self.debug_lines = lines;
    }

    /// Drop cached terrain chunk meshes after loading a different scene.
    pub fn clear_terrain_cache(&mut self) {
        self.terrain_meshes.clear();
        self.terrain_layer_cache.clear();
        self.terrain_wireframe_cache.clear();
    }

    /// Number of textures currently uploaded to the GPU.
    pub fn texture_count(&self) -> usize {
        self.textures.len()
    }

    /// Number of OBJ meshes currently cached (including failed loads).
    pub fn mesh_count(&self) -> usize {
        self.meshes.len()
    }

    /// Counters from the most recently submitted frame.
    pub fn last_stats(&self) -> RenderStats {
        self.last_stats
    }

    /// Apply scene-authoring lighting and exposure controls.
    pub fn set_render_settings(&mut self, settings: RenderSettings) {
        self.render_settings = settings.clamped();
    }

    /// Preferred Phase 19 name for the expanded environment settings.
    pub fn set_environment_settings(&mut self, settings: nuts_core::EnvironmentSettings) {
        self.render_settings = settings.clamped();
    }

    /// Apply the active post-processing volume settings for this camera.
    pub fn set_post_process(&mut self, settings: PostProcessSettings) {
        self.post_process = settings.clamped();
    }

    fn ensure_shadow_resources(&mut self, device: &wgpu::Device, resolution: u32) {
        let max_dimension = device.limits().max_texture_dimension_2d.max(1);
        let resolution = [512u32, 1024, 2048, 4096]
            .into_iter()
            .min_by_key(|candidate| (*candidate).abs_diff(resolution))
            .unwrap_or(2048)
            .min(max_dimension);
        if self.current_shadow_resolution == resolution {
            return;
        }
        let (texture, array_view, cascade_views) = create_shadow_target(device, resolution);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nuts-shadow-sampling-bind-group"),
            layout: &self.shadow_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&array_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                },
            ],
        });
        self.shadow_texture = texture;
        self.shadow_array_view = array_view;
        self.shadow_cascade_views = cascade_views;
        self.shadow_sampling_bind_group = bind_group;
        self.current_shadow_resolution = resolution;
    }

    fn ensure_scene_depth(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let max = device.limits().max_texture_dimension_2d.max(1);
        let width = width.clamp(1, max);
        let height = height.clamp(1, max);
        if self.scene_depth_size == (width, height) && self.scene_depth_view.is_some() {
            return;
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("nuts-scene-depth"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        self.scene_depth_view = Some(texture.create_view(&wgpu::TextureViewDescriptor::default()));
        self.scene_depth_texture = Some(texture);
        self.scene_depth_size = (width, height);
    }

    fn bloom_mip_count(&self) -> usize {
        self.render_settings.bloom_mip_count.clamp(1, 6) as usize
    }

    fn bloom_settings(&self) -> (bool, f32, f32, f32, f32) {
        let override_enabled = self.post_process.bloom.enabled;
        let enabled = self.render_settings.bloom_enabled || override_enabled;
        let threshold = if override_enabled {
            self.post_process.bloom.threshold
        } else {
            self.render_settings.bloom_threshold
        };
        let knee = if override_enabled {
            self.post_process.bloom.soft_knee
        } else {
            self.render_settings.bloom_soft_knee
        };
        let intensity = if override_enabled {
            self.post_process.bloom.intensity
        } else {
            self.render_settings.bloom_intensity
        };
        let radius = if override_enabled {
            self.post_process.bloom.radius
        } else {
            self.render_settings.bloom_radius
        };
        (enabled, threshold, knee, intensity, radius)
    }

    fn create_bloom_resources(
        &self,
        device: &wgpu::Device,
        source_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        mip_count: usize,
    ) -> BloomResources {
        let make_target = |label: &str, width: u32, height: u32| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            (texture, view)
        };
        let make_uniform = || {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nuts-bloom-uniform"),
                size: std::mem::size_of::<BloomUniforms>() as wgpu::BufferAddress,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let bind = |view: &wgpu::TextureView, buffer: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("nuts-bloom-pass-bind-group"),
                layout: &self.bloom_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.post_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: buffer.as_entire_binding(),
                    },
                ],
            })
        };

        let mut mips = Vec::with_capacity(mip_count);
        let mut mip_width = (width / 2).max(1);
        let mut mip_height = (height / 2).max(1);
        for _ in 0..mip_count {
            mips.push(make_target("nuts-bloom-mip", mip_width, mip_height));
            mip_width = (mip_width / 2).max(1);
            mip_height = (mip_height / 2).max(1);
        }

        let prefilter_uniform = make_uniform();
        let prefilter_bind_group = bind(source_view, &prefilter_uniform);
        let mut downsample = Vec::with_capacity(mip_count.saturating_sub(1));
        for index in 1..mip_count {
            let uniform = make_uniform();
            downsample.push((bind(&mips[index - 1].1, &uniform), uniform));
        }
        let mut upsample = Vec::with_capacity(mip_count.saturating_sub(1));
        for index in 0..mip_count.saturating_sub(1) {
            let uniform = make_uniform();
            upsample.push((bind(&mips[index + 1].1, &uniform), uniform));
        }

        BloomResources {
            size: (width, height),
            mips,
            prefilter_bind_group,
            prefilter_uniform,
            downsample,
            upsample,
        }
    }

    fn ensure_water_snapshot(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        if self.water_snapshot_size == (width, height)
            && self.water_snapshot_bind_group.is_some()
            && self.water_snapshot_color.is_some()
            && self.water_snapshot_depth.is_some()
        {
            return;
        }
        let color = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("nuts-water-color-snapshot"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let color_view = color.create_view(&wgpu::TextureViewDescriptor::default());
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("nuts-water-depth-snapshot"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nuts-water-snapshot-bind-group"),
            layout: &self.water_texture_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.post_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&depth_view),
                },
            ],
        });
        self.water_snapshot_color = Some((color, color_view));
        self.water_snapshot_depth = Some((depth, depth_view));
        self.water_snapshot_bind_group = Some(bind_group);
        self.water_snapshot_size = (width, height);
    }

    fn ensure_hdr_target(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let max = device.limits().max_texture_dimension_2d.max(1);
        let width = width.clamp(1, max);
        let height = height.clamp(1, max);
        let mip_count = self.bloom_mip_count();
        let bloom_matches = self.bloom_resources.as_ref().is_some_and(|resources| {
            resources.size == (width, height) && resources.mips.len() == mip_count
        });
        let water_matches =
            self.water_snapshot_size == (width, height) && self.water_snapshot_bind_group.is_some();
        if self.hdr_size == (width, height)
            && self.hdr_view.is_some()
            && bloom_matches
            && water_matches
        {
            return;
        }

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("nuts-scene-hdr-color"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bloom_resources = self.create_bloom_resources(device, &view, width, height, mip_count);
        let bloom_view = bloom_resources.mips[0].1.clone();

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nuts-post-bind-group"),
            layout: &self.post_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.post_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.post_uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&bloom_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.post_sampler),
                },
            ],
        });
        self.hdr_texture = Some(texture);
        self.hdr_view = Some(view);
        self.hdr_size = (width, height);
        self.bloom_resources = Some(bloom_resources);
        self.post_bind_group = Some(bind_group);
        self.ensure_water_snapshot(device, width, height);
    }

    fn bloom_mip_size(&self, index: usize) -> (u32, u32) {
        let mut width = (self.hdr_size.0 / 2).max(1);
        let mut height = (self.hdr_size.1 / 2).max(1);
        for _ in 0..index {
            width = (width / 2).max(1);
            height = (height / 2).max(1);
        }
        (width, height)
    }

    fn render_bloom(&self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder) {
        let Some(bloom) = self.bloom_resources.as_ref() else {
            return;
        };
        if bloom.mips.is_empty() {
            return;
        }
        let (_, threshold, knee, _, radius) = self.bloom_settings();

        let prefilter = BloomUniforms {
            params: [threshold, knee, radius, 0.0],
            texel: [
                1.0 / self.hdr_size.0.max(1) as f32,
                1.0 / self.hdr_size.1.max(1) as f32,
                0.0,
                0.0,
            ],
        };
        queue.write_buffer(&bloom.prefilter_uniform, 0, bytemuck::bytes_of(&prefilter));
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("nuts-bloom-prefilter-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &bloom.mips[0].1,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.bloom_prefilter_pipeline);
            pass.set_bind_group(0, &bloom.prefilter_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        for (index, (bind_group, uniform)) in bloom.downsample.iter().enumerate() {
            let source = self.bloom_mip_size(index);
            let uniforms = BloomUniforms {
                params: [threshold, knee, radius, 0.0],
                texel: [
                    1.0 / source.0.max(1) as f32,
                    1.0 / source.1.max(1) as f32,
                    0.0,
                    0.0,
                ],
            };
            queue.write_buffer(uniform, 0, bytemuck::bytes_of(&uniforms));
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("nuts-bloom-downsample-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &bloom.mips[index + 1].1,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.bloom_downsample_pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        for index in (0..bloom.mips.len().saturating_sub(1)).rev() {
            let Some((bind_group, uniform)) = bloom.upsample.get(index) else {
                continue;
            };
            let source = self.bloom_mip_size(index + 1);
            let uniforms = BloomUniforms {
                params: [threshold, knee, radius, 0.0],
                texel: [
                    1.0 / source.0.max(1) as f32,
                    1.0 / source.1.max(1) as f32,
                    0.0,
                    0.0,
                ],
            };
            queue.write_buffer(uniform, 0, bytemuck::bytes_of(&uniforms));
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("nuts-bloom-upsample-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &bloom.mips[index].1,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.bloom_upsample_pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    fn render_post(&self, encoder: &mut wgpu::CommandEncoder, color_view: &wgpu::TextureView) {
        let Some(bind_group) = self.post_bind_group.as_ref() else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("nuts-post-process-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.post_pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.draw(0..3, 0..1);
    }

    fn render_shadow_map(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        cascade_count: usize,
        shadow_draws: &[ShadowBatchDraw],
        skinned_draws: &[SkinnedShadowDraw],
        terrain_draws: &[TerrainShadowDraw],
    ) {
        for layer in 0..cascade_count.min(MAX_SHADOW_CASCADES) {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("nuts-shadow-map-pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_cascade_views[layer],
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.shadow_pipeline);
            pass.set_bind_group(0, &self.shadow_uniform_bind_groups[layer], &[]);
            pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
            for draw in shadow_draws {
                pass.set_vertex_buffer(0, draw.gpu_mesh.vertex_buffer.slice(..));
                pass.set_index_buffer(
                    draw.gpu_mesh.index_buffer.slice(..),
                    wgpu::IndexFormat::Uint32,
                );
                pass.draw_indexed(
                    0..draw.gpu_mesh.index_count,
                    0,
                    draw.instance_start..draw.instance_start + draw.instance_count,
                );
            }
            if !terrain_draws.is_empty() {
                pass.set_pipeline(&self.terrain_shadow_pipeline);
                for draw in terrain_draws {
                    pass.set_vertex_buffer(0, draw.vertex_buffer.slice(..));
                    pass.set_index_buffer(draw.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(
                        0..draw.index_count,
                        0,
                        draw.instance_start..draw.instance_start + draw.instance_count,
                    );
                }
            }
            if !skinned_draws.is_empty() {
                for draw in skinned_draws {
                    pass.set_pipeline(if draw.double_sided {
                        &self.skinned_shadow_double_sided_pipeline
                    } else {
                        &self.skinned_shadow_pipeline
                    });
                    pass.set_bind_group(1, &draw.palette.bind_group, &[]);
                    pass.set_vertex_buffer(0, draw.mesh.vertex_buffer.slice(..));
                    pass.set_vertex_buffer(1, draw.palette.instance_buffer.slice(..));
                    pass.set_index_buffer(
                        draw.mesh.index_buffer.slice(..),
                        wgpu::IndexFormat::Uint32,
                    );
                    pass.draw_indexed(0..draw.mesh.index_count, 0, 0..1);
                }
            }
        }
    }

    /// Drop cached OBJ meshes and character GPU buffers so re-imported models
    /// reload from disk.
    pub fn reload_meshes(&mut self) {
        self.meshes.clear();
        self.gpu_meshes.clear();
        self.skinned_meshes.clear();
        self.skinned_palettes.clear();
    }

    /// Load and cache a Wavefront mesh, remembering failures.
    fn mesh_asset(&mut self, path: &str) -> Option<Arc<MeshAsset>> {
        if let Some(entry) = self.meshes.get(path) {
            return entry.clone();
        }
        let loaded = MeshAsset::load_from_file(Path::new(path))
            .ok()
            .map(Arc::new);
        self.meshes.insert(path.to_owned(), loaded.clone());
        loaded
    }

    fn obj_gpu_mesh(&mut self, device: &wgpu::Device, path: &str) -> Option<Arc<GpuMesh>> {
        if let Some(entry) = self.gpu_meshes.get(path) {
            return entry.clone();
        }
        let loaded = self
            .mesh_asset(path)
            .map(|mesh| Arc::new(create_gpu_mesh_from_obj(device, path, &mesh)));
        self.gpu_meshes.insert(path.to_owned(), loaded.clone());
        loaded
    }

    fn skinned_mesh(
        &mut self,
        device: &wgpu::Device,
        path: &str,
        asset: &CharacterAsset,
    ) -> Arc<GpuSkinnedMesh> {
        if let Some(mesh) = self.skinned_meshes.get(path) {
            return mesh.clone();
        }
        let mesh = Arc::new(create_gpu_skinned_mesh(device, path, asset));
        self.skinned_meshes.insert(path.to_owned(), mesh.clone());
        mesh
    }

    fn skinned_palette(&mut self, device: &wgpu::Device, key: u64) -> Arc<SkinnedPalette> {
        if let Some(palette) = self.skinned_palettes.get(&key) {
            return palette.clone();
        }
        let identity = vec![Mat4::IDENTITY; MAX_BONES];
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nuts-skinned-bone-palette"),
            contents: bytemuck::cast_slice(&identity),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nuts-skinned-bone-palette-bind-group"),
            layout: &self.bone_palette_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });
        let instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nuts-skinned-instance"),
            size: std::mem::size_of::<GpuInstance>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let palette = Arc::new(SkinnedPalette {
            bone_palette_buffer: buffer,
            bind_group,
            instance_buffer,
        });
        self.skinned_palettes.insert(key, palette.clone());
        palette
    }

    fn item_mesh(&mut self, device: &wgpu::Device, item: &RenderItem) -> (MeshId, Arc<GpuMesh>) {
        if let Some(path) = item.mesh_path.as_deref() {
            if let Some(mesh) = self.obj_gpu_mesh(device, path) {
                return (MeshId::Obj(path.to_owned()), mesh);
            }
        }
        let primitive = item.primitive;
        (MeshId::primitive(primitive), self.primitive_mesh(primitive))
    }

    fn primitive_mesh(&self, primitive: PrimitiveKind) -> Arc<GpuMesh> {
        let index = match primitive {
            PrimitiveKind::Cube => 0,
            PrimitiveKind::Plane => 1,
            PrimitiveKind::SpriteQuad => 2,
        };
        self.primitive_meshes[index].clone()
    }

    fn terrain_gpu_mesh(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entity_id: u64,
        terrain: &TerrainComponent,
    ) -> Option<()> {
        let revision = terrain.revision;
        let stale = self
            .terrain_meshes
            .get(&entity_id)
            .map(|mesh| mesh.revision != revision)
            .unwrap_or(true);
        if stale {
            let Some(packed) = pack_terrain_mesh(terrain) else {
                self.terrain_meshes.remove(&entity_id);
                self.terrain_layer_cache.remove(&entity_id);
                return None;
            };
            if let Some(mesh) = self.terrain_meshes.get_mut(&entity_id) {
                mesh.update(device, queue, &packed.vertices, &packed.indices, revision);
            } else {
                self.terrain_meshes.insert(
                    entity_id,
                    TerrainGpuMesh::new(
                        device,
                        queue,
                        entity_id,
                        &packed.vertices,
                        &packed.indices,
                        revision,
                    ),
                );
            }
        }
        self.terrain_meshes.get(&entity_id).map(|_| ())
    }

    /// Rebuild and cache the independent four-slot terrain layer bind group.
    fn terrain_layer_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entity_id: u64,
        terrain: &TerrainComponent,
    ) -> wgpu::BindGroup {
        let descriptor = terrain_layer_binding_descriptor(terrain);
        let signature = terrain_layer_signature(terrain, &descriptor);
        if let Some(cached) = self.terrain_layer_cache.get(&entity_id) {
            if cached.signature == signature {
                return cached.bind_group.clone();
            }
        }

        let mut albedo_views = Vec::with_capacity(4);
        for slot in &descriptor.albedo_slots {
            let view = match slot {
                TerrainAlbedoSlot::Texture(path) => self.albedo_view(device, queue, path),
                TerrainAlbedoSlot::WhiteFallback => None,
            };
            albedo_views.push(view.unwrap_or_else(|| self.white_view.clone()));
        }
        let mut normal_views = Vec::with_capacity(4);
        for slot in &descriptor.normal_slots {
            let view = match slot {
                TerrainNormalSlot::Texture(path) => self.normal_view(device, queue, path),
                TerrainNormalSlot::FlatNormalFallback => None,
            };
            normal_views.push(view.unwrap_or_else(|| self.flat_normal_view.clone()));
        }

        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nuts-terrain-layer-uniforms"),
            contents: bytemuck::bytes_of(&descriptor.uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let mut entries = Vec::with_capacity(10);
        entries.push(wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform_buffer.as_entire_binding(),
        });
        for (index, view) in albedo_views.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: 1 + index as u32,
                resource: wgpu::BindingResource::TextureView(view),
            });
        }
        for (index, view) in normal_views.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: 5 + index as u32,
                resource: wgpu::BindingResource::TextureView(view),
            });
        }
        entries.push(wgpu::BindGroupEntry {
            binding: 9,
            resource: wgpu::BindingResource::Sampler(&self.sampler),
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nuts-terrain-layer-bind-group"),
            layout: &self.terrain_layer_layout,
            entries: &entries,
        });
        self.terrain_layer_cache.insert(
            entity_id,
            TerrainLayerGpu {
                _buffer: uniform_buffer,
                bind_group: bind_group.clone(),
                signature,
            },
        );
        bind_group
    }

    fn terrain_wireframe(&mut self, entity_id: u64, terrain: &TerrainComponent) -> Vec<[Vec3; 2]> {
        if let Some((cached_revision, lines)) = self.terrain_wireframe_cache.get(&entity_id) {
            if *cached_revision == terrain.revision {
                return lines.clone();
            }
        }
        let mut lines = Vec::new();
        let mut seen: HashSet<(u32, u32)> = HashSet::new();
        for (triangle_index, triangle) in terrain.mesh.triangles.iter().enumerate() {
            if !terrain
                .mesh
                .tri_alive
                .get(triangle_index)
                .copied()
                .unwrap_or(false)
            {
                continue;
            }
            for (left, right) in [
                (triangle[0], triangle[1]),
                (triangle[1], triangle[2]),
                (triangle[2], triangle[0]),
            ] {
                let key = if left < right {
                    (left, right)
                } else {
                    (right, left)
                };
                if !seen.insert(key) {
                    continue;
                }
                let Some(a) = terrain.mesh.vertices.get(left as usize) else {
                    continue;
                };
                let Some(b) = terrain.mesh.vertices.get(right as usize) else {
                    continue;
                };
                lines.push([Vec3::from_array(a.position), Vec3::from_array(b.position)]);
            }
        }
        self.terrain_wireframe_cache
            .insert(entity_id, (terrain.revision, lines.clone()));
        lines
    }

    fn ensure_instance_capacity(&mut self, device: &wgpu::Device, count: usize) {
        if count <= self.instance_capacity {
            return;
        }
        let mut capacity = self.instance_capacity.max(1);
        while capacity < count {
            capacity = capacity.saturating_mul(2);
        }
        self.instance_buffer = create_instance_buffer(device, capacity);
        self.instance_capacity = capacity;
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_water(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        water: &WaterDraw,
        view_proj: Mat4,
        inverse_view_proj: Mat4,
        camera_pos: Vec3,
        sun_direction: Vec3,
        sun_intensity: f32,
        screen_size: Vec2,
    ) {
        let key = (
            water.water.subdivisions,
            u64::from(water.water.size[0].to_bits()),
            u64::from(water.water.size[1].to_bits()),
        );
        if !self.water_meshes.contains_key(&key) {
            let mesh = build_water_mesh(
                device,
                water.water.subdivisions,
                water.water.size[0],
                water.water.size[1],
            );
            self.water_meshes.insert(key, Arc::new(mesh));
        }
        let entity = water.entity_id.0;
        if !self.water_entity_bind_groups.contains_key(&entity) {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nuts-water-entity-uniform"),
                size: std::mem::size_of::<WaterUniforms>() as wgpu::BufferAddress,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("nuts-water-entity-bind-group"),
                layout: &self.water_uniform_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }],
            });
            self.water_entity_bind_groups
                .insert(entity, (buffer, bind_group));
        }
        let Some((buffer, _)) = self.water_entity_bind_groups.get(&entity) else {
            return;
        };
        let component = water.water.clamped();
        let time = self.post_frame as f32 / 60.0;
        let uniforms = WaterUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            inverse_view_proj: inverse_view_proj.to_cols_array_2d(),
            model: water.world_matrix.to_cols_array_2d(),
            camera_pos: [camera_pos.x, camera_pos.y, camera_pos.z, 1.0],
            shallow_color: [
                component.shallow_color[0],
                component.shallow_color[1],
                component.shallow_color[2],
                0.72,
            ],
            deep_color: [
                component.deep_color[0],
                component.deep_color[1],
                component.deep_color[2],
                0.96,
            ],
            foam_color: [
                component.foam_color[0],
                component.foam_color[1],
                component.foam_color[2],
                1.0,
            ],
            sun_direction: [
                sun_direction.x,
                sun_direction.y,
                sun_direction.z,
                sun_intensity.max(0.0),
            ],
            sky_zenith: [
                self.render_settings.sky_zenith_color[0],
                self.render_settings.sky_zenith_color[1],
                self.render_settings.sky_zenith_color[2],
                1.0,
            ],
            sky_horizon: [
                self.render_settings.sky_horizon_color[0],
                self.render_settings.sky_horizon_color[1],
                self.render_settings.sky_horizon_color[2],
                1.0,
            ],
            ground_horizon: [
                self.render_settings.ground_horizon_color[0],
                self.render_settings.ground_horizon_color[1],
                self.render_settings.ground_horizon_color[2],
                1.0,
            ],
            params0: [
                component.wave_amplitude,
                component.wave_frequency,
                component.wave_speed,
                time,
            ],
            params1: [
                component.ripple_strength,
                component.depth_absorption,
                component.foam_depth,
                component.reflection_strength,
            ],
            params2: [
                component.refraction_strength,
                component.smoothness,
                self.render_settings.sun_size,
                0.0,
            ],
            screen: [
                screen_size.x.max(1.0),
                screen_size.y.max(1.0),
                1.0 / screen_size.x.max(1.0),
                1.0 / screen_size.y.max(1.0),
            ],
        };
        queue.write_buffer(buffer, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Render the supplied entity batches into the offscreen attachments.
    ///
    /// Regular objects use retained vertex buffers. Character meshes upload
    /// their rest-pose vertices once and are deformed by the GPU bone palette
    /// every frame; no character mesh is rebuilt on the CPU here.
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        _depth_view: &wgpu::TextureView,
        view_proj: Mat4,
        camera: CameraBasis,
        camera_pos: Vec3,
        show_grid: bool,
        items: &[RenderItem],
        terrains: &[TerrainDraw<'_>],
        waters: &[WaterDraw],
        lights: &[ResolvedLight],
        light_gizmos: &[LightGizmoItem],
        particles: &[ParticleRenderBatch],
        emitters: &[EmitterWireframe],
        colliders: &[ColliderWireframe],
        bones: &[BoneGizmoLine],
        show_colliders: bool,
        viewport_size: Vec2,
        ui_elements: &[ResolvedUiElement],
        world_canvases: &[WorldUiCanvas],
        ui_selection: Option<EntityId>,
        ui_edit_mode: bool,
    ) {
        self.ensure_shadow_resources(device, self.render_settings.shadow_resolution);
        let render_scale = self.render_settings.render_scale.clamp(0.5, 1.0);
        let scene_width = ((viewport_size.x * render_scale).round().max(1.0)) as u32;
        let scene_height = ((viewport_size.y * render_scale).round().max(1.0)) as u32;
        self.ensure_hdr_target(device, scene_width, scene_height);
        self.ensure_scene_depth(device, scene_width, scene_height);
        let mut gpu_lights = [EMPTY_GPU_LIGHT; MAX_LIGHTS];
        let light_count = lights.len().min(MAX_LIGHTS);
        for (index, light) in lights.iter().take(MAX_LIGHTS).enumerate() {
            let (kind, range, spot_params) = match light.kind {
                LightKind::Directional => (0.0, 0.0, [0.0; 4]),
                LightKind::Point { range } => (1.0, range.max(0.001), [0.0; 4]),
                LightKind::Spot {
                    range,
                    inner_angle_deg,
                    outer_angle_deg,
                } => (
                    2.0,
                    range.max(0.001),
                    [
                        inner_angle_deg.clamp(1.0, 90.0).to_radians().cos(),
                        outer_angle_deg.clamp(1.0, 90.0).to_radians().cos(),
                        0.0,
                        0.0,
                    ],
                ),
            };
            gpu_lights[index] = GpuLight {
                pos_kind: [light.position.x, light.position.y, light.position.z, kind],
                dir_range: [
                    light.direction.x,
                    light.direction.y,
                    light.direction.z,
                    range,
                ],
                color_intensity: [
                    light.color[0],
                    light.color[1],
                    light.color[2],
                    light.intensity.max(0.0),
                ],
                spot_params,
            };
        }

        let shadow_light = if self.render_settings.shadows_enabled {
            lights
                .iter()
                .find(|light| matches!(light.kind, LightKind::Directional) && light.cast_shadows)
        } else {
            None
        };
        let camera_forward = camera.forward.normalize_or(Vec3::NEG_Z);
        let inverse_view_proj = view_proj.inverse();
        let shadow_distance = self.render_settings.shadow_distance.max(0.1);
        let configured_cascades = self.render_settings.shadow_cascade_count.clamp(1, 3);
        let active_cascades = if shadow_light.is_some() {
            configured_cascades as usize
        } else {
            0
        };
        let splits = compute_csm_splits(
            0.1,
            shadow_distance,
            configured_cascades,
            self.render_settings.shadow_cascade_split_lambda,
        );
        let mut cascade_matrices = [Mat4::IDENTITY; MAX_SHADOW_CASCADES];
        if active_cascades > 0 {
            let light_direction = shadow_light
                .map(|light| light.direction)
                .unwrap_or(Vec3::NEG_Y);
            for index in 0..active_cascades {
                let near = if index == 0 { 0.1 } else { splits[index - 1] };
                let far = splits[index];
                cascade_matrices[index] = compute_stabilized_cascade_matrix(
                    light_direction,
                    inverse_view_proj,
                    camera_pos,
                    camera_forward,
                    near,
                    far,
                    self.current_shadow_resolution,
                );
            }
            for index in 0..active_cascades {
                let shadow_uniforms = ShadowUniforms {
                    light_view_proj: cascade_matrices[index].to_cols_array_2d(),
                };
                queue.write_buffer(
                    &self.shadow_uniform_buffers[index],
                    0,
                    bytemuck::bytes_of(&shadow_uniforms),
                );
            }
        }
        let shadows_enabled = shadow_light.is_some();
        self.post_frame = self.post_frame.wrapping_add(1);
        let (bloom_enabled, bloom_threshold, bloom_knee, bloom_intensity, bloom_radius) =
            self.bloom_settings();
        let bloom_mip_size = self.bloom_mip_size(0);
        let bloom_width = bloom_mip_size.0.max(1) as f32;
        let bloom_height = bloom_mip_size.1.max(1) as f32;
        let grading = self.post_process.color_grading;
        let post_uniforms = PostUniforms {
            exposure: [
                self.render_settings.exposure,
                if bloom_enabled { 1.0 } else { 0.0 },
                bloom_intensity,
                bloom_threshold,
            ],
            bloom: [
                bloom_knee,
                bloom_radius,
                if self.post_process.vignette.enabled {
                    1.0
                } else {
                    0.0
                },
                self.post_process.vignette.intensity,
            ],
            color: [
                self.post_process.vignette.smoothness,
                if grading.enabled {
                    grading.saturation
                } else {
                    1.0
                },
                if grading.enabled {
                    grading.contrast
                } else {
                    1.0
                },
                if grading.enabled {
                    grading.brightness
                } else {
                    1.0
                },
            ],
            effects: [
                if self.post_process.chromatic_aberration.enabled {
                    1.0
                } else {
                    0.0
                },
                self.post_process.chromatic_aberration.intensity,
                if self.post_process.film_grain.enabled {
                    1.0
                } else {
                    0.0
                },
                self.post_process.film_grain.intensity,
            ],
            time: [
                self.post_frame as f32 / 60.0,
                1.0 / bloom_width,
                1.0 / bloom_height,
                0.0,
            ],
            vignette_color: [
                self.post_process.vignette.color[0],
                self.post_process.vignette.color[1],
                self.post_process.vignette.color[2],
                0.0,
            ],
            environment: [
                self.render_settings.tonemapping.as_u32() as f32,
                self.render_settings.contrast,
                self.render_settings.saturation,
                0.0,
            ],
        };
        queue.write_buffer(
            &self.post_uniform_buffer,
            0,
            bytemuck::bytes_of(&post_uniforms),
        );

        let env_sun = lights
            .iter()
            .find(|light| matches!(light.kind, LightKind::Directional))
            .map(|light| -light.direction.normalize_or(Vec3::NEG_Y))
            .unwrap_or(Vec3::Y);
        let uniforms = SceneUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            cascade_view_proj: std::array::from_fn(|index| {
                cascade_matrices[index].to_cols_array_2d()
            }),
            inverse_view_proj: inverse_view_proj.to_cols_array_2d(),
            camera_pos: [camera_pos.x, camera_pos.y, camera_pos.z, 1.0],
            ambient: [0.16, 0.18, 0.22, 1.0],
            env_sky: [
                self.render_settings.sky_zenith_color[0],
                self.render_settings.sky_zenith_color[1],
                self.render_settings.sky_zenith_color[2],
                if self.render_settings.skybox_enabled {
                    1.0
                } else {
                    0.0
                },
            ],
            env_horizon: [
                self.render_settings.sky_horizon_color[0],
                self.render_settings.sky_horizon_color[1],
                self.render_settings.sky_horizon_color[2],
                self.render_settings.sun_size,
            ],
            env_ground: [
                self.render_settings.ground_horizon_color[0],
                self.render_settings.ground_horizon_color[1],
                self.render_settings.ground_horizon_color[2],
                self.render_settings.ambient_intensity,
            ],
            env_fog: [
                self.render_settings.fog_color[0],
                self.render_settings.fog_color[1],
                self.render_settings.fog_color[2],
                if self.render_settings.fog_enabled {
                    1.0
                } else {
                    0.0
                },
            ],
            env_params: [
                self.render_settings.fog_density,
                self.render_settings.reflection_intensity,
                self.render_settings.shadow_normal_bias,
                self.render_settings.shadow_distance,
            ],
            env_params2: [
                if self.render_settings.ibl_reflections_enabled {
                    1.0
                } else {
                    0.0
                },
                self.render_settings.shadow_filter.as_u32() as f32,
                0.0,
                0.0,
            ],
            env_sun: [env_sun.x, env_sun.y, env_sun.z, 0.0],
            camera_forward: [camera_forward.x, camera_forward.y, camera_forward.z, 0.0],
            shadow_params: [
                if shadows_enabled { 1.0 } else { 0.0 },
                1.0 / self.current_shadow_resolution.max(1) as f32,
                self.render_settings.shadow_bias,
                self.render_settings.shadow_normal_bias,
            ],
            cascade_splits: [splits[0], splits[1], splits[2], active_cascades as f32],
            cascade_params: [
                self.render_settings.shadow_cascade_blend,
                if self.render_settings.debug_visualize_cascades {
                    1.0
                } else {
                    0.0
                },
                shadow_distance,
                self.current_shadow_resolution as f32,
            ],
            light_count: light_count as u32,
            _padding: [0; 3],
            lights: gpu_lights,
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let frustum = Frustum::from_view_proj(view_proj);
        let mut records = Vec::new();
        let mut culled_instances = 0u32;

        // Load custom meshes once for the selection wireframes. The actual
        // scene geometry lives in the retained GPU cache below.
        let mesh_assets: Vec<Option<Arc<MeshAsset>>> = items
            .iter()
            .map(|item| {
                item.mesh_path
                    .as_deref()
                    .and_then(|path| self.mesh_asset(path))
            })
            .collect();
        let mut skinned_draws: Vec<SkinnedDraw> = Vec::new();
        let mut skinned_shadow_draws: Vec<SkinnedShadowDraw> = Vec::new();
        let mut skinned_instance_count = 0u32;
        let mut skinned_triangles = 0u32;

        for item in items {
            if let Some(matrices) = item.skin_matrices.as_ref() {
                let path = item.character_path.as_deref().unwrap_or("character");
                let Some(asset) = item
                    .character_asset
                    .clone()
                    .or_else(|| load_character_cached(Path::new("."), path).ok())
                else {
                    continue;
                };
                if asset.mesh.vertices.is_empty() || asset.mesh.indices.is_empty() {
                    continue;
                }
                let mesh = self.skinned_mesh(device, path, &asset);
                if !skinned_mesh_visible(&frustum, &mesh, item.world_matrix, camera_pos) {
                    culled_instances += 1;
                    continue;
                }
                let key = item.character_id.unwrap_or_else(|| {
                    let mut hasher = std::collections::hash_map::DefaultHasher::new();
                    path.hash(&mut hasher);
                    hasher.finish()
                });
                let palette = self.skinned_palette(device, key);
                let matrix_count = matrices.len().min(MAX_BONES);
                if matrix_count > 0 {
                    queue.write_buffer(
                        &palette.bone_palette_buffer,
                        0,
                        bytemuck::cast_slice(&matrices[..matrix_count]),
                    );
                }
                let instance = instance_from_item(item);
                queue.write_buffer(&palette.instance_buffer, 0, bytemuck::bytes_of(&instance));
                let material_bind_group = self.texture_bind_group(
                    device,
                    queue,
                    item.texture_path.as_deref(),
                    item.normal_map_path.as_deref(),
                );
                let transparent = item.transparent;
                let cast_shadows = !item.unlit && !transparent;
                skinned_instance_count += 1;
                skinned_triangles = skinned_triangles.saturating_add(mesh.index_count / 3);
                if shadows_enabled && cast_shadows {
                    skinned_shadow_draws.push(SkinnedShadowDraw {
                        mesh: mesh.clone(),
                        palette: palette.clone(),
                        double_sided: item.double_sided,
                    });
                }
                skinned_draws.push(SkinnedDraw {
                    mesh,
                    palette,
                    material_bind_group,
                    index_count: asset.mesh.indices.len() as u32,
                    transparent,
                    double_sided: item.double_sided,
                });
                continue;
            }
            let (mesh_id, gpu_mesh) = self.item_mesh(device, item);
            if !mesh_visible(&frustum, &gpu_mesh, item.world_matrix, camera_pos, None) {
                culled_instances += 1;
                continue;
            }
            records.push(InstanceRecord {
                key: item_batch_key(item, mesh_id, !item.unlit && !item.transparent),
                instance: instance_from_item(item),
                depth: camera_pos.distance(item.world_matrix.w_axis.truncate()),
            });
        }

        // Mesh3D particles use the same retained meshes and instancing path.
        for batch in particles {
            let ParticleRenderMode::Mesh3D { primitive, .. } = batch.render_mode else {
                continue;
            };
            for particle in &batch.particles {
                let transform = Mat4::from_scale_rotation_translation(
                    Vec3::splat(particle.size.max(0.0)),
                    Quat::from_rotation_y(particle.rotation_deg.to_radians()),
                    particle.world_pos,
                );
                let item = RenderItem::new(transform, primitive, particle.color)
                    .with_texture(batch.texture_path.clone());
                let (mesh_id, gpu_mesh) = self.item_mesh(device, &item);
                if !mesh_visible(&frustum, &gpu_mesh, transform, camera_pos, None) {
                    culled_instances += 1;
                    continue;
                }
                records.push(InstanceRecord {
                    key: item_batch_key(&item, mesh_id, false),
                    instance: instance_from_item(&item),
                    depth: camera_pos.distance(transform.w_axis.truncate()),
                });
            }
        }

        // Foliage and rocks painted onto the terrain surface share the regular
        // retained-mesh instancing path.
        for terrain in terrains {
            for instance in &terrain.terrain.scattered_meshes {
                let Some(prototype) = terrain
                    .terrain
                    .mesh_prototypes
                    .get(instance.mesh_entry_index)
                else {
                    continue;
                };
                let local = Mat4::from_scale_rotation_translation(
                    Vec3::from(instance.scale),
                    Quat::from_rotation_y(instance.rotation_y),
                    Vec3::from(instance.local_pos),
                );
                let world = terrain.world_matrix * local;
                let mut item = prototype
                    .material_path
                    .as_deref()
                    .and_then(|path| MaterialAsset::load_from_file(Path::new(path)).ok())
                    .map(|material| {
                        RenderItem::from_material(world, prototype.primitive, &material)
                    })
                    .unwrap_or_else(|| RenderItem::new(world, prototype.primitive, [1.0; 4]));
                item.mesh_path = prototype.mesh_path.clone();
                let (mesh_id, gpu_mesh) = self.item_mesh(device, &item);
                if !mesh_visible(&frustum, &gpu_mesh, world, camera_pos, None) {
                    culled_instances += 1;
                    continue;
                }
                records.push(InstanceRecord {
                    key: item_batch_key(&item, mesh_id, !item.unlit && !item.transparent),
                    instance: instance_from_item(&item),
                    depth: camera_pos.distance(world.w_axis.truncate()),
                });
            }
        }

        // Dynamic-mesh terrain keeps one indexed GPU buffer pair per entity.
        // The buffers grow with `write_buffer` so sculpting avoids reallocating
        // GPU resources every stamp.
        let terrain_base = records.len() as u32;
        let mut terrain_instances = Vec::new();
        let mut terrain_draws = Vec::new();
        let mut terrain_shadow_draws = Vec::new();
        let mut terrain_triangles = 0u32;
        for terrain in terrains {
            let entity_id = terrain.entity_id.0;
            if self
                .terrain_gpu_mesh(device, queue, entity_id, &terrain.terrain)
                .is_none()
            {
                continue;
            }
            let Some(gpu_mesh) = self.terrain_meshes.get(&entity_id) else {
                continue;
            };
            let center = terrain.world_matrix.transform_point3(gpu_mesh.center());
            let radius =
                gpu_mesh.bounding_radius * matrix_max_scale(terrain.world_matrix).max(1.0e-4);
            if !frustum.intersects_sphere(center, radius) {
                culled_instances += 1;
                continue;
            }
            let vertex_buffer = gpu_mesh.vertex_buffer.clone();
            let index_buffer = gpu_mesh.index_buffer.clone();
            let index_count = gpu_mesh.index_count;
            // Terrain shading reads only the dedicated four-layer bind group.
            // Keep the generic material slot neutral so Layer 0 can never tint
            // or multiply the entire terrain.
            let layer_bind_group =
                self.terrain_layer_gpu(device, queue, entity_id, &terrain.terrain);
            let item = terrain_generic_material(terrain.world_matrix);
            let bind_group = self.default_bind_group.clone();
            let instance_index = terrain_base + terrain_instances.len() as u32;
            terrain_instances.push(instance_from_item(&item));
            terrain_triangles = terrain_triangles.saturating_add(index_count / 3);
            terrain_draws.push(TerrainMeshDraw {
                bind_group,
                vertex_buffer: vertex_buffer.clone(),
                index_buffer: index_buffer.clone(),
                index_count,
                layer_bind_group,
                instance_index,
            });
            if shadows_enabled {
                terrain_shadow_draws.push(TerrainShadowDraw {
                    vertex_buffer,
                    index_buffer,
                    index_count,
                    instance_start: instance_index,
                    instance_count: 1,
                });
            }
        }
        records.sort_by(|a, b| match (a.key.transparent, b.key.transparent) {
            (false, true) => std::cmp::Ordering::Less,
            (true, false) => std::cmp::Ordering::Greater,
            (true, true) => b.depth.total_cmp(&a.depth).then_with(|| a.key.cmp(&b.key)),
            (false, false) => a.key.cmp(&b.key),
        });
        let mut instances: Vec<GpuInstance> =
            records.iter().map(|record| record.instance).collect();
        instances.extend(terrain_instances);
        let total_instances = instances.len() as u32;
        if !instances.is_empty() {
            self.ensure_instance_capacity(device, instances.len());
            queue.write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(&instances));
        }

        let mut draws = Vec::with_capacity(records.len());
        let mut shadow_draws = Vec::new();
        let mut triangles = 0u32;
        for batch in build_instance_batches(&records) {
            let gpu_mesh = match &batch.key.mesh {
                MeshId::Primitive(index) => self.primitive_meshes.get(*index as usize).cloned(),
                MeshId::Obj(path) => self
                    .gpu_meshes
                    .get(path)
                    .and_then(|mesh| mesh.as_ref())
                    .cloned(),
            };
            let Some(gpu_mesh) = gpu_mesh else {
                continue;
            };
            let bind_group = Some(self.texture_bind_group(
                device,
                queue,
                batch.key.albedo_key.as_deref(),
                batch.key.normal_map_key.as_deref(),
            ));
            let Some(bind_group) = bind_group else {
                continue;
            };
            let instance_count = batch.instance_count();
            triangles =
                triangles.saturating_add((gpu_mesh.index_count / 3).saturating_mul(instance_count));
            if shadows_enabled && batch.key.cast_shadows && !batch.key.transparent {
                shadow_draws.push(ShadowBatchDraw {
                    gpu_mesh: gpu_mesh.clone(),
                    instance_start: batch.instance_start,
                    instance_count,
                });
            }
            draws.push(InstanceBatchDraw {
                bind_group,
                gpu_mesh,
                instance_start: batch.instance_start,
                instance_count,
                transparent: batch.key.transparent,
                double_sided: batch.key.double_sided,
            });
        }
        self.last_stats = RenderStats {
            draw_calls: (draws.len() + skinned_draws.len() + terrain_draws.len()) as u32,
            total_instances: total_instances + skinned_instance_count,
            culled_instances,
            shadow_draw_calls: (shadow_draws.len()
                + skinned_shadow_draws.len()
                + terrain_shadow_draws.len()) as u32,
            transparent_draw_calls: draws.iter().filter(|draw| draw.transparent).count() as u32
                + skinned_draws.iter().filter(|draw| draw.transparent).count() as u32,
            triangles: triangles
                .saturating_add(skinned_triangles)
                .saturating_add(terrain_triangles),
        };

        // Billboard particles are expanded into camera-facing quads.
        let mut particle_draws = Vec::new();
        for batch in particles {
            if matches!(batch.render_mode, ParticleRenderMode::Mesh3D { .. }) {
                continue;
            }
            let mut vertices = Vec::new();
            for particle in &batch.particles {
                push_particle_quad(&mut vertices, particle, &batch.render_mode, camera);
            }
            if vertices.is_empty() {
                continue;
            }
            let bind_group =
                self.texture_bind_group(device, queue, batch.texture_path.as_deref(), None);
            let (buffer, vertex_count) =
                create_vertex_buffer(device, "nuts-scene-particles", &vertices);
            particle_draws.push(ParticleBatchDraw {
                additive: batch.blend_mode == nuts_core::ParticleBlendMode::Additive,
                bind_group,
                buffer,
                vertex_count,
            });
        }
        // Alpha-blended smoke first, then glowing additive sparks.
        particle_draws.sort_by_key(|draw| draw.additive);

        let selection_vertices = build_selection_vertices(items, &mesh_assets);
        let selection_buffer = if selection_vertices.is_empty() {
            None
        } else {
            Some(create_vertex_buffer(
                device,
                "nuts-scene-selection-lines",
                &selection_vertices,
            ))
        };

        let mut terrain_wire_vertices = Vec::new();
        for terrain in terrains.iter().filter(|terrain| terrain.show_wireframe) {
            for [start, end] in self.terrain_wireframe(terrain.entity_id.0, &terrain.terrain) {
                for point in [start, end] {
                    terrain_wire_vertices.push(Vertex {
                        position: terrain.world_matrix.transform_point3(point).to_array(),
                        color: [0.15, 0.95, 0.85, 1.0],
                        normal: [0.0, 1.0, 0.0],
                        tangent: [1.0, 0.0, 0.0],
                        uv: [0.0, 0.0],
                        unlit: 1.0,
                        metallic: 0.0,
                        smoothness: 0.5,
                        reflectance: 0.5,
                        alpha_cutoff: 0.0,
                        normal_strength: 1.0,
                        emission: [0.0; 3],
                    });
                }
            }
        }
        let terrain_wire_buffer = if terrain_wire_vertices.is_empty() {
            None
        } else {
            Some(create_vertex_buffer(
                device,
                "nuts-scene-terrain-wire-lines",
                &terrain_wire_vertices,
            ))
        };

        let collider_buffer = if show_colliders || !colliders.is_empty() {
            let collider_vertices = build_collider_vertices(colliders);
            if collider_vertices.is_empty() {
                None
            } else {
                Some(create_vertex_buffer(
                    device,
                    "nuts-scene-collider-lines",
                    &collider_vertices,
                ))
            }
        } else {
            None
        };

        let bone_vertices = build_bone_gizmo_vertices(bones);
        let bone_buffer = if bone_vertices.is_empty() {
            None
        } else {
            Some(create_vertex_buffer(
                device,
                "nuts-scene-bone-lines",
                &bone_vertices,
            ))
        };

        let emitter_vertices = build_emitter_vertices(emitters);
        let emitter_buffer = if emitter_vertices.is_empty() {
            None
        } else {
            Some(create_vertex_buffer(
                device,
                "nuts-scene-emitter-lines",
                &emitter_vertices,
            ))
        };

        let light_vertices = build_light_gizmo_vertices(light_gizmos);
        let light_buffer = if light_vertices.is_empty() {
            None
        } else {
            Some(create_vertex_buffer(
                device,
                "nuts-scene-light-lines",
                &light_vertices,
            ))
        };

        let debug_vertices = build_debug_line_vertices(&self.debug_lines);
        let debug_buffer = if debug_vertices.is_empty() {
            None
        } else {
            Some(create_vertex_buffer(
                device,
                "nuts-scene-debug-lines",
                &debug_vertices,
            ))
        };

        let sun_intensity = lights
            .iter()
            .find(|light| matches!(light.kind, LightKind::Directional))
            .map(|light| light.intensity)
            .unwrap_or(1.0);
        for water in waters {
            self.prepare_water(
                device,
                queue,
                water,
                view_proj,
                inverse_view_proj,
                camera_pos,
                env_sun,
                sun_intensity,
                Vec2::new(scene_width as f32, scene_height as f32),
            );
        }

        if shadows_enabled
            && active_cascades > 0
            && (!shadow_draws.is_empty()
                || !skinned_shadow_draws.is_empty()
                || !terrain_shadow_draws.is_empty())
        {
            self.render_shadow_map(
                encoder,
                active_cascades,
                &shadow_draws,
                &skinned_shadow_draws,
                &terrain_shadow_draws,
            );
        }
        let hdr_view = self
            .hdr_view
            .as_ref()
            .expect("HDR target is created above")
            .clone();
        let scene_depth_view = self
            .scene_depth_view
            .as_ref()
            .expect("scene depth target is created above")
            .clone();

        let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("nuts-scene-hdr-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &hdr_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.012,
                        g: 0.014,
                        b: 0.020,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &scene_depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        render_pass.set_bind_group(1, &self.shadow_sampling_bind_group, &[]);

        if self.render_settings.skybox_enabled {
            render_pass.set_pipeline(&self.sky_pipeline);
            render_pass.set_bind_group(0, &self.default_bind_group, &[]);
            render_pass.draw(0..3, 0..1);
        }

        // Opaque GPU-skinned characters write depth before the normal opaque
        // and transparent batches, so transparent scene geometry behind them
        // blends correctly.
        for draw in &skinned_draws {
            if draw.transparent {
                continue;
            }
            let pipeline = if draw.double_sided {
                &self.skinned_double_sided_pipeline
            } else {
                &self.skinned_pipeline
            };
            render_pass.set_pipeline(pipeline);
            render_pass.set_bind_group(0, &draw.material_bind_group, &[]);
            render_pass.set_bind_group(2, &draw.palette.bind_group, &[]);
            render_pass.set_vertex_buffer(0, draw.mesh.vertex_buffer.slice(..));
            render_pass.set_vertex_buffer(1, draw.palette.instance_buffer.slice(..));
            render_pass
                .set_index_buffer(draw.mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            render_pass.draw_indexed(0..draw.index_count, 0, 0..1);
        }

        for draw in &draws {
            if draw.transparent {
                continue;
            }
            let pipeline = match (draw.transparent, draw.double_sided) {
                (false, false) => &self.triangle_pipeline,
                (false, true) => &self.triangle_double_sided_pipeline,
                (true, false) => &self.transparent_pipeline,
                (true, true) => &self.transparent_double_sided_pipeline,
            };
            render_pass.set_pipeline(pipeline);
            render_pass.set_bind_group(0, &draw.bind_group, &[]);
            render_pass.set_vertex_buffer(0, draw.gpu_mesh.vertex_buffer.slice(..));
            render_pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
            render_pass.set_index_buffer(
                draw.gpu_mesh.index_buffer.slice(..),
                wgpu::IndexFormat::Uint32,
            );
            render_pass.draw_indexed(
                0..draw.gpu_mesh.index_count,
                0,
                draw.instance_start..draw.instance_start + draw.instance_count,
            );
        }

        for draw in &terrain_draws {
            render_pass.set_pipeline(&self.terrain_pipeline);
            render_pass.set_bind_group(0, &draw.bind_group, &[]);
            render_pass.set_bind_group(3, &draw.layer_bind_group, &[]);
            render_pass.set_vertex_buffer(0, draw.vertex_buffer.slice(..));
            render_pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
            render_pass.set_index_buffer(draw.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            render_pass.draw_indexed(
                0..draw.index_count,
                0,
                draw.instance_index..draw.instance_index + 1,
            );
        }

        drop(render_pass);

        if !waters.is_empty() {
            if let (
                Some(hdr_texture),
                Some((snapshot_texture, _)),
                Some((snapshot_depth, _)),
                Some(scene_depth_texture),
            ) = (
                self.hdr_texture.as_ref(),
                self.water_snapshot_color.as_ref(),
                self.water_snapshot_depth.as_ref(),
                self.scene_depth_texture.as_ref(),
            ) {
                let extent = wgpu::Extent3d {
                    width: scene_width,
                    height: scene_height,
                    depth_or_array_layers: 1,
                };
                encoder.copy_texture_to_texture(
                    hdr_texture.as_image_copy(),
                    snapshot_texture.as_image_copy(),
                    extent,
                );
                encoder.copy_texture_to_texture(
                    scene_depth_texture.as_image_copy(),
                    snapshot_depth.as_image_copy(),
                    extent,
                );
            }
        }

        // Transparent geometry and water are composited into the HDR target
        // after the opaque depth buffer and color have been snapshotted for
        // refraction. Water samples the snapshot rather than the live view
        // (which would be a read/write hazard on the same texture).
        let mut transparent_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("nuts-scene-hdr-transparent-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &hdr_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &scene_depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        transparent_pass.set_bind_group(1, &self.shadow_sampling_bind_group, &[]);

        for draw in &skinned_draws {
            if !draw.transparent {
                continue;
            }
            let pipeline = if draw.double_sided {
                &self.skinned_transparent_double_sided_pipeline
            } else {
                &self.skinned_transparent_pipeline
            };
            transparent_pass.set_pipeline(pipeline);
            transparent_pass.set_bind_group(0, &draw.material_bind_group, &[]);
            transparent_pass.set_bind_group(2, &draw.palette.bind_group, &[]);
            transparent_pass.set_vertex_buffer(0, draw.mesh.vertex_buffer.slice(..));
            transparent_pass.set_vertex_buffer(1, draw.palette.instance_buffer.slice(..));
            transparent_pass
                .set_index_buffer(draw.mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            transparent_pass.draw_indexed(0..draw.index_count, 0, 0..1);
        }

        for draw in &draws {
            if !draw.transparent {
                continue;
            }
            let pipeline = if draw.double_sided {
                &self.transparent_double_sided_pipeline
            } else {
                &self.transparent_pipeline
            };
            transparent_pass.set_pipeline(pipeline);
            transparent_pass.set_bind_group(0, &draw.bind_group, &[]);
            transparent_pass.set_vertex_buffer(0, draw.gpu_mesh.vertex_buffer.slice(..));
            transparent_pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
            transparent_pass.set_index_buffer(
                draw.gpu_mesh.index_buffer.slice(..),
                wgpu::IndexFormat::Uint32,
            );
            transparent_pass.draw_indexed(
                0..draw.gpu_mesh.index_count,
                0,
                draw.instance_start..draw.instance_start + draw.instance_count,
            );
        }

        transparent_pass.set_bind_group(0, &self.default_bind_group, &[]);
        for draw in &particle_draws {
            transparent_pass.set_pipeline(if draw.additive {
                &self.particle_additive_pipeline
            } else {
                &self.particle_alpha_pipeline
            });
            transparent_pass.set_bind_group(0, &draw.bind_group, &[]);
            transparent_pass.set_vertex_buffer(0, draw.buffer.slice(..));
            transparent_pass.draw(0..draw.vertex_count, 0..1);
        }

        if let (false, Some(bind_group)) =
            (waters.is_empty(), self.water_snapshot_bind_group.as_ref())
        {
            transparent_pass.set_pipeline(&self.water_pipeline);
            transparent_pass.set_bind_group(1, bind_group, &[]);
            for water in waters {
                let key = (
                    water.water.subdivisions,
                    u64::from(water.water.size[0].to_bits()),
                    u64::from(water.water.size[1].to_bits()),
                );
                let Some(mesh) = self.water_meshes.get(&key) else {
                    continue;
                };
                let Some((_, entity_bind_group)) =
                    self.water_entity_bind_groups.get(&water.entity_id.0)
                else {
                    continue;
                };
                transparent_pass.set_bind_group(0, entity_bind_group, &[]);
                transparent_pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                transparent_pass
                    .set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                transparent_pass.draw_indexed(0..mesh.index_count, 0, 0..1);
            }
        }
        drop(transparent_pass);

        if bloom_enabled {
            self.render_bloom(queue, encoder);
        }
        self.render_post(encoder, color_view);

        let has_overlay = show_grid
            || selection_buffer.is_some()
            || terrain_wire_buffer.is_some()
            || collider_buffer.is_some()
            || bone_buffer.is_some()
            || emitter_buffer.is_some()
            || light_buffer.is_some()
            || debug_buffer.is_some();
        if has_overlay {
            let mut overlay_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("nuts-scene-overlay-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &scene_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            overlay_pass.set_bind_group(0, &self.default_bind_group, &[]);
            // The overlay line pipelines share the scene pipeline layout, so the
            // shadow sampling group must be bound even though editor helpers do
            // not read it.
            overlay_pass.set_bind_group(1, &self.shadow_sampling_bind_group, &[]);
            if show_grid {
                overlay_pass.set_pipeline(&self.overlay_grid_pipeline);
                overlay_pass.set_vertex_buffer(0, self.grid_vertex_buffer.slice(..));
                overlay_pass.draw(0..self.grid_vertex_count, 0..1);
            }
            if let Some((buffer, vertex_count)) = selection_buffer.as_ref() {
                overlay_pass.set_pipeline(&self.overlay_selection_pipeline);
                overlay_pass.set_vertex_buffer(0, buffer.slice(..));
                overlay_pass.draw(0..*vertex_count, 0..1);
            }
            if let Some((buffer, vertex_count)) = terrain_wire_buffer.as_ref() {
                overlay_pass.set_pipeline(&self.overlay_selection_pipeline);
                overlay_pass.set_vertex_buffer(0, buffer.slice(..));
                overlay_pass.draw(0..*vertex_count, 0..1);
            }
            if let Some((buffer, vertex_count)) = collider_buffer.as_ref() {
                overlay_pass.set_pipeline(&self.overlay_selection_pipeline);
                overlay_pass.set_vertex_buffer(0, buffer.slice(..));
                overlay_pass.draw(0..*vertex_count, 0..1);
            }
            if let Some((buffer, vertex_count)) = bone_buffer.as_ref() {
                overlay_pass.set_pipeline(&self.overlay_selection_pipeline);
                overlay_pass.set_vertex_buffer(0, buffer.slice(..));
                overlay_pass.draw(0..*vertex_count, 0..1);
            }
            if let Some((buffer, vertex_count)) = emitter_buffer.as_ref() {
                overlay_pass.set_pipeline(&self.overlay_selection_pipeline);
                overlay_pass.set_vertex_buffer(0, buffer.slice(..));
                overlay_pass.draw(0..*vertex_count, 0..1);
            }
            if let Some((buffer, vertex_count)) = light_buffer.as_ref() {
                overlay_pass.set_pipeline(&self.overlay_selection_pipeline);
                overlay_pass.set_vertex_buffer(0, buffer.slice(..));
                overlay_pass.draw(0..*vertex_count, 0..1);
            }
            if let Some((buffer, vertex_count)) = debug_buffer.as_ref() {
                overlay_pass.set_pipeline(&self.overlay_selection_pipeline);
                overlay_pass.set_vertex_buffer(0, buffer.slice(..));
                overlay_pass.draw(0..*vertex_count, 0..1);
            }
        }

        if !world_canvases.is_empty() {
            self.render_world_ui(
                device,
                queue,
                encoder,
                color_view,
                &scene_depth_view,
                world_canvases,
            );
        }

        if !ui_elements.is_empty() {
            self.render_ui(
                device,
                queue,
                encoder,
                color_view,
                viewport_size,
                ui_elements,
                ui_selection,
                ui_edit_mode,
            );
        }
    }

    fn render_world_ui(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        canvases: &[WorldUiCanvas],
    ) {
        let mut batches: Vec<UiWorldBatch> = Vec::new();
        for canvas in canvases {
            for element in &canvas.elements {
                if !element.visible || element.is_canvas {
                    continue;
                }
                let rect = element.virtual_rect;
                let matrix = canvas.world_matrix;
                if let Some(image) = element.image.as_ref() {
                    let tint = element
                        .button
                        .as_ref()
                        .map(|button| match element.interaction {
                            UiInteractionState::Highlighted => button.colors.highlighted_color,
                            UiInteractionState::Pressed => button.colors.pressed_color,
                            UiInteractionState::Disabled => button.colors.disabled_color,
                            _ => button.colors.normal_color,
                        });
                    push_ui_world_image(
                        &mut batches,
                        image,
                        rect,
                        matrix,
                        element.rotation_deg,
                        element.scale,
                        tint,
                    );
                }
                if let Some(button) = element.button.as_ref() {
                    let color = match element.interaction {
                        UiInteractionState::Highlighted => button.colors.highlighted_color,
                        UiInteractionState::Pressed => button.colors.pressed_color,
                        UiInteractionState::Disabled => button.colors.disabled_color,
                        _ => button.colors.normal_color,
                    };
                    if element.image.is_none() {
                        push_ui_world_rect(
                            &mut batches,
                            UiTextureKey::Solid,
                            rect,
                            [0.0, 0.0, 1.0, 1.0],
                            color,
                            matrix,
                            element.rotation_deg,
                            element.scale,
                        );
                    }
                    push_ui_world_border(
                        &mut batches,
                        rect,
                        [0.55, 0.65, 0.82, 0.8],
                        1.5,
                        matrix,
                        element.rotation_deg,
                        element.scale,
                    );
                }
                if let Some(slider) = element.slider.as_ref() {
                    push_ui_world_slider(
                        &mut batches,
                        slider,
                        rect,
                        matrix,
                        element.rotation_deg,
                        element.scale,
                    );
                }
                if let Some(toggle) = element.toggle.as_ref() {
                    push_ui_world_toggle(
                        &mut batches,
                        toggle,
                        rect,
                        matrix,
                        element.rotation_deg,
                        element.scale,
                    );
                }
                if let Some(text) = element.text.as_ref() {
                    push_ui_world_text(
                        &mut batches,
                        text,
                        rect,
                        matrix,
                        element.rotation_deg,
                        element.scale,
                    );
                }
            }
            if canvas.show_frame {
                let size = canvas.reference_size;
                push_ui_world_border(
                    &mut batches,
                    UiRect::new(0.0, 0.0, size.x, size.y),
                    [0.95, 0.96, 1.0, 0.9],
                    2.0,
                    canvas.world_matrix,
                    0.0,
                    Vec2::ONE,
                );
            }
        }

        let mut draws = Vec::new();
        for batch in batches {
            if batch.vertices.is_empty() {
                continue;
            }
            let bind_group = self.ui_world_bind_group(device, queue, &batch.key);
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("nuts-ui-world-vertices"),
                contents: bytemuck::cast_slice(&batch.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            draws.push(UiBatchDraw {
                bind_group,
                buffer,
                vertex_count: batch.vertices.len() as u32,
            });
        }
        if draws.is_empty() {
            return;
        }

        let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("nuts-ui-world-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        render_pass.set_pipeline(&self.ui_world_pipeline);
        for draw in &draws {
            render_pass.set_bind_group(0, &draw.bind_group, &[]);
            render_pass.set_vertex_buffer(0, draw.buffer.slice(..));
            render_pass.draw(0..draw.vertex_count, 0..1);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_ui(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        viewport_size: Vec2,
        elements: &[ResolvedUiElement],
        selection: Option<EntityId>,
        edit_mode: bool,
    ) {
        let viewport_size = Vec2::new(viewport_size.x.max(1.0), viewport_size.y.max(1.0));
        let mut batches = Vec::new();
        for element in elements {
            if !element.visible || element.is_canvas {
                continue;
            }
            if let Some(image) = element.image.as_ref() {
                let tint = element
                    .button
                    .as_ref()
                    .map(|button| match element.interaction {
                        UiInteractionState::Highlighted => button.colors.highlighted_color,
                        UiInteractionState::Pressed => button.colors.pressed_color,
                        UiInteractionState::Disabled => button.colors.disabled_color,
                        _ => button.colors.normal_color,
                    });
                push_ui_image(
                    &mut batches,
                    image,
                    element.rect,
                    element.rotation_deg,
                    element.scale,
                    viewport_size,
                    tint,
                );
            }
            if let Some(button) = element.button.as_ref() {
                let color = match element.interaction {
                    UiInteractionState::Highlighted => button.colors.highlighted_color,
                    UiInteractionState::Pressed => button.colors.pressed_color,
                    UiInteractionState::Disabled => button.colors.disabled_color,
                    _ => button.colors.normal_color,
                };
                if element.image.is_none() {
                    push_ui_rect(
                        &mut batches,
                        UiTextureKey::Solid,
                        element.rect,
                        [0.0, 0.0, 1.0, 1.0],
                        color,
                        element.rotation_deg,
                        element.scale,
                        viewport_size,
                    );
                }
                push_ui_border(
                    &mut batches,
                    element.rect,
                    [0.55, 0.65, 0.82, 0.8],
                    1.0,
                    element.rotation_deg,
                    element.scale,
                    viewport_size,
                );
            }
            if let Some(slider) = element.slider.as_ref() {
                push_ui_slider(
                    &mut batches,
                    slider,
                    element.rect,
                    element.rotation_deg,
                    element.scale,
                    viewport_size,
                );
            }
            if let Some(toggle) = element.toggle.as_ref() {
                push_ui_toggle(
                    &mut batches,
                    toggle,
                    element.rect,
                    element.rotation_deg,
                    element.scale,
                    viewport_size,
                );
            }
            if let Some(text) = element.text.as_ref() {
                push_ui_text(
                    &mut batches,
                    text,
                    element.rect,
                    element.rotation_deg,
                    element.scale,
                    viewport_size,
                );
            }
            if edit_mode && selection == Some(element.entity_id) {
                push_ui_border(
                    &mut batches,
                    element.rect,
                    [1.0, 0.12, 0.78, 1.0],
                    2.0,
                    element.rotation_deg,
                    element.scale,
                    viewport_size,
                );
            }
        }
        if edit_mode {
            for element in elements.iter().filter(|element| element.is_canvas) {
                push_ui_border(
                    &mut batches,
                    element.rect,
                    [0.1, 0.85, 1.0, 0.7],
                    1.0,
                    0.0,
                    Vec2::ONE,
                    viewport_size,
                );
            }
            if let Some(selected) = selection {
                if let Some(element) = elements
                    .iter()
                    .find(|element| element.entity_id == selected)
                {
                    push_ui_border(
                        &mut batches,
                        element.rect,
                        [1.0, 0.12, 0.78, 1.0],
                        2.0,
                        element.rotation_deg,
                        element.scale,
                        viewport_size,
                    );
                }
            }
        }

        let mut draws = Vec::new();
        for batch in batches {
            if batch.vertices.is_empty() {
                continue;
            }
            let bind_group = self.ui_bind_group(device, queue, &batch.key);
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("nuts-ui-vertices"),
                contents: bytemuck::cast_slice(&batch.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            draws.push(UiBatchDraw {
                bind_group,
                buffer,
                vertex_count: batch.vertices.len() as u32,
            });
        }
        if draws.is_empty() {
            return;
        }

        let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("nuts-ui-overlay-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        render_pass.set_pipeline(&self.ui_pipeline);
        for draw in &draws {
            render_pass.set_bind_group(0, &draw.bind_group, &[]);
            render_pass.set_vertex_buffer(0, draw.buffer.slice(..));
            render_pass.draw(0..draw.vertex_count, 0..1);
        }
    }

    fn ui_bind_group(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: &UiTextureKey,
    ) -> wgpu::BindGroup {
        if let Some(bind_group) = self.ui_bind_groups.get(key) {
            return bind_group.clone();
        }
        let view = match key {
            UiTextureKey::Solid => self.white_view.clone(),
            UiTextureKey::Font => self.font_view.clone(),
            UiTextureKey::Image(path) => self
                .albedo_view(device, queue, path)
                .unwrap_or_else(|| self.white_view.clone()),
        };
        let bind_group =
            create_ui_bind_group(device, &self.ui_bind_group_layout, &view, &self.sampler);
        self.ui_bind_groups.insert(key.clone(), bind_group.clone());
        bind_group
    }

    fn ui_world_bind_group(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: &UiTextureKey,
    ) -> wgpu::BindGroup {
        if let Some(bind_group) = self.ui_world_bind_groups.get(key) {
            return bind_group.clone();
        }
        let view = match key {
            UiTextureKey::Solid => self.white_view.clone(),
            UiTextureKey::Font => self.font_view.clone(),
            UiTextureKey::Image(path) => self
                .albedo_view(device, queue, path)
                .unwrap_or_else(|| self.white_view.clone()),
        };
        let bind_group = create_ui_world_bind_group(
            device,
            &self.ui_world_bind_group_layout,
            &self.uniform_buffer,
            &view,
            &self.sampler,
        );
        self.ui_world_bind_groups
            .insert(key.clone(), bind_group.clone());
        bind_group
    }

    /// Resolve (and cache) the combined albedo + normal bind group.
    ///
    /// Unknown or unreadable paths fall back to the opaque white albedo or the
    /// flat `[128, 128, 255, 255]` normal texture, respectively. Missing paths
    /// are remembered so files are only reported once.
    fn texture_bind_group(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        albedo_path: Option<&str>,
        normal_path: Option<&str>,
    ) -> wgpu::BindGroup {
        if albedo_path.is_none() && normal_path.is_none() {
            return self.default_bind_group.clone();
        }

        let key = (
            albedo_path.map(str::to_owned),
            normal_path.map(str::to_owned),
        );
        if let Some(bind_group) = self.bind_groups.get(&key) {
            return bind_group.clone();
        }

        let albedo_view = albedo_path.and_then(|path| self.albedo_view(device, queue, path));
        let normal_view = normal_path.and_then(|path| self.normal_view(device, queue, path));
        let bind_group = create_bind_group(
            device,
            &self.bind_group_layout,
            &self.uniform_buffer,
            albedo_view.as_ref().unwrap_or(&self.white_view),
            &self.sampler,
            normal_view.as_ref().unwrap_or(&self.flat_normal_view),
            &self.sampler,
        );
        self.bind_groups.insert(key, bind_group.clone());
        bind_group
    }

    fn albedo_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        path: &str,
    ) -> Option<wgpu::TextureView> {
        if let Some(entry) = self.textures.get(path) {
            return Some(entry.view.clone());
        }
        if self.missing_textures.contains(path) {
            return None;
        }

        match self.load_texture(device, queue, path, ALBEDO_TEXTURE_FORMAT) {
            Ok(entry) => {
                log::info!("Uploaded texture {path} ({}x{})", entry.width, entry.height);
                let view = entry.view.clone();
                self.textures.insert(path.to_owned(), entry);
                Some(view)
            }
            Err(error) => {
                log::warn!("Falling back to the white texture for {path}: {error}");
                self.missing_textures.insert(path.to_owned());
                None
            }
        }
    }

    fn normal_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        path: &str,
    ) -> Option<wgpu::TextureView> {
        if let Some(entry) = self.normal_textures.get(path) {
            return Some(entry.view.clone());
        }
        if self.missing_normal_textures.contains(path) {
            return None;
        }

        match self.load_texture(device, queue, path, NORMAL_TEXTURE_FORMAT) {
            Ok(entry) => {
                log::info!(
                    "Uploaded normal map {path} ({}x{}) as Rgba8Unorm",
                    entry.width,
                    entry.height
                );
                let view = entry.view.clone();
                self.normal_textures.insert(path.to_owned(), entry);
                Some(view)
            }
            Err(error) => {
                log::warn!("Falling back to the flat normal map for {path}: {error}");
                self.missing_normal_textures.insert(path.to_owned());
                None
            }
        }
    }

    fn load_texture(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        path: &str,
        format: wgpu::TextureFormat,
    ) -> Result<TextureEntry, String> {
        let (pixels, width, height) =
            load_rgba(path).ok_or_else(|| format!("cannot read {}", Path::new(path).display()))?;

        let mip_levels = mip_level_count(width, height);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(path),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let mut mip_width = width;
        let mut mip_height = height;
        let mut mip_pixels = pixels;
        for level in 0..mip_levels {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: level,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &mip_pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * mip_width),
                    rows_per_image: Some(mip_height),
                },
                wgpu::Extent3d {
                    width: mip_width,
                    height: mip_height,
                    depth_or_array_layers: 1,
                },
            );
            if level + 1 < mip_levels {
                let (next_width, next_height, next_pixels) =
                    downsample_rgba(&mip_pixels, mip_width, mip_height);
                mip_width = next_width;
                mip_height = next_height;
                mip_pixels = next_pixels;
            }
        }

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Ok(TextureEntry {
            _texture: texture,
            view,
            width,
            height,
        })
    }
}

/// One billboard particle draw.
struct ParticleBatchDraw {
    additive: bool,
    bind_group: wgpu::BindGroup,
    buffer: wgpu::Buffer,
    vertex_count: u32,
}

/// CPU-side triangle batch used by the legacy geometry tests.
#[cfg(test)]
struct TriangleBatch {
    texture_key: Option<String>,
    normal_map_key: Option<String>,
    vertices: Vec<Vertex>,
}

#[cfg(test)]
impl TriangleBatch {
    fn new(texture_key: Option<String>, normal_map_key: Option<String>) -> Self {
        Self {
            texture_key,
            normal_map_key,
            vertices: Vec::new(),
        }
    }
}

/// Decode `path` into tightly packed RGBA8 pixels.
fn load_rgba(path: &str) -> Option<(Vec<u8>, u32, u32)> {
    let reader = image::ImageReader::open(path).ok()?;
    let image = reader.decode().ok()?;
    let rgba = image.to_rgba8();
    let (width, height) = (rgba.width(), rgba.height());
    if width == 0 || height == 0 {
        return None;
    }
    Some((rgba.into_raw(), width, height))
}

fn mip_level_count(width: u32, height: u32) -> u32 {
    let max_dimension = width.max(height).max(1);
    32 - max_dimension.leading_zeros()
}

fn downsample_rgba(pixels: &[u8], width: u32, height: u32) -> (u32, u32, Vec<u8>) {
    let next_width = (width / 2).max(1);
    let next_height = (height / 2).max(1);
    let mut output = vec![0u8; next_width as usize * next_height as usize * 4];
    for y in 0..next_height {
        for x in 0..next_width {
            let mut accum = [0u32; 4];
            let mut samples = 0u32;
            for dy in 0..2 {
                for dx in 0..2 {
                    let sample_x = (x * 2 + dx).min(width.saturating_sub(1));
                    let sample_y = (y * 2 + dy).min(height.saturating_sub(1));
                    let index = ((sample_y * width + sample_x) * 4) as usize;
                    if index + 3 < pixels.len() {
                        for channel in 0..4 {
                            accum[channel] += u32::from(pixels[index + channel]);
                        }
                        samples += 1;
                    }
                }
            }
            let target = ((y * next_width + x) * 4) as usize;
            for channel in 0..4 {
                output[target + channel] = (accum[channel] / samples.max(1)) as u8;
            }
        }
    }
    (next_width, next_height, output)
}

fn create_texture_view(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    pixels: &[u8],
) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    queue.write_texture(
        texture.as_image_copy(),
        pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * width),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );

    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

fn create_ui_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    texture_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("nuts-ui-bind-group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(texture_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

fn create_fullscreen_effect_pipeline(
    device: &wgpu::Device,
    pipeline_layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    color_format: wgpu::TextureFormat,
    label: &str,
    vertex_entry: &str,
    fragment_entry: &str,
) -> wgpu::RenderPipeline {
    let targets = [Some(wgpu::ColorTargetState {
        format: color_format,
        blend: Some(wgpu::BlendState::REPLACE),
        write_mask: wgpu::ColorWrites::ALL,
    })];
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(vertex_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fragment_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn create_upsample_pipeline(
    device: &wgpu::Device,
    pipeline_layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    color_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let additive = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    };
    let targets = [Some(wgpu::ColorTargetState {
        format: color_format,
        blend: Some(wgpu::BlendState {
            color: additive,
            alpha: additive,
        }),
        write_mask: wgpu::ColorWrites::ALL,
    })];
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("nuts-bloom-upsample-pipeline"),
        layout: Some(pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_bloom"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_upsample"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn create_water_pipeline(
    device: &wgpu::Device,
    pipeline_layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    const ATTRIBUTES: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x3,
        3 => Float32x2,
    ];
    let vertex_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<GpuMeshVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRIBUTES,
    };
    let targets = [Some(wgpu::ColorTargetState {
        format: color_format,
        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
        write_mask: wgpu::ColorWrites::ALL,
    })];
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("nuts-water-pipeline"),
        layout: Some(pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_water"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(vertex_layout)],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: depth_format,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_water"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn build_water_mesh(device: &wgpu::Device, subdivisions: u32, size_x: f32, size_z: f32) -> GpuMesh {
    let subdivisions = subdivisions.clamp(2, 128);
    let size_x = size_x.max(0.5);
    let size_z = size_z.max(0.5);
    let row_stride = subdivisions + 1;
    let mut vertices = Vec::with_capacity((row_stride * row_stride) as usize);
    for row in 0..=subdivisions {
        let v = row as f32 / subdivisions as f32;
        let z = -size_z * 0.5 + v * size_z;
        for column in 0..=subdivisions {
            let u = column as f32 / subdivisions as f32;
            let x = -size_x * 0.5 + u * size_x;
            vertices.push(GpuMeshVertex {
                position: [x, 0.0, z],
                normal: [0.0, 1.0, 0.0],
                tangent: [1.0, 0.0, 0.0],
                uv: [u, v],
            });
        }
    }
    let mut indices = Vec::with_capacity((subdivisions * subdivisions * 6) as usize);
    for row in 0..subdivisions {
        for column in 0..subdivisions {
            let a = row * row_stride + column;
            let b = a + 1;
            let d = (row + 1) * row_stride + column;
            let c = d + 1;
            // Counter-clockwise from above so normals face up.
            indices.extend_from_slice(&[a, c, b, a, d, c]);
        }
    }
    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("nuts-water-vertices"),
        contents: bytemuck::cast_slice(&vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("nuts-water-indices"),
        contents: bytemuck::cast_slice(&indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    let half_x = size_x * 0.5;
    let half_z = size_z * 0.5;
    GpuMesh {
        vertex_buffer,
        index_buffer,
        index_count: indices.len() as u32,
        aabb_min: Vec3::new(-half_x, -1.0, -half_z),
        aabb_max: Vec3::new(half_x, 1.0, half_z),
        bounding_radius: (half_x * half_x + half_z * half_z).sqrt(),
    }
}

fn create_shadow_target(
    device: &wgpu::Device,
    resolution: u32,
) -> (
    wgpu::Texture,
    wgpu::TextureView,
    [wgpu::TextureView; MAX_SHADOW_CASCADES],
) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("nuts-cascaded-shadow-map"),
        size: wgpu::Extent3d {
            width: resolution,
            height: resolution,
            depth_or_array_layers: MAX_SHADOW_CASCADES as u32,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let array_view = texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("nuts-shadow-array-view"),
        format: Some(wgpu::TextureFormat::Depth32Float),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        usage: Some(wgpu::TextureUsages::TEXTURE_BINDING),
        aspect: wgpu::TextureAspect::DepthOnly,
        base_mip_level: 0,
        mip_level_count: Some(1),
        base_array_layer: 0,
        array_layer_count: Some(MAX_SHADOW_CASCADES as u32),
        ..Default::default()
    });
    let cascade_views = std::array::from_fn(|layer| {
        texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("nuts-shadow-cascade-view"),
            format: Some(wgpu::TextureFormat::Depth32Float),
            dimension: Some(wgpu::TextureViewDimension::D2),
            usage: Some(wgpu::TextureUsages::RENDER_ATTACHMENT),
            aspect: wgpu::TextureAspect::DepthOnly,
            base_mip_level: 0,
            mip_level_count: Some(1),
            base_array_layer: layer as u32,
            array_layer_count: Some(1),
            ..Default::default()
        })
    });
    (texture, array_view, cascade_views)
}

fn create_terrain_shadow_pipeline(
    device: &wgpu::Device,
    pipeline_layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    depth_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    const MESH_ATTRIBUTES: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x3];
    const INSTANCE_ATTRIBUTES: [wgpu::VertexAttribute; 9] = wgpu::vertex_attr_array![
        4 => Float32x4,
        5 => Float32x4,
        6 => Float32x4,
        7 => Float32x4,
        8 => Float32x4,
        9 => Float32x4,
        10 => Float32x4,
        11 => Float32x4,
        12 => Float32x4
    ];
    let mesh_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<GpuTerrainVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &MESH_ATTRIBUTES,
    };
    let instance_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<GpuInstance>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &INSTANCE_ATTRIBUTES,
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("nuts-terrain-shadow-pipeline"),
        layout: Some(pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_shadow"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(mesh_layout), Some(instance_layout)],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: depth_format,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState {
                constant: 2,
                slope_scale: 2.0,
                clamp: 0.0,
            },
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: None,
        multiview_mask: None,
        cache: None,
    })
}

fn create_terrain_pipeline(
    device: &wgpu::Device,
    pipeline_layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    const MESH_ATTRIBUTES: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x3,
        3 => Float32x2,
        15 => Float32x4
    ];
    const INSTANCE_ATTRIBUTES: [wgpu::VertexAttribute; 9] = wgpu::vertex_attr_array![
        4 => Float32x4,
        5 => Float32x4,
        6 => Float32x4,
        7 => Float32x4,
        8 => Float32x4,
        9 => Float32x4,
        10 => Float32x4,
        11 => Float32x4,
        12 => Float32x4
    ];
    let mesh_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<GpuTerrainVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &MESH_ATTRIBUTES,
    };
    let instance_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<GpuInstance>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &INSTANCE_ATTRIBUTES,
    };
    create_pipeline_common(
        device,
        pipeline_layout,
        shader,
        color_format,
        depth_format,
        "nuts-terrain-pipeline",
        wgpu::PrimitiveTopology::TriangleList,
        true,
        wgpu::CompareFunction::Less,
        wgpu::BlendState::REPLACE,
        Some(wgpu::Face::Back),
        "vs_terrain",
        "fs_terrain",
        &[Some(mesh_layout), Some(instance_layout)],
    )
}

fn create_shadow_pipeline(
    device: &wgpu::Device,
    pipeline_layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    depth_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    const MESH_ATTRIBUTES: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x3,
        3 => Float32x2
    ];
    const INSTANCE_ATTRIBUTES: [wgpu::VertexAttribute; 9] = wgpu::vertex_attr_array![
        4 => Float32x4,
        5 => Float32x4,
        6 => Float32x4,
        7 => Float32x4,
        8 => Float32x4,
        9 => Float32x4,
        10 => Float32x4,
        11 => Float32x4,
        12 => Float32x4
    ];
    let mesh_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<GpuMeshVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &MESH_ATTRIBUTES,
    };
    let instance_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<GpuInstance>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &INSTANCE_ATTRIBUTES,
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("nuts-shadow-pipeline"),
        layout: Some(pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_shadow"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(mesh_layout), Some(instance_layout)],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: depth_format,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState {
                constant: 2,
                slope_scale: 2.0,
                clamp: 0.0,
            },
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: None,
        multiview_mask: None,
        cache: None,
    })
}

fn create_post_pipeline(
    device: &wgpu::Device,
    pipeline_layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    color_format: wgpu::TextureFormat,
    label: &str,
) -> wgpu::RenderPipeline {
    let targets = [Some(wgpu::ColorTargetState {
        format: color_format,
        blend: Some(wgpu::BlendState::REPLACE),
        write_mask: wgpu::ColorWrites::ALL,
    })];
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_post"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_post"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn create_ui_world_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    texture_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("nuts-ui-world-bind-group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(texture_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

fn create_ui_world_pipeline(
    device: &wgpu::Device,
    pipeline_layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    label: &str,
) -> wgpu::RenderPipeline {
    const ATTRIBUTES: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x2,
        2 => Float32x4
    ];
    let layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<UiWorldVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRIBUTES,
    };
    let targets = [Some(wgpu::ColorTargetState {
        format: color_format,
        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
        write_mask: wgpu::ColorWrites::ALL,
    })];
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_ui_world"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(layout)],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: depth_format,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_ui_world"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn create_ui_pipeline(
    device: &wgpu::Device,
    pipeline_layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    color_format: wgpu::TextureFormat,
    label: &str,
) -> wgpu::RenderPipeline {
    const ATTRIBUTES: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![
        0 => Float32x2,
        1 => Float32x2,
        2 => Float32x4
    ];
    let layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<UiVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRIBUTES,
    };
    let targets = [Some(wgpu::ColorTargetState {
        format: color_format,
        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
        write_mask: wgpu::ColorWrites::ALL,
    })];
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_ui"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(layout)],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_ui"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn create_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    albedo_view: &wgpu::TextureView,
    albedo_sampler: &wgpu::Sampler,
    normal_view: &wgpu::TextureView,
    normal_sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("nuts-scene-bind-group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(albedo_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(albedo_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(normal_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(normal_sampler),
            },
        ],
    })
}

fn create_vertex_buffer(
    device: &wgpu::Device,
    label: &str,
    vertices: &[Vertex],
) -> (wgpu::Buffer, u32) {
    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    (buffer, vertices.len() as u32)
}

fn create_instance_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("nuts-scene-instance-buffer"),
        size: (capacity.max(1) * std::mem::size_of::<GpuInstance>()) as wgpu::BufferAddress,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_gpu_mesh(
    device: &wgpu::Device,
    label: &str,
    vertices: &[GpuMeshVertex],
    indices: &[u32],
) -> GpuMesh {
    let mut aabb_min = Vec3::splat(f32::INFINITY);
    let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
    for vertex in vertices {
        let position = Vec3::from(vertex.position);
        aabb_min = aabb_min.min(position);
        aabb_max = aabb_max.max(position);
    }
    if vertices.is_empty() {
        aabb_min = Vec3::ZERO;
        aabb_max = Vec3::ZERO;
    }
    let bounding_radius = (aabb_max - aabb_min).length() * 0.5;
    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    GpuMesh {
        vertex_buffer,
        index_buffer,
        index_count: indices.len() as u32,
        aabb_min,
        aabb_max,
        bounding_radius,
    }
}

fn create_primitive_gpu_meshes(device: &wgpu::Device) -> [Arc<GpuMesh>; 3] {
    let cube: Vec<GpuMeshVertex> = CUBE_VERTICES
        .iter()
        .map(|vertex| GpuMeshVertex {
            position: vertex.position,
            normal: vertex.normal,
            tangent: vertex.tangent,
            uv: vertex.uv,
        })
        .collect();
    let plane: Vec<GpuMeshVertex> = PLANE_VERTICES
        .iter()
        .map(|vertex| GpuMeshVertex {
            position: vertex.position,
            normal: vertex.normal,
            tangent: vertex.tangent,
            uv: vertex.uv,
        })
        .collect();
    let sprite: Vec<GpuMeshVertex> = SPRITE_VERTICES
        .iter()
        .map(|vertex| GpuMeshVertex {
            position: vertex.position,
            normal: vertex.normal,
            tangent: vertex.tangent,
            uv: vertex.uv,
        })
        .collect();
    [
        Arc::new(create_gpu_mesh(
            device,
            "nuts-gpu-cube",
            &cube,
            &(0..cube.len() as u32).collect::<Vec<_>>(),
        )),
        Arc::new(create_gpu_mesh(
            device,
            "nuts-gpu-plane",
            &plane,
            &(0..plane.len() as u32).collect::<Vec<_>>(),
        )),
        Arc::new(create_gpu_mesh(
            device,
            "nuts-gpu-sprite-quad",
            &sprite,
            &(0..sprite.len() as u32).collect::<Vec<_>>(),
        )),
    ]
}

fn create_gpu_skinned_mesh(
    device: &wgpu::Device,
    path: &str,
    asset: &CharacterAsset,
) -> GpuSkinnedMesh {
    let vertices: Vec<GpuSkinnedVertex> = asset
        .mesh
        .vertices
        .iter()
        .map(|vertex| {
            let tangent = vertex
                .tangent
                .try_normalize()
                .unwrap_or_else(|| fallback_tangent(vertex.normal));
            GpuSkinnedVertex {
                position: vertex.position.to_array(),
                normal: vertex.normal.to_array(),
                tangent: tangent.to_array(),
                uv: vertex.uv.to_array(),
                joint_indices: [
                    vertex.joint_indices[0] as u32,
                    vertex.joint_indices[1] as u32,
                    vertex.joint_indices[2] as u32,
                    vertex.joint_indices[3] as u32,
                ],
                joint_weights: vertex.joint_weights,
            }
        })
        .collect();
    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(&format!("nuts-gpu-skinned-vertices-{path}")),
        contents: bytemuck::cast_slice(&vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(&format!("nuts-gpu-skinned-indices-{path}")),
        contents: bytemuck::cast_slice(&asset.mesh.indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    let aabb_min = asset.mesh.aabb_min;
    let aabb_max = asset.mesh.aabb_max;
    GpuSkinnedMesh {
        vertex_buffer,
        index_buffer,
        index_count: asset.mesh.indices.len() as u32,
        aabb_min,
        aabb_max,
        bounding_radius: (aabb_max - aabb_min).length() * 0.5,
    }
}

fn create_gpu_mesh_from_obj(device: &wgpu::Device, path: &str, mesh: &MeshAsset) -> GpuMesh {
    let vertices: Vec<GpuMeshVertex> = mesh
        .vertices
        .iter()
        .map(|vertex| {
            let tangent = vertex
                .tangent
                .try_normalize()
                .unwrap_or_else(|| fallback_tangent(vertex.normal));
            GpuMeshVertex {
                position: vertex.position.to_array(),
                normal: vertex.normal.to_array(),
                tangent: tangent.to_array(),
                uv: vertex.uv.to_array(),
            }
        })
        .collect();
    create_gpu_mesh(
        device,
        &format!("nuts-gpu-obj-{}", Path::new(path).display()),
        &vertices,
        &mesh.indices,
    )
}

fn instance_from_item(item: &RenderItem) -> GpuInstance {
    let columns = item.world_matrix.to_cols_array_2d();
    GpuInstance {
        model_col0: columns[0],
        model_col1: columns[1],
        model_col2: columns[2],
        model_col3: columns[3],
        base_color: item.color,
        material_params: [
            if item.unlit { 1.0 } else { 0.0 },
            item.metallic.clamp(0.0, 1.0),
            item.smoothness.clamp(0.0, 1.0),
            item.normal_strength.clamp(0.0, 3.0),
        ],
        extra_params: [
            item.reflectance.clamp(0.0, 1.0),
            item.alpha_cutoff.clamp(0.0, 1.0),
            1.0,
            0.0,
        ],
        emission: [item.emission[0], item.emission[1], item.emission[2], 0.0],
        uv_rect: item.uv_rect,
    }
}

fn ui_batch_for<'a>(batches: &'a mut Vec<UiBatch>, key: &UiTextureKey) -> &'a mut UiBatch {
    if batches.last().is_some_and(|batch| &batch.key == key) {
        return batches.last_mut().expect("last batch exists");
    }
    batches.push(UiBatch {
        key: key.clone(),
        vertices: Vec::new(),
    });
    batches.last_mut().expect("batch was just pushed")
}

fn ui_ndc(point: Vec2, viewport_size: Vec2) -> [f32; 2] {
    [
        point.x / viewport_size.x * 2.0 - 1.0,
        1.0 - point.y / viewport_size.y * 2.0,
    ]
}

#[allow(clippy::too_many_arguments)]
fn push_ui_rect(
    batches: &mut Vec<UiBatch>,
    key: UiTextureKey,
    rect: UiRect,
    uv: [f32; 4],
    color: [f32; 4],
    rotation_deg: f32,
    scale: Vec2,
    viewport_size: Vec2,
) {
    let center = rect.center();
    let rotation = rotation_deg.to_radians();
    let (sin, cos) = rotation.sin_cos();
    let transform = |point: Vec2| {
        let local = (point - center) * scale;
        let rotated = Vec2::new(local.x * cos - local.y * sin, local.x * sin + local.y * cos);
        ui_ndc(center + rotated, viewport_size)
    };
    let corners = [
        transform(Vec2::new(rect.x, rect.y)),
        transform(Vec2::new(rect.right(), rect.y)),
        transform(Vec2::new(rect.right(), rect.bottom())),
        transform(Vec2::new(rect.x, rect.bottom())),
    ];
    let uvs = [
        [uv[0], uv[1]],
        [uv[2], uv[1]],
        [uv[2], uv[3]],
        [uv[0], uv[3]],
    ];
    let batch = ui_batch_for(batches, &key);
    for index in [0usize, 1, 2, 0, 2, 3] {
        batch.vertices.push(UiVertex {
            position: corners[index],
            uv: uvs[index],
            color,
        });
    }
}

fn push_ui_border(
    batches: &mut Vec<UiBatch>,
    rect: UiRect,
    color: [f32; 4],
    thickness: f32,
    rotation_deg: f32,
    scale: Vec2,
    viewport_size: Vec2,
) {
    let thickness = thickness.max(0.5);
    let edges = [
        UiRect::new(rect.x, rect.y, rect.width, thickness),
        UiRect::new(rect.x, rect.bottom() - thickness, rect.width, thickness),
        UiRect::new(rect.x, rect.y, thickness, rect.height),
        UiRect::new(rect.right() - thickness, rect.y, thickness, rect.height),
    ];
    for edge in edges {
        push_ui_rect(
            batches,
            UiTextureKey::Solid,
            edge,
            [0.0, 0.0, 1.0, 1.0],
            color,
            rotation_deg,
            scale,
            viewport_size,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn push_ui_image(
    batches: &mut Vec<UiBatch>,
    image: &UiImage,
    rect: UiRect,
    rotation_deg: f32,
    scale: Vec2,
    viewport_size: Vec2,
    tint: Option<[f32; 4]>,
) {
    let key = image
        .texture_path
        .as_ref()
        .map(|path| UiTextureKey::Image(path.clone()))
        .unwrap_or(UiTextureKey::Solid);
    let mut color = image.color;
    if let Some(tint) = tint {
        for channel in 0..4 {
            color[channel] *= tint[channel];
        }
    }
    let mut uv = [0.0, 0.0, 1.0, 1.0];
    match image.image_type {
        UiImageType::Filled {
            fill_method,
            fill_amount,
        } => {
            let amount = fill_amount.clamp(0.0, 1.0);
            match fill_method {
                nuts_core::UiFillMethod::Horizontal => uv[2] = uv[0] + (uv[2] - uv[0]) * amount,
                nuts_core::UiFillMethod::Vertical => uv[3] = uv[1] + (uv[3] - uv[1]) * amount,
            }
        }
        _ => {}
    }
    push_ui_rect(
        batches,
        key,
        rect,
        uv,
        color,
        rotation_deg,
        scale,
        viewport_size,
    );
    if image.border_thickness > 0.0 && image.border_color[3] > 0.0 {
        push_ui_border(
            batches,
            rect,
            image.border_color,
            image.border_thickness,
            rotation_deg,
            scale,
            viewport_size,
        );
    }
}

fn push_ui_slider(
    batches: &mut Vec<UiBatch>,
    slider: &UiSlider,
    rect: UiRect,
    rotation_deg: f32,
    scale: Vec2,
    viewport_size: Vec2,
) {
    let track_height = (rect.height * 0.28).clamp(4.0, 18.0);
    let track = UiRect::new(
        rect.x,
        rect.center().y - track_height * 0.5,
        rect.width,
        track_height,
    );
    push_ui_rect(
        batches,
        UiTextureKey::Solid,
        track,
        [0.0, 0.0, 1.0, 1.0],
        slider.background_color,
        rotation_deg,
        scale,
        viewport_size,
    );
    let min = slider.min_value.min(slider.max_value);
    let max = slider.min_value.max(slider.max_value);
    let ratio = if (max - min).abs() > 1.0e-6 {
        ((slider.value - min) / (max - min)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let fill = match slider.direction {
        nuts_core::SliderDirection::LeftToRight => {
            UiRect::new(track.x, track.y, track.width * ratio, track.height)
        }
        nuts_core::SliderDirection::RightToLeft => UiRect::new(
            track.right() - track.width * ratio,
            track.y,
            track.width * ratio,
            track.height,
        ),
        nuts_core::SliderDirection::BottomToTop => UiRect::new(
            track.x,
            track.bottom() - track.height * ratio,
            track.width,
            track.height * ratio,
        ),
        nuts_core::SliderDirection::TopToBottom => {
            UiRect::new(track.x, track.y, track.width, track.height * ratio)
        }
    };
    push_ui_rect(
        batches,
        UiTextureKey::Solid,
        fill,
        [0.0, 0.0, 1.0, 1.0],
        slider.fill_color,
        rotation_deg,
        scale,
        viewport_size,
    );
    let handle_size = rect.height.max(14.0);
    let handle_center = match slider.direction {
        nuts_core::SliderDirection::LeftToRight => {
            Vec2::new(track.x + track.width * ratio, track.center().y)
        }
        nuts_core::SliderDirection::RightToLeft => {
            Vec2::new(track.right() - track.width * ratio, track.center().y)
        }
        nuts_core::SliderDirection::BottomToTop => {
            Vec2::new(track.center().x, track.bottom() - track.height * ratio)
        }
        nuts_core::SliderDirection::TopToBottom => {
            Vec2::new(track.center().x, track.y + track.height * ratio)
        }
    };
    push_ui_rect(
        batches,
        UiTextureKey::Solid,
        UiRect::new(
            handle_center.x - handle_size * 0.5,
            handle_center.y - handle_size * 0.5,
            handle_size,
            handle_size,
        ),
        [0.0, 0.0, 1.0, 1.0],
        slider.handle_color,
        rotation_deg,
        scale,
        viewport_size,
    );
}

fn push_ui_toggle(
    batches: &mut Vec<UiBatch>,
    toggle: &UiToggle,
    rect: UiRect,
    rotation_deg: f32,
    scale: Vec2,
    viewport_size: Vec2,
) {
    let box_size = rect.height.min(28.0).max(12.0);
    let box_rect = UiRect::new(rect.x, rect.center().y - box_size * 0.5, box_size, box_size);
    push_ui_rect(
        batches,
        UiTextureKey::Solid,
        box_rect,
        [0.0, 0.0, 1.0, 1.0],
        toggle.box_color,
        rotation_deg,
        scale,
        viewport_size,
    );
    push_ui_border(
        batches,
        box_rect,
        [0.55, 0.62, 0.76, 1.0],
        1.0,
        rotation_deg,
        scale,
        viewport_size,
    );
    if toggle.is_on {
        let inset = (box_size * 0.22).max(2.0);
        push_ui_rect(
            batches,
            UiTextureKey::Solid,
            UiRect::new(
                box_rect.x + inset,
                box_rect.y + inset,
                box_rect.width - inset * 2.0,
                box_rect.height - inset * 2.0,
            ),
            [0.0, 0.0, 1.0, 1.0],
            toggle.checkmark_color,
            rotation_deg,
            scale,
            viewport_size,
        );
    }
    let label = UiText {
        text: toggle.label.clone(),
        font_size: toggle.font_size,
        color: toggle.text_color,
        alignment: TextAlignment::MiddleLeft,
        wrap: false,
        drop_shadow: false,
        ..UiText::default()
    };
    push_ui_text(
        batches,
        &label,
        UiRect::new(
            box_rect.right() + 8.0,
            rect.y,
            (rect.right() - box_rect.right() - 8.0).max(0.0),
            rect.height,
        ),
        rotation_deg,
        scale,
        viewport_size,
    );
}

fn push_ui_text(
    batches: &mut Vec<UiBatch>,
    text: &UiText,
    rect: UiRect,
    rotation_deg: f32,
    scale: Vec2,
    viewport_size: Vec2,
) {
    let font_size = text.font_size.clamp(6.0, 120.0);
    let glyph_scale = font_size / 12.0;
    let (cell_width, cell_height) = UiFontAtlas::cell_size();
    let advance = cell_width * glyph_scale * 0.9;
    let line_height = cell_height * glyph_scale * 1.12;
    let lines = layout_ui_text_lines(&text.text, rect.width, advance, text.wrap);
    if lines.is_empty() {
        return;
    }
    let total_height = line_height * lines.len() as f32;
    let start_y = rect.y
        + match text.alignment.vertical() {
            0 => 0.0,
            1 => (rect.height - total_height).max(0.0) * 0.5,
            _ => (rect.height - total_height).max(0.0),
        };
    for (line_index, line) in lines.iter().enumerate() {
        let line_width = line.chars().count() as f32 * advance;
        let start_x = rect.x
            + match text.alignment.horizontal() {
                0 => 0.0,
                1 => (rect.width - line_width).max(0.0) * 0.5,
                _ => (rect.width - line_width).max(0.0),
            };
        let y = start_y + line_index as f32 * line_height;
        if text.drop_shadow {
            push_ui_text_line(
                batches,
                line,
                Vec2::new(start_x + 1.0, y + 1.0),
                glyph_scale,
                advance,
                cell_width,
                cell_height,
                [0.0, 0.0, 0.0, 0.55 * text.color[3]],
                text.bold,
                rotation_deg,
                scale,
                viewport_size,
            );
        }
        push_ui_text_line(
            batches,
            line,
            Vec2::new(start_x, y),
            glyph_scale,
            advance,
            cell_width,
            cell_height,
            text.color,
            text.bold,
            rotation_deg,
            scale,
            viewport_size,
        );
        if text.bold {
            push_ui_text_line(
                batches,
                line,
                Vec2::new(start_x + 1.0, y),
                glyph_scale,
                advance,
                cell_width,
                cell_height,
                text.color,
                false,
                rotation_deg,
                scale,
                viewport_size,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_ui_text_line(
    batches: &mut Vec<UiBatch>,
    line: &str,
    origin: Vec2,
    glyph_scale: f32,
    advance: f32,
    cell_width: f32,
    cell_height: f32,
    color: [f32; 4],
    _bold: bool,
    rotation_deg: f32,
    scale: Vec2,
    viewport_size: Vec2,
) {
    let mut pen_x = origin.x;
    for character in line.chars() {
        if character == ' ' {
            pen_x += advance;
            continue;
        }
        let uv = UiFontAtlas::glyph_uv(character);
        push_ui_rect(
            batches,
            UiTextureKey::Font,
            UiRect::new(
                pen_x,
                origin.y,
                cell_width * glyph_scale,
                cell_height * glyph_scale,
            ),
            uv,
            color,
            rotation_deg,
            scale,
            viewport_size,
        );
        pen_x += advance;
    }
}

fn layout_ui_text_lines(text: &str, max_width: f32, advance: f32, wrap: bool) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    let mut lines = Vec::new();
    for paragraph in text.split('\n') {
        if !wrap || max_width <= advance {
            lines.push(paragraph.to_owned());
            continue;
        }
        let mut current = String::new();
        let mut current_width = 0.0;
        for word in paragraph.split_inclusive(' ') {
            let word_width = word.chars().count() as f32 * advance;
            if current_width > 0.0 && current_width + word_width > max_width {
                lines.push(current.trim_end().to_owned());
                current.clear();
                current_width = 0.0;
            }
            if word_width > max_width {
                for character in word.chars() {
                    if current_width + advance > max_width && !current.is_empty() {
                        lines.push(current.trim_end().to_owned());
                        current.clear();
                        current_width = 0.0;
                    }
                    current.push(character);
                    current_width += advance;
                }
            } else {
                current.push_str(word);
                current_width += word_width;
            }
        }
        if !current.is_empty() {
            lines.push(current.trim_end().to_owned());
        }
        if paragraph.is_empty() {
            lines.push(String::new());
        }
    }
    lines
}

fn ui_world_batch_for<'a>(
    batches: &'a mut Vec<UiWorldBatch>,
    key: &UiTextureKey,
) -> &'a mut UiWorldBatch {
    if batches.last().is_some_and(|batch| &batch.key == key) {
        return batches.last_mut().expect("last batch exists");
    }
    batches.push(UiWorldBatch {
        key: key.clone(),
        vertices: Vec::new(),
    });
    batches.last_mut().expect("batch was just pushed")
}

#[allow(clippy::too_many_arguments)]
fn push_ui_world_rect(
    batches: &mut Vec<UiWorldBatch>,
    key: UiTextureKey,
    rect: UiRect,
    uv: [f32; 4],
    color: [f32; 4],
    world_matrix: Mat4,
    rotation_deg: f32,
    scale: Vec2,
) {
    let center = rect.center();
    let rotation = rotation_deg.to_radians();
    let (sin, cos) = rotation.sin_cos();
    let transform = |point: Vec2| {
        let local = (point - center) * scale;
        let rotated = Vec2::new(local.x * cos - local.y * sin, local.x * sin + local.y * cos);
        let ui = center + rotated;
        world_matrix.transform_point3(Vec3::new(ui.x, ui.y, 0.0))
    };
    let corners = [
        transform(Vec2::new(rect.x, rect.y)),
        transform(Vec2::new(rect.right(), rect.y)),
        transform(Vec2::new(rect.right(), rect.bottom())),
        transform(Vec2::new(rect.x, rect.bottom())),
    ];
    let uvs = [
        [uv[0], uv[1]],
        [uv[2], uv[1]],
        [uv[2], uv[3]],
        [uv[0], uv[3]],
    ];
    let batch = ui_world_batch_for(batches, &key);
    for index in [0usize, 1, 2, 0, 2, 3] {
        batch.vertices.push(UiWorldVertex {
            position: corners[index].to_array(),
            uv: uvs[index],
            color,
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn push_ui_world_border(
    batches: &mut Vec<UiWorldBatch>,
    rect: UiRect,
    color: [f32; 4],
    thickness: f32,
    world_matrix: Mat4,
    rotation_deg: f32,
    scale: Vec2,
) {
    let thickness = thickness.max(0.5);
    for edge in [
        UiRect::new(rect.x, rect.y, rect.width, thickness),
        UiRect::new(rect.x, rect.bottom() - thickness, rect.width, thickness),
        UiRect::new(rect.x, rect.y, thickness, rect.height),
        UiRect::new(rect.right() - thickness, rect.y, thickness, rect.height),
    ] {
        push_ui_world_rect(
            batches,
            UiTextureKey::Solid,
            edge,
            [0.0, 0.0, 1.0, 1.0],
            color,
            world_matrix,
            rotation_deg,
            scale,
        );
    }
}

fn push_ui_world_image(
    batches: &mut Vec<UiWorldBatch>,
    image: &UiImage,
    rect: UiRect,
    world_matrix: Mat4,
    rotation_deg: f32,
    scale: Vec2,
    tint: Option<[f32; 4]>,
) {
    let key = image
        .texture_path
        .as_ref()
        .map(|path| UiTextureKey::Image(path.clone()))
        .unwrap_or(UiTextureKey::Solid);
    let mut color = image.color;
    if let Some(tint) = tint {
        for channel in 0..4 {
            color[channel] *= tint[channel];
        }
    }
    let mut uv = [0.0, 0.0, 1.0, 1.0];
    if let UiImageType::Filled {
        fill_method,
        fill_amount,
    } = image.image_type
    {
        let amount = fill_amount.clamp(0.0, 1.0);
        match fill_method {
            nuts_core::UiFillMethod::Horizontal => uv[2] = uv[0] + (uv[2] - uv[0]) * amount,
            nuts_core::UiFillMethod::Vertical => uv[3] = uv[1] + (uv[3] - uv[1]) * amount,
        }
    }
    push_ui_world_rect(
        batches,
        key,
        rect,
        uv,
        color,
        world_matrix,
        rotation_deg,
        scale,
    );
    if image.border_thickness > 0.0 && image.border_color[3] > 0.0 {
        push_ui_world_border(
            batches,
            rect,
            image.border_color,
            image.border_thickness,
            world_matrix,
            rotation_deg,
            scale,
        );
    }
}

fn push_ui_world_slider(
    batches: &mut Vec<UiWorldBatch>,
    slider: &UiSlider,
    rect: UiRect,
    world_matrix: Mat4,
    rotation_deg: f32,
    scale: Vec2,
) {
    let track_height = (rect.height * 0.28).clamp(4.0, 18.0);
    let track = UiRect::new(
        rect.x,
        rect.center().y - track_height * 0.5,
        rect.width,
        track_height,
    );
    push_ui_world_rect(
        batches,
        UiTextureKey::Solid,
        track,
        [0.0, 0.0, 1.0, 1.0],
        slider.background_color,
        world_matrix,
        rotation_deg,
        scale,
    );
    let min = slider.min_value.min(slider.max_value);
    let max = slider.min_value.max(slider.max_value);
    let ratio = if (max - min).abs() > 1.0e-6 {
        ((slider.value - min) / (max - min)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let fill = match slider.direction {
        nuts_core::SliderDirection::LeftToRight => {
            UiRect::new(track.x, track.y, track.width * ratio, track.height)
        }
        nuts_core::SliderDirection::RightToLeft => UiRect::new(
            track.right() - track.width * ratio,
            track.y,
            track.width * ratio,
            track.height,
        ),
        nuts_core::SliderDirection::BottomToTop => UiRect::new(
            track.x,
            track.bottom() - track.height * ratio,
            track.width,
            track.height * ratio,
        ),
        nuts_core::SliderDirection::TopToBottom => {
            UiRect::new(track.x, track.y, track.width, track.height * ratio)
        }
    };
    push_ui_world_rect(
        batches,
        UiTextureKey::Solid,
        fill,
        [0.0, 0.0, 1.0, 1.0],
        slider.fill_color,
        world_matrix,
        rotation_deg,
        scale,
    );
    let handle_size = rect.height.max(14.0);
    let handle_center = match slider.direction {
        nuts_core::SliderDirection::LeftToRight => {
            Vec2::new(track.x + track.width * ratio, track.center().y)
        }
        nuts_core::SliderDirection::RightToLeft => {
            Vec2::new(track.right() - track.width * ratio, track.center().y)
        }
        nuts_core::SliderDirection::BottomToTop => {
            Vec2::new(track.center().x, track.bottom() - track.height * ratio)
        }
        nuts_core::SliderDirection::TopToBottom => {
            Vec2::new(track.center().x, track.y + track.height * ratio)
        }
    };
    push_ui_world_rect(
        batches,
        UiTextureKey::Solid,
        UiRect::new(
            handle_center.x - handle_size * 0.5,
            handle_center.y - handle_size * 0.5,
            handle_size,
            handle_size,
        ),
        [0.0, 0.0, 1.0, 1.0],
        slider.handle_color,
        world_matrix,
        rotation_deg,
        scale,
    );
}

fn push_ui_world_toggle(
    batches: &mut Vec<UiWorldBatch>,
    toggle: &UiToggle,
    rect: UiRect,
    world_matrix: Mat4,
    rotation_deg: f32,
    scale: Vec2,
) {
    let box_size = rect.height.min(28.0).max(12.0);
    let box_rect = UiRect::new(rect.x, rect.center().y - box_size * 0.5, box_size, box_size);
    push_ui_world_rect(
        batches,
        UiTextureKey::Solid,
        box_rect,
        [0.0, 0.0, 1.0, 1.0],
        toggle.box_color,
        world_matrix,
        rotation_deg,
        scale,
    );
    push_ui_world_border(
        batches,
        box_rect,
        [0.55, 0.62, 0.76, 1.0],
        1.0,
        world_matrix,
        rotation_deg,
        scale,
    );
    if toggle.is_on {
        let inset = (box_size * 0.22).max(2.0);
        push_ui_world_rect(
            batches,
            UiTextureKey::Solid,
            UiRect::new(
                box_rect.x + inset,
                box_rect.y + inset,
                box_rect.width - inset * 2.0,
                box_rect.height - inset * 2.0,
            ),
            [0.0, 0.0, 1.0, 1.0],
            toggle.checkmark_color,
            world_matrix,
            rotation_deg,
            scale,
        );
    }
    let label = UiText {
        text: toggle.label.clone(),
        font_size: toggle.font_size,
        color: toggle.text_color,
        alignment: TextAlignment::MiddleLeft,
        wrap: false,
        drop_shadow: false,
        ..UiText::default()
    };
    push_ui_world_text(
        batches,
        &label,
        UiRect::new(
            box_rect.right() + 8.0,
            rect.y,
            (rect.right() - box_rect.right() - 8.0).max(0.0),
            rect.height,
        ),
        world_matrix,
        rotation_deg,
        scale,
    );
}

fn push_ui_world_text(
    batches: &mut Vec<UiWorldBatch>,
    text: &UiText,
    rect: UiRect,
    world_matrix: Mat4,
    rotation_deg: f32,
    scale: Vec2,
) {
    let font_size = text.font_size.clamp(6.0, 120.0);
    let glyph_scale = font_size / 12.0;
    let (cell_width, cell_height) = UiFontAtlas::cell_size();
    let advance = cell_width * glyph_scale * 0.9;
    let line_height = cell_height * glyph_scale * 1.12;
    let lines = layout_ui_text_lines(&text.text, rect.width, advance, text.wrap);
    if lines.is_empty() {
        return;
    }
    let total_height = line_height * lines.len() as f32;
    let start_y = rect.y
        + match text.alignment.vertical() {
            0 => 0.0,
            1 => (rect.height - total_height).max(0.0) * 0.5,
            _ => (rect.height - total_height).max(0.0),
        };
    for (line_index, line) in lines.iter().enumerate() {
        let line_width = line.chars().count() as f32 * advance;
        let start_x = rect.x
            + match text.alignment.horizontal() {
                0 => 0.0,
                1 => (rect.width - line_width).max(0.0) * 0.5,
                _ => (rect.width - line_width).max(0.0),
            };
        let y = start_y + line_index as f32 * line_height;
        if text.drop_shadow {
            push_ui_world_text_line(
                batches,
                line,
                Vec2::new(start_x + 1.0, y + 1.0),
                glyph_scale,
                advance,
                cell_width,
                cell_height,
                [0.0, 0.0, 0.0, 0.55 * text.color[3]],
                world_matrix,
                rotation_deg,
                scale,
            );
        }
        push_ui_world_text_line(
            batches,
            line,
            Vec2::new(start_x, y),
            glyph_scale,
            advance,
            cell_width,
            cell_height,
            text.color,
            world_matrix,
            rotation_deg,
            scale,
        );
        if text.bold {
            push_ui_world_text_line(
                batches,
                line,
                Vec2::new(start_x + 1.0, y),
                glyph_scale,
                advance,
                cell_width,
                cell_height,
                text.color,
                world_matrix,
                rotation_deg,
                scale,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_ui_world_text_line(
    batches: &mut Vec<UiWorldBatch>,
    line: &str,
    origin: Vec2,
    glyph_scale: f32,
    advance: f32,
    cell_width: f32,
    cell_height: f32,
    color: [f32; 4],
    world_matrix: Mat4,
    rotation_deg: f32,
    scale: Vec2,
) {
    let mut pen_x = origin.x;
    for character in line.chars() {
        if character == ' ' {
            pen_x += advance;
            continue;
        }
        let uv = UiFontAtlas::glyph_uv(character);
        push_ui_world_rect(
            batches,
            UiTextureKey::Font,
            UiRect::new(
                pen_x,
                origin.y,
                cell_width * glyph_scale,
                cell_height * glyph_scale,
            ),
            uv,
            color,
            world_matrix,
            rotation_deg,
            scale,
        );
        pen_x += advance;
    }
}

#[cfg(test)]
fn directional_shadow_matrix(light: &ResolvedLight, center: Vec3, distance: f32) -> Mat4 {
    let direction = light.direction.normalize_or(Vec3::NEG_Y);
    let up = if direction.y.abs() > 0.98 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let distance = distance.max(5.0);
    let eye = center - direction * (distance * 2.0);
    let forward = (center - eye).normalize_or(Vec3::NEG_Z);
    let right = forward.cross(up).normalize_or(Vec3::X);
    let up = right.cross(forward);
    let view = Mat4::from_cols(
        Vec4::new(right.x, up.x, -forward.x, 0.0),
        Vec4::new(right.y, up.y, -forward.y, 0.0),
        Vec4::new(right.z, up.z, -forward.z, 0.0),
        Vec4::new(-right.dot(eye), -up.dot(eye), forward.dot(eye), 1.0),
    );
    let near = 0.1;
    let far = distance * 4.0;
    let projection = Mat4::from_cols(
        Vec4::new(1.0 / distance, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 1.0 / distance, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 1.0 / (near - far), 0.0),
        Vec4::new(0.0, 0.0, near / (near - far), 1.0),
    );
    projection * view
}

fn item_batch_key(item: &RenderItem, mesh: MeshId, cast_shadows: bool) -> InstanceBatchKey {
    InstanceBatchKey {
        mesh,
        albedo_key: item.texture_path.clone(),
        normal_map_key: item.normal_map_path.clone(),
        cast_shadows,
        transparent: item.transparent,
        double_sided: item.double_sided,
    }
}

/// Pack sorted instance records into contiguous draw ranges with one batch per
/// unique `(mesh, albedo, normal map, shadow)` key.
fn build_instance_batches(records: &[InstanceRecord]) -> Vec<InstanceBatch> {
    let mut batches = Vec::new();
    let mut start = 0usize;
    while start < records.len() {
        let mut end = start + 1;
        while end < records.len() && records[end].key == records[start].key {
            end += 1;
        }
        batches.push(InstanceBatch {
            key: records[start].key.clone(),
            instance_start: start as u32,
            instance_end: end as u32,
        });
        start = end;
    }
    batches
}

fn matrix_max_scale(matrix: Mat4) -> f32 {
    matrix
        .x_axis
        .truncate()
        .length()
        .max(matrix.y_axis.truncate().length())
        .max(matrix.z_axis.truncate().length())
}

fn mesh_visible(
    frustum: &Frustum,
    gpu_mesh: &GpuMesh,
    model: Mat4,
    camera_pos: Vec3,
    max_distance: Option<f32>,
) -> bool {
    let center = model.transform_point3(gpu_mesh.center());
    let radius = gpu_mesh.bounding_radius * matrix_max_scale(model).max(1.0e-4);
    if !frustum.intersects_sphere(center, radius) {
        return false;
    }
    if let Some(max_distance) = max_distance {
        if camera_pos.distance(center) > max_distance {
            return false;
        }
    }
    true
}

fn skinned_mesh_visible(
    frustum: &Frustum,
    mesh: &GpuSkinnedMesh,
    model: Mat4,
    camera_pos: Vec3,
) -> bool {
    let center = model.transform_point3((mesh.aabb_min + mesh.aabb_max) * 0.5);
    let radius = mesh.bounding_radius * matrix_max_scale(model).max(1.0e-4) * 1.15;
    frustum.intersects_sphere(center, radius) && camera_pos.distance(center) < 10000.0
}

#[cfg(test)]
fn primitive_vertices(primitive: PrimitiveKind) -> &'static [Vertex] {
    match primitive {
        PrimitiveKind::Cube => &CUBE_VERTICES,
        PrimitiveKind::Plane => &PLANE_VERTICES,
        PrimitiveKind::SpriteQuad => &SPRITE_VERTICES,
    }
}

/// Collect every item's world-space vertices.
///
/// Used by the unit tests to check matrix, color, UV and shading plumbing in a
/// single call; the render loop builds batches item by item.
#[cfg(test)]
fn build_scene_vertices(items: &[RenderItem]) -> Vec<Vertex> {
    let mut vertices = Vec::new();
    for item in items {
        build_item_vertices(item, &mut vertices);
    }
    vertices
}

/// Transform one item into world-space vertices, applying its UV rect.
#[cfg(test)]
fn build_item_vertices(item: &RenderItem, vertices: &mut Vec<Vertex>) {
    let start = vertices.len();
    for vertex in primitive_vertices(item.primitive) {
        let position = item
            .world_matrix
            .transform_point3(Vec3::from(vertex.position))
            .to_array();
        let normal = item
            .world_matrix
            .transform_vector3(Vec3::from(vertex.normal))
            .normalize_or_zero()
            .to_array();
        let uv = [
            item.uv_rect[0] + vertex.uv[0] * (item.uv_rect[2] - item.uv_rect[0]),
            item.uv_rect[1] + vertex.uv[1] * (item.uv_rect[3] - item.uv_rect[1]),
        ];

        vertices.push(Vertex {
            position,
            color: [
                vertex.color[0] * item.color[0],
                vertex.color[1] * item.color[1],
                vertex.color[2] * item.color[2],
                vertex.color[3] * item.color[3],
            ],
            normal,
            tangent: vertex.tangent,
            uv,
            unlit: if item.unlit { 1.0 } else { vertex.unlit },
            metallic: item.metallic.clamp(0.0, 1.0),
            smoothness: item.smoothness.clamp(0.0, 1.0),
            reflectance: item.reflectance.clamp(0.0, 1.0),
            alpha_cutoff: item.alpha_cutoff.clamp(0.0, 1.0),
            normal_strength: item.normal_strength.clamp(0.0, 3.0),
            emission: item.emission,
        });
    }
    assign_triangle_tangents(&mut vertices[start..]);
}

/// Compute a world-space tangent for each triangle from position/UV deltas and
/// orthogonalize it against the triangle's vertex normals.
#[cfg(test)]
fn assign_triangle_tangents(vertices: &mut [Vertex]) {
    for triangle in vertices.chunks_exact_mut(3) {
        let p0 = Vec3::from(triangle[0].position);
        let p1 = Vec3::from(triangle[1].position);
        let p2 = Vec3::from(triangle[2].position);
        let uv0 = Vec2::from(triangle[0].uv);
        let uv1 = Vec2::from(triangle[1].uv);
        let uv2 = Vec2::from(triangle[2].uv);
        let edge1 = p1 - p0;
        let edge2 = p2 - p0;
        let delta_uv1 = uv1 - uv0;
        let delta_uv2 = uv2 - uv0;
        let determinant = delta_uv1.x * delta_uv2.y - delta_uv2.x * delta_uv1.y;
        let tangent = if determinant.abs() > 1.0e-8 {
            (edge1 * delta_uv2.y - edge2 * delta_uv1.y) / determinant
        } else {
            Vec3::ZERO
        };
        for vertex in triangle {
            let normal = Vec3::from(vertex.normal).normalize_or(Vec3::Y);
            vertex.normal = normal.to_array();
            vertex.tangent = orthogonal_tangent(tangent, normal).to_array();
        }
    }
}

#[cfg(test)]
fn orthogonal_tangent(tangent: Vec3, normal: Vec3) -> Vec3 {
    let normal = normal.normalize_or(Vec3::Y);
    let projected = tangent - normal * normal.dot(tangent);
    projected
        .try_normalize()
        .unwrap_or_else(|| fallback_tangent(normal))
}

fn fallback_tangent(normal: Vec3) -> Vec3 {
    let hint = if normal.y.abs() < 0.9 {
        Vec3::Y
    } else {
        Vec3::X
    };
    normal.cross(hint).try_normalize().unwrap_or(Vec3::X)
}

/// Append an item (primitive or cached OBJ) to the matching texture batch.
#[cfg(test)]
fn append_item_to_batches(
    item: &RenderItem,
    mesh: Option<&MeshAsset>,
    batches: &mut Vec<TriangleBatch>,
) {
    let index = batches
        .iter()
        .position(|batch| {
            batch.texture_key == item.texture_path && batch.normal_map_key == item.normal_map_path
        })
        .unwrap_or_else(|| {
            batches.push(TriangleBatch::new(
                item.texture_path.clone(),
                item.normal_map_path.clone(),
            ));
            batches.len() - 1
        });
    match mesh {
        Some(mesh) => append_mesh_vertices(item, mesh, &mut batches[index].vertices),
        None => build_item_vertices(item, &mut batches[index].vertices),
    }
}

/// Expand one evaluated particle into a six-vertex camera-facing quad.
fn push_particle_quad(
    vertices: &mut Vec<Vertex>,
    particle: &RenderedParticle,
    mode: &ParticleRenderMode,
    camera: CameraBasis,
) {
    let half_size = particle.size.max(0.0) * 0.5;
    let rotation = particle.rotation_deg.to_radians();
    let (cos, sin) = rotation.sin_cos();

    let (axis_u, axis_v, half_u, half_v) = match mode {
        ParticleRenderMode::Billboard => (
            camera.right * cos + camera.up * sin,
            -camera.right * sin + camera.up * cos,
            half_size,
            half_size,
        ),
        ParticleRenderMode::HorizontalBillboard => (
            Vec3::X * cos + Vec3::Z * sin,
            -Vec3::X * sin + Vec3::Z * cos,
            half_size,
            half_size,
        ),
        ParticleRenderMode::StretchedBillboard {
            speed_scale,
            length_scale,
        } => {
            let velocity =
                particle.velocity - camera.forward * particle.velocity.dot(camera.forward);
            let direction = if velocity.length_squared() > 1.0e-8 {
                velocity.normalize()
            } else {
                camera.up
            };
            let mut side = direction.cross(camera.forward).normalize_or_zero();
            if side.length_squared() < 1.0e-8 {
                side = camera.right;
            }
            let half_length = (particle.size * length_scale.max(0.0)
                + particle.velocity.length() * speed_scale.max(0.0))
                * 0.5;
            (
                direction * cos + side * sin,
                -direction * sin + side * cos,
                half_length,
                half_size,
            )
        }
        ParticleRenderMode::Mesh3D { .. } => return,
    };

    let u = axis_u * half_u;
    let v = axis_v * half_v;
    let center = particle.world_pos;
    let uv = particle.uv_rect;
    let corners = [
        (center - u - v, [uv[0], uv[3]]),
        (center + u - v, [uv[2], uv[3]]),
        (center + u + v, [uv[2], uv[1]]),
        (center - u + v, [uv[0], uv[1]]),
    ];
    for index in [0usize, 1, 2, 0, 2, 3] {
        let (position, uv) = corners[index];
        vertices.push(vertex(
            position.to_array(),
            particle.color,
            [0.0, 1.0, 0.0],
            uv,
            2.0,
        ));
    }
}

/// Append one item's custom OBJ mesh, transformed into world space.
#[cfg(test)]
fn append_mesh_vertices(item: &RenderItem, mesh: &MeshAsset, vertices: &mut Vec<Vertex>) {
    let normal_matrix = Mat3::from_mat4(item.world_matrix).inverse().transpose();
    for index in &mesh.indices {
        let Some(vertex) = mesh.vertices.get(*index as usize) else {
            continue;
        };

        let position = item
            .world_matrix
            .transform_point3(vertex.position)
            .to_array();
        let mut normal = normal_matrix * vertex.normal;
        normal = if normal.length_squared() < 1.0e-8 {
            Vec3::Y
        } else {
            normal.normalize()
        };
        let object_tangent = Mat3::from_mat4(item.world_matrix) * vertex.tangent;
        let tangent = orthogonal_tangent(object_tangent, normal);
        let uv = [
            item.uv_rect[0] + vertex.uv.x * (item.uv_rect[2] - item.uv_rect[0]),
            item.uv_rect[1] + vertex.uv.y * (item.uv_rect[3] - item.uv_rect[1]),
        ];

        vertices.push(Vertex {
            position,
            color: item.color,
            normal: normal.to_array(),
            tangent: tangent.to_array(),
            uv,
            unlit: if item.unlit { 1.0 } else { 0.0 },
            metallic: item.metallic.clamp(0.0, 1.0),
            smoothness: item.smoothness.clamp(0.0, 1.0),
            reflectance: item.reflectance.clamp(0.0, 1.0),
            alpha_cutoff: item.alpha_cutoff.clamp(0.0, 1.0),
            normal_strength: item.normal_strength.clamp(0.0, 3.0),
            emission: item.emission,
        });
    }
}

fn build_selection_vertices(
    items: &[RenderItem],
    meshes: &[Option<Arc<MeshAsset>>],
) -> Vec<Vertex> {
    let mut vertices = Vec::new();

    for (index, item) in items.iter().enumerate() {
        if !item.selected {
            continue;
        }
        let mesh = meshes.get(index).and_then(|mesh| mesh.as_deref());
        let character_aabb = item
            .character_asset
            .as_ref()
            .map(|asset| (asset.mesh.aabb_min, asset.mesh.aabb_max));
        for (start, end) in CUBE_EDGES {
            for corner in [start, end] {
                let local = match (mesh, character_aabb) {
                    // Imported models use their snug local AABB.
                    (Some(mesh), _) => aabb_corner(mesh.aabb_min, mesh.aabb_max, corner),
                    (None, Some((min, max))) => aabb_corner(min, max, corner),
                    (None, None) => cube_corner(corner),
                };
                vertices.push(helper_vertex(
                    item.world_matrix.transform_point3(local),
                    SELECTION_COLOR,
                ));
            }
        }
    }

    vertices
}

/// Green wireframes for every collider the editor asked to visualize.
fn build_bone_gizmo_vertices(bones: &[BoneGizmoLine]) -> Vec<Vertex> {
    let mut vertices = Vec::new();
    let color = [0.15, 0.85, 1.0, 0.9];
    for bone in bones {
        let color = if bone.selected {
            [1.0, 0.88, 0.15, 1.0]
        } else {
            color
        };
        let joint_color = color;
        let direction = bone.end - bone.start;
        let side = direction.cross(Vec3::Y).try_normalize().unwrap_or(Vec3::X)
            * direction.length().max(0.05)
            * 0.08;
        let other = direction.cross(side).try_normalize().unwrap_or(Vec3::Z) * side.length();
        let middle = (bone.start + bone.end) * 0.5;
        for offset in [side, other, -side, -other] {
            vertices.push(helper_vertex(bone.start, color));
            vertices.push(helper_vertex(middle + offset, color));
            vertices.push(helper_vertex(middle + offset, color));
            vertices.push(helper_vertex(bone.end, color));
        }
        vertices.push(helper_vertex(bone.start, color));
        vertices.push(helper_vertex(bone.end, color));
        let radius = 0.04;
        for (offset, color) in [
            (Vec3::X, joint_color),
            (Vec3::Y, joint_color),
            (Vec3::Z, joint_color),
        ] {
            vertices.push(helper_vertex(bone.end - offset * radius, color));
            vertices.push(helper_vertex(bone.end + offset * radius, color));
        }
        for ring in 0..3 {
            for segment in 0..12 {
                let start = segment as f32 / 12.0 * std::f32::consts::TAU;
                let end = (segment + 1) as f32 / 12.0 * std::f32::consts::TAU;
                for angle in [start, end] {
                    let (sin, cos) = angle.sin_cos();
                    let offset = match ring {
                        0 => Vec3::new(cos, sin, 0.0),
                        1 => Vec3::new(cos, 0.0, sin),
                        _ => Vec3::new(0.0, cos, sin),
                    };
                    vertices.push(helper_vertex(bone.end + offset * radius, color));
                }
            }
        }
        if bone.selected {
            vertices.push(helper_vertex(bone.start, joint_color));
            vertices.push(helper_vertex(bone.end, joint_color));
        }
    }
    vertices
}

fn build_debug_line_vertices(lines: &[nuts_core::DebugLine]) -> Vec<Vertex> {
    let mut vertices = Vec::with_capacity(lines.len() * 2);
    for line in lines {
        let color = line.color;
        vertices.push(helper_vertex(line.start, color));
        vertices.push(helper_vertex(line.end, color));
    }
    vertices
}

fn build_collider_vertices(colliders: &[ColliderWireframe]) -> Vec<Vertex> {
    let mut vertices = Vec::new();

    for entry in colliders {
        let color = entry.color();
        match entry.collider.shape {
            ColliderShape::Box { half_extents } => {
                push_wire_box(
                    &mut vertices,
                    entry.world_matrix,
                    entry.collider.offset,
                    half_extents.abs() + Vec3::splat(COLLIDER_WIRE_OFFSET),
                    color,
                );
            }
            ColliderShape::Sphere { radius } => {
                let scale = matrix_scale(&entry.world_matrix);
                let world_radius = radius.abs() * scale.max_element() + COLLIDER_WIRE_OFFSET;
                let center = entry.world_matrix.transform_point3(entry.collider.offset);
                push_sphere_rings_colored(&mut vertices, center, world_radius, color);
            }
            ColliderShape::Capsule {
                radius,
                half_height,
            } => {
                push_capsule_wire(
                    &mut vertices,
                    entry.world_matrix,
                    entry.collider.offset,
                    radius.abs(),
                    half_height.abs(),
                    color,
                );
            }
            ColliderShape::Mesh => {
                let Some(mesh) = entry.mesh_collider.as_deref() else {
                    continue;
                };
                let stride = mesh
                    .unique_edges
                    .len()
                    .div_ceil(MAX_MESH_COLLIDER_EDGES)
                    .max(1);
                for edge in mesh.unique_edges.iter().step_by(stride) {
                    let Some(start) = mesh.vertices.get(edge[0] as usize) else {
                        continue;
                    };
                    let Some(end) = mesh.vertices.get(edge[1] as usize) else {
                        continue;
                    };
                    let start_normal = mesh
                        .normals
                        .get(edge[0] as usize)
                        .copied()
                        .unwrap_or(Vec3::Y);
                    let end_normal = mesh
                        .normals
                        .get(edge[1] as usize)
                        .copied()
                        .unwrap_or(Vec3::Y);
                    let start = entry
                        .world_matrix
                        .transform_point3(*start + start_normal * COLLIDER_WIRE_OFFSET);
                    let end = entry
                        .world_matrix
                        .transform_point3(*end + end_normal * COLLIDER_WIRE_OFFSET);
                    push_colored_line(&mut vertices, start, end, color);
                }
            }
        }
    }

    vertices
}

/// Axis lengths of a transform, matching `nuts_core`'s physics scale helper.
fn matrix_scale(matrix: &Mat4) -> Vec3 {
    Vec3::new(
        matrix.x_axis.truncate().length(),
        matrix.y_axis.truncate().length(),
        matrix.z_axis.truncate().length(),
    )
}

/// Twelve oriented edges of the collider box under the full world transform.
fn push_wire_box(
    vertices: &mut Vec<Vertex>,
    world: Mat4,
    offset: Vec3,
    half_extents: Vec3,
    color: [f32; 4],
) {
    let mut corners = [Vec3::ZERO; 8];
    for (index, corner) in corners.iter_mut().enumerate() {
        let local = offset
            + Vec3::new(
                if index & 1 == 0 {
                    -half_extents.x
                } else {
                    half_extents.x
                },
                if index & 2 == 0 {
                    -half_extents.y
                } else {
                    half_extents.y
                },
                if index & 4 == 0 {
                    -half_extents.z
                } else {
                    half_extents.z
                },
            );
        *corner = world.transform_point3(local);
    }
    for (start, end) in CUBE_EDGES {
        push_colored_line(vertices, corners[start], corners[end], color);
    }
}

/// Wireframe sphere as three orthogonal great circles.
fn push_sphere_rings_colored(
    vertices: &mut Vec<Vertex>,
    center: Vec3,
    radius: f32,
    color: [f32; 4],
) {
    for (axis_a, axis_b) in [(Vec3::X, Vec3::Y), (Vec3::X, Vec3::Z), (Vec3::Y, Vec3::Z)] {
        push_colored_ring(
            vertices,
            center,
            axis_a,
            axis_b,
            radius,
            SPHERE_RING_SEGMENTS,
            std::f32::consts::TAU,
            color,
        );
    }
}

/// Capsule matching the physics scale rules: radius follows XZ, height follows Y.
fn push_capsule_wire(
    vertices: &mut Vec<Vertex>,
    world: Mat4,
    offset: Vec3,
    radius: f32,
    half_height: f32,
    color: [f32; 4],
) {
    let scale = matrix_scale(&world);
    let world_radius = radius * scale.x.max(scale.z) + COLLIDER_WIRE_OFFSET;
    let world_half_height = half_height * scale.y + COLLIDER_WIRE_OFFSET;
    let x_axis = world.x_axis.truncate().normalize_or(Vec3::X);
    let y_axis = world.y_axis.truncate().normalize_or(Vec3::Y);
    let z_axis = world.z_axis.truncate().normalize_or(Vec3::Z);
    let center = world.transform_point3(offset);
    let top = center + y_axis * world_half_height;
    let bottom = center - y_axis * world_half_height;

    for cap in [top, bottom] {
        push_colored_ring(
            vertices,
            cap,
            x_axis,
            z_axis,
            world_radius,
            CAPSULE_RING_SEGMENTS,
            std::f32::consts::TAU,
            color,
        );
    }

    for side in [x_axis, -x_axis, z_axis, -z_axis] {
        push_colored_line(
            vertices,
            bottom + side * world_radius,
            top + side * world_radius,
            color,
        );
    }

    for (horizontal, vertical) in [(x_axis, y_axis), (z_axis, y_axis)] {
        push_colored_ring(
            vertices,
            top,
            horizontal,
            vertical,
            world_radius,
            CAPSULE_DOME_SEGMENTS,
            std::f32::consts::PI,
            color,
        );
        push_colored_ring(
            vertices,
            bottom,
            horizontal,
            -vertical,
            world_radius,
            CAPSULE_DOME_SEGMENTS,
            std::f32::consts::PI,
            color,
        );
    }
}

/// Gold color used for selected light helpers.
const LIGHT_GIZMO_GOLD: [f32; 4] = [1.0, 0.82, 0.18, 1.0];
const LIGHT_ICON_RADIUS: f32 = 0.18;

/// Build editor light icons and selected range/cone helpers.
fn build_light_gizmo_vertices(gizmos: &[LightGizmoItem]) -> Vec<Vertex> {
    let mut vertices = Vec::new();
    for gizmo in gizmos {
        let position = gizmo.world_matrix.w_axis.truncate();
        let direction = (-gizmo.world_matrix.z_axis.truncate()).normalize_or(Vec3::NEG_Z);
        let tint = if gizmo.enabled {
            [
                gizmo.color[0].max(0.35),
                gizmo.color[1].max(0.35),
                gizmo.color[2].max(0.35),
                1.0,
            ]
        } else {
            [0.45, 0.45, 0.45, 1.0]
        };

        push_light_icon(&mut vertices, position, tint);

        if gizmo.selected {
            match gizmo.kind {
                LightKind::Directional => {
                    push_directional_light_gizmo(&mut vertices, position, direction)
                }
                LightKind::Point { range } => {
                    push_colored_ring(
                        &mut vertices,
                        position,
                        Vec3::X,
                        Vec3::Y,
                        range.max(0.1),
                        32,
                        std::f32::consts::TAU,
                        LIGHT_GIZMO_GOLD,
                    );
                    push_colored_ring(
                        &mut vertices,
                        position,
                        Vec3::X,
                        Vec3::Z,
                        range.max(0.1),
                        32,
                        std::f32::consts::TAU,
                        LIGHT_GIZMO_GOLD,
                    );
                    push_colored_ring(
                        &mut vertices,
                        position,
                        Vec3::Y,
                        Vec3::Z,
                        range.max(0.1),
                        32,
                        std::f32::consts::TAU,
                        LIGHT_GIZMO_GOLD,
                    );
                }
                LightKind::Spot {
                    range,
                    inner_angle_deg,
                    outer_angle_deg,
                } => push_spot_light_gizmo(
                    &mut vertices,
                    position,
                    direction,
                    range,
                    inner_angle_deg,
                    outer_angle_deg,
                ),
            }
        }
    }
    vertices
}

/// Small cyan-ish/light-tinted octahedron visible for every light.
fn push_light_icon(vertices: &mut Vec<Vertex>, center: Vec3, color: [f32; 4]) {
    let up = center + Vec3::Y * LIGHT_ICON_RADIUS;
    let down = center - Vec3::Y * LIGHT_ICON_RADIUS;
    let ring = [
        center + Vec3::X * LIGHT_ICON_RADIUS,
        center + Vec3::Z * LIGHT_ICON_RADIUS,
        center - Vec3::X * LIGHT_ICON_RADIUS,
        center - Vec3::Z * LIGHT_ICON_RADIUS,
    ];
    for index in 0..4 {
        let next = (index + 1) % 4;
        push_colored_line(vertices, up, ring[index], color);
        push_colored_line(vertices, ring[index], down, color);
        push_colored_line(vertices, ring[index], ring[next], color);
    }
}

fn push_directional_light_gizmo(vertices: &mut Vec<Vertex>, position: Vec3, direction: Vec3) {
    let (right, up) = light_basis(direction);
    push_colored_ring(
        vertices,
        position,
        right,
        up,
        0.5,
        28,
        std::f32::consts::TAU,
        LIGHT_GIZMO_GOLD,
    );

    for offset in [right * 0.35, right * -0.35, up * 0.35, up * -0.35] {
        let start = position + direction * 0.3 + offset;
        let end = start + direction * 2.5;
        push_colored_line(vertices, start, end, LIGHT_GIZMO_GOLD);
        // Small arrowhead.
        let side = offset.normalize_or(right) * 0.12;
        push_colored_line(
            vertices,
            end,
            end - direction * 0.3 + side,
            LIGHT_GIZMO_GOLD,
        );
        push_colored_line(
            vertices,
            end,
            end - direction * 0.3 - side,
            LIGHT_GIZMO_GOLD,
        );
    }
}

fn push_spot_light_gizmo(
    vertices: &mut Vec<Vertex>,
    position: Vec3,
    direction: Vec3,
    range: f32,
    inner_angle_deg: f32,
    outer_angle_deg: f32,
) {
    let range = range.max(0.1);
    let (right, up) = light_basis(direction);
    let end = position + direction * range;
    let outer_radius = range * outer_angle_deg.clamp(1.0, 89.0).to_radians().tan();
    let inner_radius = range * inner_angle_deg.clamp(1.0, 89.0).to_radians().tan();

    push_colored_ring(
        vertices,
        end,
        right,
        up,
        outer_radius,
        32,
        std::f32::consts::TAU,
        LIGHT_GIZMO_GOLD,
    );
    push_colored_ring(
        vertices,
        end,
        right,
        up,
        inner_radius.min(outer_radius),
        24,
        std::f32::consts::TAU,
        LIGHT_GIZMO_GOLD,
    );

    for spoke in 0..8 {
        let angle = std::f32::consts::TAU * spoke as f32 / 8.0;
        let point = end + (right * angle.cos() + up * angle.sin()) * outer_radius;
        push_colored_line(vertices, position, point, LIGHT_GIZMO_GOLD);
    }
}

fn light_basis(direction: Vec3) -> (Vec3, Vec3) {
    let hint = if direction.y.abs() > 0.95 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let right = direction.cross(hint).normalize_or(Vec3::X);
    let up = right.cross(direction).normalize_or(Vec3::Z);
    (right, up)
}

fn push_colored_line(vertices: &mut Vec<Vertex>, from: Vec3, to: Vec3, color: [f32; 4]) {
    vertices.push(helper_vertex(from, color));
    vertices.push(helper_vertex(to, color));
}

#[allow(clippy::too_many_arguments)]
fn push_colored_ring(
    vertices: &mut Vec<Vertex>,
    center: Vec3,
    axis_a: Vec3,
    axis_b: Vec3,
    radius: f32,
    segments: usize,
    arc: f32,
    color: [f32; 4],
) {
    let segments = segments.max(2);
    for segment in 0..segments {
        let start = arc * segment as f32 / segments as f32;
        let end = arc * (segment + 1) as f32 / segments as f32;
        let a = center + (axis_a * start.cos() + axis_b * start.sin()) * radius;
        let b = center + (axis_a * end.cos() + axis_b * end.sin()) * radius;
        push_colored_line(vertices, a, b, color);
    }
}

fn helper_vertex(position: Vec3, color: [f32; 4]) -> Vertex {
    vertex(position.to_array(), color, [0.0, 1.0, 0.0], [0.0, 0.0], 1.0)
}

/// Cyan wireframes showing particle spawn volumes.
fn build_emitter_vertices(emitters: &[EmitterWireframe]) -> Vec<Vertex> {
    let mut vertices = Vec::new();
    for emitter in emitters {
        let matrix = emitter.world_matrix;
        match emitter.shape {
            EmitterShape::Cone {
                angle_deg: _,
                radius,
                length,
                ..
            } => {
                let base = Vec3::new(0.0, -length * 0.5, 0.0);
                let apex = Vec3::new(0.0, length * 0.5, 0.0);
                push_wire_ring(
                    &mut vertices,
                    matrix,
                    base,
                    Vec3::X,
                    Vec3::Z,
                    radius,
                    28,
                    std::f32::consts::TAU,
                );
                for spoke in 0..8 {
                    let angle = std::f32::consts::TAU * spoke as f32 / 8.0;
                    let point = base + (Vec3::X * angle.cos() + Vec3::Z * angle.sin()) * radius;
                    push_wire_line(&mut vertices, matrix, point, apex);
                }
            }
            EmitterShape::Sphere { radius, .. } => {
                push_wire_ring(
                    &mut vertices,
                    matrix,
                    Vec3::ZERO,
                    Vec3::X,
                    Vec3::Y,
                    radius,
                    28,
                    std::f32::consts::TAU,
                );
                push_wire_ring(
                    &mut vertices,
                    matrix,
                    Vec3::ZERO,
                    Vec3::X,
                    Vec3::Z,
                    radius,
                    28,
                    std::f32::consts::TAU,
                );
                push_wire_ring(
                    &mut vertices,
                    matrix,
                    Vec3::ZERO,
                    Vec3::Y,
                    Vec3::Z,
                    radius,
                    28,
                    std::f32::consts::TAU,
                );
            }
            EmitterShape::Hemisphere { radius, .. } => {
                push_wire_ring(
                    &mut vertices,
                    matrix,
                    Vec3::ZERO,
                    Vec3::X,
                    Vec3::Z,
                    radius,
                    28,
                    std::f32::consts::TAU,
                );
                push_wire_ring(
                    &mut vertices,
                    matrix,
                    Vec3::ZERO,
                    Vec3::X,
                    Vec3::Y,
                    radius,
                    15,
                    std::f32::consts::PI,
                );
                push_wire_ring(
                    &mut vertices,
                    matrix,
                    Vec3::ZERO,
                    Vec3::Z,
                    Vec3::Y,
                    radius,
                    15,
                    std::f32::consts::PI,
                );
            }
            EmitterShape::Box { half_extents } => {
                let half = half_extents.abs();
                let min = -half;
                let max = half;
                for (start, end) in CUBE_EDGES {
                    push_wire_line(
                        &mut vertices,
                        matrix,
                        aabb_corner(min, max, start),
                        aabb_corner(min, max, end),
                    );
                }
            }
            EmitterShape::Circle { radius, arc_deg } => {
                push_wire_ring(
                    &mut vertices,
                    matrix,
                    Vec3::ZERO,
                    Vec3::X,
                    Vec3::Z,
                    radius,
                    32,
                    arc_deg.clamp(0.0, 360.0).to_radians(),
                );
            }
            EmitterShape::Edge { half_length } => {
                let half = half_length.abs();
                push_wire_line(
                    &mut vertices,
                    matrix,
                    Vec3::new(-half, 0.0, 0.0),
                    Vec3::new(half, 0.0, 0.0),
                );
                for end in [-half, half] {
                    push_wire_line(
                        &mut vertices,
                        matrix,
                        Vec3::new(end, -0.08, 0.0),
                        Vec3::new(end, 0.08, 0.0),
                    );
                }
            }
        }
    }
    vertices
}

fn push_wire_line(vertices: &mut Vec<Vertex>, matrix: Mat4, from: Vec3, to: Vec3) {
    for point in [from, to] {
        vertices.push(helper_vertex(
            matrix.transform_point3(point),
            EMITTER_WIREFRAME_COLOR,
        ));
    }
}

#[allow(clippy::too_many_arguments)]
fn push_wire_ring(
    vertices: &mut Vec<Vertex>,
    matrix: Mat4,
    center: Vec3,
    axis_a: Vec3,
    axis_b: Vec3,
    radius: f32,
    segments: usize,
    arc: f32,
) {
    let segments = segments.max(2);
    for segment in 0..segments {
        let start = arc * segment as f32 / segments as f32;
        let end = arc * (segment + 1) as f32 / segments as f32;
        let a = center + (axis_a * start.cos() + axis_b * start.sin()) * radius;
        let b = center + (axis_a * end.cos() + axis_b * end.sin()) * radius;
        push_wire_line(vertices, matrix, a, b);
    }
}

/// Corner of a unit cube from index bits (x = bit 0, y = bit 1, z = bit 2).
fn cube_corner(index: usize) -> Vec3 {
    aabb_corner(Vec3::splat(-0.5), Vec3::splat(0.5), index)
}

fn aabb_corner(min: Vec3, max: Vec3, index: usize) -> Vec3 {
    Vec3::new(
        if index & 1 == 0 { min.x } else { max.x },
        if index & 2 == 0 { min.y } else { max.y },
        if index & 4 == 0 { min.z } else { max.z },
    )
}

#[allow(clippy::too_many_arguments)]
fn create_line_pipeline(
    device: &wgpu::Device,
    pipeline_layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    label: &str,
    topology: wgpu::PrimitiveTopology,
    depth_write: bool,
    depth_compare: wgpu::CompareFunction,
    blend: wgpu::BlendState,
    fragment_entry: &str,
) -> wgpu::RenderPipeline {
    const ATTRIBUTES: [wgpu::VertexAttribute; 12] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x4,
        2 => Float32x3,
        3 => Float32x3,
        4 => Float32x2,
        5 => Float32,
        6 => Float32,
        7 => Float32,
        8 => Float32,
        9 => Float32,
        10 => Float32,
        11 => Float32x3
    ];

    let vertex_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRIBUTES,
    };

    create_pipeline_common(
        device,
        pipeline_layout,
        shader,
        color_format,
        depth_format,
        label,
        topology,
        depth_write,
        depth_compare,
        blend,
        None,
        "vs_line",
        fragment_entry,
        &[Some(vertex_layout)],
    )
}

fn create_sky_pipeline(
    device: &wgpu::Device,
    pipeline_layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let targets = [Some(wgpu::ColorTargetState {
        format: color_format,
        blend: Some(wgpu::BlendState::REPLACE),
        write_mask: wgpu::ColorWrites::ALL,
    })];
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("nuts-scene-sky-pipeline"),
        layout: Some(pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_sky"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: depth_format,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_sky"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn create_skinned_instanced_pipeline(
    device: &wgpu::Device,
    pipeline_layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    label: &str,
    topology: wgpu::PrimitiveTopology,
    depth_write: bool,
    depth_compare: wgpu::CompareFunction,
    blend: wgpu::BlendState,
    cull_mode: Option<wgpu::Face>,
    fragment_entry: &str,
) -> wgpu::RenderPipeline {
    const INSTANCE_ATTRIBUTES: [wgpu::VertexAttribute; 9] = wgpu::vertex_attr_array![
        4 => Float32x4,
        5 => Float32x4,
        6 => Float32x4,
        7 => Float32x4,
        8 => Float32x4,
        9 => Float32x4,
        10 => Float32x4,
        11 => Float32x4,
        12 => Float32x4
    ];
    let mesh_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<GpuSkinnedVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &SKINNED_MESH_ATTRIBUTES,
    };
    let instance_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<GpuInstance>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &INSTANCE_ATTRIBUTES,
    };
    create_pipeline_common(
        device,
        pipeline_layout,
        shader,
        color_format,
        depth_format,
        label,
        topology,
        depth_write,
        depth_compare,
        blend,
        cull_mode,
        "vs_skinned_main",
        fragment_entry,
        &[Some(mesh_layout), Some(instance_layout)],
    )
}

fn create_skinned_shadow_pipeline(
    device: &wgpu::Device,
    pipeline_layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    depth_format: wgpu::TextureFormat,
    double_sided: bool,
) -> wgpu::RenderPipeline {
    const INSTANCE_ATTRIBUTES: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        4 => Float32x4,
        5 => Float32x4,
        6 => Float32x4,
        7 => Float32x4
    ];
    let mesh_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<GpuSkinnedVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &SKINNED_MESH_ATTRIBUTES,
    };
    let instance_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<GpuInstance>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &INSTANCE_ATTRIBUTES,
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("nuts-skinned-shadow-pipeline"),
        layout: Some(pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_shadow_skinned_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(mesh_layout), Some(instance_layout)],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: (!double_sided).then_some(wgpu::Face::Back),
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: depth_format,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState {
                constant: 2,
                slope_scale: 2.0,
                clamp: 0.0,
            },
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: None,
        multiview_mask: None,
        cache: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn create_instanced_pipeline(
    device: &wgpu::Device,
    pipeline_layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    label: &str,
    topology: wgpu::PrimitiveTopology,
    depth_write: bool,
    depth_compare: wgpu::CompareFunction,
    blend: wgpu::BlendState,
    cull_mode: Option<wgpu::Face>,
    fragment_entry: &str,
) -> wgpu::RenderPipeline {
    const MESH_ATTRIBUTES: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x3,
        3 => Float32x2
    ];
    const INSTANCE_ATTRIBUTES: [wgpu::VertexAttribute; 9] = wgpu::vertex_attr_array![
        4 => Float32x4,
        5 => Float32x4,
        6 => Float32x4,
        7 => Float32x4,
        8 => Float32x4,
        9 => Float32x4,
        10 => Float32x4,
        11 => Float32x4,
        12 => Float32x4
    ];
    let mesh_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<GpuMeshVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &MESH_ATTRIBUTES,
    };
    let instance_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<GpuInstance>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &INSTANCE_ATTRIBUTES,
    };

    create_pipeline_common(
        device,
        pipeline_layout,
        shader,
        color_format,
        depth_format,
        label,
        topology,
        depth_write,
        depth_compare,
        blend,
        cull_mode,
        "vs_main",
        fragment_entry,
        &[Some(mesh_layout), Some(instance_layout)],
    )
}

#[allow(clippy::too_many_arguments)]
fn create_pipeline_common(
    device: &wgpu::Device,
    pipeline_layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    label: &str,
    topology: wgpu::PrimitiveTopology,
    depth_write: bool,
    depth_compare: wgpu::CompareFunction,
    blend: wgpu::BlendState,
    cull_mode: Option<wgpu::Face>,
    vertex_entry: &str,
    fragment_entry: &str,
    vertex_buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
) -> wgpu::RenderPipeline {
    let targets = [Some(wgpu::ColorTargetState {
        format: color_format,
        blend: Some(blend),
        write_mask: wgpu::ColorWrites::ALL,
    })];

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(vertex_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: vertex_buffers,
        },
        primitive: wgpu::PrimitiveState {
            topology,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: depth_format,
            depth_write_enabled: Some(depth_write),
            depth_compare: Some(depth_compare),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fragment_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn build_grid() -> Vec<Vertex> {
    const EXTENT: f32 = 10.0;
    const MAJOR_COLOR: [f32; 4] = [0.25, 0.27, 0.33, 1.0];
    const AXIS_X_COLOR: [f32; 4] = [0.72, 0.28, 0.28, 1.0];
    const AXIS_Z_COLOR: [f32; 4] = [0.28, 0.46, 0.78, 1.0];

    let mut vertices = Vec::with_capacity(21 * 4);
    for i in -10..=10 {
        let offset = i as f32;

        // Lines parallel to Z, offset along X.
        let color = if i == 0 { AXIS_Z_COLOR } else { MAJOR_COLOR };
        vertices.push(helper_vertex(Vec3::new(offset, 0.0, -EXTENT), color));
        vertices.push(helper_vertex(Vec3::new(offset, 0.0, EXTENT), color));

        // Lines parallel to X, offset along Z.
        let color = if i == 0 { AXIS_X_COLOR } else { MAJOR_COLOR };
        vertices.push(helper_vertex(Vec3::new(-EXTENT, 0.0, offset), color));
        vertices.push(helper_vertex(Vec3::new(EXTENT, 0.0, offset), color));
    }
    vertices
}

#[cfg(test)]
mod tests {
    use super::*;
    use nuts_core::{AlphaMode, ColliderBounds, TerrainLayer};

    fn bounds(vertices: &[Vertex]) -> (Vec3, Vec3) {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for vertex in vertices {
            let position = Vec3::from(vertex.position);
            min = min.min(position);
            max = max.max(position);
        }
        (min, max)
    }

    fn cube_item() -> RenderItem {
        RenderItem::new(
            Mat4::from_translation(Vec3::new(2.0, 3.0, 4.0)),
            PrimitiveKind::Cube,
            [0.5, 0.25, 0.1, 1.0],
        )
    }

    #[test]
    fn grid_has_expected_vertex_count() {
        assert_eq!(build_grid().len(), 21 * 4);
    }

    #[test]
    fn cube_is_centered_unit_geometry() {
        let (min, max) = bounds(&CUBE_VERTICES);
        assert_eq!(min, Vec3::splat(-0.5));
        assert_eq!(max, Vec3::splat(0.5));
    }

    #[test]
    fn cube_has_per_face_normals_and_uvs() {
        for face in 0..6 {
            let normal = Vec3::from(CUBE_VERTICES[face * 6].normal);
            assert!((normal.length() - 1.0).abs() < 1.0e-6);
            for corner in 0..6 {
                let vertex = CUBE_VERTICES[face * 6 + corner];
                assert_eq!(Vec3::from(vertex.normal), normal);
                assert!((0.0..=1.0).contains(&vertex.uv[0]));
                assert!((0.0..=1.0).contains(&vertex.uv[1]));
            }
            assert_eq!(CUBE_VERTICES[face * 6].uv, [0.0, 0.0]);
            assert_eq!(CUBE_VERTICES[face * 6 + 2].uv, [1.0, 1.0]);
        }
    }

    #[test]
    fn plane_lies_on_the_xz_plane() {
        let (min, max) = bounds(&PLANE_VERTICES);
        assert_eq!(min, Vec3::new(-0.5, 0.0, -0.5));
        assert_eq!(max, Vec3::new(0.5, 0.0, 0.5));
        assert_eq!(PLANE_VERTICES[0].normal, [0.0, 1.0, 0.0]);
    }

    #[test]
    fn sprite_lies_on_the_xy_plane() {
        let (min, max) = bounds(&SPRITE_VERTICES);
        assert_eq!(min, Vec3::new(-0.5, -0.5, 0.0));
        assert_eq!(max, Vec3::new(0.5, 0.5, 0.0));
        assert_eq!(SPRITE_VERTICES[0].normal, [0.0, 0.0, 1.0]);
    }

    #[test]
    fn scene_geometry_uses_item_matrices_and_colors() {
        let vertices = build_scene_vertices(&[cube_item()]);

        assert_eq!(vertices.len(), CUBE_VERTICES.len());
        assert_eq!(vertices[0].position, [1.5, 3.5, 4.5]);
        assert!((vertices[0].color[0] - 0.5).abs() < 1.0e-6);
        assert!(build_selection_vertices(&[cube_item()], &[]).is_empty());
    }

    #[test]
    fn uv_rect_remaps_vertex_uvs() {
        let item = cube_item().with_uv_rect([0.25, 0.5, 0.75, 1.0]);
        let vertices = build_scene_vertices(&[item]);

        assert_eq!(vertices[0].uv, [0.25, 0.5]);
        assert_eq!(vertices[2].uv, [0.75, 1.0]);
        assert!((vertices[1].uv[0] - 0.75).abs() < 1.0e-6);
    }

    #[test]
    fn unlit_items_keep_their_own_shading_flag() {
        let lit = build_scene_vertices(&[cube_item()]);
        assert_eq!(lit[0].unlit, 0.0);

        let unlit = build_scene_vertices(&[cube_item().with_unlit(true)]);
        assert_eq!(unlit[0].unlit, 1.0);

        let sprite = RenderItem::new(Mat4::IDENTITY, PrimitiveKind::SpriteQuad, [1.0; 4]);
        assert!(sprite.unlit);
    }

    #[test]
    fn normals_follow_the_world_matrix() {
        let item = RenderItem::new(
            Mat4::from_rotation_y(std::f32::consts::FRAC_PI_2),
            PrimitiveKind::Cube,
            [1.0; 4],
        );
        let vertices = build_scene_vertices(&[item]);
        let normal = Vec3::from(vertices[0].normal);
        assert!(normal.distance(Vec3::new(0.0, 1.0, 0.0)) < 1.0e-6);

        let rotated = RenderItem::new(
            Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2),
            PrimitiveKind::Plane,
            [1.0; 4],
        );
        let vertices = build_scene_vertices(&[rotated]);
        let normal = Vec3::from(vertices[0].normal);
        assert!(normal.distance(Vec3::new(0.0, 0.0, 1.0)) < 1.0e-6);
    }

    #[test]
    fn selected_items_produce_a_wireframe_box() {
        let mut item = RenderItem::new(Mat4::IDENTITY, PrimitiveKind::Plane, [1.0, 1.0, 1.0, 1.0]);
        item.selected = true;
        let vertices = build_selection_vertices(&[item], &[]);
        assert_eq!(vertices.len(), CUBE_EDGES.len() * 2);
        assert_eq!(vertices[0].color, SELECTION_COLOR);
        assert_eq!(vertices[0].position, [-0.5, -0.5, -0.5]);
    }

    #[test]
    fn custom_mesh_geometry_and_selection_use_the_mesh_bounds() {
        let mesh = MeshAsset::load_obj_from_str(
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n",
        )
        .expect("parse triangle");
        let mut item = RenderItem::new(
            Mat4::from_translation(Vec3::new(0.0, 2.0, 0.0)),
            PrimitiveKind::Cube,
            [0.5, 0.5, 0.5, 1.0],
        )
        .with_mesh(Some("triangle.obj".to_owned()));
        item.selected = true;

        let mut vertices = Vec::new();
        append_mesh_vertices(&item, &mesh, &mut vertices);
        assert_eq!(vertices.len(), 3);
        assert_eq!(vertices[1].position, [1.0, 2.0, 0.0]);
        assert_eq!(vertices[1].uv, [1.0, 1.0]);
        let normal = Vec3::from(vertices[0].normal);
        assert!((normal - Vec3::Z).length() < 1.0e-6);

        let selection =
            build_selection_vertices(std::slice::from_ref(&item), &[Some(Arc::new(mesh))]);
        assert_eq!(selection.len(), CUBE_EDGES.len() * 2);
        let (min, max) = bounds(&selection);
        assert!((min - Vec3::new(0.0, 2.0, 0.0)).length() < 1.0e-5);
        assert!((max - Vec3::new(1.0, 3.0, 0.0)).length() < 1.0e-5);
    }

    #[test]
    fn collider_wireframes_use_green_box_and_sphere_geometry() {
        let ground = Collider::box_collider(Vec3::new(0.5, 0.05, 0.5))
            .with_offset(Vec3::new(0.0, -0.05, 0.0));
        let wireframes = [ColliderWireframe {
            world_matrix: Mat4::from_scale(Vec3::new(20.0, 1.0, 20.0)),
            collider: ground,
            selected: false,
            editing: false,
            mesh_collider: None,
        }];
        let vertices = build_collider_vertices(&wireframes);
        assert_eq!(vertices.len(), CUBE_EDGES.len() * 2);
        assert_eq!(vertices[0].color, COLLIDER_UNSELECTED_COLOR);
        assert_eq!(vertices[0].unlit, 1.0);

        let (min, max) = bounds(&vertices);
        assert!(
            (min - Vec3::new(-10.08, -0.104, -10.08)).length() < 1.0e-4,
            "min={min:?}"
        );
        assert!(
            (max - Vec3::new(10.08, 0.004, 10.08)).length() < 1.0e-4,
            "max={max:?}"
        );

        let sphere = [ColliderWireframe {
            world_matrix: Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0)),
            collider: Collider::sphere(0.75),
            selected: true,
            editing: false,
            mesh_collider: None,
        }];
        let vertices = build_collider_vertices(&sphere);
        assert_eq!(vertices.len(), 3 * SPHERE_RING_SEGMENTS * 2);
        assert_eq!(vertices[0].color, COLLIDER_COLOR);
        let (min, max) = bounds(&vertices);
        assert!(
            (min - Vec3::new(0.246, 1.246, 2.246)).length() < 1.0e-4,
            "min={min:?}"
        );
        assert!(
            (max - Vec3::new(1.754, 2.754, 3.754)).length() < 1.0e-4,
            "max={max:?}"
        );
    }

    #[test]
    fn collider_wireframes_render_capsule_rings_lines_and_domes() {
        let capsule = [ColliderWireframe {
            world_matrix: Mat4::from_translation(Vec3::new(0.0, 3.0, 0.0)),
            collider: Collider::capsule(0.5, 1.0),
            selected: true,
            editing: true,
            mesh_collider: None,
        }];
        let vertices = build_collider_vertices(&capsule);
        let expected = (CAPSULE_RING_SEGMENTS * 2 * 2) + (4 * 2) + (4 * CAPSULE_DOME_SEGMENTS * 2);
        assert_eq!(vertices.len(), expected);
        assert_eq!(vertices[0].color, COLLIDER_EDIT_COLOR);
        let (min, max) = bounds(&vertices);
        assert!(
            (min - Vec3::new(-0.504, 1.492, -0.504)).length() < 1.0e-4,
            "min={min:?}"
        );
        assert!(
            (max - Vec3::new(0.504, 4.508, 0.504)).length() < 1.0e-4,
            "max={max:?}"
        );
    }

    #[test]
    fn trigger_colliders_use_cyan_wireframe() {
        let trigger = [ColliderWireframe {
            world_matrix: Mat4::IDENTITY,
            collider: Collider::sphere(1.0).as_trigger(),
            selected: true,
            editing: false,
            mesh_collider: None,
        }];
        let vertices = build_collider_vertices(&trigger);
        assert_eq!(vertices[0].color, COLLIDER_TRIGGER_COLOR);

        let unselected = [ColliderWireframe {
            collider: Collider::sphere(1.0).as_trigger(),
            selected: false,
            ..trigger[0].clone()
        }];
        let vertices = build_collider_vertices(&unselected);
        assert_eq!(vertices[0].color, COLLIDER_UNSELECTED_COLOR);
    }

    #[test]
    fn mesh_collider_wireframes_draw_every_shape_with_offsets() {
        let cube = MeshColliderGeometry::for_primitive(PrimitiveKind::Cube).expect("cube");
        let mesh_entry = [ColliderWireframe {
            world_matrix: Mat4::from_translation(Vec3::new(0.0, 2.0, 0.0)),
            collider: Collider::mesh_collider(),
            selected: true,
            editing: false,
            mesh_collider: Some(Arc::new(cube)),
        }];
        let vertices = build_collider_vertices(&mesh_entry);
        assert_eq!(vertices.len(), 18 * 2);
        assert_eq!(vertices[0].color, COLLIDER_COLOR);
        let (min, max) = bounds(&vertices);
        assert!((min - Vec3::new(-0.5, 1.5, -0.5)).length() < 0.01);
        assert!((max - Vec3::new(0.5, 2.5, 0.5)).length() < 0.01);

        let plane = MeshColliderGeometry::for_primitive(PrimitiveKind::Plane).expect("plane");
        let entries = [
            ColliderWireframe {
                world_matrix: Mat4::IDENTITY,
                collider: Collider::mesh_collider(),
                selected: false,
                editing: false,
                mesh_collider: Some(Arc::new(plane)),
            },
            ColliderWireframe {
                world_matrix: Mat4::IDENTITY,
                collider: Collider::mesh_collider().as_trigger(),
                selected: false,
                editing: false,
                mesh_collider: None,
            },
            ColliderWireframe {
                world_matrix: Mat4::IDENTITY,
                collider: Collider::box_collider(Vec3::splat(0.5)),
                selected: false,
                editing: false,
                mesh_collider: None,
            },
            ColliderWireframe {
                world_matrix: Mat4::IDENTITY,
                collider: Collider::sphere(0.5),
                selected: false,
                editing: false,
                mesh_collider: None,
            },
            ColliderWireframe {
                world_matrix: Mat4::IDENTITY,
                collider: Collider::capsule(0.5, 0.5),
                selected: false,
                editing: false,
                mesh_collider: None,
            },
        ];
        let vertices = build_collider_vertices(&entries);
        assert_eq!(vertices[0].color, COLLIDER_UNSELECTED_COLOR);
        assert!(!vertices.is_empty());
    }

    #[test]
    fn collider_bounds_helper_matches_the_solver() {
        let bounds = ColliderBounds {
            center: Vec3::new(1.0, 2.0, 3.0),
            half_extents: Vec3::splat(0.5),
            radius: None,
        };
        assert_eq!(bounds.min(), Vec3::new(0.5, 1.5, 2.5));
        assert_eq!(bounds.max(), Vec3::new(1.5, 2.5, 3.5));
    }

    #[test]
    fn scene_uniform_layout_matches_the_wgsl_definition() {
        assert_eq!(std::mem::size_of::<GpuLight>(), 64);
        assert_eq!(std::mem::size_of::<SceneUniforms>(), 1568);
        assert_eq!(std::mem::offset_of!(SceneUniforms, view_proj), 0);
        assert_eq!(std::mem::offset_of!(SceneUniforms, cascade_view_proj), 64);
        assert_eq!(std::mem::offset_of!(SceneUniforms, inverse_view_proj), 256);
        assert_eq!(std::mem::offset_of!(SceneUniforms, camera_pos), 320);
        assert_eq!(std::mem::offset_of!(SceneUniforms, ambient), 336);
        assert_eq!(std::mem::offset_of!(SceneUniforms, env_sky), 352);
        assert_eq!(std::mem::offset_of!(SceneUniforms, env_horizon), 368);
        assert_eq!(std::mem::offset_of!(SceneUniforms, env_ground), 384);
        assert_eq!(std::mem::offset_of!(SceneUniforms, env_fog), 400);
        assert_eq!(std::mem::offset_of!(SceneUniforms, env_params), 416);
        assert_eq!(std::mem::offset_of!(SceneUniforms, env_params2), 432);
        assert_eq!(std::mem::offset_of!(SceneUniforms, env_sun), 448);
        assert_eq!(std::mem::offset_of!(SceneUniforms, camera_forward), 464);
        assert_eq!(std::mem::offset_of!(SceneUniforms, shadow_params), 480);
        assert_eq!(std::mem::offset_of!(SceneUniforms, cascade_splits), 496);
        assert_eq!(std::mem::offset_of!(SceneUniforms, cascade_params), 512);
        assert_eq!(std::mem::offset_of!(SceneUniforms, light_count), 528);
        assert_eq!(std::mem::offset_of!(SceneUniforms, lights), 544);
        assert_eq!(std::mem::size_of::<ShadowUniforms>(), 64);
        assert_eq!(std::mem::size_of::<PostUniforms>(), 112);
        assert_eq!(std::mem::size_of::<BloomUniforms>(), 32);
        assert_eq!(std::mem::size_of::<WaterUniforms>(), 384);
        assert_eq!(MAX_LIGHTS, 16);
    }

    #[test]
    fn transparent_double_sided_items_get_their_own_batch() {
        let mut material = MaterialAsset::default();
        material.alpha_mode = AlphaMode::Transparent;
        material.double_sided = true;
        let item = RenderItem::from_material(Mat4::IDENTITY, PrimitiveKind::Cube, &material);
        assert!(item.transparent);
        assert!(item.double_sided);
        let key = item_batch_key(&item, MeshId::primitive(PrimitiveKind::Cube), true);
        assert!(key.transparent);
        assert!(key.double_sided);
    }

    #[test]
    fn mip_chain_halves_each_level_and_averages_rgba() {
        assert_eq!(mip_level_count(128, 128), 8);
        assert_eq!(mip_level_count(1, 1), 1);
        assert_eq!(mip_level_count(4, 2), 3);
        let pixels = [
            255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
        ];
        let (width, height, next) = downsample_rgba(&pixels, 2, 2);
        assert_eq!((width, height), (1, 1));
        assert_eq!(next, vec![127, 127, 127, 255]);
    }

    #[test]
    fn directional_shadow_projection_keeps_the_target_near_the_center() {
        let light = ResolvedLight {
            entity_id: EntityId(1),
            position: Vec3::new(0.0, 10.0, 0.0),
            direction: Vec3::new(0.0, -1.0, 0.0),
            kind: LightKind::Directional,
            color: [1.0; 3],
            intensity: 1.0,
            cast_shadows: true,
        };
        let matrix = directional_shadow_matrix(&light, Vec3::ZERO, 20.0);
        let clip = matrix * Vec4::new(0.0, 0.0, 0.0, 1.0);
        assert!(clip.w > 0.0);
        assert!(clip.x.abs() / clip.w < 1.0e-4);
        assert!(clip.y.abs() / clip.w < 1.0e-4);
        assert!((0.0..=1.0).contains(&(clip.z / clip.w)));
    }

    #[test]
    fn material_params_reach_lit_vertices_and_clamp() {
        let vertices = build_scene_vertices(&[cube_item()
            .with_pbr(0.8, 0.2, 0.6)
            .with_alpha_cutoff(0.25)
            .with_emission([1.0, 2.0, 3.0])]);
        assert!((vertices[0].metallic - 0.8).abs() < 1.0e-6);
        assert!((vertices[0].smoothness - 0.2).abs() < 1.0e-6);
        assert!((vertices[0].reflectance - 0.6).abs() < 1.0e-6);
        assert!((vertices[0].alpha_cutoff - 0.25).abs() < 1.0e-6);
        assert_eq!(vertices[0].emission, [1.0, 2.0, 3.0]);

        let clamped = build_scene_vertices(&[cube_item().with_pbr(-1.0, 2.0, 3.0)]);
        assert_eq!(clamped[0].metallic, 0.0);
        assert_eq!(clamped[0].smoothness, 1.0);
        assert_eq!(clamped[0].reflectance, 1.0);
    }

    #[test]
    fn render_items_carry_resolved_material_properties() {
        let gold = RenderItem::from_material(
            Mat4::IDENTITY,
            PrimitiveKind::Cube,
            &MaterialAsset::brushed_gold(),
        );
        assert!((gold.metallic - 0.92).abs() < 1.0e-6);
        assert!((gold.smoothness - 0.85).abs() < 1.0e-6);
        assert!((gold.reflectance - 0.9).abs() < 1.0e-6);
        assert!(!gold.unlit);

        let neon = RenderItem::from_material(
            Mat4::IDENTITY,
            PrimitiveKind::Cube,
            &MaterialAsset::neon_cyber(),
        );
        assert!(neon.emission[0] > 0.0 && neon.emission[2] > 0.0);

        let badge = RenderItem::from_material(
            Mat4::IDENTITY,
            PrimitiveKind::SpriteQuad,
            &MaterialAsset::badge_sprite(),
        );
        assert!(badge.unlit);
        assert!((badge.alpha_cutoff - 0.05).abs() < 1.0e-6);
        assert_eq!(
            badge.texture_path.as_deref(),
            Some("assets/textures/badge_star.png")
        );

        let floor = RenderItem::from_material(
            Mat4::IDENTITY,
            PrimitiveKind::Plane,
            &MaterialAsset::checker_floor(),
        );
        assert_eq!(floor.uv_rect, [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(
            floor.normal_map_path.as_deref(),
            Some("assets/textures/checker_normal.png")
        );
    }

    #[test]
    fn light_gizmos_draw_icons_and_selected_range_rings() {
        let gizmo = LightGizmoItem {
            world_matrix: Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0)),
            kind: LightKind::Point { range: 5.0 },
            color: [1.0, 0.8, 0.6],
            enabled: true,
            selected: true,
        };
        let vertices = build_light_gizmo_vertices(&[gizmo]);
        // 12 icon edges plus three 32-segment range circles.
        assert_eq!(vertices.len(), (12 + 3 * 32) * 2);
        assert_eq!(vertices[0].unlit, 1.0);
        let (min, max) = bounds(&vertices);
        assert!((min - Vec3::new(-4.0, -3.0, -2.0)).length() < 1.0e-4);
        assert!((max - Vec3::new(6.0, 7.0, 8.0)).length() < 1.0e-4);

        let mut unselected = gizmo;
        unselected.selected = false;
        let icon_only = build_light_gizmo_vertices(&[unselected]);
        assert_eq!(icon_only.len(), 12 * 2);
    }

    #[test]
    fn spot_light_gizmo_extends_along_its_forward_axis() {
        let gizmo = LightGizmoItem {
            world_matrix: Mat4::IDENTITY,
            kind: LightKind::Spot {
                range: 4.0,
                inner_angle_deg: 20.0,
                outer_angle_deg: 35.0,
            },
            color: [0.9, 0.95, 1.0],
            enabled: true,
            selected: true,
        };
        let vertices = build_light_gizmo_vertices(&[gizmo]);
        let (min, max) = bounds(&vertices);
        // The cone opens toward -Z, so the minimum Z is roughly -4.
        assert!(min.z <= -3.9, "spot cone must extend along -Z, min={min:?}");
        assert!(max.z > 0.0);
        let outer_radius = 4.0 * 35.0_f32.to_radians().tan();
        assert!((min.x + outer_radius).abs() < 0.05);
        assert!((max.x - outer_radius).abs() < 0.05);
    }

    #[test]
    fn normal_textures_use_a_linear_format_and_flat_default_bytes() {
        assert_eq!(ALBEDO_TEXTURE_FORMAT, wgpu::TextureFormat::Rgba8UnormSrgb);
        assert_eq!(NORMAL_TEXTURE_FORMAT, wgpu::TextureFormat::Rgba8Unorm);
        assert_eq!(FLAT_NORMAL_RGBA, [128, 128, 255, 255]);
    }

    fn mixed_layer_terrain() -> TerrainComponent {
        let mut grass = TerrainLayer::new("Grass", "assets/grass.png");
        grass.tint_color = [1.0, 1.0, 1.0, 1.0];
        grass.normal_map_path = Some("assets/grass_normal.png".to_owned());
        grass.roughness = 0.91;
        grass.metallic = 0.05;
        grass.normal_strength = 1.25;
        grass.uv_scale = 0.5;

        let mut dirt = TerrainLayer::new("Dirt", "");
        dirt.tint_color = [0.6, 0.6, 0.6, 1.0];
        dirt.normal_map_path = Some(String::new());
        dirt.roughness = 0.88;
        dirt.metallic = 0.0;
        dirt.normal_strength = 1.0;
        dirt.uv_scale = 0.35;

        let mut rock = TerrainLayer::new("Rock", "assets/rock.png");
        rock.tint_color = [0.9, 0.9, 0.9, 1.0];
        rock.roughness = 0.72;
        rock.metallic = 0.1;
        rock.normal_strength = 1.5;
        rock.uv_scale = 1.75;

        let mut terrain = TerrainComponent::default();
        terrain.revision = 36;
        terrain.layers = vec![grass, dirt, rock];
        terrain
    }

    #[test]
    fn terrain_layer_slots_resolve_independently() {
        let terrain = mixed_layer_terrain();
        let descriptor = terrain_layer_binding_descriptor(&terrain);

        assert_eq!(
            descriptor.albedo_slots,
            [
                TerrainAlbedoSlot::Texture("assets/grass.png".to_owned()),
                TerrainAlbedoSlot::WhiteFallback,
                TerrainAlbedoSlot::Texture("assets/rock.png".to_owned()),
                TerrainAlbedoSlot::WhiteFallback,
            ]
        );
        assert_eq!(
            descriptor.normal_slots,
            [
                TerrainNormalSlot::Texture("assets/grass_normal.png".to_owned()),
                TerrainNormalSlot::FlatNormalFallback,
                TerrainNormalSlot::FlatNormalFallback,
                TerrainNormalSlot::FlatNormalFallback,
            ]
        );
        assert_eq!(descriptor.uniforms.layer_flags, [3, 0, 1, 0]);
        assert_eq!(descriptor.uniforms.layer_tints[0], [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(descriptor.uniforms.layer_tints[1], [0.6, 0.6, 0.6, 1.0]);
        assert_eq!(descriptor.uniforms.layer_tints[2], [0.9, 0.9, 0.9, 1.0]);
        assert_eq!(descriptor.uniforms.layer_tints[3], [1.0; 4]);
        assert_eq!(descriptor.uniforms.layer_params[0], [0.91, 0.05, 1.25, 0.5]);
        assert_eq!(descriptor.uniforms.layer_params[1], [0.88, 0.0, 1.0, 0.35]);
        assert_eq!(descriptor.uniforms.layer_params[2], [0.72, 0.1, 1.5, 1.75]);
        assert_eq!(descriptor.uniforms.layer_params[3], [0.75, 0.0, 1.0, 0.25]);

        assert_eq!(std::mem::size_of::<GpuTerrainLayers>(), 144);
        assert_eq!(std::mem::offset_of!(GpuTerrainLayers, layer_tints), 0);
        assert_eq!(std::mem::offset_of!(GpuTerrainLayers, layer_params), 64);
        assert_eq!(std::mem::offset_of!(GpuTerrainLayers, layer_flags), 128);
        let base = std::ptr::addr_of!(descriptor.uniforms) as usize;
        for index in 0..4 {
            assert_eq!(
                std::ptr::addr_of!(descriptor.uniforms.layer_tints[index]) as usize - base,
                index * 16
            );
            assert_eq!(
                std::ptr::addr_of!(descriptor.uniforms.layer_params[index]) as usize - base,
                64 + index * 16
            );
            assert_eq!(
                std::ptr::addr_of!(descriptor.uniforms.layer_flags[index]) as usize - base,
                128 + index * 4
            );
        }
    }

    fn evaluate_terrain_albedo(
        descriptor: &TerrainLayerBindingDescriptor,
        weights: [f32; 4],
        mut sample: impl FnMut(usize, &str, f32) -> [f32; 3],
    ) -> ([f32; 3], Vec<(usize, String, f32)>) {
        let raw = weights.map(|value| value.max(0.0));
        let weight_sum = (raw[0] + raw[1] + raw[2] + raw[3]).max(0.0001);
        let mut albedo = [0.0f32; 3];
        let mut sampled = Vec::new();
        for index in 0..4 {
            let weight = raw[index] / weight_sum;
            if weight <= 0.001 {
                continue;
            }
            let (path, rgb) = match &descriptor.albedo_slots[index] {
                TerrainAlbedoSlot::Texture(path) => (
                    path.clone(),
                    sample(index, path, descriptor.uniforms.layer_params[index][3]),
                ),
                TerrainAlbedoSlot::WhiteFallback => (
                    String::new(),
                    sample(index, "", descriptor.uniforms.layer_params[index][3]),
                ),
            };
            let tint = descriptor.uniforms.layer_tints[index];
            for channel in 0..3 {
                albedo[channel] += rgb[channel] * tint[channel] * weight;
            }
            sampled.push((index, path, descriptor.uniforms.layer_params[index][3]));
        }
        (albedo, sampled)
    }

    #[test]
    fn terrain_mixed_layer_blend_skips_zero_weight_layers() {
        let terrain = mixed_layer_terrain();
        let descriptor = terrain_layer_binding_descriptor(&terrain);

        let (layer_one, calls) =
            evaluate_terrain_albedo(&descriptor, [0.0, 1.0, 0.0, 0.0], |index, _, _| {
                assert_ne!(index, 0, "zero-weight Layer 0 must not contribute");
                [1.0, 1.0, 1.0]
            });
        assert_eq!(calls, vec![(1, String::new(), 0.35)]);
        assert_eq!(layer_one, [0.6, 0.6, 0.6]);

        let rock_rgb = [0.8, 0.2, 0.1];
        let (layer_two, calls) = evaluate_terrain_albedo(
            &descriptor,
            [0.0, 0.0, 1.0, 0.0],
            |index, path, uv_scale| {
                assert_eq!(index, 2, "only Layer 2 should be sampled");
                assert_eq!(path, "assets/rock.png");
                assert_eq!(uv_scale, 1.75);
                rock_rgb
            },
        );
        assert_eq!(calls, vec![(2, "assets/rock.png".to_owned(), 1.75)]);
        assert_eq!(
            layer_two,
            [rock_rgb[0] * 0.9, rock_rgb[1] * 0.9, rock_rgb[2] * 0.9,]
        );
    }

    #[test]
    fn render_items_default_to_flat_normals_and_unit_strength() {
        let item = cube_item();
        assert!(item.normal_map_path.is_none());
        assert!((item.normal_strength - 1.0).abs() < 1.0e-6);
        let item = item
            .with_normal_map(Some("assets/textures/crate_box_normal.png".to_owned()))
            .with_normal_strength(2.25);
        assert_eq!(
            item.normal_map_path.as_deref(),
            Some("assets/textures/crate_box_normal.png")
        );
        assert!((item.normal_strength - 2.25).abs() < 1.0e-6);
    }

    #[test]
    fn primitive_vertices_keep_valid_tangents_and_normal_strength() {
        let item = cube_item()
            .with_normal_map(Some("assets/textures/crate_box_normal.png".to_owned()))
            .with_normal_strength(1.5);
        let vertices = build_scene_vertices(&[item]);
        for (index, vertex) in vertices.iter().enumerate() {
            let tangent = Vec3::from(vertex.tangent);
            let normal = Vec3::from(vertex.normal);
            assert!(
                (tangent.length() - 1.0).abs() < 1.0e-5,
                "vertex {index} tangent length was {}",
                tangent.length()
            );
            assert!(
                tangent.dot(normal).abs() < 1.0e-4,
                "vertex {index} tangent must be orthogonal to its normal"
            );
            assert!(tangent.is_finite());
            assert!((vertex.normal_strength - 1.5).abs() < 1.0e-6);
        }
    }

    #[test]
    fn scene_batches_are_split_by_albedo_and_normal_map() {
        let mut batches = Vec::new();
        let albedo = Some("assets/textures/crate_box.png".to_owned());
        let normal = Some("assets/textures/crate_box_normal.png".to_owned());
        let first = cube_item().with_texture(albedo.clone());
        let second = first.clone().with_normal_map(normal.clone());
        append_item_to_batches(&first, None, &mut batches);
        append_item_to_batches(&second, None, &mut batches);
        append_item_to_batches(&first, None, &mut batches);
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].texture_key, albedo);
        assert!(batches[0].normal_map_key.is_none());
        assert_eq!(batches[1].normal_map_key, normal);
        assert!(!batches[0].vertices.is_empty());
        assert!(!batches[1].vertices.is_empty());
    }

    #[test]
    fn thousand_shared_render_items_plan_one_instanced_batch() {
        let albedo = Some("assets/textures/crate_box.png".to_owned());
        let normal = Some("assets/textures/crate_box_normal.png".to_owned());
        let mut records = Vec::with_capacity(1000);
        for index in 0..1000 {
            let item = cube_item()
                .with_texture(albedo.clone())
                .with_normal_map(normal.clone())
                .with_uv_rect([0.0, 0.0, 1.0, 1.0]);
            let mut item = item;
            item.world_matrix = Mat4::from_translation(Vec3::new(index as f32, 0.0, 0.0));
            records.push(InstanceRecord {
                key: item_batch_key(&item, MeshId::primitive(PrimitiveKind::Cube), true),
                instance: instance_from_item(&item),
                depth: index as f32,
            });
        }
        records.sort_by(|a, b| a.key.cmp(&b.key));
        let batches = build_instance_batches(&records);
        let stats = RenderStats {
            draw_calls: batches.len() as u32,
            total_instances: records.len() as u32,
            culled_instances: 0,
            shadow_draw_calls: 0,
            transparent_draw_calls: 0,
            triangles: 0,
        };
        assert_eq!(stats.draw_calls, 1);
        assert_eq!(stats.total_instances, 1000);
        assert_eq!(batches[0].instance_count(), 1000);
        assert_eq!(batches[0].instance_start, 0);
        assert_eq!(batches[0].instance_end, 1000);
    }

    #[test]
    fn gpu_instance_layout_matches_the_vertex_shader_buffers() {
        assert_eq!(std::mem::size_of::<GpuMeshVertex>(), 44);
        assert_eq!(std::mem::size_of::<GpuInstance>(), 144);
        assert_eq!(std::mem::offset_of!(GpuInstance, model_col0), 0);
        assert_eq!(std::mem::offset_of!(GpuInstance, base_color), 64);
        assert_eq!(std::mem::offset_of!(GpuInstance, material_params), 80);
        assert_eq!(std::mem::offset_of!(GpuInstance, extra_params), 96);
        assert_eq!(std::mem::offset_of!(GpuInstance, emission), 112);
        assert_eq!(std::mem::offset_of!(GpuInstance, uv_rect), 128);
    }

    #[test]
    fn skinned_shadow_vertex_layout_matches_gpu_skinned_vertex() {
        let attribute = |location: u32| {
            SKINNED_MESH_ATTRIBUTES
                .iter()
                .find(|attribute| attribute.shader_location == location)
                .expect("skinned mesh attribute")
        };
        assert_eq!(
            attribute(0).offset as usize,
            std::mem::offset_of!(GpuSkinnedVertex, position)
        );
        assert_eq!(
            attribute(13).offset as usize,
            std::mem::offset_of!(GpuSkinnedVertex, joint_indices)
        );
        assert_eq!(
            attribute(14).offset as usize,
            std::mem::offset_of!(GpuSkinnedVertex, joint_weights)
        );
        assert_eq!(
            std::mem::size_of::<GpuSkinnedVertex>(),
            76,
            "shadow and visible skinned pipelines require this interleaved stride"
        );
    }
}
