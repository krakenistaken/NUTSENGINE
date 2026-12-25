//! wgpu-based offscreen scene renderer and egui integration helpers.

pub mod gpu;
pub mod lights;
pub mod offscreen;
pub mod particles;
pub mod scene_renderer;

pub use gpu::{FrameStatus, GpuContext, RendererError};
pub use lights::LightGizmoItem;
pub use offscreen::OffscreenTarget;
pub use particles::{
    CameraBasis, EmitterWireframe, ParticleRenderBatch, RenderedParticle, EMITTER_WIREFRAME_COLOR,
};
mod ui_font;

pub use scene_renderer::{
    collect_terrain_draws, pack_terrain_mesh, terrain_generic_material,
    terrain_layer_binding_descriptor, BoneGizmoLine, ColliderWireframe, GpuInstance, GpuMesh,
    GpuMeshVertex, GpuSkinnedMesh, GpuSkinnedVertex, RenderItem, RenderStats, SceneRenderer,
    TerrainAlbedoSlot, TerrainDraw, TerrainLayerBindingDescriptor, TerrainNormalSlot,
    TerrainPackedMesh, UiVertex, WaterDraw, WorldUiCanvas, COLLIDER_COLOR,
};

/// Renderer backend identifier.
pub const BACKEND: &str = "wgpu";
/// Renderer crate version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod shader_validation_tests {
    /// Parse and validate every WGSL source so syntax and type errors fail the
    /// test suite instead of appearing as a blank viewport at runtime.
    fn validate(name: &str, source: &str) {
        let module = naga::front::wgsl::Frontend::new()
            .parse(source)
            .unwrap_or_else(|error| panic!("{name} failed to parse: {error:?}"));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator
            .validate(&module)
            .unwrap_or_else(|error| panic!("{name} failed validation: {error:?}"));
    }

    #[test]
    fn all_wgsl_shaders_parse_and_validate() {
        validate("scene.wgsl", include_str!("scene.wgsl"));
        validate("shadow.wgsl", include_str!("shadow.wgsl"));
        validate("post.wgsl", include_str!("post.wgsl"));
        validate("bloom.wgsl", include_str!("bloom.wgsl"));
        validate("water.wgsl", include_str!("water.wgsl"));
        validate("ui.wgsl", include_str!("ui.wgsl"));
        validate("ui_world.wgsl", include_str!("ui_world.wgsl"));
    }
}
