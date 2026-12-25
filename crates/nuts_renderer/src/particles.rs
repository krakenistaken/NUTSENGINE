//! CPU-side particle render data handed to [`crate::SceneRenderer`].
//!
//! The editor and player build one [`ParticleRenderBatch`] per emitter and pass
//! them to the renderer, which expands billboards into camera-facing quads on
//! the CPU and uploads Mesh3D particles into the opaque triangle pass.

use glam::{Mat4, Vec3};
use nuts_core::{EmitterShape, ParticleBlendMode, ParticleRenderMode};

/// Camera basis used to orient billboards.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraBasis {
    pub forward: Vec3,
    pub right: Vec3,
    pub up: Vec3,
}

impl CameraBasis {
    /// Derive the basis from a scene camera.
    pub fn from_camera(camera: &nuts_core::Camera) -> Self {
        let (forward, right, up) = camera.basis();
        Self { forward, right, up }
    }
}

/// One evaluated particle ready to be drawn.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderedParticle {
    pub world_pos: Vec3,
    pub velocity: Vec3,
    pub size: f32,
    pub rotation_deg: f32,
    pub color: [f32; 4],
    pub uv_rect: [f32; 4],
}

/// One emitter's draw request for this frame.
#[derive(Debug, Clone)]
pub struct ParticleRenderBatch {
    pub blend_mode: ParticleBlendMode,
    pub render_mode: ParticleRenderMode,
    pub texture_path: Option<String>,
    pub particles: Vec<RenderedParticle>,
}

/// Cyan wireframe showing an emitter's spawn volume.
#[derive(Debug, Clone, Copy)]
pub struct EmitterWireframe {
    pub world_matrix: Mat4,
    pub shape: EmitterShape,
}

/// Color used by emitter shape helpers.
pub const EMITTER_WIREFRAME_COLOR: [f32; 4] = [0.12, 0.94, 1.0, 1.0];
