//! Editor-only light gizmo data passed to [`crate::SceneRenderer`].

use glam::Mat4;
use nuts_core::LightKind;

/// One light entity icon/gizmo request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightGizmoItem {
    /// World matrix of the light entity (position and orientation).
    pub world_matrix: Mat4,
    pub kind: LightKind,
    pub color: [f32; 3],
    pub enabled: bool,
    pub selected: bool,
}
