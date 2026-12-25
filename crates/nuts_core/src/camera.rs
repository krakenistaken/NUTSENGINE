use glam::camera::rh::{proj::directx, view};
use glam::{Mat4, Vec3, Vec4};
use serde::{Deserialize, Serialize};

/// Default vertical field of view (60 degrees) in radians.
pub const DEFAULT_FOV_Y: f32 = std::f32::consts::FRAC_PI_3;

/// Default vertical size of the orthographic view volume, in world units.
pub const DEFAULT_ORTHO_SIZE: f32 = 10.0;

/// Describes how a [`Camera`] projects the world onto the viewport.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ProjectionMode {
    /// Perspective projection with a vertical field of view in radians.
    Perspective { fov_y: f32, near: f32, far: f32 },
    /// Orthographic projection with a vertical view size in world units.
    Orthographic { size: f32, near: f32, far: f32 },
}

impl Default for ProjectionMode {
    fn default() -> Self {
        Self::Perspective {
            fov_y: DEFAULT_FOV_Y,
            near: 0.1,
            far: 20000.0,
        }
    }
}

impl ProjectionMode {
    /// Returns `true` when this is a perspective projection.
    pub fn is_perspective(self) -> bool {
        matches!(self, Self::Perspective { .. })
    }

    /// A short human-readable label, handy for editor status text.
    pub fn label(self) -> &'static str {
        if self.is_perspective() {
            "Perspective"
        } else {
            "Orthographic"
        }
    }
}

/// A simple look-at camera used by the editor and runtime.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Camera {
    pub position: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub projection: ProjectionMode,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            position: Vec3::new(5.0, 3.5, 7.0),
            target: Vec3::new(0.0, 0.5, 0.0),
            up: Vec3::Y,
            projection: ProjectionMode::default(),
        }
    }
}

impl Camera {
    pub fn new(position: Vec3, target: Vec3) -> Self {
        Self {
            position,
            target,
            ..Self::default()
        }
    }

    /// The normalized direction the camera is looking in.
    pub fn forward(&self) -> Vec3 {
        (self.target - self.position).normalize_or_zero()
    }

    /// Camera-relative `(forward, right, up)` vectors.
    ///
    /// `right` and `up` are orthonormalized against the look direction, which
    /// is exactly what camera-facing particle quads need.
    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let forward = self.forward();
        let right = forward.cross(self.up).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        (forward, right, up)
    }

    /// Right-handed view matrix mapping world space into camera space.
    pub fn view(&self) -> Mat4 {
        view::look_at_mat4(self.position, self.target, self.up)
    }

    /// Projection matrix for the given viewport aspect ratio (`width / height`).
    ///
    /// The returned matrix maps depth to the `0..1` range expected by wgpu.
    pub fn projection(&self, aspect: f32) -> Mat4 {
        let aspect = aspect.max(1.0e-4);
        match self.projection {
            ProjectionMode::Perspective { fov_y, near, far } => {
                directx::perspective(fov_y, aspect, near, far)
            }
            ProjectionMode::Orthographic { size, near, far } => {
                let half_height = size.max(1.0e-4) * 0.5;
                let half_width = half_height * aspect;
                directx::orthographic(
                    -half_width,
                    half_width,
                    -half_height,
                    half_height,
                    near,
                    far,
                )
            }
        }
    }

    /// Combined projection and view matrix for the given viewport aspect ratio.
    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        self.projection(aspect) * self.view()
    }
}

/// Six normalized clipping planes extracted from a view-projection matrix.
///
/// Planes point inward, so a point is inside the frustum when its signed
/// distance is greater than or equal to zero. The near/far extraction follows
/// the WebGPU depth convention (`0..1`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Frustum {
    pub planes: [Vec4; 6],
}

impl Frustum {
    /// Extract the six planes using the Gribb-Hartmann method.
    pub fn from_view_proj(view_proj: Mat4) -> Self {
        let row0 = view_proj.row(0);
        let row1 = view_proj.row(1);
        let row2 = view_proj.row(2);
        let row3 = view_proj.row(3);
        let mut planes = [
            row3 + row0, // left
            row3 - row0, // right
            row3 + row1, // bottom
            row3 - row1, // top
            row2,        // near (WebGPU depth starts at 0)
            row3 - row2, // far
        ];
        for plane in &mut planes {
            let length = plane.truncate().length();
            if length > 1.0e-8 {
                *plane /= length;
            }
        }
        Self { planes }
    }

    /// `false` means the bounding sphere is completely outside a clipping plane.
    pub fn intersects_sphere(&self, center: Vec3, radius: f32) -> bool {
        let radius = radius.max(0.0);
        self.planes.iter().all(|plane| {
            plane.x * center.x + plane.y * center.y + plane.z * center.z + plane.w >= -radius
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frustum_keeps_visible_spheres_and_culls_outside_spheres() {
        let camera = Camera::new(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);
        let frustum = Frustum::from_view_proj(camera.view_proj(1.0));

        assert!(frustum.intersects_sphere(Vec3::ZERO, 0.5));
        assert!(frustum.intersects_sphere(Vec3::new(0.0, 0.0, 4.9), 0.25));
        assert!(!frustum.intersects_sphere(Vec3::new(0.0, 0.0, 7.0), 0.5));
        assert!(!frustum.intersects_sphere(Vec3::new(-100.0, 0.0, 0.0), 1.0));
        assert!(!frustum.intersects_sphere(Vec3::new(0.0, 100.0, 0.0), 1.0));
        assert!(!frustum.intersects_sphere(Vec3::new(0.0, 0.0, -30000.0), 1.0));
    }

    #[test]
    fn frustum_sphere_radius_expands_the_test() {
        let camera = Camera::new(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);
        let frustum = Frustum::from_view_proj(camera.view_proj(1.0));
        let just_outside = Vec3::new(-6.0, 0.0, 0.0);
        assert!(!frustum.intersects_sphere(just_outside, 0.0));
        assert!(frustum.intersects_sphere(just_outside, 10.0));
    }

    #[test]
    fn matrices_are_finite_for_degenerate_aspect() {
        let camera = Camera::default();
        let view_proj = camera.view_proj(0.0);
        assert!(view_proj.is_finite());
    }

    #[test]
    fn perspective_and_orthographic_map_center_depth_into_wgpu_range() {
        let mut camera = Camera::new(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);

        let perspective = camera.view_proj(1.0) * glam::Vec4::new(0.0, 0.0, 0.0, 1.0);
        let ndc = perspective.truncate() / perspective.w;
        assert!((0.0..=1.0).contains(&ndc.z), "ndc.z was {}", ndc.z);

        camera.projection = ProjectionMode::Orthographic {
            size: 10.0,
            near: 0.1,
            far: 100.0,
        };
        let orthographic = camera.view_proj(1.0) * glam::Vec4::new(0.0, 0.0, 0.0, 1.0);
        let ndc = orthographic.truncate() / orthographic.w;
        assert!((0.0..=1.0).contains(&ndc.z), "ndc.z was {}", ndc.z);
    }
}
