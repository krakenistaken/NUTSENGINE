//! Cascaded shadow map math shared by the renderer and tests.
//!
//! Splits use the practical split scheme (a blend of uniform and logarithmic
//! distributions). Cascade matrices are fitted to the camera slice and snapped
//! to whole shadow texels so translating the camera does not make shadows swim.

use glam::camera::rh::view;
use glam::{Mat4, Vec3, Vec4};

/// Maximum number of shadow cascades supported by the renderer.
pub const MAX_SHADOW_CASCADES: usize = 3;

/// Compute PSSM cascade split distances.
///
/// Returns three distances even when fewer cascades are active; unused entries
/// are filled with `shadow_distance` so shader range checks remain branch-free.
pub fn compute_csm_splits(
    near: f32,
    shadow_distance: f32,
    cascade_count: u32,
    lambda: f32,
) -> [f32; 3] {
    let near = near.max(0.001);
    let far = shadow_distance.max(near + 0.001);
    let count = cascade_count.clamp(1, MAX_SHADOW_CASCADES as u32);
    let lambda = lambda.clamp(0.0, 1.0);
    let mut splits = [far; MAX_SHADOW_CASCADES];
    for (index, split) in splits.iter_mut().enumerate() {
        let i = index as f32 + 1.0;
        if i > count as f32 {
            *split = far;
            continue;
        }
        let fraction = i / count as f32;
        let logarithmic = near * (far / near).powf(fraction);
        let uniform = near + (far - near) * fraction;
        *split = (lambda * logarithmic + (1.0 - lambda) * uniform).clamp(near, far);
    }
    splits
}

fn ndc_point(inverse_view_proj: Mat4, x: f32, y: f32, z: f32) -> Vec3 {
    let point = inverse_view_proj * Vec4::new(x, y, z, 1.0);
    point.truncate() / point.w.max(1e-6)
}

/// Build the eight frustum corners for one shadow slice.
///
/// `inverse_view_proj` must be the inverse of the camera's 0..1 depth
/// projection. Interpolating between the near and far plane corners is correct
/// for both perspective and orthographic cameras because the two points lie on
/// the same view ray (or share lateral offsets under orthographic projection).
pub fn csm_frustum_corners(
    inverse_view_proj: Mat4,
    camera_position: Vec3,
    camera_forward: Vec3,
    near: f32,
    far: f32,
) -> [Vec3; 8] {
    let forward = camera_forward.normalize_or(Vec3::NEG_Z);
    let near = near.max(0.0);
    let far = far.max(near + 0.001);
    let mut corners = [Vec3::ZERO; 8];
    let mut index = 0;
    for y in [-1.0f32, 1.0] {
        for x in [-1.0f32, 1.0] {
            let near_point = ndc_point(inverse_view_proj, x, y, 0.0);
            let far_point = ndc_point(inverse_view_proj, x, y, 1.0);
            let near_distance = (near_point - camera_position).dot(forward);
            let far_distance = (far_point - camera_position).dot(forward);
            let span = (far_distance - near_distance).abs().max(1e-5);
            let t_near = ((near - near_distance) / span).clamp(0.0, 1.0);
            let t_far = ((far - near_distance) / span).clamp(0.0, 1.0);
            corners[index] = near_point.lerp(far_point, t_near);
            corners[index + 4] = near_point.lerp(far_point, t_far);
            index += 1;
        }
    }
    corners
}

/// Fit an orthographic light matrix to a camera slice, snapped to texels.
pub fn compute_stabilized_cascade_matrix(
    light_direction: Vec3,
    inverse_view_proj: Mat4,
    camera_position: Vec3,
    camera_forward: Vec3,
    near: f32,
    far: f32,
    resolution: u32,
) -> Mat4 {
    let direction = light_direction.normalize_or(Vec3::NEG_Y);
    let corners = csm_frustum_corners(
        inverse_view_proj,
        camera_position,
        camera_forward,
        near,
        far,
    );
    let mut center = Vec3::ZERO;
    for corner in corners {
        center += corner;
    }
    center /= corners.len() as f32;
    if !center.is_finite() {
        return Mat4::IDENTITY;
    }

    let up = if direction.y.abs() > 0.98 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let eye = center - direction * 1000.0;
    let light_view = view::look_at_mat4(eye, center, up);

    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for corner in corners {
        let light_space = light_view.transform_point3(corner);
        min = min.min(light_space);
        max = max.max(light_space);
    }
    if !min.is_finite() || !max.is_finite() {
        return Mat4::IDENTITY;
    }

    let resolution = resolution.max(1) as f32;
    let half_size = ((max.x - min.x).max(max.y - min.y) * 0.5).max(0.05);
    let texel = (half_size * 2.0 / resolution).max(1e-5);
    let half_size = (half_size / texel).ceil() * texel;
    let center_x = ((min.x + max.x) * 0.5 / texel).floor() * texel;
    let center_y = ((min.y + max.y) * 0.5 / texel).floor() * texel;
    let left = center_x - half_size;
    let right = center_x + half_size;
    let bottom = center_y - half_size;
    let top = center_y + half_size;

    let padding = (half_size * 0.1).max(1.0);
    let near_plane = (-max.z - padding).max(0.01);
    let far_plane = (-min.z + padding).max(near_plane + 0.1);
    let projection = orthographic_rh_zo(left, right, bottom, top, near_plane, far_plane);
    projection * light_view
}

fn orthographic_rh_zo(left: f32, right: f32, bottom: f32, top: f32, near: f32, far: f32) -> Mat4 {
    let r_l = right - left;
    let t_b = top - bottom;
    let n_f = near - far;
    Mat4::from_cols(
        Vec4::new(2.0 / r_l, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 2.0 / t_b, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 1.0 / n_f, 0.0),
        Vec4::new(
            -(right + left) / r_l,
            -(top + bottom) / t_b,
            near / n_f,
            1.0,
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::camera::rh::proj::directx;
    use glam::Quat;

    fn camera_view_proj(position: Vec3, forward: Vec3) -> Mat4 {
        let view = view::look_at_mat4(position, position + forward, Vec3::Y);
        let projection = directx::perspective(60.0f32.to_radians(), 16.0 / 9.0, 0.1, 500.0);
        projection * view
    }

    #[test]
    fn splits_are_strictly_increasing_and_end_at_shadow_distance() {
        let splits = compute_csm_splits(0.1, 100.0, 3, 0.65);
        assert!(splits[0] > 0.1);
        assert!(splits[0] < splits[1]);
        assert!(splits[1] < splits[2]);
        assert!((splits[2] - 100.0).abs() < 1e-3);
    }

    #[test]
    fn single_cascade_uses_full_range() {
        let splits = compute_csm_splits(0.1, 42.0, 1, 0.65);
        assert!((splits[0] - 42.0).abs() < 1e-4);
        assert!((splits[1] - 42.0).abs() < 1e-4);
        assert!((splits[2] - 42.0).abs() < 1e-4);
    }

    #[test]
    fn stabilized_matrix_is_finite_for_arbitrary_angles() {
        let cases = [
            (Vec3::new(12.0, 4.0, -9.0), Vec3::new(0.2, -0.3, 0.9)),
            (Vec3::new(-30.0, 12.0, 7.0), Vec3::new(-0.5, -0.8, 0.2)),
            (Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.99, -0.1, 0.0)),
        ];
        for (position, forward) in cases {
            let view_proj = camera_view_proj(position, forward.normalize());
            let matrix = compute_stabilized_cascade_matrix(
                Vec3::new(-0.4, -1.0, -0.2),
                view_proj.inverse(),
                position,
                forward.normalize(),
                0.1,
                50.0,
                2048,
            );
            assert!(matrix.is_finite());
            let corners = csm_frustum_corners(
                view_proj.inverse(),
                position,
                forward.normalize(),
                0.1,
                50.0,
            );
            let center = corners.iter().copied().sum::<Vec3>() / corners.len() as f32;
            let clip = matrix * center.extend(1.0);
            assert!(clip.w.abs() > 1e-5);
            let ndc = clip.truncate() / clip.w;
            assert!(ndc.x.abs() <= 1.01);
            assert!(ndc.y.abs() <= 1.01);
            assert!((0.0..=1.0).contains(&ndc.z));
        }
    }

    #[test]
    fn texel_snapping_reduces_sub_texel_motion() {
        let position = Vec3::new(3.0, 2.0, 1.0);
        let forward = Quat::from_rotation_y(0.3) * Vec3::NEG_Z;
        let base = camera_view_proj(position, forward);
        let matrix_a = compute_stabilized_cascade_matrix(
            Vec3::new(0.3, -1.0, 0.4),
            base.inverse(),
            position,
            forward,
            0.1,
            40.0,
            1024,
        );
        let shifted = position + Vec3::new(0.000_01, 0.0, 0.0);
        let matrix_b = compute_stabilized_cascade_matrix(
            Vec3::new(0.3, -1.0, 0.4),
            base.inverse(),
            shifted,
            forward,
            0.1,
            40.0,
            1024,
        );
        let delta = matrix_a.w_axis - matrix_b.w_axis;
        assert!(delta.length() < 1e-3, "matrix moved too much: {delta:?}");
    }
}
