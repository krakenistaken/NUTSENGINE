//! Pure mathematics for the editor's Unity-style collider resize handles.
//!
//! The editor projects these local-space positions to screen space and turns
//! mouse drags into a delta along the handle's local axis. Keeping the resize
//! rules here makes them unit-testable without a renderer or window.

use glam::Vec3;

use crate::physics::{Collider, ColliderShape};

/// Smallest half extent a handle drag may produce.
pub const MIN_COLLIDER_EXTENT: f32 = 0.02;

/// The six resizable directions shared by every collider shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColliderHandleId {
    PosX,
    NegX,
    PosY,
    NegY,
    PosZ,
    NegZ,
}

impl ColliderHandleId {
    /// Every handle, in Inspector/viewport order.
    pub const ALL: [Self; 6] = [
        Self::PosX,
        Self::NegX,
        Self::PosY,
        Self::NegY,
        Self::PosZ,
        Self::NegZ,
    ];

    /// Local-space unit direction from the collider centre to this handle.
    pub fn local_dir(self) -> Vec3 {
        match self {
            Self::PosX => Vec3::X,
            Self::NegX => Vec3::NEG_X,
            Self::PosY => Vec3::Y,
            Self::NegY => Vec3::NEG_Y,
            Self::PosZ => Vec3::Z,
            Self::NegZ => Vec3::NEG_Z,
        }
    }

    /// Axis index into a [`Vec3`]: X is 0, Y is 1 and Z is 2.
    pub fn axis_index(self) -> usize {
        match self {
            Self::PosX | Self::NegX => 0,
            Self::PosY | Self::NegY => 1,
            Self::PosZ | Self::NegZ => 2,
        }
    }

    /// `+1.0` for positive handles and `-1.0` for negative handles.
    pub fn sign(self) -> f32 {
        match self {
            Self::PosX | Self::PosY | Self::PosZ => 1.0,
            Self::NegX | Self::NegY | Self::NegZ => -1.0,
        }
    }

    /// Human readable name used by tests and debug overlays.
    pub fn label(self) -> &'static str {
        match self {
            Self::PosX => "+X",
            Self::NegX => "-X",
            Self::PosY => "+Y",
            Self::NegY => "-Y",
            Self::PosZ => "+Z",
            Self::NegZ => "-Z",
        }
    }
}

/// The capsule's total half height from its centre to a hemisphere tip.
pub fn capsule_total_half_height(radius: f32, half_height: f32) -> f32 {
    radius.abs() + half_height.abs()
}

/// Local-space positions of all six handles for `collider`.
///
/// Box handles sit on the six faces, sphere handles on the six axis poles and
/// capsule handles on the two tips plus the four equatorial extremes.
pub fn compute_collider_handles_local(collider: &Collider) -> [(ColliderHandleId, Vec3); 6] {
    let offset = collider.offset;
    let mut handles = [(ColliderHandleId::PosX, Vec3::ZERO); 6];
    for (slot, handle) in handles.iter_mut().zip(ColliderHandleId::ALL) {
        let dir = handle.local_dir();
        let position = match collider.shape {
            ColliderShape::Box { half_extents } => {
                let extent = half_extents.abs();
                offset + dir * extent[handle.axis_index()]
            }
            ColliderShape::Sphere { radius } => offset + dir * radius.abs(),
            ColliderShape::Capsule {
                radius,
                half_height,
            } => match handle {
                ColliderHandleId::PosY | ColliderHandleId::NegY => {
                    offset + dir * capsule_total_half_height(radius, half_height)
                }
                _ => offset + dir * radius.abs(),
            },
            ColliderShape::Mesh => offset,
        };
        *slot = (handle, position);
    }
    handles
}

/// Apply a handle drag to `collider`.
///
/// `local_delta_along_dir` is measured in local collider units along
/// `handle.local_dir()`; a positive value pulls the handle outwards. With
/// `symmetric_alt` the shape grows on both sides around the current offset,
/// otherwise the opposite face stays anchored and the offset shifts.
pub fn apply_collider_handle_drag(
    collider: &mut Collider,
    handle: ColliderHandleId,
    local_delta_along_dir: f32,
    symmetric_alt: bool,
) {
    if !local_delta_along_dir.is_finite() {
        return;
    }
    let axis = handle.axis_index();
    let sign = handle.sign();

    match &mut collider.shape {
        ColliderShape::Box { half_extents } => {
            let old_he = half_extents[axis].abs().max(MIN_COLLIDER_EXTENT);
            let new_he = if symmetric_alt {
                (old_he + local_delta_along_dir).max(MIN_COLLIDER_EXTENT)
            } else {
                (old_he + local_delta_along_dir * 0.5).max(MIN_COLLIDER_EXTENT)
            };
            half_extents[axis] = new_he;
            if !symmetric_alt {
                let applied_delta = (new_he - old_he) * 2.0;
                collider.offset[axis] += sign * (applied_delta * 0.5);
            }
        }
        ColliderShape::Sphere { radius } => {
            let old_r = radius.abs().max(MIN_COLLIDER_EXTENT);
            let new_r = if symmetric_alt {
                (old_r + local_delta_along_dir).max(MIN_COLLIDER_EXTENT)
            } else {
                (old_r + local_delta_along_dir * 0.5).max(MIN_COLLIDER_EXTENT)
            };
            *radius = new_r;
            if !symmetric_alt {
                let applied_delta = (new_r - old_r) * 2.0;
                collider.offset[axis] += sign * (applied_delta * 0.5);
            }
        }
        ColliderShape::Capsule {
            radius,
            half_height,
        } => {
            let old_r = radius.abs().max(MIN_COLLIDER_EXTENT);
            let old_total_half = capsule_total_half_height(old_r, *half_height);
            match handle {
                ColliderHandleId::PosY | ColliderHandleId::NegY => {
                    let new_total_half = if symmetric_alt {
                        (old_total_half + local_delta_along_dir).max(old_r)
                    } else {
                        (old_total_half + local_delta_along_dir * 0.5).max(old_r)
                    };
                    *half_height = (new_total_half - old_r).max(0.0);
                    if !symmetric_alt {
                        let applied_delta = (new_total_half - old_total_half) * 2.0;
                        collider.offset[1] += sign * (applied_delta * 0.5);
                    }
                }
                _ => {
                    let new_r = if symmetric_alt {
                        (old_r + local_delta_along_dir).max(MIN_COLLIDER_EXTENT)
                    } else {
                        (old_r + local_delta_along_dir * 0.5).max(MIN_COLLIDER_EXTENT)
                    };
                    *radius = new_r;
                    if !symmetric_alt {
                        let applied_delta = (new_r - old_r) * 2.0;
                        collider.offset[axis] += sign * (applied_delta * 0.5);
                    }
                    if capsule_total_half_height(new_r, *half_height) < new_r {
                        *half_height = 0.0;
                    }
                }
            }
        }
        ColliderShape::Mesh => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_collider(half_extents: Vec3) -> Collider {
        Collider::box_collider(half_extents)
    }

    #[test]
    fn handle_directions_match_axes() {
        assert_eq!(ColliderHandleId::PosX.local_dir(), Vec3::X);
        assert_eq!(ColliderHandleId::NegY.local_dir(), Vec3::NEG_Y);
        assert_eq!(ColliderHandleId::PosZ.axis_index(), 2);
        assert_eq!(ColliderHandleId::NegX.sign(), -1.0);
    }

    #[test]
    fn box_handles_sit_on_faces_plus_offset() {
        let mut collider = box_collider(Vec3::new(1.0, 0.5, 0.5));
        collider.offset = Vec3::new(0.25, -0.5, 2.0);
        let handles = compute_collider_handles_local(&collider);
        let pos_x = handles
            .iter()
            .find(|(id, _)| *id == ColliderHandleId::PosX)
            .unwrap()
            .1;
        assert_eq!(pos_x, Vec3::new(1.25, -0.5, 2.0));
        let neg_y = handles
            .iter()
            .find(|(id, _)| *id == ColliderHandleId::NegY)
            .unwrap()
            .1;
        assert_eq!(neg_y, Vec3::new(0.25, -1.0, 2.0));
    }

    #[test]
    fn box_pos_x_drag_anchors_opposite_face() {
        let mut collider = box_collider(Vec3::new(1.0, 0.5, 0.5));
        let opposite_before = collider.offset.x - collider.shape_half_x();
        apply_collider_handle_drag(&mut collider, ColliderHandleId::PosX, 2.0, false);
        assert_eq!(collider.shape_half_x(), 2.0);
        assert_eq!(collider.offset.x, 1.0);
        assert_eq!(collider.offset.x - collider.shape_half_x(), opposite_before);
        assert_eq!(
            collider.offset.x + collider.shape_half_x(),
            3.0,
            "+X face moved outward"
        );
    }

    #[test]
    fn box_neg_y_drag_anchors_top_face() {
        let mut collider = box_collider(Vec3::new(1.0, 0.5, 0.5));
        apply_collider_handle_drag(&mut collider, ColliderHandleId::NegY, 1.0, false);
        assert_eq!(collider.shape_half_y(), 1.0);
        assert_eq!(collider.offset.y, -0.5);
        assert_eq!(collider.offset.y + collider.shape_half_y(), 0.5);
        assert_eq!(collider.offset.y - collider.shape_half_y(), -1.5);
    }

    #[test]
    fn box_symmetric_drag_keeps_offset() {
        let mut collider = box_collider(Vec3::new(1.0, 0.5, 0.5));
        apply_collider_handle_drag(&mut collider, ColliderHandleId::PosZ, 1.0, true);
        assert_eq!(collider.shape_half_z(), 1.5);
        assert_eq!(collider.offset.z, 0.0);
    }

    #[test]
    fn box_drag_clamps_instead_of_crossing() {
        let mut collider = box_collider(Vec3::new(1.0, 0.5, 0.5));
        apply_collider_handle_drag(&mut collider, ColliderHandleId::PosX, -100.0, false);
        assert!(collider.shape_half_x() >= MIN_COLLIDER_EXTENT);
        assert!(collider.offset.x.is_finite());
    }

    #[test]
    fn sphere_drag_anchors_opposite_pole() {
        let mut collider = Collider::sphere(0.5);
        let opposite_before = -0.5;
        apply_collider_handle_drag(&mut collider, ColliderHandleId::PosX, 1.0, false);
        let radius = collider.shape_radius();
        assert_eq!(radius, 1.0);
        assert_eq!(collider.offset.x, 0.5);
        assert_eq!(collider.offset.x - radius, opposite_before);
    }

    #[test]
    fn sphere_symmetric_drag_keeps_offset() {
        let mut collider = Collider::sphere(0.5);
        apply_collider_handle_drag(&mut collider, ColliderHandleId::PosX, 1.0, true);
        assert_eq!(collider.shape_radius(), 1.5);
        assert_eq!(collider.offset, Vec3::ZERO);
    }

    #[test]
    fn capsule_pole_drag_anchors_bottom_tip() {
        let mut collider = Collider::capsule(0.5, 0.5);
        apply_collider_handle_drag(&mut collider, ColliderHandleId::PosY, 2.0, false);
        let (radius, half_height) = collider.shape_capsule().unwrap();
        assert_eq!(radius, 0.5);
        assert_eq!(half_height, 1.5);
        assert_eq!(collider.offset.y, 1.0);
        let total_half = capsule_total_half_height(radius, half_height);
        assert_eq!(total_half, 2.0);
        assert_eq!(collider.offset.y - total_half, -1.0, "bottom tip pinned");
    }

    #[test]
    fn capsule_equator_drag_grows_radius() {
        let mut collider = Collider::capsule(0.5, 0.5);
        apply_collider_handle_drag(&mut collider, ColliderHandleId::PosX, 1.0, false);
        let (radius, _) = collider.shape_capsule().unwrap();
        assert_eq!(radius, 1.0);
        assert_eq!(collider.offset.x, 0.5);
    }

    #[test]
    fn capsule_radius_never_exceeds_height() {
        let mut collider = Collider::capsule(0.5, 0.1);
        apply_collider_handle_drag(&mut collider, ColliderHandleId::PosX, 2.0, true);
        let (radius, half_height) = collider.shape_capsule().unwrap();
        assert_eq!(radius, 2.5);
        assert!(half_height >= 0.0);
        assert!(capsule_total_half_height(radius, half_height) >= radius);
        assert!(radius.is_finite() && half_height.is_finite());
    }

    // Small helpers keep the assertions above readable without exposing
    // shape-specific accessors from the physics module.
    trait TestAccess {
        fn shape_half_x(&self) -> f32;
        fn shape_half_y(&self) -> f32;
        fn shape_half_z(&self) -> f32;
        fn shape_radius(&self) -> f32;
        fn shape_capsule(&self) -> Option<(f32, f32)>;
    }

    impl TestAccess for Collider {
        fn shape_half_x(&self) -> f32 {
            match self.shape {
                ColliderShape::Box { half_extents } => half_extents.x,
                _ => panic!("not a box"),
            }
        }

        fn shape_half_y(&self) -> f32 {
            match self.shape {
                ColliderShape::Box { half_extents } => half_extents.y,
                _ => panic!("not a box"),
            }
        }

        fn shape_half_z(&self) -> f32 {
            match self.shape {
                ColliderShape::Box { half_extents } => half_extents.z,
                _ => panic!("not a box"),
            }
        }

        fn shape_radius(&self) -> f32 {
            match self.shape {
                ColliderShape::Sphere { radius } => radius,
                _ => panic!("not a sphere"),
            }
        }

        fn shape_capsule(&self) -> Option<(f32, f32)> {
            match self.shape {
                ColliderShape::Capsule {
                    radius,
                    half_height,
                } => Some((radius, half_height)),
                _ => None,
            }
        }
    }
}
