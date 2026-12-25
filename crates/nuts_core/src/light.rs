//! Dynamic scene lights: directional, point and spot sources.
//!
//! Lights are scene components. The renderer receives their resolved world
//! positions and forward directions each frame through
//! [`Scene::collect_active_lights`].

use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};

use crate::camera::Frustum;
use crate::scene::{EntityId, Scene, WorldTransform};

fn default_true() -> bool {
    true
}

fn default_point_range() -> f32 {
    10.0
}

fn default_spot_range() -> f32 {
    12.0
}

fn default_inner_angle() -> f32 {
    22.0
}

fn default_outer_angle() -> f32 {
    35.0
}

fn default_directional_color() -> [f32; 3] {
    [1.0, 0.96, 0.88]
}

fn default_directional_intensity() -> f32 {
    1.2
}

/// Shape and range of a light source.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum LightKind {
    /// Infinite directional sunlight pointing along the entity's forward axis.
    Directional,
    /// Omnidirectional point light with a finite range.
    Point {
        #[serde(default = "default_point_range")]
        range: f32,
    },
    /// Cone light with inner/outer angles and a finite range.
    Spot {
        #[serde(default = "default_spot_range")]
        range: f32,
        #[serde(default = "default_inner_angle")]
        inner_angle_deg: f32,
        #[serde(default = "default_outer_angle")]
        outer_angle_deg: f32,
    },
}

impl Default for LightKind {
    fn default() -> Self {
        Self::Directional
    }
}

impl LightKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Directional => "Directional",
            Self::Point { .. } => "Point",
            Self::Spot { .. } => "Spot",
        }
    }

    pub fn range(self) -> f32 {
        match self {
            Self::Directional => 0.0,
            Self::Point { range } => range,
            Self::Spot { range, .. } => range,
        }
    }
}

/// A light attached to a scene entity.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LightComponent {
    #[serde(default)]
    pub kind: LightKind,
    #[serde(default = "default_directional_color")]
    pub color: [f32; 3],
    #[serde(default = "default_directional_intensity")]
    pub intensity: f32,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_true")]
    pub cast_shadows: bool,
}

impl Default for LightComponent {
    fn default() -> Self {
        Self::directional()
    }
}

impl LightComponent {
    pub fn directional() -> Self {
        Self {
            kind: LightKind::Directional,
            color: [1.0, 0.96, 0.88],
            intensity: 1.2,
            enabled: true,
            cast_shadows: true,
        }
    }

    pub fn point(range: f32) -> Self {
        Self {
            kind: LightKind::Point {
                range: range.max(0.01),
            },
            color: [1.0, 0.85, 0.6],
            intensity: 2.5,
            enabled: true,
            cast_shadows: true,
        }
    }

    pub fn spot(range: f32, inner_angle_deg: f32, outer_angle_deg: f32) -> Self {
        let outer = outer_angle_deg.clamp(1.0, 90.0);
        let inner = inner_angle_deg.clamp(1.0, outer);
        Self {
            kind: LightKind::Spot {
                range: range.max(0.01),
                inner_angle_deg: inner,
                outer_angle_deg: outer,
            },
            color: [0.9, 0.95, 1.0],
            intensity: 3.0,
            enabled: true,
            cast_shadows: true,
        }
    }
}

/// One light prepared for the renderer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedLight {
    pub entity_id: EntityId,
    pub position: Vec3,
    /// Normalized direction the light travels: from the source toward the scene.
    pub direction: Vec3,
    pub kind: LightKind,
    pub color: [f32; 3],
    pub intensity: f32,
    /// Authoring flag copied from [`LightComponent::cast_shadows`].
    pub cast_shadows: bool,
}

impl WorldTransform {
    /// World-space position of the transform.
    pub fn position(&self) -> Vec3 {
        self.0.w_axis.truncate()
    }

    /// World-space forward direction (`-Z`), matching cameras and gizmos.
    pub fn forward(&self) -> Vec3 {
        forward_from_matrix(&self.0)
    }
}

/// Forward direction of a world matrix: local `-Z`, normalized.
pub fn forward_from_matrix(matrix: &Mat4) -> Vec3 {
    (-matrix.z_axis.truncate()).normalize_or(Vec3::NEG_Z)
}

impl Scene {
    /// Every enabled light with its world position and forward direction.
    pub fn collect_active_lights(&self) -> Vec<ResolvedLight> {
        self.collect_active_lights_for_camera(Vec3::ZERO, None)
    }

    /// Camera-aware importance-culled active lights.
    ///
    /// Directional lights always come first. Point/spot lights are distance
    /// faded near `max_light_distance`, optionally frustum-culled, scored by
    /// distance/range/intensity importance, and limited to
    /// `max_active_lights` (capped at the shader's 16-light budget).
    pub fn collect_active_lights_for_camera(
        &self,
        camera_pos: Vec3,
        frustum: Option<&Frustum>,
    ) -> Vec<ResolvedLight> {
        let budget = self.environment.max_active_lights as usize;
        if budget == 0 {
            return Vec::new();
        }
        let max_distance = self.environment.max_light_distance.max(5.0);
        let fade_start = max_distance * 0.8;
        let mut directional = Vec::new();
        let mut local = Vec::new();
        for (id, light, world) in self
            .world()
            .query::<(&EntityId, &LightComponent, &WorldTransform)>()
            .iter()
        {
            if !light.enabled || !self.is_entity_active(*id) {
                continue;
            }
            let position = world.0.w_axis.truncate();
            let mut resolved = ResolvedLight {
                entity_id: *id,
                position,
                direction: forward_from_matrix(&world.0),
                kind: light.kind,
                color: light.color,
                intensity: light.intensity.max(0.0),
                cast_shadows: light.cast_shadows,
            };
            if matches!(light.kind, LightKind::Directional) {
                directional.push(resolved);
                continue;
            }
            let range = light.kind.range().max(0.01);
            if let Some(frustum) = frustum {
                if !frustum.intersects_sphere(position, range) {
                    continue;
                }
            }
            let distance = (position - camera_pos).length();
            if distance >= max_distance + range {
                continue;
            }
            let fade = 1.0 - smoothstep(fade_start, max_distance, distance);
            if fade <= 0.0 {
                continue;
            }
            resolved.intensity *= fade;
            let score = distance / (range.max(1.0) * resolved.intensity.max(0.1));
            local.push((score, resolved));
        }
        directional.sort_by_key(|light| light.entity_id);
        local.sort_by(|left, right| {
            left.0
                .total_cmp(&right.0)
                .then_with(|| left.1.entity_id.cmp(&right.1.entity_id))
        });
        let mut result = directional;
        result.extend(local.into_iter().map(|(_, light)| light));
        result.truncate(budget.min(16));
        result
    }
}

fn smoothstep(edge0: f32, edge1: f32, value: f32) -> f32 {
    if edge1 <= edge0 {
        return if value >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::{Camera, Frustum};
    use crate::scene::{Scene, Transform};
    use glam::Vec3;

    #[test]
    fn active_lights_resolve_world_positions_and_directions() {
        let mut scene = Scene::empty();
        let directional = scene.create_entity(
            "Sun",
            Transform {
                position: Vec3::new(2.0, 6.0, 4.0),
                rotation_euler_deg: Vec3::new(-45.0, -35.0, 0.0),
                scale: Vec3::ONE,
            },
        );
        scene.insert_component(directional, LightComponent::directional());

        let point = scene.create_entity(
            "Bulb",
            Transform::from_translation(Vec3::new(0.0, 2.0, 0.0)),
        );
        scene.insert_component(point, LightComponent::point(8.0));

        let disabled =
            scene.create_entity("Off", Transform::from_translation(Vec3::new(5.0, 5.0, 5.0)));
        let mut off = LightComponent::point(4.0);
        off.enabled = false;
        scene.insert_component(disabled, off);
        scene.update_world_transforms();

        let lights = scene.collect_active_lights();
        assert_eq!(lights.len(), 2);
        assert_eq!(lights[0].entity_id, directional);
        assert_eq!(lights[0].position, Vec3::new(2.0, 6.0, 4.0));
        assert!(lights[0].direction.y < 0.0, "sun must point downward");
        assert!((lights[0].direction.length() - 1.0).abs() < 1.0e-5);
        assert_eq!(lights[0].kind, LightKind::Directional);

        assert_eq!(lights[1].entity_id, point);
        assert_eq!(lights[1].position, Vec3::ZERO + Vec3::new(0.0, 2.0, 0.0));
        assert_eq!(lights[1].kind, LightKind::Point { range: 8.0 });

        assert!(!lights.iter().any(|light| light.entity_id == disabled));
    }

    #[test]
    fn light_components_round_trip_through_ron() {
        for light in [
            LightComponent::directional(),
            LightComponent::point(7.5),
            LightComponent::spot(11.0, 20.0, 40.0),
        ] {
            let text = ron::ser::to_string_pretty(&light, ron::ser::PrettyConfig::default())
                .expect("serialize light");
            let decoded: LightComponent = ron::from_str(&text).expect("parse light");
            assert_eq!(decoded, light);
        }
    }

    #[test]
    fn scene_ron_round_trip_preserves_all_light_kinds() {
        let mut scene = Scene::empty();
        for (name, transform, light) in [
            (
                "Sun",
                Transform {
                    position: Vec3::new(2.0, 6.0, 4.0),
                    rotation_euler_deg: Vec3::new(-45.0, -35.0, 0.0),
                    scale: Vec3::ONE,
                },
                LightComponent::directional(),
            ),
            (
                "Bulb",
                Transform::from_translation(Vec3::new(1.0, 2.0, 3.0)),
                LightComponent::point(8.0),
            ),
            (
                "Cone",
                Transform::from_translation(Vec3::new(-2.0, 4.0, 2.0)),
                LightComponent::spot(12.0, 22.0, 35.0),
            ),
        ] {
            let id = scene.create_entity(name, transform);
            scene.insert_component(id, light);
        }
        scene.update_world_transforms();

        let ron = scene.to_ron_pretty().expect("serialize scene");
        let loaded = Scene::from_ron_str(&ron).expect("parse scene");
        assert_eq!(
            loaded.collect_active_lights(),
            scene.collect_active_lights()
        );
        assert_eq!(
            loaded.to_ron_pretty().expect("re-serialize"),
            ron,
            "scene RON must be stable through a load/save cycle"
        );

        let kinds: Vec<LightKind> = loaded
            .collect_active_lights()
            .into_iter()
            .map(|light| light.kind)
            .collect();
        assert!(kinds.contains(&LightKind::Directional));
        assert!(kinds.contains(&LightKind::Point { range: 8.0 }));
        assert!(kinds.contains(&LightKind::Spot {
            range: 12.0,
            inner_angle_deg: 22.0,
            outer_angle_deg: 35.0,
        }));
    }

    #[test]
    fn camera_importance_culling_prioritizes_directional_and_near_lights() {
        let mut scene = Scene::empty();
        scene.environment.max_active_lights = 2;
        let sun = scene.create_entity("Sun", Transform::default());
        scene.insert_component(sun, LightComponent::directional());
        let near = scene.create_entity(
            "Near",
            Transform::from_translation(Vec3::new(4.0, 0.0, 0.0)),
        );
        scene.insert_component(near, LightComponent::point(20.0));
        let far = scene.create_entity(
            "Far",
            Transform::from_translation(Vec3::new(30.0, 0.0, 0.0)),
        );
        scene.insert_component(far, LightComponent::point(20.0));
        scene.update_world_transforms();

        let lights = scene.collect_active_lights_for_camera(Vec3::ZERO, None);
        assert_eq!(lights.len(), 2);
        assert_eq!(lights[0].entity_id, sun);
        assert_eq!(lights[1].entity_id, near);

        scene.environment.max_active_lights = 0;
        assert!(scene
            .collect_active_lights_for_camera(Vec3::ZERO, None)
            .is_empty());
    }

    #[test]
    fn distant_lights_fade_before_the_budget_cutoff() {
        let mut scene = Scene::empty();
        scene.environment.max_active_lights = 4;
        scene.environment.max_light_distance = 100.0;
        let point = scene.create_entity(
            "Distant",
            Transform::from_translation(Vec3::new(90.0, 0.0, 0.0)),
        );
        scene.insert_component(point, LightComponent::point(40.0));
        scene.update_world_transforms();

        let lights = scene.collect_active_lights_for_camera(Vec3::ZERO, None);
        assert_eq!(lights.len(), 1);
        assert!(lights[0].intensity < 2.5);
    }

    #[test]
    fn camera_frustum_rejects_lights_behind_the_view() {
        let camera = Camera::default();
        let frustum = Frustum::from_view_proj(camera.view_proj(16.0 / 9.0));
        let mut scene = Scene::empty();
        scene.environment.max_active_lights = 8;
        let behind = camera.position + (camera.position - camera.target).normalize() * 20.0;
        let light = scene.create_entity("Behind", Transform::from_translation(behind));
        scene.insert_component(light, LightComponent::point(4.0));
        scene.update_world_transforms();
        assert!(scene
            .collect_active_lights_for_camera(camera.position, Some(&frustum))
            .is_empty());

        let visible = scene.create_entity("Visible", Transform::from_translation(camera.target));
        scene.insert_component(visible, LightComponent::point(4.0));
        scene.update_world_transforms();
        let lights = scene.collect_active_lights_for_camera(camera.position, Some(&frustum));
        assert_eq!(lights.len(), 1);
        assert_eq!(lights[0].entity_id, visible);
    }

    #[test]
    fn spot_angles_are_clamped_when_constructed() {
        let light = LightComponent::spot(10.0, 80.0, 40.0);
        match light.kind {
            LightKind::Spot {
                inner_angle_deg,
                outer_angle_deg,
                ..
            } => {
                assert!(inner_angle_deg <= outer_angle_deg);
                assert_eq!(outer_angle_deg, 40.0);
                assert_eq!(inner_angle_deg, 40.0);
            }
            _ => panic!("expected spot"),
        }
    }
}
