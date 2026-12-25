//! Post-processing volume data shared by the editor, player and renderer.
//!
//! A volume carries a full set of effect settings. The highest-priority enabled
//! volume that contains the camera wins; global volumes contain every camera.
//! Local volumes use their world transform and size as a box trigger.

use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};

use crate::scene::{EntityId, Scene, WorldTransform};

fn default_true() -> bool {
    true
}

fn default_volume_size() -> Vec3 {
    Vec3::new(6.0, 4.0, 6.0)
}

fn default_local_priority() -> i32 {
    1
}

fn default_bloom_intensity() -> f32 {
    0.65
}

fn default_bloom_threshold() -> f32 {
    1.0
}

fn default_bloom_soft_knee() -> f32 {
    0.5
}

fn default_bloom_radius() -> f32 {
    2.0
}

fn default_vignette_intensity() -> f32 {
    0.35
}

fn default_vignette_smoothness() -> f32 {
    0.4
}

fn default_saturation() -> f32 {
    1.0
}

fn default_contrast() -> f32 {
    1.0
}

fn default_brightness() -> f32 {
    1.0
}

fn default_aberration_intensity() -> f32 {
    0.12
}

fn default_grain_intensity() -> f32 {
    0.035
}

/// Bloom/glow settings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BloomSettings {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_bloom_intensity")]
    pub intensity: f32,
    #[serde(default = "default_bloom_threshold")]
    pub threshold: f32,
    #[serde(default = "default_bloom_soft_knee")]
    pub soft_knee: f32,
    /// Blur spread in half-resolution texels.
    #[serde(default = "default_bloom_radius")]
    pub radius: f32,
}

impl Default for BloomSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            intensity: default_bloom_intensity(),
            threshold: default_bloom_threshold(),
            soft_knee: default_bloom_soft_knee(),
            radius: default_bloom_radius(),
        }
    }
}

/// Darkened screen edges.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VignetteSettings {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_vignette_intensity")]
    pub intensity: f32,
    #[serde(default = "default_vignette_smoothness")]
    pub smoothness: f32,
    #[serde(default)]
    pub color: [f32; 3],
}

impl Default for VignetteSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            intensity: default_vignette_intensity(),
            smoothness: default_vignette_smoothness(),
            color: [0.0; 3],
        }
    }
}

/// Simple linear color grading controls.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ColorGradingSettings {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_saturation")]
    pub saturation: f32,
    #[serde(default = "default_contrast")]
    pub contrast: f32,
    #[serde(default = "default_brightness")]
    pub brightness: f32,
}

impl Default for ColorGradingSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            saturation: default_saturation(),
            contrast: default_contrast(),
            brightness: default_brightness(),
        }
    }
}

/// Lens-style RGB separation toward the screen edges.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChromaticAberrationSettings {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_aberration_intensity")]
    pub intensity: f32,
}

impl Default for ChromaticAberrationSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            intensity: default_aberration_intensity(),
        }
    }
}

/// Animated film-grain overlay.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FilmGrainSettings {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_grain_intensity")]
    pub intensity: f32,
}

impl Default for FilmGrainSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            intensity: default_grain_intensity(),
        }
    }
}

/// Complete effect set used by a volume and by the renderer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct PostProcessSettings {
    #[serde(default)]
    pub bloom: BloomSettings,
    #[serde(default)]
    pub vignette: VignetteSettings,
    #[serde(default)]
    pub color_grading: ColorGradingSettings,
    #[serde(default)]
    pub chromatic_aberration: ChromaticAberrationSettings,
    #[serde(default)]
    pub film_grain: FilmGrainSettings,
}

impl PostProcessSettings {
    pub fn clamped(mut self) -> Self {
        self.bloom.intensity = self.bloom.intensity.clamp(0.0, 4.0);
        self.bloom.threshold = self.bloom.threshold.clamp(0.0, 8.0);
        self.bloom.soft_knee = self.bloom.soft_knee.clamp(0.0, 2.0);
        self.bloom.radius = self.bloom.radius.clamp(0.0, 8.0);
        self.vignette.intensity = self.vignette.intensity.clamp(0.0, 1.0);
        self.vignette.smoothness = self.vignette.smoothness.clamp(0.01, 1.0);
        self.color_grading.saturation = self.color_grading.saturation.clamp(0.0, 2.0);
        self.color_grading.contrast = self.color_grading.contrast.clamp(0.0, 2.0);
        self.color_grading.brightness = self.color_grading.brightness.clamp(0.0, 2.0);
        self.chromatic_aberration.intensity = self.chromatic_aberration.intensity.clamp(0.0, 1.0);
        self.film_grain.intensity = self.film_grain.intensity.clamp(0.0, 1.0);
        self
    }
}

/// Scene component defining a global or local post-processing volume.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PostProcessVolume {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub global: bool,
    /// Local box half-extents before the entity transform is applied.
    #[serde(default = "default_volume_size")]
    pub size: Vec3,
    /// Higher priority wins when several volumes contain the camera.
    #[serde(default = "default_local_priority")]
    pub priority: i32,
    #[serde(default)]
    pub settings: PostProcessSettings,
}

impl Default for PostProcessVolume {
    fn default() -> Self {
        Self::local()
    }
}

impl PostProcessVolume {
    pub fn local() -> Self {
        Self {
            enabled: true,
            global: false,
            size: default_volume_size(),
            priority: default_local_priority(),
            settings: PostProcessSettings::default(),
        }
    }

    pub fn global() -> Self {
        Self {
            enabled: true,
            global: true,
            size: default_volume_size(),
            priority: 0,
            settings: PostProcessSettings::default(),
        }
    }

    /// True when the camera is inside this volume. Global volumes always match.
    pub fn contains(&self, camera_world_position: Vec3, world_matrix: Mat4) -> bool {
        if self.global {
            return true;
        }
        let local = world_matrix
            .inverse()
            .transform_point3(camera_world_position);
        local.x.abs() <= self.size.x.abs().max(0.1) * 0.5
            && local.y.abs() <= self.size.y.abs().max(0.1) * 0.5
            && local.z.abs() <= self.size.z.abs().max(0.1) * 0.5
    }
}

impl Scene {
    /// Resolve the highest-priority enabled volume containing the camera.
    ///
    /// Global volumes always participate. A local volume uses its world
    /// transform and `size` as a box trigger, so moving or scaling the volume
    /// entity changes the affected area.
    pub fn active_post_process(&self, camera_world_position: Vec3) -> PostProcessSettings {
        let mut active: Vec<(i32, EntityId, PostProcessVolume)> = self
            .world()
            .query::<(&EntityId, &PostProcessVolume, &WorldTransform)>()
            .iter()
            .filter_map(|(id, volume, world)| {
                (volume.enabled && volume.contains(camera_world_position, world.0)).then_some((
                    volume.priority,
                    *id,
                    *volume,
                ))
            })
            .collect();
        active.sort_by_key(|(priority, id, _)| (*priority, *id));

        let mut settings = PostProcessSettings::default();
        for (_, _, volume) in active {
            if volume.settings.bloom.enabled {
                settings.bloom = volume.settings.bloom;
            }
            if volume.settings.vignette.enabled {
                settings.vignette = volume.settings.vignette;
            }
            if volume.settings.color_grading.enabled {
                settings.color_grading = volume.settings.color_grading;
            }
            if volume.settings.chromatic_aberration.enabled {
                settings.chromatic_aberration = volume.settings.chromatic_aberration;
            }
            if volume.settings.film_grain.enabled {
                settings.film_grain = volume.settings.film_grain;
            }
        }
        settings.clamped()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{Scene, Transform};

    #[test]
    fn local_volume_contains_only_inside_its_transformed_box() {
        let volume = PostProcessVolume::local();
        let world = Mat4::from_scale_rotation_translation(
            Vec3::splat(2.0),
            glam::Quat::IDENTITY,
            Vec3::new(4.0, 1.0, 0.0),
        );
        assert!(volume.contains(Vec3::new(4.0, 1.0, 0.0), world));
        assert!(volume.contains(Vec3::new(9.5, 1.0, 0.0), world));
        assert!(!volume.contains(Vec3::new(10.5, 1.0, 0.0), world));
    }

    #[test]
    fn global_volume_contains_every_camera() {
        let volume = PostProcessVolume::global();
        assert!(volume.contains(Vec3::new(1000.0, -500.0, 40.0), Mat4::IDENTITY));
    }

    #[test]
    fn local_volume_overrides_global_inside_its_bounds() {
        let mut scene = Scene::empty();
        let global = scene.create_entity("Global Volume", Transform::default());
        let mut global_volume = PostProcessVolume::global();
        global_volume.settings.bloom.enabled = true;
        scene.insert_component(global, global_volume);
        let local = scene.create_entity(
            "Local Volume",
            Transform::from_translation(Vec3::new(10.0, 0.0, 0.0)),
        );
        let mut local_volume = PostProcessVolume::local();
        local_volume.size = Vec3::splat(4.0);
        local_volume.priority = 5;
        local_volume.settings.vignette.enabled = true;
        scene.insert_component(local, local_volume);
        scene.update_world_transforms();

        let inside = scene.active_post_process(Vec3::new(10.0, 0.0, 0.0));
        assert!(inside.vignette.enabled);
        assert!(inside.bloom.enabled);
        let outside = scene.active_post_process(Vec3::new(100.0, 0.0, 0.0));
        assert!(outside.bloom.enabled);
        assert!(!outside.vignette.enabled);
    }

    #[test]
    fn volume_settings_clamp_to_supported_ranges() {
        let mut settings = PostProcessSettings::default();
        settings.bloom.intensity = 999.0;
        settings.color_grading.contrast = -2.0;
        settings.vignette.smoothness = 0.0;
        let clamped = settings.clamped();
        assert_eq!(clamped.bloom.intensity, 4.0);
        assert_eq!(clamped.color_grading.contrast, 0.0);
        assert_eq!(clamped.vignette.smoothness, 0.01);
    }
}
