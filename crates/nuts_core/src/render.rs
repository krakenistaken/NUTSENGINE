//! Scene-wide environment, lighting, shadow and graphics controls shared by the
//! editor, player and headless builds.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;

fn default_true() -> bool {
    true
}

fn default_shadow_distance() -> f32 {
    50.0
}

fn default_shadow_resolution() -> u32 {
    2048
}

fn default_shadow_bias() -> f32 {
    0.0015
}

fn default_shadow_normal_bias() -> f32 {
    0.015
}

fn default_shadow_cascade_count() -> u32 {
    3
}

fn default_shadow_cascade_split_lambda() -> f32 {
    0.65
}

fn default_shadow_cascade_blend() -> f32 {
    0.10
}

fn default_bloom_threshold() -> f32 {
    1.0
}

fn default_bloom_soft_knee() -> f32 {
    0.5
}

fn default_bloom_intensity() -> f32 {
    0.35
}

fn default_bloom_radius() -> f32 {
    1.0
}

fn default_bloom_mip_count() -> u32 {
    4
}

fn default_max_active_lights() -> u32 {
    8
}

fn default_max_light_distance() -> f32 {
    60.0
}

fn default_reflection_intensity() -> f32 {
    1.0
}

fn default_ambient_intensity() -> f32 {
    1.0
}

fn default_sun_size() -> f32 {
    0.04
}

fn default_render_scale() -> f32 {
    1.0
}

fn default_detail_distance_multiplier() -> f32 {
    1.0
}

fn default_exposure() -> f32 {
    1.0
}

fn default_contrast() -> f32 {
    1.0
}

fn default_saturation() -> f32 {
    1.05
}

fn default_fog_density() -> f32 {
    0.015
}

fn default_sky_zenith_color() -> [f32; 3] {
    [0.08, 0.14, 0.28]
}

fn default_sky_horizon_color() -> [f32; 3] {
    [0.52, 0.66, 0.88]
}

fn default_ground_horizon_color() -> [f32; 3] {
    [0.16, 0.14, 0.12]
}

fn default_fog_color() -> [f32; 3] {
    [0.55, 0.67, 0.82]
}

fn default_gravity() -> [f32; 3] {
    [0.0, -9.81, 0.0]
}

/// Shadow sampling strategy used by the scene shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[repr(u32)]
pub enum ShadowFilterMode {
    /// One depth comparison per fragment.
    Hard = 0,
    /// Four-tap rotated Poisson disk filter.
    #[default]
    MediumPoisson = 1,
    /// Nine-tap 3x3 PCF kernel.
    SoftPcf = 2,
}

impl ShadowFilterMode {
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Hard => "Hard (1-Tap)",
            Self::MediumPoisson => "Medium (4-Tap Poisson)",
            Self::SoftPcf => "Soft (9-Tap PCF)",
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Hard => "Hard",
            Self::MediumPoisson => "MediumPoisson",
            Self::SoftPcf => "SoftPcf",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "hard" | "hard (1-tap)" | "0" => Some(Self::Hard),
            "medium"
            | "mediumpoisson"
            | "medium_poisson"
            | "medium poisson"
            | "medium (4-tap poisson)"
            | "1" => Some(Self::MediumPoisson),
            "soft" | "softpcf" | "soft_pcf" | "soft pcf" | "soft (9-tap pcf)" | "2" => {
                Some(Self::SoftPcf)
            }
            _ => None,
        }
    }
}

/// Display tonemapping curve applied after HDR lighting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[repr(u32)]
pub enum TonemappingMode {
    /// Straight clamp to the display range.
    None = 0,
    /// Reinhard 2002 curve.
    Reinhard = 1,
    /// Narkowicz ACES Filmic approximation.
    #[default]
    AcesFilmic = 2,
}

impl TonemappingMode {
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Reinhard => "Reinhard",
            Self::AcesFilmic => "ACES Filmic",
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Reinhard => "Reinhard",
            Self::AcesFilmic => "AcesFilmic",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "none" | "0" => Some(Self::None),
            "reinhard" | "1" => Some(Self::Reinhard),
            "aces" | "acesfilmic" | "aces_filmic" | "aces filmic" | "2" => Some(Self::AcesFilmic),
            _ => None,
        }
    }
}

/// Errors for persisted player graphics settings.
#[derive(Debug, Error)]
pub enum EnvironmentSettingsError {
    #[error("graphics settings I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("graphics settings RON failed: {0}")]
    Ron(String),
}

/// Granular scene-wide lighting, shadow and graphics settings.
///
/// Every field has a `serde` default so older `.nutscene` files and tests load
/// unchanged. Presets only write these normal fields; nothing is locked.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EnvironmentSettings {
    #[serde(default = "default_true")]
    pub skybox_enabled: bool,
    #[serde(default = "default_sky_zenith_color")]
    pub sky_zenith_color: [f32; 3],
    #[serde(default = "default_sky_horizon_color")]
    pub sky_horizon_color: [f32; 3],
    #[serde(default = "default_ground_horizon_color")]
    pub ground_horizon_color: [f32; 3],
    #[serde(default = "default_sun_size")]
    pub sun_size: f32,
    #[serde(default = "default_ambient_intensity")]
    pub ambient_intensity: f32,
    #[serde(default)]
    pub fog_enabled: bool,
    #[serde(default = "default_fog_color")]
    pub fog_color: [f32; 3],
    #[serde(default = "default_fog_density")]
    pub fog_density: f32,
    #[serde(default = "default_true", alias = "shadows")]
    pub shadows_enabled: bool,
    #[serde(default = "default_shadow_distance")]
    pub shadow_distance: f32,
    #[serde(default = "default_shadow_resolution")]
    pub shadow_resolution: u32,
    #[serde(default)]
    pub shadow_filter: ShadowFilterMode,
    #[serde(default = "default_shadow_bias")]
    pub shadow_bias: f32,
    #[serde(default = "default_shadow_normal_bias")]
    pub shadow_normal_bias: f32,
    /// Number of cascaded shadow maps rendered (`1..=3`).
    #[serde(default = "default_shadow_cascade_count")]
    pub shadow_cascade_count: u32,
    /// PSSM logarithmic/linear split blend (`0.0` = linear, `1.0` = logarithmic).
    #[serde(default = "default_shadow_cascade_split_lambda")]
    pub shadow_cascade_split_lambda: f32,
    /// Fraction of a cascade range used to smoothly blend into the next one.
    #[serde(default = "default_shadow_cascade_blend")]
    pub shadow_cascade_blend: f32,
    /// Tint near/mid/far cascades green/yellow/blue while tuning.
    #[serde(default)]
    pub debug_visualize_cascades: bool,
    #[serde(default = "default_max_active_lights")]
    pub max_active_lights: u32,
    #[serde(default = "default_max_light_distance")]
    pub max_light_distance: f32,
    #[serde(default = "default_true")]
    pub ibl_reflections_enabled: bool,
    #[serde(default = "default_reflection_intensity")]
    pub reflection_intensity: f32,
    #[serde(default = "default_render_scale")]
    pub render_scale: f32,
    #[serde(default = "default_detail_distance_multiplier")]
    pub detail_distance_multiplier: f32,
    /// World-space gravity applied to dynamic rigid bodies.
    #[serde(default = "default_gravity")]
    pub gravity: [f32; 3],
    #[serde(default)]
    pub tonemapping: TonemappingMode,
    #[serde(default = "default_exposure")]
    pub exposure: f32,
    #[serde(default = "default_contrast")]
    pub contrast: f32,
    #[serde(default = "default_saturation")]
    pub saturation: f32,
    /// Enable the mobile-friendly dual-filter HDR bloom chain.
    #[serde(default = "default_true")]
    pub bloom_enabled: bool,
    #[serde(default = "default_bloom_threshold")]
    pub bloom_threshold: f32,
    #[serde(default = "default_bloom_soft_knee")]
    pub bloom_soft_knee: f32,
    #[serde(default = "default_bloom_intensity")]
    pub bloom_intensity: f32,
    #[serde(default = "default_bloom_radius")]
    pub bloom_radius: f32,
    /// Number of half-resolution mip levels used by the bloom chain (`2..=5`).
    #[serde(default = "default_bloom_mip_count")]
    pub bloom_mip_count: u32,
}

impl Default for EnvironmentSettings {
    fn default() -> Self {
        Self {
            skybox_enabled: true,
            sky_zenith_color: default_sky_zenith_color(),
            sky_horizon_color: default_sky_horizon_color(),
            ground_horizon_color: default_ground_horizon_color(),
            sun_size: default_sun_size(),
            ambient_intensity: default_ambient_intensity(),
            fog_enabled: false,
            fog_color: default_fog_color(),
            fog_density: default_fog_density(),
            shadows_enabled: true,
            shadow_distance: default_shadow_distance(),
            shadow_resolution: default_shadow_resolution(),
            shadow_filter: ShadowFilterMode::MediumPoisson,
            shadow_bias: default_shadow_bias(),
            shadow_normal_bias: default_shadow_normal_bias(),
            shadow_cascade_count: default_shadow_cascade_count(),
            shadow_cascade_split_lambda: default_shadow_cascade_split_lambda(),
            shadow_cascade_blend: default_shadow_cascade_blend(),
            debug_visualize_cascades: false,
            max_active_lights: default_max_active_lights(),
            max_light_distance: default_max_light_distance(),
            ibl_reflections_enabled: true,
            reflection_intensity: default_reflection_intensity(),
            render_scale: default_render_scale(),
            detail_distance_multiplier: default_detail_distance_multiplier(),
            gravity: default_gravity(),
            tonemapping: TonemappingMode::AcesFilmic,
            exposure: default_exposure(),
            contrast: default_contrast(),
            saturation: default_saturation(),
            bloom_enabled: true,
            bloom_threshold: default_bloom_threshold(),
            bloom_soft_knee: default_bloom_soft_knee(),
            bloom_intensity: default_bloom_intensity(),
            bloom_radius: default_bloom_radius(),
            bloom_mip_count: default_bloom_mip_count(),
        }
    }
}

impl EnvironmentSettings {
    /// Gravity as a vector for physics stepping.
    pub fn gravity_vec3(&self) -> glam::Vec3 {
        glam::Vec3::from_array(self.gravity)
    }

    /// Clamp every field into the range accepted by the renderer and UI.
    pub fn clamped(mut self) -> Self {
        self.sky_zenith_color = clamp_color(self.sky_zenith_color);
        self.sky_horizon_color = clamp_color(self.sky_horizon_color);
        self.ground_horizon_color = clamp_color(self.ground_horizon_color);
        self.fog_color = clamp_color(self.fog_color);
        self.sun_size = self.sun_size.clamp(0.0, 1.0);
        self.ambient_intensity = self.ambient_intensity.clamp(0.0, 3.0);
        self.fog_density = self.fog_density.clamp(0.0, 1.0);
        self.shadow_distance = self.shadow_distance.clamp(5.0, 250.0);
        self.shadow_resolution = sanitize_shadow_resolution(self.shadow_resolution);
        self.shadow_bias = self.shadow_bias.clamp(0.0001, 0.02);
        self.shadow_normal_bias = self.shadow_normal_bias.clamp(0.0, 0.1);
        self.shadow_cascade_count = self.shadow_cascade_count.clamp(1, 3);
        self.shadow_cascade_split_lambda = self.shadow_cascade_split_lambda.clamp(0.0, 1.0);
        self.shadow_cascade_blend = self.shadow_cascade_blend.clamp(0.0, 0.25);
        self.max_active_lights = self.max_active_lights.min(16);
        self.max_light_distance = self.max_light_distance.clamp(5.0, 300.0);
        self.reflection_intensity = self.reflection_intensity.clamp(0.0, 3.0);
        self.render_scale = self.render_scale.clamp(0.5, 1.0);
        self.detail_distance_multiplier = self.detail_distance_multiplier.clamp(0.2, 2.0);
        self.exposure = self.exposure.clamp(0.1, 5.0);
        self.contrast = self.contrast.clamp(0.5, 2.0);
        self.saturation = self.saturation.clamp(0.0, 2.0);
        self.bloom_threshold = self.bloom_threshold.clamp(0.1, 5.0);
        self.bloom_soft_knee = self.bloom_soft_knee.clamp(0.0, 1.0);
        self.bloom_intensity = self.bloom_intensity.clamp(0.0, 2.0);
        self.bloom_radius = self.bloom_radius.clamp(0.25, 2.0);
        self.bloom_mip_count = self.bloom_mip_count.clamp(2, 5);
        self
    }

    /// True when every field still has its default value.
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Populate all fields for a convenience preset. Individual fields remain
    /// freely editable afterward.
    pub fn apply_preset(&mut self, preset_name: &str) {
        match preset_name.trim().to_ascii_lowercase().as_str() {
            "low" => {
                self.shadows_enabled = true;
                self.shadow_distance = 20.0;
                self.shadow_resolution = 512;
                self.shadow_filter = ShadowFilterMode::Hard;
                self.shadow_bias = 0.003;
                self.shadow_normal_bias = 0.03;
                self.shadow_cascade_count = 1;
                self.shadow_cascade_split_lambda = 0.65;
                self.shadow_cascade_blend = 0.10;
                self.debug_visualize_cascades = false;
                self.bloom_enabled = false;
                self.bloom_mip_count = 3;
                self.bloom_intensity = 0.30;
                self.max_active_lights = 2;
                self.max_light_distance = 30.0;
                self.ibl_reflections_enabled = false;
                self.reflection_intensity = 0.5;
                self.ambient_intensity = 0.7;
                self.render_scale = 0.75;
                self.detail_distance_multiplier = 0.5;
                self.tonemapping = TonemappingMode::AcesFilmic;
                self.exposure = 1.0;
                self.contrast = 0.95;
                self.saturation = 1.0;
                self.fog_enabled = true;
                self.fog_density = 0.025;
            }
            "medium" => {
                self.shadows_enabled = true;
                self.shadow_distance = 35.0;
                self.shadow_resolution = 1024;
                self.shadow_filter = ShadowFilterMode::MediumPoisson;
                self.shadow_bias = 0.002;
                self.shadow_normal_bias = 0.02;
                self.shadow_cascade_count = 2;
                self.shadow_cascade_split_lambda = 0.65;
                self.shadow_cascade_blend = 0.10;
                self.debug_visualize_cascades = false;
                self.bloom_enabled = true;
                self.bloom_mip_count = 3;
                self.bloom_intensity = 0.30;
                self.max_active_lights = 4;
                self.max_light_distance = 50.0;
                self.ibl_reflections_enabled = true;
                self.reflection_intensity = 0.8;
                self.ambient_intensity = 0.9;
                self.render_scale = 0.9;
                self.detail_distance_multiplier = 0.8;
                self.tonemapping = TonemappingMode::AcesFilmic;
                self.exposure = 1.0;
                self.contrast = 1.0;
                self.saturation = 1.0;
                self.fog_enabled = true;
                self.fog_density = 0.018;
            }
            "high" => {
                self.shadows_enabled = true;
                self.shadow_distance = 50.0;
                self.shadow_resolution = 2048;
                self.shadow_filter = ShadowFilterMode::MediumPoisson;
                self.shadow_bias = 0.0015;
                self.shadow_normal_bias = 0.015;
                self.shadow_cascade_count = 3;
                self.shadow_cascade_split_lambda = 0.65;
                self.shadow_cascade_blend = 0.10;
                self.debug_visualize_cascades = false;
                self.bloom_enabled = true;
                self.bloom_mip_count = 4;
                self.bloom_intensity = 0.35;
                self.max_active_lights = 8;
                self.max_light_distance = 60.0;
                self.ibl_reflections_enabled = true;
                self.reflection_intensity = 1.0;
                self.ambient_intensity = 1.0;
                self.render_scale = 1.0;
                self.detail_distance_multiplier = 1.0;
                self.tonemapping = TonemappingMode::AcesFilmic;
                self.exposure = 1.0;
                self.contrast = 1.0;
                self.saturation = 1.05;
                self.fog_enabled = false;
                self.fog_density = 0.015;
            }
            "ultra" => {
                self.shadows_enabled = true;
                self.shadow_distance = 100.0;
                self.shadow_resolution = 4096;
                self.shadow_filter = ShadowFilterMode::SoftPcf;
                self.shadow_bias = 0.001;
                self.shadow_normal_bias = 0.01;
                self.shadow_cascade_count = 3;
                self.shadow_cascade_split_lambda = 0.65;
                self.shadow_cascade_blend = 0.10;
                self.debug_visualize_cascades = false;
                self.bloom_enabled = true;
                self.bloom_mip_count = 5;
                self.bloom_intensity = 0.40;
                self.max_active_lights = 16;
                self.max_light_distance = 120.0;
                self.ibl_reflections_enabled = true;
                self.reflection_intensity = 1.25;
                self.ambient_intensity = 1.1;
                self.render_scale = 1.0;
                self.detail_distance_multiplier = 1.5;
                self.tonemapping = TonemappingMode::AcesFilmic;
                self.exposure = 1.0;
                self.contrast = 1.0;
                self.saturation = 1.1;
                self.fog_enabled = false;
                self.fog_density = 0.012;
            }
            _ => {}
        }
        *self = self.clamped();
    }

    /// Persist player-selected graphics settings as pretty RON.
    pub fn save_user_settings(&self, path: &Path) -> Result<(), EnvironmentSettingsError> {
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent)?;
        }
        let text = ron::ser::to_string_pretty(&self.clamped(), ron::ser::PrettyConfig::default())
            .map_err(|error| EnvironmentSettingsError::Ron(error.to_string()))?;
        fs::write(path, text)?;
        Ok(())
    }

    /// Load player-selected graphics settings, applying serde defaults for
    /// fields added by newer engine versions.
    pub fn load_user_settings(path: &Path) -> Result<Self, EnvironmentSettingsError> {
        let text = fs::read_to_string(path)?;
        let settings: Self = ron::from_str(&text)
            .map_err(|error| EnvironmentSettingsError::Ron(error.to_string()))?;
        Ok(settings.clamped())
    }
}

fn clamp_color(color: [f32; 3]) -> [f32; 3] {
    [
        color[0].clamp(0.0, 4.0),
        color[1].clamp(0.0, 4.0),
        color[2].clamp(0.0, 4.0),
    ]
}

fn sanitize_shadow_resolution(value: u32) -> u32 {
    [512u32, 1024, 2048, 4096]
        .into_iter()
        .min_by_key(|candidate| (*candidate).abs_diff(value))
        .unwrap_or(2048)
}

/// Backwards-compatible name for the expanded environment settings.
pub type RenderSettings = EnvironmentSettings;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_granular_and_backwards_compatible() {
        let settings = EnvironmentSettings::default();
        assert!(settings.shadows_enabled);
        assert_eq!(settings.shadow_distance, 50.0);
        assert_eq!(settings.shadow_resolution, 2048);
        assert_eq!(settings.shadow_filter, ShadowFilterMode::MediumPoisson);
        assert_eq!(settings.tonemapping, TonemappingMode::AcesFilmic);
        assert_eq!(settings.max_active_lights, 8);
        assert_eq!(settings.shadow_cascade_count, 3);
        assert_eq!(settings.shadow_cascade_split_lambda, 0.65);
        assert_eq!(settings.shadow_cascade_blend, 0.10);
        assert!(!settings.debug_visualize_cascades);
        assert!(settings.bloom_enabled);
        assert_eq!(settings.bloom_mip_count, 4);
        assert!(settings.is_default());
    }

    #[test]
    fn clamping_and_resolution_sanitizing_work() {
        let settings = EnvironmentSettings {
            shadow_distance: 1.0,
            shadow_resolution: 900,
            shadow_bias: 1.0,
            shadow_normal_bias: 1.0,
            max_active_lights: 99,
            max_light_distance: 1.0,
            reflection_intensity: 9.0,
            render_scale: 0.1,
            detail_distance_multiplier: 9.0,
            exposure: 100.0,
            contrast: 9.0,
            saturation: 9.0,
            shadow_cascade_count: 9,
            shadow_cascade_split_lambda: -1.0,
            shadow_cascade_blend: 7.0,
            bloom_threshold: 0.0,
            bloom_soft_knee: 5.0,
            bloom_intensity: 9.0,
            bloom_radius: 9.0,
            bloom_mip_count: 99,
            ..EnvironmentSettings::default()
        }
        .clamped();
        assert_eq!(settings.shadow_distance, 5.0);
        assert_eq!(settings.shadow_resolution, 1024);
        assert_eq!(settings.shadow_bias, 0.02);
        assert_eq!(settings.shadow_normal_bias, 0.1);
        assert_eq!(settings.max_active_lights, 16);
        assert_eq!(settings.max_light_distance, 5.0);
        assert_eq!(settings.reflection_intensity, 3.0);
        assert_eq!(settings.render_scale, 0.5);
        assert_eq!(settings.detail_distance_multiplier, 2.0);
        assert_eq!(settings.exposure, 5.0);
        assert_eq!(settings.contrast, 2.0);
        assert_eq!(settings.saturation, 2.0);
        assert_eq!(settings.shadow_cascade_count, 3);
        assert_eq!(settings.shadow_cascade_split_lambda, 0.0);
        assert_eq!(settings.shadow_cascade_blend, 0.25);
        assert_eq!(settings.bloom_threshold, 0.1);
        assert_eq!(settings.bloom_soft_knee, 1.0);
        assert_eq!(settings.bloom_intensity, 2.0);
        assert_eq!(settings.bloom_radius, 2.0);
        assert_eq!(settings.bloom_mip_count, 5);
    }

    #[test]
    fn presets_populate_individual_fields() {
        let mut settings = EnvironmentSettings::default();
        settings.apply_preset("Low");
        assert_eq!(settings.shadow_distance, 20.0);
        assert_eq!(settings.shadow_resolution, 512);
        assert_eq!(settings.shadow_filter, ShadowFilterMode::Hard);
        settings.shadow_distance = 42.0;
        assert_eq!(settings.shadow_distance, 42.0);
        settings.apply_preset("Ultra");
        assert_eq!(settings.shadow_resolution, 4096);
        assert_eq!(settings.max_active_lights, 16);
        assert_eq!(settings.shadow_filter, ShadowFilterMode::SoftPcf);
    }

    #[test]
    fn old_scenes_default_missing_fields() {
        let settings: EnvironmentSettings =
            ron::from_str("(shadows: false, shadow_distance: 12.5, exposure: 1.8)")
                .expect("legacy settings parse");
        assert!(!settings.shadows_enabled);
        assert_eq!(settings.shadow_distance, 12.5);
        assert_eq!(settings.exposure, 1.8);
        assert_eq!(settings.shadow_filter, ShadowFilterMode::MediumPoisson);
        assert_eq!(settings.shadow_cascade_count, 3);
        assert_eq!(settings.shadow_cascade_split_lambda, 0.65);
        assert_eq!(settings.shadow_cascade_blend, 0.10);
        assert!(settings.bloom_enabled);
        assert_eq!(settings.bloom_mip_count, 4);
    }

    #[test]
    fn user_settings_round_trip() {
        let path = std::env::temp_dir().join(format!(
            "nuts_graphics_settings_{}_{}.ron",
            std::process::id(),
            crate::hub::unix_now()
        ));
        let mut settings = EnvironmentSettings::default();
        settings.shadow_distance = 33.0;
        settings.render_scale = 0.75;
        settings.save_user_settings(&path).expect("save settings");
        let loaded = EnvironmentSettings::load_user_settings(&path).expect("load settings");
        assert_eq!(loaded.shadow_distance, 33.0);
        assert_eq!(loaded.render_scale, 0.75);
        std::fs::remove_file(path).ok();
    }
}
