//! Depth-aware, animated water surfaces.
//!
//! The CPU helpers in this module mirror `water.wgsl` exactly so gameplay code
//! (`Water:GetHeightAt`) agrees with what the renderer draws.

use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};

fn default_water_size() -> [f32; 2] {
    [50.0, 50.0]
}

fn default_water_subdivisions() -> u32 {
    64
}

fn default_wave_amplitude() -> f32 {
    0.6
}

fn default_wave_frequency() -> f32 {
    0.35
}

fn default_wave_speed() -> f32 {
    1.0
}

fn default_ripple_strength() -> f32 {
    0.35
}

fn default_shallow_color() -> [f32; 3] {
    [0.10, 0.32, 0.38]
}

fn default_deep_color() -> [f32; 3] {
    [0.015, 0.055, 0.12]
}

fn default_foam_color() -> [f32; 3] {
    [0.92, 0.96, 1.0]
}

fn default_depth_absorption() -> f32 {
    0.65
}

fn default_foam_depth() -> f32 {
    0.65
}

fn default_refraction_strength() -> f32 {
    0.08
}

fn default_reflection_strength() -> f32 {
    0.75
}

fn default_smoothness() -> f32 {
    0.85
}

/// Four directional wave components shared by the CPU and GPU samplers.
///
/// Directions are kept normalized and constants are duplicated in `water.wgsl`
/// on purpose: keeping the data static avoids a uniform round-trip for every
/// wave evaluation while still letting `GetHeightAt` match the visual surface.
pub const WATER_WAVE_DIRECTIONS: [[f32; 2]; 4] = [
    [0.8, 0.6],
    [-0.6, 0.8],
    [0.2, -0.979_795_96],
    [-0.94, -0.342_857_88],
];
/// Relative amplitude of each wave (the sum is exactly 1).
pub const WATER_WAVE_AMPLITUDES: [f32; 4] = [0.50, 0.25, 0.15, 0.10];
/// Relative spatial frequency of each wave.
pub const WATER_WAVE_FREQUENCIES: [f32; 4] = [1.0, 1.7, 2.6, 4.1];
/// Relative travel speed of each wave.
pub const WATER_WAVE_SPEEDS: [f32; 4] = [1.0, 1.35, 1.8, 2.2];
/// Phase offset so the four waves do not line up at the origin.
pub const WATER_WAVE_PHASES: [f32; 4] = [0.0, 1.3, 2.1, 4.2];

/// One animated water surface, designed to sit over dynamic-mesh terrain or a mesh.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WaterComponent {
    pub enabled: bool,
    /// Local XZ extents of the generated water plane in world units.
    pub size: [f32; 2],
    /// Grid resolution per axis. Clamped to keep mobile builds responsive.
    pub subdivisions: u32,
    pub wave_amplitude: f32,
    pub wave_frequency: f32,
    pub wave_speed: f32,
    /// Small scrolling normal ripples layered on top of the broad waves.
    pub ripple_strength: f32,
    pub shallow_color: [f32; 3],
    pub deep_color: [f32; 3],
    pub foam_color: [f32; 3],
    /// How quickly water absorbs light with depth.
    pub depth_absorption: f32,
    /// Depth range where shoreline foam appears.
    pub foam_depth: f32,
    pub refraction_strength: f32,
    pub reflection_strength: f32,
    pub smoothness: f32,
}

impl Default for WaterComponent {
    fn default() -> Self {
        Self {
            enabled: true,
            size: default_water_size(),
            subdivisions: default_water_subdivisions(),
            wave_amplitude: default_wave_amplitude(),
            wave_frequency: default_wave_frequency(),
            wave_speed: default_wave_speed(),
            ripple_strength: default_ripple_strength(),
            shallow_color: default_shallow_color(),
            deep_color: default_deep_color(),
            foam_color: default_foam_color(),
            depth_absorption: default_depth_absorption(),
            foam_depth: default_foam_depth(),
            refraction_strength: default_refraction_strength(),
            reflection_strength: default_reflection_strength(),
            smoothness: default_smoothness(),
        }
    }
}

impl WaterComponent {
    /// Clamp values to ranges the GPU shader and editor expect.
    pub fn clamped(mut self) -> Self {
        self.size[0] = self.size[0].clamp(0.5, 2_000.0);
        self.size[1] = self.size[1].clamp(0.5, 2_000.0);
        self.subdivisions = self.subdivisions.clamp(2, 128);
        self.wave_amplitude = self.wave_amplitude.clamp(0.0, 2.0);
        self.wave_frequency = self.wave_frequency.clamp(0.0, 4.0);
        self.wave_speed = self.wave_speed.clamp(0.0, 8.0);
        self.ripple_strength = self.ripple_strength.clamp(0.0, 2.0);
        self.shallow_color = clamp_color(self.shallow_color);
        self.deep_color = clamp_color(self.deep_color);
        self.foam_color = clamp_color(self.foam_color);
        self.depth_absorption = self.depth_absorption.clamp(0.0, 4.0);
        self.foam_depth = self.foam_depth.clamp(0.0, 4.0);
        self.refraction_strength = self.refraction_strength.clamp(0.0, 0.5);
        self.reflection_strength = self.reflection_strength.clamp(0.0, 2.0);
        self.smoothness = self.smoothness.clamp(0.0, 1.0);
        self
    }

    pub fn ensure_valid(&mut self) {
        *self = self.clamped();
    }

    /// Analytic sum of the four directional waves at a local XZ position.
    pub fn sample_local_height(&self, local_x: f32, local_z: f32, time: f32) -> f32 {
        water_wave_height(
            local_x,
            local_z,
            time,
            self.wave_amplitude,
            self.wave_frequency,
            self.wave_speed,
        )
    }

    /// Analytical normal for [`Self::sample_local_height`].
    pub fn sample_local_normal(&self, local_x: f32, local_z: f32, time: f32) -> Vec3 {
        water_wave_normal(
            local_x,
            local_z,
            time,
            self.wave_amplitude,
            self.wave_frequency,
            self.wave_speed,
        )
    }

    /// Sample the world-space water height below `(world_x, world_z)`.
    ///
    /// The entity's world matrix maps the local plane into the scene, so parent
    /// rotations and non-uniform scales are handled correctly.
    pub fn sample_world_height(
        &self,
        world_matrix: Mat4,
        world_x: f32,
        world_z: f32,
        time: f32,
    ) -> f32 {
        let inverse = world_matrix.inverse();
        if !inverse.is_finite() {
            return world_matrix.w_axis.y + self.sample_local_height(world_x, world_z, time);
        }
        let local = inverse.transform_point3(Vec3::new(world_x, 0.0, world_z));
        let height = self.sample_local_height(local.x, local.z, time);
        world_matrix
            .transform_point3(Vec3::new(local.x, height, local.z))
            .y
    }
}

fn clamp_color(color: [f32; 3]) -> [f32; 3] {
    [
        color[0].clamp(0.0, 4.0),
        color[1].clamp(0.0, 4.0),
        color[2].clamp(0.0, 4.0),
    ]
}

/// Shared height evaluation used by `WaterComponent` and Lua.
pub fn water_wave_height(
    local_x: f32,
    local_z: f32,
    time: f32,
    amplitude: f32,
    frequency: f32,
    speed: f32,
) -> f32 {
    let base = frequency.max(0.0);
    let mut height = 0.0;
    for index in 0..4 {
        let direction = WATER_WAVE_DIRECTIONS[index];
        let phase = (direction[0] * local_x + direction[1] * local_z)
            * base
            * WATER_WAVE_FREQUENCIES[index]
            + time * speed * WATER_WAVE_SPEEDS[index]
            + WATER_WAVE_PHASES[index];
        height += phase.sin() * amplitude * WATER_WAVE_AMPLITUDES[index];
    }
    height
}

/// Analytical normal matching [`water_wave_height`].
pub fn water_wave_normal(
    local_x: f32,
    local_z: f32,
    time: f32,
    amplitude: f32,
    frequency: f32,
    speed: f32,
) -> Vec3 {
    let base = frequency.max(0.0);
    let mut slope_x = 0.0;
    let mut slope_z = 0.0;
    for index in 0..4 {
        let direction = WATER_WAVE_DIRECTIONS[index];
        let phase = (direction[0] * local_x + direction[1] * local_z)
            * base
            * WATER_WAVE_FREQUENCIES[index]
            + time * speed * WATER_WAVE_SPEEDS[index]
            + WATER_WAVE_PHASES[index];
        let derivative = phase.cos() * amplitude * WATER_WAVE_AMPLITUDES[index];
        slope_x += derivative * direction[0] * base * WATER_WAVE_FREQUENCIES[index];
        slope_z += derivative * direction[1] * base * WATER_WAVE_FREQUENCIES[index];
    }
    Vec3::new(-slope_x, 1.0, -slope_z).normalize_or(Vec3::Y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave_height_matches_hand_evaluated_sum() {
        let component = WaterComponent {
            wave_amplitude: 0.5,
            wave_frequency: 0.4,
            wave_speed: 1.2,
            ..WaterComponent::default()
        };
        let x = 3.25;
        let z = -1.5;
        let time = 2.0;
        let mut expected = 0.0;
        for index in 0..4 {
            let direction = WATER_WAVE_DIRECTIONS[index];
            let phase = (direction[0] * x + direction[1] * z) * 0.4 * WATER_WAVE_FREQUENCIES[index]
                + time * 1.2 * WATER_WAVE_SPEEDS[index]
                + WATER_WAVE_PHASES[index];
            expected += phase.sin() * 0.5 * WATER_WAVE_AMPLITUDES[index];
        }
        let actual = component.sample_local_height(x, z, time);
        assert!((actual - expected).abs() < 1e-6);
        assert!(actual.abs() <= component.wave_amplitude + 1e-6);
    }

    #[test]
    fn normal_faces_up_and_is_finite() {
        let component = WaterComponent::default();
        let normal = component.sample_local_normal(10.0, -4.0, 0.75);
        assert!(normal.is_finite());
        assert!(normal.y > 0.0);
        assert!((normal.length() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn world_height_respects_entity_transform() {
        let component = WaterComponent {
            wave_amplitude: 0.0,
            ..WaterComponent::default()
        };
        let matrix = Mat4::from_scale_rotation_translation(
            Vec3::new(2.0, 3.0, 2.0),
            glam::Quat::IDENTITY,
            Vec3::new(5.0, 10.0, -2.0),
        );
        let height = component.sample_world_height(matrix, 9.0, 2.0, 0.0);
        assert!((height - 10.0).abs() < 1e-5);
    }

    #[test]
    fn invalid_values_are_clamped() {
        let component = WaterComponent {
            size: [0.0, 9_999.0],
            subdivisions: 0,
            wave_amplitude: 99.0,
            wave_frequency: -2.0,
            wave_speed: 100.0,
            ripple_strength: 5.0,
            depth_absorption: -1.0,
            foam_depth: 9.0,
            refraction_strength: 1.0,
            reflection_strength: 9.0,
            smoothness: 2.0,
            ..WaterComponent::default()
        }
        .clamped();
        assert_eq!(component.size, [0.5, 2_000.0]);
        assert_eq!(component.subdivisions, 2);
        assert_eq!(component.wave_amplitude, 2.0);
        assert_eq!(component.wave_frequency, 0.0);
        assert_eq!(component.wave_speed, 8.0);
        assert_eq!(component.ripple_strength, 2.0);
        assert_eq!(component.depth_absorption, 0.0);
        assert_eq!(component.foam_depth, 4.0);
        assert_eq!(component.refraction_strength, 0.5);
        assert_eq!(component.reflection_strength, 2.0);
        assert_eq!(component.smoothness, 1.0);
    }

    #[test]
    fn water_round_trips_through_ron() {
        let component = WaterComponent {
            size: [12.0, 8.0],
            wave_amplitude: 0.9,
            ..WaterComponent::default()
        };
        let text = ron::ser::to_string(&component).expect("serialize water");
        let loaded: WaterComponent = ron::from_str(&text).expect("deserialize water");
        assert_eq!(loaded, component);
    }
}
