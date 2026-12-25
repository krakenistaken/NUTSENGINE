//! Unity Shuriken-style particle system, implemented without external crates.
//!
//! The module contains three layers:
//!
//! * authoring data ([`ParticleConfig`] with eight independent modules),
//! * `.nutfx` persistence (pretty RON), and
//! * a deterministic runtime pool stepped by [`Scene::step_particles`].
//!
//! All randomness flows through [`ParticleRng`], a tiny xorshift generator
//! seeded from the entity's stable ID, so playback is reproducible for the same
//! sequence of steps.

use std::fs;
use std::path::Path;

use glam::{EulerRot, Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::scene::{EntityId, PrimitiveKind, Scene};

/// World gravity used by [`MainModule::gravity_modifier`].
pub const PARTICLE_GRAVITY: Vec3 = Vec3::new(0.0, -9.81, 0.0);
/// Hard upper bound for [`MainModule::max_particles`].
pub const MAX_PARTICLES: usize = 20_000;

/// Deterministic xorshift32 generator used by the particle simulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParticleRng {
    state: u32,
}

impl ParticleRng {
    pub fn new(seed: u32) -> Self {
        Self { state: seed.max(1) }
    }

    pub fn next_u32(&mut self) -> u32 {
        let mut value = self.state;
        value ^= value << 13;
        value ^= value >> 17;
        value ^= value << 5;
        self.state = value;
        value
    }

    /// Uniform float in `0.0..1.0`.
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / 16_777_216.0
    }

    /// Uniform float in `min..=max`.
    pub fn range(&mut self, min: f32, max: f32) -> f32 {
        if max <= min {
            min
        } else {
            min + (max - min) * self.next_f32()
        }
    }

    /// Uniform random point on the unit sphere.
    pub fn unit_vector(&mut self) -> Vec3 {
        let z = self.range(-1.0, 1.0);
        let angle = self.range(0.0, std::f32::consts::TAU);
        let radius = (1.0 - z * z).max(0.0).sqrt();
        Vec3::new(radius * angle.cos(), z, radius * angle.sin()).normalize_or_zero()
    }

    /// Uniform point inside the unit disk, returned as `(x, z)`.
    pub fn unit_disk(&mut self) -> (f32, f32) {
        let angle = self.range(0.0, std::f32::consts::TAU);
        let radius = self.next_f32().sqrt();
        (radius * angle.cos(), radius * angle.sin())
    }
}

/// A random range sampled uniformly on spawn.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RangeValue {
    pub min: f32,
    pub max: f32,
}

impl RangeValue {
    pub const fn constant(value: f32) -> Self {
        Self {
            min: value,
            max: value,
        }
    }

    pub fn sample(&self, rng: &mut ParticleRng) -> f32 {
        rng.range(self.min, self.max)
    }
}

impl Default for RangeValue {
    fn default() -> Self {
        Self::constant(1.0)
    }
}

/// Four-stop RGBA gradient sampled over normalized particle age.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ColorGradient {
    /// `(time 0..=1, rgba)` stops.
    #[serde(default = "default_gradient_stops")]
    pub stops: [(f32, [f32; 4]); 4],
}

fn default_gradient_stops() -> [(f32, [f32; 4]); 4] {
    [
        (0.0, [1.0, 1.0, 1.0, 1.0]),
        (0.33, [1.0, 1.0, 1.0, 0.85]),
        (0.66, [1.0, 1.0, 1.0, 0.4]),
        (1.0, [1.0, 1.0, 1.0, 0.0]),
    ]
}

impl Default for ColorGradient {
    fn default() -> Self {
        Self {
            stops: default_gradient_stops(),
        }
    }
}

impl ColorGradient {
    /// Smooth RGBA sample at `t`, clamped to `0..=1`.
    ///
    /// Stops are sorted defensively so Inspector edits with out-of-order times
    /// still produce a sensible gradient.
    pub fn evaluate(&self, t: f32) -> [f32; 4] {
        let t = t.clamp(0.0, 1.0);
        let mut stops = self.stops;
        stops.sort_by(|left, right| left.0.total_cmp(&right.0));

        let first = stops[0];
        if t <= first.0 {
            return first.1;
        }
        for pair in stops.windows(2) {
            let (t0, c0) = pair[0];
            let (t1, c1) = pair[1];
            if t <= t1 {
                let span = (t1 - t0).max(1.0e-6);
                let k = ((t - t0) / span).clamp(0.0, 1.0);
                let mut color = [0.0; 4];
                for index in 0..4 {
                    color[index] = c0[index] + (c1[index] - c0[index]) * k;
                }
                return color;
            }
        }
        stops[3].1
    }
}

/// Size multiplier over a particle's lifetime.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SizeCurveMode {
    Constant(f32),
    LinearShrink,
    LinearGrow,
    PulseBell,
    EaseOutGrow,
    /// Four `(time, scale)` control points with linear interpolation.
    CustomKeyframes([(f32, f32); 4]),
}

impl Default for SizeCurveMode {
    fn default() -> Self {
        Self::LinearShrink
    }
}

impl SizeCurveMode {
    pub const ALL: [Self; 6] = [
        Self::Constant(1.0),
        Self::LinearShrink,
        Self::LinearGrow,
        Self::PulseBell,
        Self::EaseOutGrow,
        Self::CustomKeyframes([(0.0, 0.4), (0.33, 1.0), (0.66, 0.8), (1.0, 0.1)]),
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Constant(_) => "Constant",
            Self::LinearShrink => "Linear Shrink",
            Self::LinearGrow => "Linear Grow",
            Self::PulseBell => "Pulse Bell",
            Self::EaseOutGrow => "Ease Out Grow",
            Self::CustomKeyframes(_) => "Custom Keyframes",
        }
    }

    pub fn evaluate(self, t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        match self {
            Self::Constant(value) => value,
            Self::LinearShrink => 1.0 - t,
            Self::LinearGrow => 0.2 + 0.8 * t,
            Self::PulseBell => (std::f32::consts::PI * t).sin().max(0.0),
            Self::EaseOutGrow => 1.0 - (1.0 - t) * (1.0 - t),
            Self::CustomKeyframes(mut keys) => {
                keys.sort_by(|left, right| left.0.total_cmp(&right.0));
                if t <= keys[0].0 {
                    return keys[0].1;
                }
                for pair in keys.windows(2) {
                    let (t0, v0) = pair[0];
                    let (t1, v1) = pair[1];
                    if t <= t1 {
                        let span = (t1 - t0).max(1.0e-6);
                        let k = ((t - t0) / span).clamp(0.0, 1.0);
                        return v0 + (v1 - v0) * k;
                    }
                }
                keys[3].1
            }
        }
    }
}

/// Whether particles simulate in world space or follow the emitter transform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SimulationSpace {
    Local,
    #[default]
    World,
}

impl SimulationSpace {
    pub const ALL: [Self; 2] = [Self::World, Self::Local];

    pub fn label(self) -> &'static str {
        match self {
            Self::World => "World",
            Self::Local => "Local",
        }
    }
}

/// Emission volume.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum EmitterShape {
    Cone {
        angle_deg: f32,
        radius: f32,
        length: f32,
        emit_from_volume: bool,
    },
    Sphere {
        radius: f32,
        /// `0` emits on the surface, `1` fills the volume.
        shell_thickness: f32,
    },
    Hemisphere {
        radius: f32,
        shell_thickness: f32,
    },
    Box {
        half_extents: Vec3,
    },
    Circle {
        radius: f32,
        arc_deg: f32,
    },
    Edge {
        half_length: f32,
    },
}

impl Default for EmitterShape {
    fn default() -> Self {
        Self::Cone {
            angle_deg: 22.0,
            radius: 0.12,
            length: 0.4,
            emit_from_volume: true,
        }
    }
}

impl EmitterShape {
    pub fn label(self) -> &'static str {
        match self {
            Self::Cone { .. } => "Cone",
            Self::Sphere { .. } => "Sphere",
            Self::Hemisphere { .. } => "Hemisphere",
            Self::Box { .. } => "Box",
            Self::Circle { .. } => "Circle",
            Self::Edge { .. } => "Edge",
        }
    }
}

/// One timed emission burst.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ParticleBurst {
    #[serde(default)]
    pub time: f32,
    #[serde(default)]
    pub count_min: u32,
    #[serde(default)]
    pub count_max: u32,
    /// Number of emissions; `0` is treated as a single burst.
    #[serde(default)]
    pub cycles: u32,
    #[serde(default)]
    pub interval: f32,
    #[serde(default = "default_probability")]
    pub probability: f32,
}

fn default_probability() -> f32 {
    1.0
}

impl Default for ParticleBurst {
    fn default() -> Self {
        Self {
            time: 0.0,
            count_min: 10,
            count_max: 10,
            cycles: 1,
            interval: 0.0,
            probability: 1.0,
        }
    }
}

/// Render primitive for particles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ParticleRenderMode {
    Billboard,
    StretchedBillboard {
        speed_scale: f32,
        length_scale: f32,
    },
    HorizontalBillboard,
    Mesh3D {
        primitive: PrimitiveKind,
        mesh_path: Option<String>,
    },
}

impl Default for ParticleRenderMode {
    fn default() -> Self {
        Self::Billboard
    }
}

impl ParticleRenderMode {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Billboard => "Billboard",
            Self::StretchedBillboard { .. } => "Stretched Billboard",
            Self::HorizontalBillboard => "Horizontal Billboard",
            Self::Mesh3D { .. } => "3D Mesh",
        }
    }
}

/// Blend mode of the particle material.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ParticleBlendMode {
    Additive,
    #[default]
    AlphaBlend,
}

impl ParticleBlendMode {
    pub const ALL: [Self; 2] = [Self::AlphaBlend, Self::Additive];

    pub fn label(self) -> &'static str {
        match self {
            Self::Additive => "Additive",
            Self::AlphaBlend => "Alpha Blend",
        }
    }
}

/// Module 1: emission lifetime, spawn ranges and global simulation settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MainModule {
    #[serde(default = "default_duration")]
    pub duration: f32,
    #[serde(default = "default_true")]
    pub looping: bool,
    #[serde(default)]
    pub prewarm: bool,
    #[serde(default)]
    pub start_delay: f32,
    #[serde(default = "default_lifetime")]
    pub start_lifetime: RangeValue,
    #[serde(default = "default_speed")]
    pub start_speed: RangeValue,
    #[serde(default = "default_size")]
    pub start_size: RangeValue,
    #[serde(default = "default_rotation")]
    pub start_rotation_deg: RangeValue,
    #[serde(default = "default_angular_velocity")]
    pub angular_velocity_deg: RangeValue,
    #[serde(default = "default_color_a")]
    pub start_color_a: [f32; 4],
    #[serde(default = "default_color_b")]
    pub start_color_b: [f32; 4],
    /// When false every particle uses [`Self::start_color_a`] exactly.
    #[serde(default = "default_true")]
    pub randomize_start_color: bool,
    #[serde(default)]
    pub gravity_modifier: f32,
    #[serde(default)]
    pub simulation_space: SimulationSpace,
    #[serde(default = "default_one")]
    pub simulation_speed: f32,
    #[serde(default = "default_max_particles")]
    pub max_particles: usize,
    #[serde(default = "default_true")]
    pub play_on_awake: bool,
}

fn default_duration() -> f32 {
    5.0
}
fn default_true() -> bool {
    true
}
fn default_one() -> f32 {
    1.0
}
fn default_lifetime() -> RangeValue {
    RangeValue { min: 1.0, max: 2.0 }
}
fn default_speed() -> RangeValue {
    RangeValue { min: 2.0, max: 4.0 }
}
fn default_size() -> RangeValue {
    RangeValue {
        min: 0.15,
        max: 0.35,
    }
}
fn default_rotation() -> RangeValue {
    RangeValue {
        min: 0.0,
        max: 360.0,
    }
}
fn default_angular_velocity() -> RangeValue {
    RangeValue {
        min: -90.0,
        max: 90.0,
    }
}
fn default_color_a() -> [f32; 4] {
    [1.0, 0.85, 0.55, 1.0]
}
fn default_color_b() -> [f32; 4] {
    [1.0, 0.4, 0.12, 1.0]
}
fn default_max_particles() -> usize {
    1000
}

impl Default for MainModule {
    fn default() -> Self {
        Self {
            duration: 5.0,
            looping: true,
            prewarm: false,
            start_delay: 0.0,
            start_lifetime: default_lifetime(),
            start_speed: default_speed(),
            start_size: default_size(),
            start_rotation_deg: default_rotation(),
            angular_velocity_deg: default_angular_velocity(),
            start_color_a: default_color_a(),
            start_color_b: default_color_b(),
            randomize_start_color: true,
            gravity_modifier: 0.0,
            simulation_space: SimulationSpace::World,
            simulation_speed: 1.0,
            max_particles: default_max_particles(),
            play_on_awake: true,
        }
    }
}

/// Module 2: continuous and burst emission.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmissionModule {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_rate")]
    pub rate_over_time: f32,
    #[serde(default)]
    pub rate_over_distance: f32,
    #[serde(default)]
    pub bursts: Vec<ParticleBurst>,
}

fn default_rate() -> f32 {
    35.0
}

impl Default for EmissionModule {
    fn default() -> Self {
        Self {
            enabled: true,
            rate_over_time: default_rate(),
            rate_over_distance: 0.0,
            bursts: Vec::new(),
        }
    }
}

/// Module 3: spawn volume.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShapeModule {
    #[serde(default)]
    pub shape: EmitterShape,
    #[serde(default = "default_randomize_direction")]
    pub randomize_direction: f32,
}

fn default_randomize_direction() -> f32 {
    0.15
}

impl Default for ShapeModule {
    fn default() -> Self {
        Self {
            shape: EmitterShape::default(),
            randomize_direction: default_randomize_direction(),
        }
    }
}

/// Module 4: forces applied over a particle's lifetime.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VelocityOverLifetimeModule {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub linear_force: Vec3,
    #[serde(default)]
    pub orbital_velocity: Vec3,
    #[serde(default)]
    pub radial_velocity: f32,
    #[serde(default)]
    pub drag: f32,
    #[serde(default)]
    pub turbulence_strength: f32,
    #[serde(default = "default_turbulence_frequency")]
    pub turbulence_frequency: f32,
}

fn default_turbulence_frequency() -> f32 {
    2.0
}

impl Default for VelocityOverLifetimeModule {
    fn default() -> Self {
        Self {
            enabled: false,
            linear_force: Vec3::ZERO,
            orbital_velocity: Vec3::ZERO,
            radial_velocity: 0.0,
            drag: 0.0,
            turbulence_strength: 0.0,
            turbulence_frequency: default_turbulence_frequency(),
        }
    }
}

/// Module 5: color gradient over lifetime.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColorOverLifetimeModule {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub gradient: ColorGradient,
}

impl Default for ColorOverLifetimeModule {
    fn default() -> Self {
        Self {
            enabled: true,
            gradient: ColorGradient::default(),
        }
    }
}

/// Module 6: size multiplier over lifetime.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SizeOverLifetimeModule {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub curve: SizeCurveMode,
}

impl Default for SizeOverLifetimeModule {
    fn default() -> Self {
        Self {
            enabled: true,
            curve: SizeCurveMode::default(),
        }
    }
}

/// Module 7: flipbook UV animation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextureSheetModule {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_one_u32")]
    pub tiles_x: u32,
    #[serde(default = "default_one_u32")]
    pub tiles_y: u32,
    #[serde(default = "default_one")]
    pub cycles: f32,
    #[serde(default)]
    pub random_start_frame: bool,
}

fn default_one_u32() -> u32 {
    1
}

impl Default for TextureSheetModule {
    fn default() -> Self {
        Self {
            enabled: false,
            tiles_x: 1,
            tiles_y: 1,
            cycles: 1.0,
            random_start_frame: false,
        }
    }
}

/// Module 8: collision, rendering and blend settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CollisionAndRendererModule {
    #[serde(default)]
    pub collide_with_ground: bool,
    #[serde(default)]
    pub ground_y: f32,
    #[serde(default)]
    pub collide_with_scene_colliders: bool,
    #[serde(default = "default_bounce")]
    pub bounce: f32,
    #[serde(default = "default_dampen")]
    pub dampen: f32,
    #[serde(default)]
    pub lifetime_loss_on_hit: f32,
    #[serde(default)]
    pub render_mode: ParticleRenderMode,
    #[serde(default)]
    pub blend_mode: ParticleBlendMode,
    #[serde(default)]
    pub texture_path: Option<String>,
}

fn default_bounce() -> f32 {
    0.45
}
fn default_dampen() -> f32 {
    0.2
}

impl Default for CollisionAndRendererModule {
    fn default() -> Self {
        Self {
            collide_with_ground: false,
            ground_y: 0.0,
            collide_with_scene_colliders: false,
            bounce: default_bounce(),
            dampen: default_dampen(),
            lifetime_loss_on_hit: 0.0,
            render_mode: ParticleRenderMode::Billboard,
            blend_mode: ParticleBlendMode::AlphaBlend,
            texture_path: Some("assets/textures/particle_soft.png".to_owned()),
        }
    }
}

/// The eight-module particle authoring configuration stored in `.nutfx` files.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParticleConfig {
    #[serde(default)]
    pub main: MainModule,
    #[serde(default)]
    pub emission: EmissionModule,
    #[serde(default)]
    pub shape: ShapeModule,
    #[serde(default)]
    pub velocity: VelocityOverLifetimeModule,
    #[serde(default)]
    pub color: ColorOverLifetimeModule,
    #[serde(default)]
    pub size: SizeOverLifetimeModule,
    #[serde(default)]
    pub texture_sheet: TextureSheetModule,
    #[serde(default)]
    pub renderer: CollisionAndRendererModule,
}

impl Default for ParticleConfig {
    fn default() -> Self {
        Self {
            main: MainModule::default(),
            emission: EmissionModule::default(),
            shape: ShapeModule::default(),
            velocity: VelocityOverLifetimeModule::default(),
            color: ColorOverLifetimeModule::default(),
            size: SizeOverLifetimeModule::default(),
            texture_sheet: TextureSheetModule::default(),
            renderer: CollisionAndRendererModule::default(),
        }
    }
}

/// Errors produced while reading or writing `.nutfx` files.
#[derive(Debug, Error)]
pub enum ParticleError {
    #[error("particle asset I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("failed to serialize particle asset: {0}")]
    Serialize(#[from] ron::Error),
    #[error("failed to parse particle asset: {0}")]
    Deserialize(#[from] ron::error::SpannedError),
}

impl ParticleConfig {
    /// Write this configuration as pretty RON.
    pub fn save_to_file(&self, path: impl AsRef<Path>) -> Result<(), ParticleError> {
        let text = ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())?;
        fs::write(path, text)?;
        Ok(())
    }

    /// Read a `.nutfx` file.
    pub fn load_from_file(path: impl AsRef<Path>) -> Result<Self, ParticleError> {
        let text = fs::read_to_string(path)?;
        Ok(ron::from_str(&text)?)
    }

    /// Evaluate the visual state of one live particle.
    pub fn render_particle(&self, particle: &ParticleInstance) -> RenderedParticle {
        let t = (particle.age / particle.lifetime.max(1.0e-5)).clamp(0.0, 1.0);
        let size_multiplier = if self.size.enabled {
            self.size.curve.evaluate(t)
        } else {
            1.0
        };
        let mut color = particle.start_color;
        if self.color.enabled {
            let gradient = self.color.gradient.evaluate(t);
            for index in 0..4 {
                color[index] *= gradient[index];
            }
        }
        RenderedParticle {
            world_pos: particle.position,
            velocity: particle.velocity,
            size: (particle.start_size * size_multiplier).max(0.0),
            rotation_deg: particle.rotation_deg,
            color,
            uv_rect: self.texture_uv_rect(particle, t),
        }
    }

    fn texture_uv_rect(&self, particle: &ParticleInstance, t: f32) -> [f32; 4] {
        let sheet = &self.texture_sheet;
        let tiles_x = sheet.tiles_x.max(1);
        let tiles_y = sheet.tiles_y.max(1);
        let frames = (tiles_x * tiles_y).max(1);
        let frame = if sheet.enabled {
            let offset = if sheet.random_start_frame {
                particle.seed % frames
            } else {
                0
            };
            let advanced = (t * sheet.cycles.max(0.0) * frames as f32).floor() as u32;
            (offset + advanced) % frames
        } else {
            0
        };
        let u0 = (frame % tiles_x) as f32 / tiles_x as f32;
        let v0 = (frame / tiles_x) as f32 / tiles_y as f32;
        [u0, v0, u0 + 1.0 / tiles_x as f32, v0 + 1.0 / tiles_y as f32]
    }
}

/// One live particle in the runtime pool.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParticleInstance {
    pub position: Vec3,
    pub velocity: Vec3,
    pub age: f32,
    pub lifetime: f32,
    pub start_size: f32,
    pub rotation_deg: f32,
    pub angular_vel_deg: f32,
    pub start_color: [f32; 4],
    pub seed: u32,
}

/// Evaluated particle state consumed by the renderer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderedParticle {
    pub world_pos: Vec3,
    pub velocity: Vec3,
    pub size: f32,
    pub rotation_deg: f32,
    pub color: [f32; 4],
    pub uv_rect: [f32; 4],
}

/// Runtime pool for one emitter entity. Never serialized.
#[derive(Debug, Clone)]
pub struct ParticleSystemState {
    /// Playback time in seconds (wraps for looping effects).
    pub time: f32,
    pub particles: Vec<ParticleInstance>,
    emission_accumulator: f32,
    distance_accumulator: f32,
    last_emitter_matrix: Mat4,
    last_emitter_position: Vec3,
    rng: ParticleRng,
    started: bool,
    first_advance: bool,
}

impl ParticleSystemState {
    fn new(id: EntityId, matrix: Mat4) -> Self {
        let seed = (id.0 as u32)
            .wrapping_mul(747_796_405)
            .wrapping_add(2_891_336_453);
        Self {
            time: 0.0,
            particles: Vec::new(),
            emission_accumulator: 0.0,
            distance_accumulator: 0.0,
            last_emitter_matrix: matrix,
            last_emitter_position: matrix.w_axis.truncate(),
            rng: ParticleRng::new(seed),
            started: false,
            first_advance: true,
        }
    }
}

/// Particle emitter attached to a scene entity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParticleEmitter {
    /// Optional shared `.nutfx` asset this emitter was loaded from.
    #[serde(default)]
    pub asset_path: Option<String>,
    #[serde(default)]
    pub config: ParticleConfig,
    #[serde(default = "default_true")]
    pub playing: bool,
}

impl Default for ParticleEmitter {
    fn default() -> Self {
        Self {
            asset_path: None,
            config: ParticleConfig::default(),
            playing: true,
        }
    }
}

impl ParticleEmitter {
    pub fn new(config: ParticleConfig) -> Self {
        Self {
            asset_path: None,
            config,
            playing: true,
        }
    }

    pub fn from_asset(path: impl Into<String>) -> Result<Self, ParticleError> {
        let path = path.into();
        Ok(Self {
            config: ParticleConfig::load_from_file(&path)?,
            asset_path: Some(path),
            playing: true,
        })
    }
}

// ---------------------------------------------------------------------------
// Built-in presets
// ---------------------------------------------------------------------------

impl ParticleConfig {
    fn campfire_gradient() -> ColorGradient {
        ColorGradient {
            stops: [
                (0.0, [1.0, 0.95, 0.55, 1.0]),
                (0.25, [1.0, 0.68, 0.16, 1.0]),
                (0.6, [0.9, 0.2, 0.03, 0.85]),
                (1.0, [0.22, 0.02, 0.0, 0.0]),
            ],
        }
    }

    pub fn preset_campfire() -> Self {
        let mut config = Self::default();
        config.main.duration = 5.0;
        config.main.looping = true;
        config.main.prewarm = true;
        config.main.start_lifetime = RangeValue { min: 0.8, max: 1.6 };
        config.main.start_speed = RangeValue { min: 0.6, max: 1.5 };
        config.main.start_size = RangeValue {
            min: 0.22,
            max: 0.52,
        };
        config.main.start_color_a = [1.0, 0.97, 0.85, 1.0];
        config.main.start_color_b = [1.0, 0.82, 0.6, 1.0];
        config.main.gravity_modifier = -0.12;
        config.main.max_particles = 600;

        config.emission.rate_over_time = 48.0;
        config.shape.shape = EmitterShape::Cone {
            angle_deg: 20.0,
            radius: 0.18,
            length: 0.35,
            emit_from_volume: true,
        };
        config.shape.randomize_direction = 0.35;

        config.velocity.enabled = true;
        config.velocity.linear_force = Vec3::new(0.0, 0.65, 0.0);
        config.velocity.drag = 0.55;
        config.velocity.turbulence_strength = 0.45;
        config.velocity.turbulence_frequency = 3.2;

        config.color.gradient = Self::campfire_gradient();
        config.size.curve = SizeCurveMode::PulseBell;

        config.renderer.render_mode = ParticleRenderMode::Billboard;
        config.renderer.blend_mode = ParticleBlendMode::Additive;
        config.renderer.texture_path = Some("assets/textures/particle_soft.png".to_owned());
        config
    }

    pub fn preset_spark_fountain() -> Self {
        let mut config = Self::default();
        config.main.duration = 5.0;
        config.main.prewarm = true;
        config.main.start_lifetime = RangeValue { min: 0.7, max: 1.5 };
        config.main.start_speed = RangeValue { min: 5.5, max: 8.5 };
        config.main.start_size = RangeValue {
            min: 0.05,
            max: 0.13,
        };
        config.main.angular_velocity_deg = RangeValue {
            min: -240.0,
            max: 240.0,
        };
        config.main.start_color_a = [1.0, 1.0, 0.9, 1.0];
        config.main.start_color_b = [1.0, 0.85, 0.55, 1.0];
        config.main.gravity_modifier = 1.2;
        config.main.max_particles = 900;

        config.emission.rate_over_time = 100.0;
        config.emission.bursts = vec![ParticleBurst {
            time: 0.0,
            count_min: 24,
            count_max: 32,
            cycles: 1,
            interval: 0.0,
            probability: 1.0,
        }];
        config.shape.shape = EmitterShape::Cone {
            angle_deg: 12.0,
            radius: 0.06,
            length: 0.18,
            emit_from_volume: true,
        };
        config.shape.randomize_direction = 0.2;

        config.velocity.enabled = true;
        config.velocity.drag = 0.12;
        config.velocity.turbulence_strength = 0.12;
        config.velocity.turbulence_frequency = 3.6;

        config.color.gradient = ColorGradient {
            stops: [
                (0.0, [1.0, 1.0, 0.92, 1.0]),
                (0.3, [1.0, 0.72, 0.22, 1.0]),
                (0.75, [1.0, 0.3, 0.05, 0.8]),
                (1.0, [0.6, 0.05, 0.0, 0.0]),
            ],
        };
        config.size.curve = SizeCurveMode::LinearShrink;

        config.renderer.collide_with_ground = true;
        config.renderer.ground_y = 0.0;
        config.renderer.bounce = 0.65;
        config.renderer.dampen = 0.15;
        config.renderer.lifetime_loss_on_hit = 0.04;
        config.renderer.render_mode = ParticleRenderMode::StretchedBillboard {
            speed_scale: 0.15,
            length_scale: 1.8,
        };
        config.renderer.blend_mode = ParticleBlendMode::Additive;
        config.renderer.texture_path = Some("assets/textures/particle_spark.png".to_owned());
        config
    }

    pub fn preset_magic_vortex() -> Self {
        let mut config = Self::default();
        config.main.duration = 4.0;
        config.main.prewarm = true;
        config.main.start_lifetime = RangeValue { min: 1.2, max: 2.4 };
        config.main.start_speed = RangeValue { min: 0.3, max: 1.0 };
        config.main.start_size = RangeValue {
            min: 0.1,
            max: 0.28,
        };
        config.main.start_color_a = [0.9, 1.0, 1.0, 1.0];
        config.main.start_color_b = [0.85, 0.8, 1.0, 1.0];
        config.main.gravity_modifier = 0.0;
        config.main.max_particles = 900;

        config.emission.rate_over_time = 85.0;
        config.shape.shape = EmitterShape::Circle {
            radius: 1.1,
            arc_deg: 360.0,
        };
        config.shape.randomize_direction = 0.4;

        config.velocity.enabled = true;
        config.velocity.orbital_velocity = Vec3::new(0.0, 4.5, 0.0);
        config.velocity.radial_velocity = -1.1;
        config.velocity.drag = 0.2;
        config.velocity.turbulence_strength = 0.28;
        config.velocity.turbulence_frequency = 1.8;

        config.color.gradient = ColorGradient {
            stops: [
                (0.0, [0.2, 1.0, 1.0, 1.0]),
                (0.35, [0.9, 0.25, 1.0, 0.95]),
                (0.7, [0.45, 0.15, 1.0, 0.7]),
                (1.0, [0.15, 0.0, 0.4, 0.0]),
            ],
        };
        config.size.curve = SizeCurveMode::EaseOutGrow;

        config.renderer.blend_mode = ParticleBlendMode::Additive;
        config.renderer.texture_path = Some("assets/textures/particle_soft.png".to_owned());
        config
    }

    pub fn preset_explosion_burst() -> Self {
        let mut config = Self::default();
        config.main.duration = 2.0;
        config.main.looping = false;
        config.main.prewarm = false;
        config.main.start_lifetime = RangeValue { min: 0.5, max: 1.4 };
        config.main.start_speed = RangeValue { min: 4.0, max: 9.5 };
        config.main.start_size = RangeValue { min: 0.3, max: 0.8 };
        config.main.start_color_a = [1.0, 1.0, 0.95, 1.0];
        config.main.start_color_b = [1.0, 0.9, 0.7, 1.0];
        config.main.gravity_modifier = 0.45;
        config.main.max_particles = 500;

        config.emission.rate_over_time = 0.0;
        config.emission.bursts = vec![ParticleBurst {
            time: 0.0,
            count_min: 120,
            count_max: 120,
            cycles: 1,
            interval: 0.0,
            probability: 1.0,
        }];
        config.shape.shape = EmitterShape::Sphere {
            radius: 0.35,
            shell_thickness: 0.8,
        };
        config.shape.randomize_direction = 0.85;

        config.velocity.enabled = true;
        config.velocity.drag = 2.4;
        config.velocity.turbulence_strength = 0.9;
        config.velocity.turbulence_frequency = 3.0;

        config.color.gradient = ColorGradient {
            stops: [
                (0.0, [1.0, 1.0, 0.95, 1.0]),
                (0.16, [1.0, 0.72, 0.2, 1.0]),
                (0.45, [0.9, 0.22, 0.03, 0.9]),
                (1.0, [0.09, 0.07, 0.06, 0.0]),
            ],
        };
        config.size.curve = SizeCurveMode::EaseOutGrow;

        config.renderer.blend_mode = ParticleBlendMode::AlphaBlend;
        config.renderer.texture_path = Some("assets/textures/particle_soft.png".to_owned());
        config
    }

    pub fn preset_debris_shower() -> Self {
        let mut config = Self::default();
        config.main.duration = 6.0;
        config.main.looping = true;
        config.main.start_lifetime = RangeValue { min: 2.0, max: 3.5 };
        config.main.start_speed = RangeValue { min: 1.5, max: 3.5 };
        config.main.start_size = RangeValue {
            min: 0.06,
            max: 0.16,
        };
        config.main.angular_velocity_deg = RangeValue {
            min: -260.0,
            max: 260.0,
        };
        config.main.start_color_a = [0.9, 0.82, 0.68, 1.0];
        config.main.start_color_b = [0.55, 0.42, 0.28, 1.0];
        config.main.gravity_modifier = 1.0;
        config.main.max_particles = 700;

        config.emission.rate_over_time = 28.0;
        config.shape.shape = EmitterShape::Box {
            half_extents: Vec3::new(1.5, 0.1, 1.5),
        };
        config.shape.randomize_direction = 0.6;

        config.velocity.enabled = true;
        config.velocity.drag = 0.05;
        config.velocity.turbulence_strength = 0.08;
        config.velocity.turbulence_frequency = 2.4;

        config.color.gradient = ColorGradient {
            stops: [
                (0.0, [1.0, 1.0, 1.0, 1.0]),
                (0.5, [1.0, 1.0, 1.0, 0.9]),
                (0.85, [1.0, 1.0, 1.0, 0.5]),
                (1.0, [1.0, 1.0, 1.0, 0.0]),
            ],
        };
        config.size.curve = SizeCurveMode::LinearShrink;

        config.renderer.collide_with_ground = true;
        config.renderer.ground_y = 0.0;
        config.renderer.bounce = 0.35;
        config.renderer.dampen = 0.25;
        config.renderer.lifetime_loss_on_hit = 0.08;
        config.renderer.render_mode = ParticleRenderMode::Mesh3D {
            primitive: PrimitiveKind::Cube,
            mesh_path: Some("assets/models/crystal_gem.obj".to_owned()),
        };
        config.renderer.blend_mode = ParticleBlendMode::AlphaBlend;
        config.renderer.texture_path = None;
        config
    }

    /// All built-in presets with their canonical `.nutfx` paths.
    pub fn built_in_presets() -> [(&'static str, fn() -> Self); 5] {
        [
            (
                "assets/particles/campfire.nutfx",
                Self::preset_campfire as fn() -> Self,
            ),
            (
                "assets/particles/spark_fountain.nutfx",
                Self::preset_spark_fountain as fn() -> Self,
            ),
            (
                "assets/particles/magic_vortex.nutfx",
                Self::preset_magic_vortex as fn() -> Self,
            ),
            (
                "assets/particles/explosion_burst.nutfx",
                Self::preset_explosion_burst as fn() -> Self,
            ),
            (
                "assets/particles/debris_shower.nutfx",
                Self::preset_debris_shower as fn() -> Self,
            ),
        ]
    }
}

// ---------------------------------------------------------------------------
// Runtime simulation
// ---------------------------------------------------------------------------

/// Per-entity runtime pools kept in [`Scene`].
pub type ParticleStates = std::collections::HashMap<EntityId, ParticleSystemState>;

impl Scene {
    /// Advance particle effects.
    ///
    /// `edit_mode_selected_only == None` is Play Mode and steps every playing
    /// emitter. `Some(id)` is Edit Mode and steps only that entity so the
    /// selected effect previews live in the viewport without touching others.
    pub fn step_particles(&mut self, dt: f32, edit_mode_selected_only: Option<EntityId>) {
        let dt = dt.clamp(0.0, 0.1);
        if dt <= 0.0 {
            return;
        }

        let mut emitters: Vec<(EntityId, ParticleEmitter, Mat4)> = self
            .world()
            .query::<(&EntityId, &ParticleEmitter, &crate::scene::WorldTransform)>()
            .iter()
            .map(|(id, emitter, world)| (*id, emitter.clone(), world.0))
            .collect();
        emitters.retain(|(id, _, _)| self.is_entity_active(*id));

        self.particle_states_mut()
            .retain(|id, _| emitters.iter().any(|(candidate, _, _)| candidate == id));

        let needs_colliders = emitters
            .iter()
            .any(|(_, emitter, _)| emitter.config.renderer.collide_with_scene_colliders);
        let colliders = if needs_colliders {
            self.particle_collider_bounds()
        } else {
            Vec::new()
        };

        let mut ordered = emitters;
        ordered.sort_by_key(|(id, _, _)| *id);

        for (id, emitter, matrix) in ordered {
            if let Some(selected) = edit_mode_selected_only {
                if selected != id {
                    continue;
                }
            }
            if !emitter.playing {
                continue;
            }

            let mut state = self
                .particle_states_mut()
                .remove(&id)
                .unwrap_or_else(|| ParticleSystemState::new(id, matrix));

            if !state.started {
                state.started = true;
                if emitter.config.main.prewarm && emitter.config.main.looping {
                    let steps = ((emitter.config.main.duration.max(0.0) * 60.0).ceil() as usize)
                        .clamp(1, 600);
                    let step = 1.0 / 60.0;
                    for _ in 0..steps {
                        advance_particles(
                            &emitter.config,
                            &mut state,
                            matrix,
                            step,
                            &colliders,
                            id,
                        );
                    }
                }
            }

            advance_particles(&emitter.config, &mut state, matrix, dt, &colliders, id);
            self.particle_states_mut().insert(id, state);
        }
    }

    /// Reset one emitter's timer and start it again from `t = 0`.
    pub fn restart_particles(&mut self, id: EntityId) {
        let Some(entity) = self.find_by_id(id) else {
            return;
        };
        let emitter = match self.world().get::<&ParticleEmitter>(entity) {
            Ok(value) => (*value).clone(),
            Err(_) => return,
        };
        let mut emitter = emitter;
        emitter.playing = true;
        self.insert_component(id, emitter);
        self.particle_states_mut().remove(&id);
    }

    /// Immediately spawn `count` particles (capped by `max_particles`).
    pub fn emit_particles(&mut self, id: EntityId, count: u32) {
        let Some(entity) = self.find_by_id(id) else {
            return;
        };
        let emitter = match self.world().get::<&ParticleEmitter>(entity) {
            Ok(value) => (*value).clone(),
            Err(_) => return,
        };
        let matrix = self
            .world()
            .get::<&crate::scene::WorldTransform>(entity)
            .map(|value| value.0)
            .unwrap_or(Mat4::IDENTITY);

        let mut state = self.particle_states_mut().remove(&id).unwrap_or_else(|| {
            let mut state = ParticleSystemState::new(id, matrix);
            state.started = true;
            state
        });
        let max = emitter.config.main.max_particles.clamp(1, MAX_PARTICLES);
        for _ in 0..count {
            if state.particles.len() >= max {
                state.particles.remove(0);
            }
            let particle = spawn_particle(&emitter.config, matrix, &mut state.rng);
            state.particles.push(particle);
        }
        self.particle_states_mut().insert(id, state);
    }

    /// Remove every live particle from one emitter and reset its accumulators.
    pub fn clear_particles(&mut self, id: EntityId) {
        if let Some(state) = self.particle_states_mut().get_mut(&id) {
            state.particles.clear();
            state.emission_accumulator = 0.0;
            state.distance_accumulator = 0.0;
            state.time = 0.0;
        }
    }

    /// Number of live particles for one emitter.
    pub fn active_particle_count(&self, id: EntityId) -> usize {
        self.particle_states
            .get(&id)
            .map(|state| state.particles.len())
            .unwrap_or(0)
    }

    /// Current playback time for one emitter.
    pub fn particle_playback_time(&self, id: EntityId) -> f32 {
        self.particle_states
            .get(&id)
            .map(|state| state.time)
            .unwrap_or(0.0)
    }

    /// Live particles for one emitter.
    pub fn particle_pool(&self, id: EntityId) -> Option<&[ParticleInstance]> {
        self.particle_states
            .get(&id)
            .map(|state| state.particles.as_slice())
    }

    /// Mutable access to the runtime pools (serialization-free).
    pub fn particle_states_mut(&mut self) -> &mut ParticleStates {
        &mut self.particle_states
    }

    /// Immutable access to the runtime pools.
    pub fn particle_states(&self) -> &ParticleStates {
        &self.particle_states
    }

    fn particle_collider_bounds(&self) -> Vec<(EntityId, crate::physics::ColliderBounds)> {
        self.world()
            .query::<(
                &EntityId,
                &crate::physics::Collider,
                &crate::scene::WorldTransform,
            )>()
            .iter()
            .map(|(id, collider, world)| (*id, collider.world_bounds(&world.0)))
            .collect()
    }
}

fn advance_particles(
    config: &ParticleConfig,
    state: &mut ParticleSystemState,
    emitter_matrix: Mat4,
    dt: f32,
    colliders: &[(EntityId, crate::physics::ColliderBounds)],
    emitter_id: EntityId,
) {
    let speed = config.main.simulation_speed.max(0.0);
    let dt_sim = dt * speed;
    let duration = config.main.duration.max(0.01);

    if dt_sim <= 0.0 {
        state.last_emitter_matrix = emitter_matrix;
        state.last_emitter_position = emitter_matrix.w_axis.truncate();
        return;
    }

    // Local space particles follow the emitter transform.
    if config.main.simulation_space == SimulationSpace::Local {
        let previous = state.last_emitter_matrix;
        if previous.determinant().abs() > 1.0e-8 {
            let delta = emitter_matrix * previous.inverse();
            for particle in &mut state.particles {
                particle.position = delta.transform_point3(particle.position);
                particle.velocity = delta.transform_vector3(particle.velocity);
            }
        }
    }

    let emitter_position = emitter_matrix.w_axis.truncate();
    let moved_distance = emitter_position.distance(state.last_emitter_position);
    let max_particles = config.main.max_particles.clamp(1, MAX_PARTICLES);
    let spawn_enabled = config.emission.enabled;

    // Continuous emission.
    if spawn_enabled {
        state.emission_accumulator += config.emission.rate_over_time.max(0.0) * dt_sim;
        while state.emission_accumulator >= 1.0 {
            state.emission_accumulator -= 1.0;
            spawn_one(config, state, emitter_matrix, max_particles);
        }

        state.distance_accumulator += config.emission.rate_over_distance.max(0.0) * moved_distance;
        while state.distance_accumulator >= 1.0 {
            state.distance_accumulator -= 1.0;
            spawn_one(config, state, emitter_matrix, max_particles);
        }

        // Timed bursts, including the initial `t = 0` burst on the first step.
        let previous_time = state.time;
        let mut advanced = dt_sim;
        let mut start = previous_time;
        if config.main.looping {
            let mut first_segment = true;
            while advanced > 1.0e-6 {
                let end = (start + advanced).min(duration);
                fire_bursts(
                    config,
                    state,
                    emitter_matrix,
                    duration,
                    start,
                    end,
                    max_particles,
                    state.first_advance && first_segment,
                );
                first_segment = false;
                advanced -= end - start;
                start = 0.0;
                if end <= 1.0e-6 {
                    break;
                }
            }
            state.time = (previous_time + dt_sim) % duration;
        } else {
            let end = (previous_time + dt_sim).min(duration);
            if previous_time < duration {
                fire_bursts(
                    config,
                    state,
                    emitter_matrix,
                    duration,
                    previous_time,
                    end,
                    max_particles,
                    state.first_advance,
                );
            }
            state.time = end.min(duration);
        }
    }

    state.first_advance = false;
    state.last_emitter_matrix = emitter_matrix;
    state.last_emitter_position = emitter_position;

    let gravity = PARTICLE_GRAVITY * config.main.gravity_modifier;
    let linear = if config.velocity.enabled {
        config.velocity.linear_force
    } else {
        Vec3::ZERO
    };
    let drag = if config.velocity.enabled {
        config.velocity.drag.clamp(0.0, 10.0)
    } else {
        0.0
    };
    let damping = (-drag * dt_sim).exp();
    let orbital = if config.velocity.enabled {
        config.velocity.orbital_velocity
    } else {
        Vec3::ZERO
    };
    let radial = if config.velocity.enabled {
        config.velocity.radial_velocity
    } else {
        0.0
    };
    let turbulence = if config.velocity.enabled {
        config.velocity.turbulence_strength
    } else {
        0.0
    };
    let frequency = config.velocity.turbulence_frequency.max(0.0);
    let rotation = Quat::from_euler(
        EulerRot::XYZ,
        orbital.x * dt_sim,
        orbital.y * dt_sim,
        orbital.z * dt_sim,
    );
    let elapsed = state.time;

    for particle in &mut state.particles {
        particle.age += dt_sim;
        particle.rotation_deg += particle.angular_vel_deg * dt_sim;

        let mut acceleration = gravity + linear;

        if orbital.length_squared() > 0.0 {
            let offset = particle.position - emitter_position;
            particle.position = emitter_position + rotation * offset;
            particle.velocity = rotation * particle.velocity;
        }
        if radial.abs() > f32::EPSILON {
            let offset = particle.position - emitter_position;
            acceleration += offset.normalize_or_zero() * radial;
        }
        if turbulence.abs() > f32::EPSILON {
            let seed = particle.seed as f32 * 0.000_013;
            let phase = elapsed * 1.7 + seed;
            acceleration += Vec3::new(
                (particle.position.y * frequency + phase * 2.1).sin(),
                (particle.position.z * frequency + phase * 1.3).cos(),
                (particle.position.x * frequency + phase * 2.7).sin(),
            ) * turbulence;
        }

        particle.velocity = (particle.velocity + acceleration * dt_sim) * damping;
        particle.position += particle.velocity * dt_sim;

        // Ground plane collision.
        if config.renderer.collide_with_ground && particle.position.y < config.renderer.ground_y {
            particle.position.y = config.renderer.ground_y;
            if particle.velocity.y < 0.0 {
                particle.velocity.y = -particle.velocity.y * config.renderer.bounce;
                particle.velocity.x *= (1.0 - config.renderer.dampen).max(0.0);
                particle.velocity.z *= (1.0 - config.renderer.dampen).max(0.0);
                particle.age += particle.lifetime * config.renderer.lifetime_loss_on_hit;
            }
        }

        // Scene collider collision (axis-aligned bounds for determinism).
        if config.renderer.collide_with_scene_colliders {
            for (collider_id, bounds) in colliders {
                if *collider_id == emitter_id {
                    continue;
                }
                collide_with_bounds(
                    particle,
                    bounds,
                    config.renderer.bounce,
                    config.renderer.dampen,
                );
            }
        }
    }

    state
        .particles
        .retain(|particle| particle.age < particle.lifetime);
}

fn spawn_one(
    config: &ParticleConfig,
    state: &mut ParticleSystemState,
    emitter_matrix: Mat4,
    max_particles: usize,
) {
    if state.particles.len() >= max_particles {
        state.particles.remove(0);
    }
    let particle = spawn_particle(config, emitter_matrix, &mut state.rng);
    state.particles.push(particle);
}

#[allow(clippy::too_many_arguments)]
fn fire_bursts(
    config: &ParticleConfig,
    state: &mut ParticleSystemState,
    emitter_matrix: Mat4,
    duration: f32,
    start: f32,
    end: f32,
    max_particles: usize,
    inclusive_start: bool,
) {
    for burst in &config.emission.bursts {
        let cycles = burst.cycles.max(1);
        for cycle in 0..cycles {
            let scheduled = burst.time + burst.interval * cycle as f32;
            if scheduled < 0.0 || scheduled > duration {
                continue;
            }
            let inside = if inclusive_start {
                scheduled >= start && scheduled <= end
            } else {
                scheduled > start && scheduled <= end
            };
            if !inside {
                continue;
            }
            let min = burst.count_min.min(burst.count_max);
            let max = burst.count_min.max(burst.count_max);
            let count = if max > min {
                state.rng.next_u32() % (max - min + 1) + min
            } else {
                min
            };
            for _ in 0..count {
                if state.rng.next_f32() > burst.probability.clamp(0.0, 1.0) {
                    continue;
                }
                if state.particles.len() >= max_particles {
                    state.particles.remove(0);
                }
                let particle = spawn_particle(config, emitter_matrix, &mut state.rng);
                state.particles.push(particle);
            }
        }
    }
}

fn spawn_particle(
    config: &ParticleConfig,
    emitter_matrix: Mat4,
    rng: &mut ParticleRng,
) -> ParticleInstance {
    let (local_position, local_direction) = sample_shape(&config.shape, rng);
    let position = emitter_matrix.transform_point3(local_position);
    let rotation = Quat::from_mat4(&emitter_matrix);
    let mut direction = (rotation * local_direction).normalize_or_zero();
    if direction.length_squared() < 1.0e-6 {
        direction = Vec3::Y;
    }
    if config.shape.randomize_direction > 0.0 {
        let random = rng.unit_vector();
        direction = direction
            .lerp(random, config.shape.randomize_direction.clamp(0.0, 1.0))
            .normalize_or_zero();
        if direction.length_squared() < 1.0e-6 {
            direction = Vec3::Y;
        }
    }

    let speed = config.main.start_speed.sample(rng);
    let color_mix = if config.main.randomize_start_color {
        rng.next_f32()
    } else {
        0.0
    };
    let mut start_color = [0.0; 4];
    for index in 0..4 {
        start_color[index] = config.main.start_color_a[index]
            + (config.main.start_color_b[index] - config.main.start_color_a[index]) * color_mix;
    }

    ParticleInstance {
        position,
        velocity: direction * speed,
        age: 0.0,
        lifetime: config.main.start_lifetime.sample(rng).max(0.01),
        start_size: config.main.start_size.sample(rng).max(0.0),
        rotation_deg: config.main.start_rotation_deg.sample(rng),
        angular_vel_deg: config.main.angular_velocity_deg.sample(rng),
        start_color,
        seed: rng.next_u32(),
    }
}

fn sample_shape(shape: &ShapeModule, rng: &mut ParticleRng) -> (Vec3, Vec3) {
    match shape.shape {
        EmitterShape::Cone {
            angle_deg,
            radius,
            length,
            emit_from_volume,
        } => {
            let (dx, dz) = rng.unit_disk();
            let height = if emit_from_volume {
                rng.range(-length * 0.5, length * 0.5)
            } else {
                -length * 0.5
            };
            let taper = if length > 1.0e-4 {
                (height + length * 0.5) / length
            } else {
                0.0
            };
            let ring = radius * (0.35 + 0.65 * rng.next_f32()) * (1.0 - taper * 0.5);
            let angle = angle_deg
                .to_radians()
                .clamp(0.0, std::f32::consts::FRAC_PI_2);
            let direction = Vec3::new(dx * angle.tan(), 1.0, dz * angle.tan()).normalize_or_zero();
            (
                Vec3::new(dx * ring, height, dz * ring),
                if direction.length_squared() > 0.0 {
                    direction
                } else {
                    Vec3::Y
                },
            )
        }
        EmitterShape::Sphere {
            radius,
            shell_thickness,
        } => {
            let direction = rng.unit_vector();
            let shell = shell_thickness.clamp(0.0, 1.0);
            let distance = radius * (1.0 - shell * rng.next_f32());
            (direction * distance, direction)
        }
        EmitterShape::Hemisphere {
            radius,
            shell_thickness,
        } => {
            let mut direction = rng.unit_vector();
            if direction.y < 0.0 {
                direction.y = -direction.y;
            }
            direction = direction.normalize_or_zero();
            let shell = shell_thickness.clamp(0.0, 1.0);
            let distance = radius * (1.0 - shell * rng.next_f32());
            (direction * distance, direction)
        }
        EmitterShape::Box { half_extents } => (
            Vec3::new(
                rng.range(-half_extents.x.abs(), half_extents.x.abs()),
                rng.range(-half_extents.y.abs(), half_extents.y.abs()),
                rng.range(-half_extents.z.abs(), half_extents.z.abs()),
            ),
            Vec3::Y,
        ),
        EmitterShape::Circle { radius, arc_deg } => {
            let arc = arc_deg.clamp(0.0, 360.0).to_radians();
            let angle = rng.range(0.0, arc.max(1.0e-4));
            let distance = radius * rng.next_f32().sqrt();
            (
                Vec3::new(angle.cos() * distance, 0.0, angle.sin() * distance),
                Vec3::Y,
            )
        }
        EmitterShape::Edge { half_length } => (
            Vec3::new(rng.range(-half_length.abs(), half_length.abs()), 0.0, 0.0),
            Vec3::Y,
        ),
    }
}

fn collide_with_bounds(
    particle: &mut ParticleInstance,
    bounds: &crate::physics::ColliderBounds,
    bounce: f32,
    dampen: f32,
) {
    let radius = (particle.start_size * 0.5).max(0.01);
    let min = bounds.min() - Vec3::splat(radius);
    let max = bounds.max() + Vec3::splat(radius);
    if !(particle.position.x >= min.x
        && particle.position.x <= max.x
        && particle.position.y >= min.y
        && particle.position.y <= max.y
        && particle.position.z >= min.z
        && particle.position.z <= max.z)
    {
        return;
    }

    let candidates = [
        (Vec3::NEG_X, particle.position.x - min.x),
        (Vec3::X, max.x - particle.position.x),
        (Vec3::NEG_Y, particle.position.y - min.y),
        (Vec3::Y, max.y - particle.position.y),
        (Vec3::NEG_Z, particle.position.z - min.z),
        (Vec3::Z, max.z - particle.position.z),
    ];
    let (normal, depth) = candidates
        .into_iter()
        .min_by(|left, right| left.1.total_cmp(&right.1))
        .unwrap_or((Vec3::Y, 0.0));
    particle.position += normal * depth;
    let into = particle.velocity.dot(normal);
    if into < 0.0 {
        particle.velocity -= normal * (1.0 + bounce.clamp(0.0, 1.0)) * into;
        particle.velocity *= 1.0 - dampen.clamp(0.0, 1.0);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{Scene, Transform};

    fn single_particle_scene(config: ParticleConfig) -> (Scene, EntityId) {
        let mut scene = Scene::empty();
        let entity = scene.create_entity("Emitter", Transform::from_translation(Vec3::ZERO));
        scene.insert_component(entity, ParticleEmitter::new(config));
        scene.update_world_transforms();
        (scene, entity)
    }

    fn burst_config(count: u32) -> ParticleConfig {
        let mut config = ParticleConfig::default();
        config.main.start_lifetime = RangeValue::constant(1.0);
        config.main.start_speed = RangeValue::constant(0.0);
        config.main.start_size = RangeValue::constant(0.1);
        config.main.gravity_modifier = 0.0;
        config.emission.rate_over_time = 0.0;
        config.emission.bursts = vec![ParticleBurst {
            time: 0.0,
            count_min: count,
            count_max: count,
            cycles: 1,
            interval: 0.0,
            probability: 1.0,
        }];
        config
    }

    #[test]
    fn gradient_and_size_curves_interpolate() {
        let gradient = ColorGradient {
            stops: [
                (0.0, [1.0, 0.0, 0.0, 1.0]),
                (0.3, [0.0, 1.0, 0.0, 1.0]),
                (0.7, [0.0, 0.0, 1.0, 1.0]),
                (1.0, [0.0, 0.0, 0.0, 0.0]),
            ],
        };
        let mid = gradient.evaluate(0.5);
        assert!((mid[1] - 0.5).abs() < 1.0e-5);
        assert!((mid[2] - 0.5).abs() < 1.0e-5);
        assert_eq!(gradient.evaluate(-1.0), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(gradient.evaluate(2.0), [0.0, 0.0, 0.0, 0.0]);

        assert!((SizeCurveMode::LinearShrink.evaluate(0.25) - 0.75).abs() < 1.0e-6);
        assert!((SizeCurveMode::LinearGrow.evaluate(0.5) - 0.6).abs() < 1.0e-6);
        assert!(SizeCurveMode::PulseBell.evaluate(0.0) < 1.0e-5);
        assert!(SizeCurveMode::PulseBell.evaluate(0.5) > 0.99);
        assert!(SizeCurveMode::PulseBell.evaluate(1.0) < 1.0e-5);
        assert!(SizeCurveMode::EaseOutGrow.evaluate(1.0) > 0.99);
        let custom =
            SizeCurveMode::CustomKeyframes([(0.0, 0.0), (0.5, 1.0), (0.75, 1.0), (1.0, 0.0)]);
        assert!((custom.evaluate(0.25) - 0.5).abs() < 1.0e-5);
    }

    #[test]
    fn fixed_start_color_uses_color_a_exactly() {
        let mut config = burst_config(8);
        config.main.randomize_start_color = false;
        config.main.start_lifetime = RangeValue::constant(5.0);
        config.main.start_color_a = [0.25, 0.5, 0.75, 1.0];
        config.main.start_color_b = [1.0, 0.0, 0.0, 1.0];
        let (mut scene, entity) = single_particle_scene(config);

        scene.step_particles(1.0 / 60.0, None);
        let pool = scene.particle_pool(entity).expect("pool");
        assert_eq!(pool.len(), 8);
        for particle in pool {
            assert_eq!(particle.start_color, [0.25, 0.5, 0.75, 1.0]);
        }
    }

    #[test]
    fn preset_configs_round_trip_through_ron() {
        for (path, preset) in ParticleConfig::built_in_presets() {
            let config = preset();
            let text = ron::ser::to_string_pretty(&config, ron::ser::PrettyConfig::default())
                .expect("serialize preset");
            let decoded: ParticleConfig = ron::from_str(&text).expect("parse preset");
            assert_eq!(decoded, config, "round trip failed for {path}");
        }
    }

    #[test]
    fn shipped_nutfx_files_match_the_built_in_presets() {
        for (path, preset) in ParticleConfig::built_in_presets() {
            let full = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("..")
                .join(path);
            let config = ParticleConfig::load_from_file(&full)
                .unwrap_or_else(|error| panic!("load {path}: {error}"));
            assert_eq!(config, preset(), "{path} must stay in sync with its preset");
        }
    }

    #[test]
    fn rate_and_max_particles_are_respected() {
        let mut config = ParticleConfig::default();
        config.main.start_lifetime = RangeValue::constant(5.0);
        config.main.start_speed = RangeValue::constant(0.0);
        config.main.max_particles = 5;
        config.emission.rate_over_time = 100.0;
        config.emission.bursts.clear();
        let (mut scene, entity) = single_particle_scene(config);

        scene.step_particles(0.1, None);
        assert_eq!(scene.active_particle_count(entity), 5);
        scene.step_particles(0.1, None);
        assert_eq!(scene.active_particle_count(entity), 5, "cap must hold");
    }

    #[test]
    fn bursts_emit_and_particles_expire() {
        let mut config = burst_config(12);
        config.main.start_lifetime = RangeValue::constant(0.2);
        let (mut scene, entity) = single_particle_scene(config);

        scene.step_particles(1.0 / 60.0, None);
        assert_eq!(scene.active_particle_count(entity), 12);
        scene.step_particles(1.0 / 60.0, None);
        assert_eq!(scene.active_particle_count(entity), 12, "burst fires once");

        scene.step_particles(0.1, None);
        scene.step_particles(0.1, None);
        assert_eq!(scene.active_particle_count(entity), 0, "lifetime expires");
    }

    #[test]
    fn ground_collision_bounces_particles() {
        let mut config = ParticleConfig::default();
        config.main.start_lifetime = RangeValue::constant(5.0);
        config.main.start_speed = RangeValue::constant(0.0);
        config.main.start_size = RangeValue::constant(0.2);
        config.main.gravity_modifier = 1.0;
        config.main.start_lifetime = RangeValue::constant(5.0);
        config.emission.rate_over_time = 0.0;
        config.emission.bursts = vec![ParticleBurst {
            time: 0.0,
            count_min: 1,
            count_max: 1,
            cycles: 1,
            interval: 0.0,
            probability: 1.0,
        }];
        config.renderer.collide_with_ground = true;
        config.renderer.ground_y = 0.0;
        config.renderer.bounce = 0.7;
        let (mut scene, entity) = single_particle_scene(config);
        scene.step_particles(1.0 / 60.0, None);

        let mut bounced = false;
        for _ in 0..120 {
            scene.step_particles(1.0 / 60.0, None);
            if let Some(particle) = scene.particle_pool(entity).and_then(|pool| pool.first()) {
                assert!(particle.position.y >= -1.0e-4);
                if particle.velocity.y > 0.05 && particle.position.y < 0.05 {
                    bounced = true;
                }
            }
        }
        assert!(bounced, "a bouncy particle must reverse velocity at y = 0");
    }

    #[test]
    fn simulation_space_controls_emitter_follow() {
        let make_config = |space| {
            let mut config = burst_config(1);
            config.main.simulation_space = space;
            config.main.start_lifetime = RangeValue::constant(10.0);
            config
        };

        let (mut world_scene, world_entity) =
            single_particle_scene(make_config(SimulationSpace::World));
        world_scene.step_particles(1.0 / 60.0, None);
        let world_before = world_scene.particle_pool(world_entity).unwrap()[0].position;
        world_scene.insert_component(
            world_entity,
            Transform::from_translation(Vec3::new(10.0, 0.0, 0.0)),
        );
        world_scene.update_world_transforms();
        world_scene.step_particles(1.0 / 60.0, None);
        let world_after = world_scene.particle_pool(world_entity).unwrap()[0].position;
        assert!(
            (world_after - world_before).length() < 1.0e-4,
            "World particles must stay put when the emitter moves"
        );

        let (mut local_scene, local_entity) =
            single_particle_scene(make_config(SimulationSpace::Local));
        local_scene.step_particles(1.0 / 60.0, None);
        let local_before = local_scene.particle_pool(local_entity).unwrap()[0].position;
        local_scene.insert_component(
            local_entity,
            Transform::from_translation(Vec3::new(10.0, 0.0, 0.0)),
        );
        local_scene.update_world_transforms();
        local_scene.step_particles(1.0 / 60.0, None);
        let local_after = local_scene.particle_pool(local_entity).unwrap()[0].position;
        assert!(
            (local_after.x - local_before.x - 10.0).abs() < 1.0e-3,
            "Local particles must follow the emitter: {local_before:?} -> {local_after:?}"
        );
    }

    #[test]
    fn emit_and_clear_helpers_work() {
        let config = burst_config(0);
        let (mut scene, entity) = single_particle_scene(config);
        scene.emit_particles(entity, 7);
        assert_eq!(scene.active_particle_count(entity), 7);
        scene.clear_particles(entity);
        assert_eq!(scene.active_particle_count(entity), 0);
        scene.restart_particles(entity);
        assert_eq!(scene.active_particle_count(entity), 0);
    }
}
