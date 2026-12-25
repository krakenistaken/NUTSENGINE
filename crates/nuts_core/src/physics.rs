//! A small, deterministic physics solver built directly on `glam`.
//!
//! The module implements exactly what NUTSSTUDIO needs for 2D/3D gameplay
//! without pulling a heavy engine crate into the workspace:
//!
//! * [`RigidBody`] with `Static`, `Dynamic` and `Kinematic` behaviour,
//! * [`Collider`] boxes, spheres, capsules and non-editable triangle meshes
//!   (optionally triggers),
//! * [`Scene::step_physics`] integration plus positional/impulse contact
//!   resolution, and
//! * [`Scene::raycast_physics`] against colliders.
//!
//! Every iteration walks entities in stable ID order, so the same scene with
//! the same `dt` always produces the same result.

use std::collections::HashSet;
use std::sync::Arc;

use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};

use crate::mesh_collider::MeshColliderGeometry;
use crate::picking::Ray;
use crate::scene::{EntityId, Scene, Transform, WorldTransform};
use crate::TerrainComponent;

/// Constant converting radians to degrees.
const RAD_TO_DEG: f32 = 180.0 / std::f32::consts::PI;
/// Constant converting degrees to radians.
const DEG_TO_RAD: f32 = std::f32::consts::PI / 180.0;

/// Longest simulation step accepted by one [`Scene::step_physics`] call.
///
/// Clamping keeps a stalled frame from tunnelling bodies through the floor.
pub const MAX_PHYSICS_STEP: f32 = 0.5;

/// Contact solver iterations per step; more iterations settle stacks faster.
const SOLVER_ITERATIONS: usize = 4;

/// Portion of the penetration removed by one solver iteration.
const POSITION_CORRECTION: f32 = 0.85;

/// Vertical speed below which a body resting on a floor stops bouncing.
const RESTING_SPEED: f32 = 0.35;

/// Horizontal speed below which a resting body stops sliding.
const RESTING_SLIDE: f32 = 0.12;

/// Contact normal counts as a floor when its Y component is at least this.
const FLOOR_NORMAL: f32 = 0.75;

/// Default [`RigidBody::mass`].
pub const DEFAULT_MASS: f32 = 1.0;
/// Default [`RigidBody::restitution`].
pub const DEFAULT_RESTITUTION: f32 = 0.35;
/// Default [`RigidBody::friction`].
pub const DEFAULT_FRICTION: f32 = 0.5;
/// Default [`ColliderShape::Box`] half extents.
pub const DEFAULT_HALF_EXTENTS: Vec3 = Vec3::splat(0.5);
/// Default [`ColliderShape::Sphere`] radius.
pub const DEFAULT_SPHERE_RADIUS: f32 = 0.5;
/// Default half-distance between [`ColliderShape::Capsule`] cap centers.
pub const DEFAULT_CAPSULE_HALF_HEIGHT: f32 = 0.5;

/// How a rigid body participates in the simulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum BodyType {
    /// Never moves; other bodies collide against it.
    Static,
    /// Falls under gravity and is pushed out of contacts.
    #[default]
    Dynamic,
    /// Moved by velocity or scripts only; infinitely heavy in contacts.
    Kinematic,
}

impl BodyType {
    /// Every body type, in Inspector order.
    pub const ALL: [Self; 3] = [Self::Static, Self::Dynamic, Self::Kinematic];

    pub fn label(self) -> &'static str {
        match self {
            Self::Static => "Static",
            Self::Dynamic => "Dynamic",
            Self::Kinematic => "Kinematic",
        }
    }

    /// True for bodies the solver is allowed to push around.
    pub fn is_dynamic(self) -> bool {
        matches!(self, Self::Dynamic)
    }

    /// True for bodies that never move on their own.
    pub fn is_fixed(self) -> bool {
        !matches!(self, Self::Dynamic)
    }

    /// True for body types whose transform is advanced by [`Scene::step_physics`].
    pub fn integrates_motion(self) -> bool {
        matches!(self, Self::Dynamic | Self::Kinematic)
    }
}

/// Per-axis rotation freeze, mirroring Unity's *Freeze Rotation* checkboxes.
///
/// Frozen axes keep their authored rotation and discard angular velocity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct FreezeRotation {
    #[serde(default)]
    pub x: bool,
    #[serde(default)]
    pub y: bool,
    #[serde(default)]
    pub z: bool,
}

impl FreezeRotation {
    /// No axes frozen.
    pub const NONE: Self = Self {
        x: false,
        y: false,
        z: false,
    };

    /// All three axes frozen.
    pub const ALL: Self = Self {
        x: true,
        y: true,
        z: true,
    };

    /// True when at least one axis is frozen.
    pub fn any(self) -> bool {
        self.x || self.y || self.z
    }
}

/// How a force/torque is interpreted, matching Unity's `ForceMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum ForceMode {
    #[default]
    Force = 0,
    Acceleration = 1,
    Impulse = 2,
    VelocityChange = 3,
}

impl ForceMode {
    pub const ALL: [Self; 4] = [
        Self::Force,
        Self::Acceleration,
        Self::Impulse,
        Self::VelocityChange,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Force => "Force",
            Self::Acceleration => "Acceleration",
            Self::Impulse => "Impulse",
            Self::VelocityChange => "VelocityChange",
        }
    }
}

/// Rigidbody interpolation mode (stored for compatibility and inspector use).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum RigidbodyInterpolation {
    #[default]
    None = 0,
    Interpolate = 1,
    Extrapolate = 2,
}

impl RigidbodyInterpolation {
    pub const ALL: [Self; 3] = [Self::None, Self::Interpolate, Self::Extrapolate];

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Interpolate => "Interpolate",
            Self::Extrapolate => "Extrapolate",
        }
    }
}

/// Collision detection mode, including CCD anti-tunneling modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum CollisionDetectionMode {
    #[default]
    Discrete = 0,
    Continuous = 1,
    ContinuousDynamic = 2,
    ContinuousSpeculative = 3,
}

impl CollisionDetectionMode {
    pub const ALL: [Self; 4] = [
        Self::Discrete,
        Self::Continuous,
        Self::ContinuousDynamic,
        Self::ContinuousSpeculative,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Discrete => "Discrete",
            Self::Continuous => "Continuous",
            Self::ContinuousDynamic => "ContinuousDynamic",
            Self::ContinuousSpeculative => "ContinuousSpeculative",
        }
    }

    pub fn uses_ccd(self) -> bool {
        !matches!(self, Self::Discrete)
    }
}

/// Unity-compatible 6-DOF rigidbody constraint bitmask.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RigidbodyConstraints {
    #[serde(default)]
    pub freeze_position_x: bool,
    #[serde(default)]
    pub freeze_position_y: bool,
    #[serde(default)]
    pub freeze_position_z: bool,
    #[serde(default)]
    pub freeze_rotation_x: bool,
    #[serde(default)]
    pub freeze_rotation_y: bool,
    #[serde(default)]
    pub freeze_rotation_z: bool,
}

impl RigidbodyConstraints {
    pub const NONE: u32 = 0;
    pub const FREEZE_POSITION_X: u32 = 2;
    pub const FREEZE_POSITION_Y: u32 = 4;
    pub const FREEZE_POSITION_Z: u32 = 8;
    pub const FREEZE_POSITION: u32 = 14;
    pub const FREEZE_ROTATION_X: u32 = 16;
    pub const FREEZE_ROTATION_Y: u32 = 32;
    pub const FREEZE_ROTATION_Z: u32 = 64;
    pub const FREEZE_ROTATION: u32 = 112;
    pub const FREEZE_ALL: u32 = 126;

    pub fn to_bits(&self) -> u32 {
        let mut bits = 0;
        if self.freeze_position_x {
            bits |= Self::FREEZE_POSITION_X;
        }
        if self.freeze_position_y {
            bits |= Self::FREEZE_POSITION_Y;
        }
        if self.freeze_position_z {
            bits |= Self::FREEZE_POSITION_Z;
        }
        if self.freeze_rotation_x {
            bits |= Self::FREEZE_ROTATION_X;
        }
        if self.freeze_rotation_y {
            bits |= Self::FREEZE_ROTATION_Y;
        }
        if self.freeze_rotation_z {
            bits |= Self::FREEZE_ROTATION_Z;
        }
        bits
    }

    pub fn from_bits(bits: u32) -> Self {
        Self {
            freeze_position_x: bits & Self::FREEZE_POSITION_X != 0,
            freeze_position_y: bits & Self::FREEZE_POSITION_Y != 0,
            freeze_position_z: bits & Self::FREEZE_POSITION_Z != 0,
            freeze_rotation_x: bits & Self::FREEZE_ROTATION_X != 0,
            freeze_rotation_y: bits & Self::FREEZE_ROTATION_Y != 0,
            freeze_rotation_z: bits & Self::FREEZE_ROTATION_Z != 0,
        }
    }

    pub fn any(self) -> bool {
        self != Self::default()
    }
}

fn default_true() -> bool {
    true
}

fn default_angular_damping() -> f32 {
    0.05
}

fn default_inertia_tensor() -> Vec3 {
    Vec3::ONE
}

fn default_max_angular_velocity() -> f32 {
    2860.0
}

fn default_max_linear_velocity() -> f32 {
    1000.0
}

fn default_max_depenetration_velocity() -> f32 {
    10.0
}

fn default_sleep_threshold() -> f32 {
    0.005
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RigidBody {
    #[serde(default)]
    pub body_type: BodyType,
    #[serde(default = "default_mass")]
    pub mass: f32,
    #[serde(default = "default_one")]
    pub gravity_scale: f32,
    #[serde(default)]
    pub linear_velocity: Vec3,
    /// Euler angular velocity in degrees per second.
    #[serde(default)]
    pub angular_velocity: Vec3,
    #[serde(default = "default_restitution")]
    pub restitution: f32,
    #[serde(default = "default_friction")]
    pub friction: f32,
    /// Locks Z translation and X/Y rotation for 2D gameplay.
    #[serde(default)]
    pub lock_z: bool,
    /// Per-axis rotation freeze. Frozen axes keep the authored rotation.
    #[serde(default)]
    pub freeze_rotation: FreezeRotation,
    #[serde(default)]
    pub linear_damping: f32,
    #[serde(default = "default_angular_damping")]
    pub angular_damping: f32,
    #[serde(default = "default_true")]
    pub use_gravity: bool,
    #[serde(default)]
    pub is_kinematic: bool,
    #[serde(default)]
    pub interpolation: RigidbodyInterpolation,
    #[serde(default)]
    pub collision_detection_mode: CollisionDetectionMode,
    #[serde(default)]
    pub constraints: RigidbodyConstraints,
    #[serde(default = "default_true")]
    pub automatic_center_of_mass: bool,
    #[serde(default)]
    pub center_of_mass: Vec3,
    #[serde(default = "default_true")]
    pub automatic_tensor: bool,
    #[serde(default = "default_inertia_tensor")]
    pub inertia_tensor: Vec3,
    #[serde(default = "default_max_angular_velocity")]
    pub max_angular_velocity: f32,
    #[serde(default = "default_max_linear_velocity")]
    pub max_linear_velocity: f32,
    #[serde(default = "default_max_depenetration_velocity")]
    pub max_depenetration_velocity: f32,
    #[serde(default = "default_sleep_threshold")]
    pub sleep_threshold: f32,
    #[serde(default = "default_true")]
    pub detect_collisions: bool,
    #[serde(skip)]
    pub accumulated_force: Vec3,
    #[serde(skip)]
    pub accumulated_acceleration: Vec3,
    #[serde(skip)]
    pub accumulated_torque: Vec3,
    #[serde(skip)]
    pub accumulated_angular_accel: Vec3,
    #[serde(skip)]
    pub kinematic_target_position: Option<Vec3>,
    #[serde(skip)]
    pub kinematic_target_rotation: Option<Vec3>,
    #[serde(skip)]
    pub is_sleeping: bool,
    #[serde(skip)]
    pub sleep_timer: f32,
}

fn default_mass() -> f32 {
    DEFAULT_MASS
}

fn default_one() -> f32 {
    1.0
}

fn default_restitution() -> f32 {
    DEFAULT_RESTITUTION
}

fn default_friction() -> f32 {
    DEFAULT_FRICTION
}

fn default_half_extents() -> Vec3 {
    DEFAULT_HALF_EXTENTS
}

fn default_sphere_radius() -> f32 {
    DEFAULT_SPHERE_RADIUS
}

fn default_capsule_half_height() -> f32 {
    DEFAULT_CAPSULE_HALF_HEIGHT
}

impl Default for RigidBody {
    fn default() -> Self {
        Self {
            body_type: BodyType::default(),
            mass: DEFAULT_MASS,
            gravity_scale: 1.0,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            restitution: DEFAULT_RESTITUTION,
            friction: DEFAULT_FRICTION,
            lock_z: false,
            freeze_rotation: FreezeRotation::NONE,
            linear_damping: 0.0,
            angular_damping: default_angular_damping(),
            use_gravity: true,
            is_kinematic: false,
            interpolation: RigidbodyInterpolation::None,
            collision_detection_mode: CollisionDetectionMode::Discrete,
            constraints: RigidbodyConstraints::default(),
            automatic_center_of_mass: true,
            center_of_mass: Vec3::ZERO,
            automatic_tensor: true,
            inertia_tensor: Vec3::ONE,
            max_angular_velocity: default_max_angular_velocity(),
            max_linear_velocity: default_max_linear_velocity(),
            max_depenetration_velocity: default_max_depenetration_velocity(),
            sleep_threshold: default_sleep_threshold(),
            detect_collisions: true,
            accumulated_force: Vec3::ZERO,
            accumulated_acceleration: Vec3::ZERO,
            accumulated_torque: Vec3::ZERO,
            accumulated_angular_accel: Vec3::ZERO,
            kinematic_target_position: None,
            kinematic_target_rotation: None,
            is_sleeping: false,
            sleep_timer: 0.0,
        }
    }
}

impl RigidBody {
    pub fn new(body_type: BodyType) -> Self {
        let mut body = Self {
            body_type,
            is_kinematic: matches!(body_type, BodyType::Kinematic),
            ..Self::default()
        };
        body.sync_body_type();
        body
    }

    /// Keep the legacy `body_type` and Unity-style `is_kinematic` flag in sync.
    pub fn sync_body_type(&mut self) {
        if self.is_kinematic {
            self.body_type = BodyType::Kinematic;
        } else if self.body_type == BodyType::Kinematic {
            self.is_kinematic = true;
        } else {
            self.is_kinematic = false;
        }
    }

    /// Keep `lock_z`, legacy `freeze_rotation` and the 6-DOF constraint mask in
    /// sync. `lock_z` freezes Z translation and X/Y rotation through
    /// [`Self::effective_constraints`]; the raw mask keeps only explicit axes.
    pub fn sync_constraints(&mut self) {
        if self.lock_z {
            self.constraints.freeze_position_z = true;
        }
        self.constraints.freeze_rotation_x |= self.freeze_rotation.x;
        self.constraints.freeze_rotation_y |= self.freeze_rotation.y;
        self.constraints.freeze_rotation_z |= self.freeze_rotation.z;
        self.freeze_rotation.x = self.constraints.freeze_rotation_x;
        self.freeze_rotation.y = self.constraints.freeze_rotation_y;
        self.freeze_rotation.z = self.constraints.freeze_rotation_z;
        self.lock_z = self.constraints.freeze_position_z;
    }

    /// Effective constraints including legacy `lock_z`/`freeze_rotation` values.
    pub fn effective_constraints(&self) -> RigidbodyConstraints {
        let mut constraints = self.constraints;
        if self.lock_z {
            constraints.freeze_position_z = true;
            constraints.freeze_rotation_x = true;
            constraints.freeze_rotation_y = true;
        }
        constraints.freeze_rotation_x |= self.freeze_rotation.x;
        constraints.freeze_rotation_y |= self.freeze_rotation.y;
        constraints.freeze_rotation_z |= self.freeze_rotation.z;
        constraints
    }

    fn inverse_inertia(&self) -> Vec3 {
        let tensor = Vec3::new(
            self.inertia_tensor.x.max(0.0001),
            self.inertia_tensor.y.max(0.0001),
            self.inertia_tensor.z.max(0.0001),
        );
        Vec3::ONE / tensor
    }

    /// World-space center of mass for this body and transform.
    pub fn world_center_of_mass(&self, transform: &Transform) -> Vec3 {
        transform.position + transform.rotation_quat() * self.center_of_mass
    }

    /// Wake the body and reset its sleep timer.
    pub fn wake_up(&mut self) {
        self.is_sleeping = false;
        self.sleep_timer = 0.0;
    }

    /// Put the body to sleep immediately.
    pub fn sleep(&mut self) {
        self.is_sleeping = true;
        self.sleep_timer = 0.0;
        self.linear_velocity = Vec3::ZERO;
        self.angular_velocity = Vec3::ZERO;
    }

    fn apply_velocity_constraints(&mut self) {
        let constraints = self.effective_constraints();
        if constraints.freeze_position_x {
            self.linear_velocity.x = 0.0;
            self.accumulated_force.x = 0.0;
            self.accumulated_acceleration.x = 0.0;
        }
        if constraints.freeze_position_y {
            self.linear_velocity.y = 0.0;
            self.accumulated_force.y = 0.0;
            self.accumulated_acceleration.y = 0.0;
        }
        if constraints.freeze_position_z {
            self.linear_velocity.z = 0.0;
            self.accumulated_force.z = 0.0;
            self.accumulated_acceleration.z = 0.0;
        }
        if constraints.freeze_rotation_x {
            self.angular_velocity.x = 0.0;
            self.accumulated_torque.x = 0.0;
            self.accumulated_angular_accel.x = 0.0;
        }
        if constraints.freeze_rotation_y {
            self.angular_velocity.y = 0.0;
            self.accumulated_torque.y = 0.0;
            self.accumulated_angular_accel.y = 0.0;
        }
        if constraints.freeze_rotation_z {
            self.angular_velocity.z = 0.0;
            self.accumulated_torque.z = 0.0;
            self.accumulated_angular_accel.z = 0.0;
        }
    }

    /// Add a force/torque according to Unity's [`ForceMode`].
    pub fn add_force(&mut self, force: Vec3, mode: ForceMode) {
        self.wake_up();
        match mode {
            ForceMode::Force => self.accumulated_force += force,
            ForceMode::Acceleration => self.accumulated_acceleration += force,
            ForceMode::Impulse => self.linear_velocity += force / self.mass.max(0.0001),
            ForceMode::VelocityChange => self.linear_velocity += force,
        }
        self.apply_velocity_constraints();
    }

    /// Add a force expressed in the transform's local coordinate space.
    pub fn add_relative_force(
        &mut self,
        transform: &Transform,
        local_force: Vec3,
        mode: ForceMode,
    ) {
        self.add_force(transform.rotation_quat() * local_force, mode);
    }

    /// Add a torque using the body's inertia tensor for mass-dependent modes.
    pub fn add_torque(&mut self, torque: Vec3, mode: ForceMode) {
        self.wake_up();
        match mode {
            ForceMode::Force => self.accumulated_torque += torque,
            ForceMode::Acceleration => self.accumulated_angular_accel += torque,
            ForceMode::Impulse => {
                self.angular_velocity += (torque * self.inverse_inertia()) * RAD_TO_DEG;
            }
            ForceMode::VelocityChange => {
                self.angular_velocity += torque * RAD_TO_DEG;
            }
        }
        self.apply_velocity_constraints();
    }

    /// Add a torque expressed in the transform's local coordinate space.
    pub fn add_relative_torque(
        &mut self,
        transform: &Transform,
        local_torque: Vec3,
        mode: ForceMode,
    ) {
        self.add_torque(transform.rotation_quat() * local_torque, mode);
    }

    /// Apply a force at a world-space position, producing torque around the COM.
    pub fn add_force_at_position(
        &mut self,
        transform: &Transform,
        force: Vec3,
        world_position: Vec3,
        mode: ForceMode,
    ) {
        let world_com = self.world_center_of_mass(transform);
        self.add_force(force, mode);
        let torque = (world_position - world_com).cross(force);
        self.add_torque(torque, mode);
    }

    /// Unity-style radial explosion with an upward bias.
    #[allow(clippy::too_many_arguments)]
    pub fn add_explosion_force(
        &mut self,
        transform: &Transform,
        explosion_force: f32,
        explosion_position: Vec3,
        explosion_radius: f32,
        upwards_modifier: f32,
        mode: ForceMode,
    ) {
        let world_com = self.world_center_of_mass(transform);
        let distance = (world_com - explosion_position).length();
        if explosion_radius > 0.0 && distance > explosion_radius {
            return;
        }
        let modified_origin = explosion_position - Vec3::Y * upwards_modifier;
        let direction = (world_com - modified_origin)
            .try_normalize()
            .unwrap_or(Vec3::Y);
        let attenuation = 1.0 - (distance / explosion_radius.max(0.0001)).clamp(0.0, 1.0);
        self.add_force(direction * explosion_force * attenuation, mode);
    }

    /// Linear + angular velocity at a world-space point.
    pub fn get_point_velocity(&self, transform: &Transform, world_point: Vec3) -> Vec3 {
        let world_com = self.world_center_of_mass(transform);
        self.linear_velocity + (self.angular_velocity * DEG_TO_RAD).cross(world_point - world_com)
    }

    /// Velocity at a point expressed in local space.
    pub fn get_relative_point_velocity(&self, transform: &Transform, local_point: Vec3) -> Vec3 {
        let world_point = transform.position + transform.rotation_quat() * local_point;
        self.get_point_velocity(transform, world_point)
    }

    /// Request a kinematic/dynamic move to a world position.
    pub fn move_position(&mut self, target_world_pos: Vec3) {
        self.wake_up();
        self.kinematic_target_position = Some(target_world_pos);
    }

    /// Request a kinematic/dynamic move to a world Euler rotation.
    pub fn move_rotation(&mut self, target_euler_deg: Vec3) {
        self.wake_up();
        self.kinematic_target_rotation = Some(target_euler_deg);
    }

    /// Reset the local center of mass to the origin.
    pub fn reset_center_of_mass(&mut self) {
        self.automatic_center_of_mass = true;
        self.center_of_mass = Vec3::ZERO;
    }

    /// Recompute an inertia tensor from a box or sphere collider.
    pub fn reset_inertia_tensor(&mut self, collider: Option<&Collider>) {
        self.automatic_tensor = true;
        let mass = self.mass.max(0.0001);
        self.inertia_tensor = match collider.map(|collider| collider.shape) {
            Some(ColliderShape::Box { half_extents }) => {
                let full = half_extents * 2.0;
                let (w2, h2, d2) = (full.x * full.x, full.y * full.y, full.z * full.z);
                Vec3::new(
                    mass * (h2 + d2) / 12.0,
                    mass * (w2 + d2) / 12.0,
                    mass * (w2 + h2) / 12.0,
                )
            }
            Some(ColliderShape::Sphere { radius }) => Vec3::splat(0.4 * mass * radius * radius),
            Some(ColliderShape::Capsule {
                radius,
                half_height,
            }) => {
                let half = Vec3::new(radius, half_height + radius, radius);
                let full = half * 2.0;
                let (w2, h2, d2) = (full.x * full.x, full.y * full.y, full.z * full.z);
                Vec3::new(
                    mass * (h2 + d2) / 12.0,
                    mass * (w2 + d2) / 12.0,
                    mass * (w2 + h2) / 12.0,
                )
            }
            Some(ColliderShape::Mesh) | None => Vec3::ONE,
        };
    }

    /// A dynamic body that falls under gravity.
    pub fn dynamic() -> Self {
        Self::new(BodyType::Dynamic)
    }

    /// A body that only moves when scripts or velocity move it.
    pub fn kinematic() -> Self {
        Self::new(BodyType::Kinematic)
    }

    /// A body that never moves; the usual choice for floors and walls.
    pub fn fixed() -> Self {
        Self::new(BodyType::Static)
    }

    pub fn with_velocity(mut self, velocity: Vec3) -> Self {
        self.linear_velocity = velocity;
        self
    }

    pub fn with_restitution(mut self, restitution: f32) -> Self {
        self.restitution = restitution;
        self
    }

    pub fn with_friction(mut self, friction: f32) -> Self {
        self.friction = friction;
        self
    }

    pub fn with_mass(mut self, mass: f32) -> Self {
        self.mass = mass;
        self
    }

    /// Inverse mass used by the solver; fixed bodies report zero.
    pub fn inverse_mass(&self) -> f32 {
        if self.body_type.is_dynamic() && self.mass > f32::EPSILON {
            1.0 / self.mass
        } else {
            0.0
        }
    }
}

/// Volume tested by the physics solver and drawn as a wireframe.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ColliderShape {
    /// Axis-aligned in local space; enclosed by an AABB in world space.
    Box {
        #[serde(default = "default_half_extents")]
        half_extents: Vec3,
    },
    Sphere {
        #[serde(default = "default_sphere_radius")]
        radius: f32,
    },
    /// Capsule aligned with local Y. `half_height` is the half-distance
    /// between the two cap centers; total height is `2 * (half_height + radius)`.
    Capsule {
        #[serde(default = "default_sphere_radius")]
        radius: f32,
        #[serde(default = "default_capsule_half_height")]
        half_height: f32,
    },
    /// Non-editable triangle mesh matching the entity's [`crate::MeshRenderer`].
    ///
    /// The actual triangles live in the renderer's mesh (or its imported asset)
    /// and are resolved and cached by the scene; this variant carries no size.
    Mesh,
}

impl Default for ColliderShape {
    fn default() -> Self {
        Self::Box {
            half_extents: DEFAULT_HALF_EXTENTS,
        }
    }
}

impl ColliderShape {
    /// One instance per shape kind, used by Inspector combo boxes.
    pub const ALL: [Self; 4] = [
        Self::Box {
            half_extents: DEFAULT_HALF_EXTENTS,
        },
        Self::Sphere {
            radius: DEFAULT_SPHERE_RADIUS,
        },
        Self::Capsule {
            radius: DEFAULT_SPHERE_RADIUS,
            half_height: DEFAULT_CAPSULE_HALF_HEIGHT,
        },
        Self::Mesh,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Box { .. } => "Box",
            Self::Sphere { .. } => "Sphere",
            Self::Capsule { .. } => "Capsule",
            Self::Mesh => "Mesh",
        }
    }

    pub fn box_with(half_extents: Vec3) -> Self {
        Self::Box { half_extents }
    }

    pub fn sphere_with(radius: f32) -> Self {
        Self::Sphere { radius }
    }

    pub fn capsule_with(radius: f32, half_height: f32) -> Self {
        Self::Capsule {
            radius,
            half_height,
        }
    }
}

/// A collider volume attached to an entity.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Collider {
    #[serde(default)]
    pub shape: ColliderShape,
    /// Local-space offset from the entity origin to the collider center.
    #[serde(default)]
    pub offset: Vec3,
    /// Trigger colliders report overlaps without pushing bodies apart.
    #[serde(default)]
    pub is_trigger: bool,
}

impl Default for Collider {
    fn default() -> Self {
        Self {
            shape: ColliderShape::default(),
            offset: Vec3::ZERO,
            is_trigger: false,
        }
    }
}

impl Collider {
    pub fn new(shape: ColliderShape) -> Self {
        Self {
            shape,
            ..Self::default()
        }
    }

    pub fn box_collider(half_extents: Vec3) -> Self {
        Self::new(ColliderShape::box_with(half_extents))
    }

    pub fn sphere(radius: f32) -> Self {
        Self::new(ColliderShape::sphere_with(radius))
    }

    pub fn capsule(radius: f32, half_height: f32) -> Self {
        Self::new(ColliderShape::capsule_with(radius, half_height))
    }

    /// Non-editable triangle collider matching the entity's `MeshRenderer`.
    pub fn mesh_collider() -> Self {
        Self::new(ColliderShape::Mesh)
    }

    /// Collider matching a unit XZ plane scaled by the entity transform.
    pub fn plane_surface(half_thickness: f32) -> Self {
        Self::box_collider(Vec3::new(0.5, half_thickness, 0.5))
    }

    pub fn with_offset(mut self, offset: Vec3) -> Self {
        self.offset = offset;
        self
    }

    pub fn as_trigger(mut self) -> Self {
        self.is_trigger = true;
        self
    }

    /// Mesh colliders cannot be resized with handles or numeric fields.
    pub fn is_editable_bounds(&self) -> bool {
        !matches!(self.shape, ColliderShape::Mesh)
    }

    /// World-space bounds of this collider under `world`.
    ///
    /// Boxes are enclosed by an axis-aligned box built from their eight
    /// transformed corners, so rotated boxes still collide robustly. Spheres
    /// use the largest axis scale so non-uniform scaling stays deterministic.
    pub fn world_bounds(&self, world: &Mat4) -> ColliderBounds {
        self.world_bounds_with_mesh(world, None)
    }

    /// World-space bounds, using resolved triangle geometry for mesh shapes.
    pub fn world_bounds_with_mesh(
        &self,
        world: &Mat4,
        mesh: Option<&MeshColliderGeometry>,
    ) -> ColliderBounds {
        match self.shape {
            ColliderShape::Box { half_extents } => {
                let half = half_extents.abs();
                let mut min = Vec3::splat(f32::INFINITY);
                let mut max = Vec3::splat(f32::NEG_INFINITY);
                for index in 0..8 {
                    let corner = Vec3::new(
                        if index & 1 == 0 { -half.x } else { half.x },
                        if index & 2 == 0 { -half.y } else { half.y },
                        if index & 4 == 0 { -half.z } else { half.z },
                    );
                    let point = world.transform_point3(corner + self.offset);
                    min = min.min(point);
                    max = max.max(point);
                }
                ColliderBounds {
                    center: (min + max) * 0.5,
                    half_extents: (max - min).abs() * 0.5,
                    radius: None,
                }
            }
            ColliderShape::Sphere { radius } => {
                let scale = world_scale(world);
                let world_radius = radius.abs() * scale.max_element();
                ColliderBounds {
                    center: world.transform_point3(self.offset),
                    half_extents: Vec3::splat(world_radius),
                    radius: Some(world_radius),
                }
            }
            ColliderShape::Capsule {
                radius,
                half_height,
            } => {
                let scale = world_scale(world);
                let world_radius = radius.abs() * scale.max_element();
                let a = world.transform_point3(self.offset - Vec3::Y * half_height.abs());
                let b = world.transform_point3(self.offset + Vec3::Y * half_height.abs());
                let min = a.min(b) - Vec3::splat(world_radius);
                let max = a.max(b) + Vec3::splat(world_radius);
                ColliderBounds {
                    center: (min + max) * 0.5,
                    half_extents: (max - min).abs() * 0.5,
                    radius: None,
                }
            }
            ColliderShape::Mesh => {
                let (local_min, local_max) = mesh
                    .map(|mesh| (mesh.local_aabb_min, mesh.local_aabb_max))
                    .unwrap_or((Vec3::splat(-0.5), Vec3::splat(0.5)));
                let mut min = Vec3::splat(f32::INFINITY);
                let mut max = Vec3::splat(f32::NEG_INFINITY);
                for index in 0..8 {
                    let corner = Vec3::new(
                        if index & 1 == 0 {
                            local_min.x
                        } else {
                            local_max.x
                        },
                        if index & 2 == 0 {
                            local_min.y
                        } else {
                            local_max.y
                        },
                        if index & 4 == 0 {
                            local_min.z
                        } else {
                            local_max.z
                        },
                    );
                    let point = world.transform_point3(corner + self.offset);
                    min = min.min(point);
                    max = max.max(point);
                }
                ColliderBounds {
                    center: (min + max) * 0.5,
                    half_extents: (max - min).abs() * 0.5,
                    radius: None,
                }
            }
        }
    }
}

/// World-space volume of a [`Collider`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColliderBounds {
    pub center: Vec3,
    /// Half extents of the enclosing world AABB (equal to the radius for spheres).
    pub half_extents: Vec3,
    /// Sphere radius when the source collider is a sphere.
    pub radius: Option<f32>,
}

impl ColliderBounds {
    pub fn min(&self) -> Vec3 {
        self.center - self.half_extents
    }

    pub fn max(&self) -> Vec3 {
        self.center + self.half_extents
    }
}

/// One ray/sphere-query hit against a collider or terrain.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhysicsHit {
    pub entity: EntityId,
    pub distance: f32,
    pub point: Vec3,
    pub normal: Vec3,
    pub is_terrain: bool,
    pub is_trigger: bool,
}

/// Contact lifecycle state reported by [`Scene::step_physics`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CollisionState {
    #[default]
    Enter,
    Stay,
    Exit,
}

/// One contact reported by [`Scene::step_physics`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CollisionEvent {
    /// First entity of the pair, always the lower stable ID.
    pub entity_a: EntityId,
    /// Second entity of the pair.
    pub entity_b: EntityId,
    /// Contact normal pointing from `entity_a` towards `entity_b`.
    pub normal: Vec3,
    /// Overlap depth along the normal, in world units.
    pub penetration: f32,
    /// True when either collider is a trigger (no physical response).
    pub is_trigger: bool,
    /// Enter on first contact, Stay while overlapping, Exit on separation.
    #[allow(dead_code)]
    pub state: CollisionState,
    /// Relative velocity at the contact before impulses.
    pub relative_velocity: Vec3,
    /// Approximate normal impulse magnitude.
    pub impulse: f32,
}

impl CollisionEvent {
    /// The other entity of the contact, or `None` when `id` is not part of it.
    pub fn other(&self, id: EntityId) -> Option<EntityId> {
        if self.entity_a == id {
            Some(self.entity_b)
        } else if self.entity_b == id {
            Some(self.entity_a)
        } else {
            None
        }
    }
}

/// Largest axis length of a matrix, used to scale sphere radii.
fn world_scale(world: &Mat4) -> Vec3 {
    Vec3::new(
        world.x_axis.truncate().length(),
        world.y_axis.truncate().length(),
        world.z_axis.truncate().length(),
    )
}

struct BodyState {
    id: EntityId,
    entity: hecs::Entity,
    parent: Option<EntityId>,
    body_type: BodyType,
    mass: f32,
    inverse_mass: f32,
    gravity_scale: f32,
    use_gravity: bool,
    linear_damping: f32,
    angular_damping: f32,
    restitution: f32,
    friction: f32,
    constraints: RigidbodyConstraints,
    max_linear_velocity: f32,
    max_angular_velocity: f32,
    max_depenetration_velocity: f32,
    sleep_threshold: f32,
    detect_collisions: bool,
    collision_detection_mode: CollisionDetectionMode,
    accumulated_force: Vec3,
    accumulated_acceleration: Vec3,
    accumulated_torque: Vec3,
    accumulated_angular_accel: Vec3,
    kinematic_target_position: Option<Vec3>,
    kinematic_target_rotation: Option<Vec3>,
    is_sleeping: bool,
    sleep_timer: f32,
    inertia_tensor: Vec3,
    is_trigger: bool,
    /// Collider shape, used to identify static mesh colliders.
    shape: ColliderShape,
    /// Resolved triangles for a mesh collider; shared with the scene cache.
    mesh_geometry: Option<Arc<MeshColliderGeometry>>,
    /// Bounds captured after the integration step; translated by `offset`.
    bounds: ColliderBounds,
    /// World matrix matching `bounds`.
    world_matrix: Mat4,
    /// Accumulated positional correction for this step.
    offset: Vec3,
    position: Vec3,
    rotation: Vec3,
    original_position: Vec3,
    /// Authored rotation, restored on frozen axes (and by `lock_z`).
    original_rotation: Vec3,
    /// Position before this step's integration, used by swept CCD.
    previous_position: Vec3,
    velocity: Vec3,
    angular_velocity: Vec3,
}

impl BodyState {
    fn is_dynamic(&self) -> bool {
        self.body_type.is_dynamic()
    }

    fn current_bounds(&self) -> ColliderBounds {
        ColliderBounds {
            center: self.bounds.center + self.offset,
            ..self.bounds
        }
    }

    /// Fixed triangle colliders are resolved by the exact mesh contact pass.
    fn is_static_mesh(&self) -> bool {
        matches!(self.shape, ColliderShape::Mesh) && self.body_type.is_fixed()
    }

    /// Direct parent/child pairs never collide with each other.
    fn is_direct_relative(&self, other: &BodyState) -> bool {
        self.parent == Some(other.id) || other.parent == Some(self.id)
    }
}

impl Scene {
    /// Advance every rigid body by `dt` seconds and resolve collisions.
    ///
    /// `gravity` is a world-space acceleration (usually `-9.81` on Y). Dynamic
    /// bodies integrate it scaled by [`RigidBody::gravity_scale`], kinematic
    /// bodies only integrate their velocities, and static bodies never move.
    /// Contacts are resolved with positional projection and impulses using the
    /// bodies' `restitution` and `friction`; trigger colliders report events
    /// without a physical response.
    pub fn step_physics(&mut self, dt: f32, gravity: Vec3) -> Vec<CollisionEvent> {
        let dt = dt.clamp(0.0, MAX_PHYSICS_STEP);
        if dt <= 0.0 {
            return Vec::new();
        }

        let mut bodies = self.collect_bodies();
        if bodies.is_empty() {
            let mut previous: Vec<(EntityId, EntityId, bool)> =
                self.active_contacts.drain().collect();
            previous.sort();
            return previous
                .into_iter()
                .map(|(entity_a, entity_b, is_trigger)| CollisionEvent {
                    entity_a,
                    entity_b,
                    normal: Vec3::ZERO,
                    penetration: 0.0,
                    is_trigger,
                    state: CollisionState::Exit,
                    relative_velocity: Vec3::ZERO,
                    impulse: 0.0,
                })
                .collect();
        }

        integrate_bodies(&mut bodies, dt, gravity);
        write_back(self.world_mut(), &mut bodies, false);
        self.update_world_transforms();
        refresh_bounds(self, &mut bodies);
        if self.resolve_terrain_contacts(&mut bodies) {
            write_back(self.world_mut(), &mut bodies, false);
            self.update_world_transforms();
            refresh_bounds(self, &mut bodies);
        }

        apply_ccd(&mut bodies);
        write_back(self.world_mut(), &mut bodies, false);
        self.update_world_transforms();
        refresh_bounds(self, &mut bodies);

        let (mesh_changed, mesh_events) = self.resolve_mesh_contacts(&mut bodies);
        if mesh_changed {
            write_back(self.world_mut(), &mut bodies, false);
            self.update_world_transforms();
            refresh_bounds(self, &mut bodies);
        }

        let mut events = solve_contacts(&mut bodies);
        events.extend(mesh_events);
        self.assign_collision_states(&mut events);

        write_back(self.world_mut(), &mut bodies, true);
        self.update_world_transforms();
        events
    }

    fn assign_collision_states(&mut self, events: &mut Vec<CollisionEvent>) {
        let mut current = HashSet::new();
        for event in events.iter_mut() {
            let key = (event.entity_a, event.entity_b, event.is_trigger);
            event.state = if self.active_contacts.contains(&key) {
                CollisionState::Stay
            } else {
                CollisionState::Enter
            };
            current.insert(key);
        }

        let mut previous: Vec<(EntityId, EntityId, bool)> =
            self.active_contacts.difference(&current).copied().collect();
        previous.sort();
        for (entity_a, entity_b, is_trigger) in previous {
            events.push(CollisionEvent {
                entity_a,
                entity_b,
                normal: Vec3::ZERO,
                penetration: 0.0,
                is_trigger,
                state: CollisionState::Exit,
                relative_velocity: Vec3::ZERO,
                impulse: 0.0,
            });
        }
        self.active_contacts = current;
    }

    /// Closest entity hit by `ray` within `max_distance`, checking colliders.
    ///
    /// Returns the entity, the hit distance along the ray and the hit point.
    pub fn raycast_physics(&self, ray: Ray, max_distance: f32) -> Option<(EntityId, f32, Vec3)> {
        let mut closest: Option<(EntityId, f32)> = None;

        for (_, id, collider, world) in self
            .world()
            .query::<(hecs::Entity, &EntityId, &Collider, &WorldTransform)>()
            .iter()
        {
            let hit = if matches!(collider.shape, ColliderShape::Mesh) {
                self.resolve_mesh_collider_geometry(*id)
                    .and_then(|geometry| {
                        let local = ray.in_local_space(&world.0.inverse());
                        geometry
                            .raycast_local(local)
                            .map(|(distance, _, _)| distance)
                    })
            } else {
                let bounds = collider.world_bounds(&world.0);
                match bounds.radius {
                    Some(radius) => ray_sphere(&ray, bounds.center, radius),
                    None => ray_aabb(&ray, bounds.min(), bounds.max()),
                }
            };
            let Some(distance) = hit else {
                continue;
            };
            if distance < 0.0 || distance > max_distance {
                continue;
            }
            if closest.map(|(_, best)| distance < best).unwrap_or(true) {
                closest = Some((*id, distance));
            }
        }

        closest.map(|(id, distance)| (id, distance, ray.at(distance)))
    }

    /// Closest collider or terrain hit, with surface information.
    ///
    /// The query only includes active entities. `layer_mask` uses one bit per
    /// entry of [`Scene::layers`] (bit 0 is the first layer). A mask of `0`
    /// means "all layers", matching the optional Lua argument.
    pub fn raycast_hit(
        &self,
        ray: Ray,
        max_distance: f32,
        ignore_id: Option<EntityId>,
        layer_mask: Option<u32>,
    ) -> Option<PhysicsHit> {
        self.raycast_hit_all(ray, max_distance, ignore_id, layer_mask)
            .into_iter()
            .next()
    }

    /// Every collider and terrain hit along a ray, sorted by distance.
    pub fn raycast_hit_all(
        &self,
        ray: Ray,
        max_distance: f32,
        ignore_id: Option<EntityId>,
        layer_mask: Option<u32>,
    ) -> Vec<PhysicsHit> {
        let mut hits = Vec::new();
        let max_distance = max_distance.max(0.0);
        for (_, id, collider, world) in self
            .world()
            .query::<(hecs::Entity, &EntityId, &Collider, &WorldTransform)>()
            .iter()
        {
            if Some(*id) == ignore_id
                || !self.is_entity_active(*id)
                || !layer_matches(self, *id, layer_mask)
            {
                continue;
            }
            let (distance, normal) = if matches!(collider.shape, ColliderShape::Mesh) {
                let Some(geometry) = self.resolve_mesh_collider_geometry(*id) else {
                    continue;
                };
                let inverse = world.0.inverse();
                let local = ray.in_local_space(&inverse);
                let Some((distance, _, local_normal)) = geometry.raycast_local(local) else {
                    continue;
                };
                (
                    distance,
                    inverse
                        .transpose()
                        .transform_vector3(local_normal)
                        .normalize_or(Vec3::Y),
                )
            } else if let Some(hit) = capsule_query_hit(&ray, collider, &world.0, 0.0) {
                hit
            } else {
                let bounds = collider.world_bounds(&world.0);
                match bounds.radius {
                    Some(radius) => {
                        let Some(distance) = ray_sphere(&ray, bounds.center, radius) else {
                            continue;
                        };
                        (
                            distance,
                            (ray.at(distance) - bounds.center).normalize_or(Vec3::Y),
                        )
                    }
                    None => {
                        let (min, max) = (bounds.min(), bounds.max());
                        let Some(distance) = ray_aabb(&ray, min, max) else {
                            continue;
                        };
                        (distance, aabb_hit_normal(ray.at(distance), min, max))
                    }
                }
            };
            if distance < 0.0 || distance > max_distance {
                continue;
            }
            hits.push(PhysicsHit {
                entity: *id,
                distance,
                point: ray.at(distance),
                normal,
                is_terrain: false,
                is_trigger: collider.is_trigger,
            });
        }

        self.collect_terrain_ray_hits(ray, max_distance, ignore_id, layer_mask, &mut hits);
        hits.sort_by(|left, right| {
            left.distance
                .total_cmp(&right.distance)
                .then_with(|| left.entity.cmp(&right.entity))
        });
        hits
    }

    /// Sweep a sphere against colliders and terrain and return the closest
    /// hit. The hit point is the sphere center at first contact.
    pub fn sphere_cast_hit(
        &self,
        ray: Ray,
        radius: f32,
        max_distance: f32,
        ignore_id: Option<EntityId>,
    ) -> Option<PhysicsHit> {
        let radius = radius.max(0.0);
        let max_distance = max_distance.max(0.0);
        let mut closest: Option<PhysicsHit> = None;
        for (_, id, collider, world) in self
            .world()
            .query::<(hecs::Entity, &EntityId, &Collider, &WorldTransform)>()
            .iter()
        {
            if Some(*id) == ignore_id || !self.is_entity_active(*id) {
                continue;
            }
            let (distance, normal) = if matches!(collider.shape, ColliderShape::Mesh) {
                let Some(geometry) = self.resolve_mesh_collider_geometry(*id) else {
                    continue;
                };
                let inverse = world.0.inverse();
                let local = ray.in_local_space(&inverse);
                let local_radius = if radius > 1.0e-5 {
                    radius / world_scale(&world.0).max_element().max(1.0e-4)
                } else {
                    0.0
                };
                let Some((distance, _, local_normal)) =
                    geometry.sphere_cast_local(local, local_radius)
                else {
                    continue;
                };
                (
                    distance,
                    inverse
                        .transpose()
                        .transform_vector3(local_normal)
                        .normalize_or(Vec3::Y),
                )
            } else if let Some(hit) = capsule_query_hit(&ray, collider, &world.0, radius) {
                hit
            } else {
                let bounds = collider.world_bounds(&world.0);
                match bounds.radius {
                    Some(target_radius) => {
                        let Some(distance) =
                            ray_sphere(&ray, bounds.center, target_radius + radius)
                        else {
                            continue;
                        };
                        (
                            distance,
                            (ray.at(distance) - bounds.center).normalize_or(Vec3::Y),
                        )
                    }
                    None => {
                        let min = bounds.min() - Vec3::splat(radius);
                        let max = bounds.max() + Vec3::splat(radius);
                        let Some(distance) = ray_aabb(&ray, min, max) else {
                            continue;
                        };
                        (distance, aabb_hit_normal(ray.at(distance), min, max))
                    }
                }
            };
            if distance < 0.0 || distance > max_distance {
                continue;
            }
            let hit = PhysicsHit {
                entity: *id,
                distance,
                point: ray.at(distance),
                normal,
                is_terrain: false,
                is_trigger: collider.is_trigger,
            };
            if closest
                .as_ref()
                .map(|best| hit.distance < best.distance)
                .unwrap_or(true)
            {
                closest = Some(hit);
            }
        }
        let mut terrain_hits = Vec::new();
        self.collect_terrain_ray_hits(ray, max_distance, ignore_id, None, &mut terrain_hits);
        if let Some(hit) = terrain_hits.into_iter().next() {
            if closest
                .as_ref()
                .map(|best| hit.distance < best.distance)
                .unwrap_or(true)
            {
                closest = Some(hit);
            }
        }
        closest
    }

    fn collect_terrain_ray_hits(
        &self,
        ray: Ray,
        max_distance: f32,
        ignore_id: Option<EntityId>,
        layer_mask: Option<u32>,
        hits: &mut Vec<PhysicsHit>,
    ) {
        for (_, id, terrain, world) in self
            .world()
            .query::<(hecs::Entity, &EntityId, &TerrainComponent, &WorldTransform)>()
            .iter()
        {
            if Some(*id) == ignore_id
                || !self.is_entity_active(*id)
                || !layer_matches(self, *id, layer_mask)
            {
                continue;
            }
            let local_ray = ray.in_local_space(&world.0.inverse());
            let Some((distance, _, local_normal)) = terrain.raycast_local(local_ray) else {
                continue;
            };
            if distance < 0.0 || distance > max_distance {
                continue;
            }
            hits.push(PhysicsHit {
                entity: *id,
                distance,
                point: ray.at(distance),
                normal: world
                    .0
                    .transform_vector3(local_normal)
                    .normalize_or(Vec3::Y),
                is_terrain: true,
                is_trigger: false,
            });
        }
    }

    /// Active entities whose collider, terrain, or origin lies inside a
    /// world-space sphere. Results are deduplicated and sorted by distance.
    pub fn overlap_sphere_hits(
        &self,
        center: Vec3,
        radius: f32,
        tag_filter: Option<&str>,
        ignore_id: Option<EntityId>,
    ) -> Vec<EntityId> {
        let radius = radius.max(0.0);
        let mut entries: Vec<(EntityId, f32)> = Vec::new();
        for id in self.entity_ids() {
            if Some(id) == ignore_id || !self.is_entity_active(id) {
                continue;
            }
            if let Some(tag) = tag_filter {
                if !self.compare_tag(id, tag) {
                    continue;
                }
            }
            let mut closest = self
                .world_position(id)
                .map(|position| position.distance(center))
                .filter(|distance| *distance <= radius);
            if let Some((collider, world)) = self
                .world()
                .query::<(hecs::Entity, &EntityId, &Collider, &WorldTransform)>()
                .iter()
                .find(|(_, entity_id, _, _)| **entity_id == id)
                .map(|(_, _, collider, world)| (collider, world))
            {
                let bounds = collider.world_bounds(&world.0);
                let distance = match collider.shape {
                    ColliderShape::Mesh => {
                        if let Some(geometry) = self.resolve_mesh_collider_geometry(id) {
                            let inverse = world.0.inverse();
                            let local = inverse.transform_point3(center);
                            if local.x >= geometry.local_aabb_min.x
                                && local.y >= geometry.local_aabb_min.y
                                && local.z >= geometry.local_aabb_min.z
                                && local.x <= geometry.local_aabb_max.x
                                && local.y <= geometry.local_aabb_max.y
                                && local.z <= geometry.local_aabb_max.z
                            {
                                0.0
                            } else if let Some((closest, _, _)) = geometry.closest_surface(local) {
                                center.distance(world.0.transform_point3(closest))
                            } else {
                                f32::INFINITY
                            }
                        } else {
                            // A mesh without a renderer contributes no volume,
                            // but the entity origin still participates in the
                            // overlap query.
                            f32::INFINITY
                        }
                    }
                    ColliderShape::Capsule {
                        radius: capsule_radius,
                        half_height,
                    } => {
                        let local = world.0.inverse().transform_point3(center);
                        let a = collider.offset - Vec3::Y * half_height.abs();
                        let b = collider.offset + Vec3::Y * half_height.abs();
                        let axis = b - a;
                        let t = if axis.length_squared() > 1.0e-8 {
                            ((local - a).dot(axis) / axis.length_squared()).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        let closest_point = a + axis * t;
                        (local.distance(closest_point) - capsule_radius.abs()).max(0.0)
                    }
                    _ => match bounds.radius {
                        Some(bounds_radius) => {
                            (bounds.center.distance(center) - bounds_radius).max(0.0)
                        }
                        None => aabb_distance(center, bounds.min(), bounds.max()),
                    },
                };
                if distance <= radius {
                    closest = Some(closest.map_or(distance, |current| current.min(distance)));
                }
            }
            if let Some((terrain, world)) = self
                .world()
                .query::<(hecs::Entity, &EntityId, &TerrainComponent, &WorldTransform)>()
                .iter()
                .find(|(_, entity_id, _, _)| **entity_id == id)
                .map(|(_, _, terrain, world)| (terrain, world))
            {
                let local = world.0.inverse().transform_point3(center);
                if terrain.collide_sphere(local, radius).is_some() {
                    closest = Some(closest.unwrap_or(0.0));
                }
            }
            if let Some(distance) = closest {
                entries.push((id, distance));
            }
        }
        entries.sort_by(|left, right| {
            left.1
                .total_cmp(&right.1)
                .then_with(|| left.0.cmp(&right.0))
        });
        entries.into_iter().map(|(id, _)| id).collect()
    }

    /// Apply a force to the entity's rigidbody.
    pub fn add_force(&mut self, id: EntityId, force: Vec3, mode: ForceMode) -> bool {
        self.update_rigidbody(id, |body, _| body.add_force(force, mode))
    }

    pub fn add_relative_force(&mut self, id: EntityId, local_force: Vec3, mode: ForceMode) -> bool {
        self.update_rigidbody(id, |body, transform| {
            body.add_relative_force(transform, local_force, mode)
        })
    }

    pub fn add_torque(&mut self, id: EntityId, torque: Vec3, mode: ForceMode) -> bool {
        self.update_rigidbody(id, |body, _| body.add_torque(torque, mode))
    }

    pub fn add_relative_torque(
        &mut self,
        id: EntityId,
        local_torque: Vec3,
        mode: ForceMode,
    ) -> bool {
        self.update_rigidbody(id, |body, transform| {
            body.add_relative_torque(transform, local_torque, mode)
        })
    }

    pub fn add_force_at_position(
        &mut self,
        id: EntityId,
        force: Vec3,
        world_position: Vec3,
        mode: ForceMode,
    ) -> bool {
        self.update_rigidbody(id, |body, transform| {
            body.add_force_at_position(transform, force, world_position, mode)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_explosion_force(
        &mut self,
        id: EntityId,
        explosion_force: f32,
        explosion_position: Vec3,
        explosion_radius: f32,
        upwards_modifier: f32,
        mode: ForceMode,
    ) -> bool {
        self.update_rigidbody(id, |body, transform| {
            body.add_explosion_force(
                transform,
                explosion_force,
                explosion_position,
                explosion_radius,
                upwards_modifier,
                mode,
            )
        })
    }

    pub fn move_position(&mut self, id: EntityId, target: Vec3) -> bool {
        self.update_rigidbody(id, |body, _| body.move_position(target))
    }

    pub fn move_rotation(&mut self, id: EntityId, target_euler_deg: Vec3) -> bool {
        self.update_rigidbody(id, |body, _| body.move_rotation(target_euler_deg))
    }

    pub fn wake_up(&mut self, id: EntityId) -> bool {
        self.update_rigidbody(id, |body, _| body.wake_up())
    }

    pub fn sleep_body(&mut self, id: EntityId) -> bool {
        self.update_rigidbody(id, |body, _| body.sleep())
    }

    pub fn set_damping(&mut self, id: EntityId, linear: f32, angular: f32) -> bool {
        self.update_rigidbody(id, |body, _| {
            body.linear_damping = linear.max(0.0);
            body.angular_damping = angular.max(0.0);
        })
    }

    pub fn set_constraints(&mut self, id: EntityId, constraints: RigidbodyConstraints) -> bool {
        self.update_rigidbody(id, |body, _| {
            body.constraints = constraints;
            body.lock_z = constraints.freeze_position_z;
            body.freeze_rotation = FreezeRotation {
                x: constraints.freeze_rotation_x,
                y: constraints.freeze_rotation_y,
                z: constraints.freeze_rotation_z,
            };
        })
    }

    pub fn set_collision_detection_mode(
        &mut self,
        id: EntityId,
        mode: CollisionDetectionMode,
    ) -> bool {
        self.update_rigidbody(id, |body, _| body.collision_detection_mode = mode)
    }

    pub fn reset_center_of_mass(&mut self, id: EntityId) -> bool {
        self.update_rigidbody(id, |body, _| body.reset_center_of_mass())
    }

    pub fn reset_inertia_tensor(&mut self, id: EntityId) -> bool {
        let collider = self
            .find_by_id(id)
            .and_then(|entity| self.world().get::<&Collider>(entity).ok().map(|c| *c));
        self.update_rigidbody(id, |body, _| body.reset_inertia_tensor(collider.as_ref()))
    }

    fn update_rigidbody(
        &mut self,
        id: EntityId,
        update: impl FnOnce(&mut RigidBody, &Transform),
    ) -> bool {
        let Some(entity) = self.find_by_id(id) else {
            return false;
        };
        let transform = self
            .world()
            .get::<&Transform>(entity)
            .map(|transform| *transform)
            .unwrap_or_default();
        let Ok(mut body) = self.world().get::<&RigidBody>(entity).map(|body| *body) else {
            return false;
        };
        body.sync_body_type();
        body.sync_constraints();
        update(&mut body, &transform);
        body.sync_body_type();
        body.sync_constraints();
        let _ = self.world_mut().insert_one(entity, body);
        self.update_world_transforms();
        true
    }

    /// Sweep the entity's collider along `direction` and return the first hit.
    pub fn sweep_test(
        &self,
        entity_id: EntityId,
        direction: Vec3,
        max_distance: f32,
    ) -> Option<(EntityId, f32, Vec3, Vec3)> {
        let entity = self.find_by_id(entity_id)?;
        let collider = self.world().get::<&Collider>(entity).ok()?;
        let world = self.world().get::<&WorldTransform>(entity).ok()?;
        let direction = direction.try_normalize()?;
        if max_distance <= 0.0 {
            return None;
        }
        let own_bounds = collider.world_bounds(&world.0);
        let moving_radius = own_bounds
            .radius
            .unwrap_or_else(|| own_bounds.half_extents.min_element());
        let ray = Ray::new(own_bounds.center, direction);

        let mut closest: Option<(EntityId, f32, Vec3, Vec3)> = None;
        for (_, id, other_collider, other_world) in self
            .world()
            .query::<(hecs::Entity, &EntityId, &Collider, &WorldTransform)>()
            .iter()
        {
            if *id == entity_id
                || self.parent_of(*id) == Some(entity_id)
                || self.parent_of(entity_id) == Some(*id)
            {
                continue;
            }
            let bounds = other_collider.world_bounds(&other_world.0);
            let (distance, normal) = match bounds.radius {
                Some(radius) => {
                    let expanded = radius + moving_radius;
                    match ray_sphere(&ray, bounds.center, expanded) {
                        Some(distance) => (
                            distance,
                            (ray.at(distance) - bounds.center).normalize_or(Vec3::Y),
                        ),
                        None => continue,
                    }
                }
                None => {
                    let min = bounds.min() - Vec3::splat(moving_radius);
                    let max = bounds.max() + Vec3::splat(moving_radius);
                    match ray_aabb(&ray, min, max) {
                        Some(distance) => (distance, aabb_hit_normal(ray.at(distance), min, max)),
                        None => continue,
                    }
                }
            };
            if distance < 0.0 || distance > max_distance {
                continue;
            }
            if closest
                .map(|(_, best, _, _)| distance < best)
                .unwrap_or(true)
            {
                closest = Some((*id, distance, ray.at(distance), normal));
            }
        }
        closest
    }

    /// Push dynamic bodies out of every active dynamic-mesh terrain using
    /// exact sphere-vs-triangle queries from the terrain spatial hash.
    fn resolve_terrain_contacts(&self, bodies: &mut [BodyState]) -> bool {
        let mut changed = false;
        for (id, terrain, world) in self
            .world()
            .query::<(&EntityId, &TerrainComponent, &WorldTransform)>()
            .iter()
        {
            if !self.is_entity_active(*id) {
                continue;
            }
            let inverse = world.0.inverse();
            for body in bodies.iter_mut() {
                if !body.body_type.is_dynamic() {
                    continue;
                }
                let bounds = body.current_bounds();
                let radius = bounds
                    .radius
                    .unwrap_or(bounds.half_extents.y.max(0.1))
                    .max(0.05);
                let local = inverse.transform_point3(bounds.center);
                let Some((local_normal, penetration)) = terrain.collide_sphere(local, radius)
                else {
                    continue;
                };
                let world_normal = world
                    .0
                    .transform_vector3(local_normal)
                    .normalize_or(Vec3::Y);
                body.position += world_normal * penetration;
                let normal_velocity = body.velocity.dot(world_normal);
                if normal_velocity < 0.0 {
                    body.velocity -=
                        world_normal * (1.0 + body.restitution.clamp(0.0, 1.0)) * normal_velocity;
                    let tangent = body.velocity - world_normal * body.velocity.dot(world_normal);
                    body.velocity -= tangent * body.friction.clamp(0.0, 1.0) * 0.2;
                }
                body.is_sleeping = false;
                body.sleep_timer = 0.0;
                changed = true;
            }
        }
        changed
    }

    /// Push dynamic bodies out of fixed triangle meshes with exact
    /// sphere-vs-triangle queries, and report mesh collision/trigger events.
    fn resolve_mesh_contacts(&self, bodies: &mut [BodyState]) -> (bool, Vec<CollisionEvent>) {
        struct StaticMesh {
            id: EntityId,
            parent: Option<EntityId>,
            world: Mat4,
            inverse: Mat4,
            normal_matrix: Mat4,
            bounds: ColliderBounds,
            is_trigger: bool,
            geometry: Arc<MeshColliderGeometry>,
        }

        let meshes: Vec<StaticMesh> = bodies
            .iter()
            .filter(|body| body.is_static_mesh() && body.detect_collisions)
            .filter_map(|body| {
                let geometry = body.mesh_geometry.clone()?;
                Some(StaticMesh {
                    id: body.id,
                    parent: body.parent,
                    world: body.world_matrix,
                    inverse: body.world_matrix.inverse(),
                    normal_matrix: body.world_matrix.inverse().transpose(),
                    bounds: body.current_bounds(),
                    is_trigger: body.is_trigger,
                    geometry,
                })
            })
            .collect();
        if meshes.is_empty() {
            return (false, Vec::new());
        }

        let mut changed = false;
        let mut events = Vec::new();
        for body in bodies.iter_mut() {
            if !body.body_type.is_dynamic() || !body.detect_collisions {
                continue;
            }
            let body_bounds = body.current_bounds();
            for mesh in &meshes {
                if body.id == mesh.id
                    || body.parent == Some(mesh.id)
                    || mesh.parent == Some(body.id)
                {
                    continue;
                }
                if body_bounds.max().x < mesh.bounds.min().x
                    || body_bounds.min().x > mesh.bounds.max().x
                    || body_bounds.max().y < mesh.bounds.min().y
                    || body_bounds.min().y > mesh.bounds.max().y
                    || body_bounds.max().z < mesh.bounds.min().z
                    || body_bounds.min().z > mesh.bounds.max().z
                {
                    continue;
                }

                let local_center = mesh.inverse.transform_point3(body_bounds.center);
                let Some((local_closest, local_normal, _)) =
                    mesh.geometry.closest_surface(local_center)
                else {
                    continue;
                };
                let world_closest = mesh.world.transform_point3(local_closest);
                let distance = body_bounds.center.distance(world_closest);
                let mut normal = mesh
                    .normal_matrix
                    .transform_vector3(local_normal)
                    .normalize_or(Vec3::Y);
                if normal.dot(body_bounds.center - world_closest) < 0.0 {
                    normal = -normal;
                }
                // Box-shaped proxies use their support radius along the contact
                // normal, which keeps every face above the mesh instead of only
                // the smallest half extent.
                let support_radius = body_bounds
                    .radius
                    .unwrap_or_else(|| normal.abs().dot(body_bounds.half_extents).max(0.05));
                if distance > support_radius + 1.0e-4 {
                    continue;
                }
                let penetration = (support_radius - distance).max(0.0);

                let is_trigger = mesh.is_trigger || body.is_trigger;
                if !is_trigger && penetration > 0.0 {
                    body.position += normal * penetration;
                    changed = true;
                }
                if !is_trigger {
                    let normal_velocity = body.velocity.dot(normal);
                    if normal_velocity < 0.0 {
                        body.velocity -=
                            normal * (1.0 + body.restitution.clamp(0.0, 1.0)) * normal_velocity;
                        let tangent = body.velocity - normal * body.velocity.dot(normal);
                        body.velocity -= tangent * body.friction.clamp(0.0, 1.0) * 0.2;
                        changed = true;
                    }
                    if normal.y.abs() >= FLOOR_NORMAL {
                        settle_on_floor(body);
                    }
                }
                body.is_sleeping = false;
                body.sleep_timer = 0.0;

                let (entity_a, entity_b, event_normal) = if mesh.id < body.id {
                    (mesh.id, body.id, normal)
                } else {
                    (body.id, mesh.id, -normal)
                };
                if !events.iter().any(|event: &CollisionEvent| {
                    event.entity_a == entity_a && event.entity_b == entity_b
                }) {
                    events.push(CollisionEvent {
                        entity_a,
                        entity_b,
                        normal: event_normal,
                        penetration,
                        is_trigger,
                        state: CollisionState::Enter,
                        relative_velocity: body.velocity,
                        impulse: body.velocity.dot(normal).abs(),
                    });
                }
            }
        }
        (changed, events)
    }

    fn collect_bodies(&self) -> Vec<BodyState> {
        let mut collected: Vec<(hecs::Entity, EntityId, Collider, Mat4)> = self
            .world()
            .query::<(hecs::Entity, &EntityId, &Collider, &WorldTransform)>()
            .iter()
            .map(|(entity, id, collider, world)| (entity, *id, *collider, world.0))
            .collect();
        collected.retain(|(_, id, _, _)| self.is_entity_active(*id));
        collected.sort_by_key(|(_, id, _, _)| *id);

        collected
            .into_iter()
            .map(|(entity, id, collider, world)| {
                let mut rigid = self
                    .world()
                    .get::<&RigidBody>(entity)
                    .map(|body| *body)
                    .unwrap_or_else(|_| RigidBody::fixed());
                rigid.sync_body_type();
                rigid.sync_constraints();
                if rigid.automatic_center_of_mass {
                    rigid.center_of_mass = Vec3::ZERO;
                }
                if rigid.automatic_tensor {
                    rigid.reset_inertia_tensor(Some(&collider));
                }
                let transform = self
                    .world()
                    .get::<&Transform>(entity)
                    .map(|value| *value)
                    .unwrap_or_default();
                let mesh_geometry = if matches!(collider.shape, ColliderShape::Mesh) {
                    self.resolve_mesh_collider_geometry(id)
                } else {
                    None
                };
                let bounds = collider.world_bounds_with_mesh(&world, mesh_geometry.as_deref());

                BodyState {
                    id,
                    entity,
                    parent: self.parent_of(id),
                    body_type: rigid.body_type,
                    mass: rigid.mass.max(0.0001),
                    inverse_mass: rigid.inverse_mass(),
                    gravity_scale: rigid.gravity_scale,
                    use_gravity: rigid.use_gravity,
                    linear_damping: rigid.linear_damping.max(0.0),
                    angular_damping: rigid.angular_damping.max(0.0),
                    restitution: rigid.restitution.clamp(0.0, 1.0),
                    friction: rigid.friction.clamp(0.0, 1.0),
                    constraints: rigid.effective_constraints(),
                    max_linear_velocity: rigid.max_linear_velocity.max(0.0),
                    max_angular_velocity: rigid.max_angular_velocity.max(0.0),
                    max_depenetration_velocity: rigid.max_depenetration_velocity.max(0.0),
                    sleep_threshold: rigid.sleep_threshold.max(0.0),
                    detect_collisions: rigid.detect_collisions,
                    collision_detection_mode: rigid.collision_detection_mode,
                    accumulated_force: rigid.accumulated_force,
                    accumulated_acceleration: rigid.accumulated_acceleration,
                    accumulated_torque: rigid.accumulated_torque,
                    accumulated_angular_accel: rigid.accumulated_angular_accel,
                    kinematic_target_position: rigid.kinematic_target_position,
                    kinematic_target_rotation: rigid.kinematic_target_rotation,
                    is_sleeping: rigid.is_sleeping,
                    sleep_timer: rigid.sleep_timer,
                    inertia_tensor: Vec3::new(
                        rigid.inertia_tensor.x.max(0.0001),
                        rigid.inertia_tensor.y.max(0.0001),
                        rigid.inertia_tensor.z.max(0.0001),
                    ),
                    is_trigger: collider.is_trigger,
                    shape: collider.shape,
                    mesh_geometry,
                    bounds,
                    world_matrix: world,
                    offset: Vec3::ZERO,
                    position: transform.position,
                    rotation: transform.rotation_euler_deg,
                    original_position: transform.position,
                    original_rotation: transform.rotation_euler_deg,
                    previous_position: transform.position,
                    velocity: rigid.linear_velocity,
                    angular_velocity: rigid.angular_velocity,
                }
            })
            .collect()
    }
}

/// Integrate velocities and positions for one step.
fn integrate_bodies(bodies: &mut [BodyState], dt: f32, gravity: Vec3) {
    for body in bodies.iter_mut() {
        if !body.body_type.integrates_motion() {
            continue;
        }
        if body.is_sleeping
            && body.kinematic_target_position.is_none()
            && body.kinematic_target_rotation.is_none()
        {
            continue;
        }

        if body.body_type.is_dynamic() {
            if body.use_gravity {
                body.velocity += gravity * body.gravity_scale * dt;
            }
            let inverse_mass = 1.0 / body.mass.max(0.0001);
            let inverse_inertia = Vec3::ONE / body.inertia_tensor.max(Vec3::splat(0.0001));
            body.velocity +=
                (body.accumulated_force * inverse_mass + body.accumulated_acceleration) * dt;
            body.angular_velocity += (body.accumulated_torque * inverse_inertia) * RAD_TO_DEG * dt;
            body.angular_velocity += body.accumulated_angular_accel * dt;
        }

        // Kinematic MovePosition / MoveRotation: use the implied velocity so
        // contact resolution can push dynamic bodies out of the way.
        if let Some(target) = body.kinematic_target_position {
            if dt > 0.0 {
                body.velocity = (target - body.position) / dt;
            }
            body.position = target;
        } else {
            body.position += body.velocity * dt;
        }
        if let Some(target) = body.kinematic_target_rotation {
            if dt > 0.0 {
                body.angular_velocity = (target - body.rotation) / dt;
            }
            body.rotation = target;
        } else {
            body.rotation += body.angular_velocity * dt;
        }

        if body.body_type.is_dynamic() {
            body.velocity /= 1.0 + body.linear_damping * dt;
            body.angular_velocity /= 1.0 + body.angular_damping * dt;
        }

        let max_linear = body.max_linear_velocity;
        if max_linear >= 0.0 && body.velocity.length() > max_linear {
            body.velocity = body.velocity.normalize_or_zero() * max_linear;
        }
        let max_angular = body.max_angular_velocity;
        if max_angular >= 0.0 && body.angular_velocity.length() > max_angular {
            body.angular_velocity = body.angular_velocity.normalize_or_zero() * max_angular;
        }

        apply_constraints(body);

        if body.body_type.is_dynamic()
            && body.kinematic_target_position.is_none()
            && body.kinematic_target_rotation.is_none()
        {
            let speed = body.velocity.length() + (body.angular_velocity * DEG_TO_RAD).length();
            if speed < body.sleep_threshold {
                body.sleep_timer += dt;
                if body.sleep_timer >= 0.5 {
                    body.is_sleeping = true;
                    body.velocity = Vec3::ZERO;
                    body.angular_velocity = Vec3::ZERO;
                }
            } else {
                body.sleep_timer = 0.0;
            }
        }

        body.accumulated_force = Vec3::ZERO;
        body.accumulated_acceleration = Vec3::ZERO;
        body.accumulated_torque = Vec3::ZERO;
        body.accumulated_angular_accel = Vec3::ZERO;
    }
}

/// Restore frozen position/rotation axes and discard their velocities.
fn apply_constraints(body: &mut BodyState) {
    let constraints = body.constraints;
    if constraints.freeze_position_x {
        body.position.x = body.original_position.x;
        body.velocity.x = 0.0;
    }
    if constraints.freeze_position_y {
        body.position.y = body.original_position.y;
        body.velocity.y = 0.0;
    }
    if constraints.freeze_position_z {
        body.position.z = body.original_position.z;
        body.velocity.z = 0.0;
    }
    if constraints.freeze_rotation_x {
        body.rotation.x = body.original_rotation.x;
        body.angular_velocity.x = 0.0;
    }
    if constraints.freeze_rotation_y {
        body.rotation.y = body.original_rotation.y;
        body.angular_velocity.y = 0.0;
    }
    if constraints.freeze_rotation_z {
        body.rotation.z = body.original_rotation.z;
        body.angular_velocity.z = 0.0;
    }
}

/// Re-read world matrices so bounds follow scripts and the integration.
fn refresh_bounds(scene: &Scene, bodies: &mut [BodyState]) {
    for body in bodies.iter_mut() {
        let Some(entity) = scene.find_by_id(body.id) else {
            continue;
        };
        body.entity = entity;

        let Ok(world) = scene.world().get::<&WorldTransform>(entity) else {
            continue;
        };
        let Ok(collider) = scene.world().get::<&Collider>(entity) else {
            continue;
        };
        body.world_matrix = world.0;
        body.bounds = collider.world_bounds_with_mesh(&world.0, body.mesh_geometry.as_deref());
    }
}

/// Resolve overlapping pairs; returns one event per pair that touched.
fn solve_contacts(bodies: &mut [BodyState]) -> Vec<CollisionEvent> {
    let mut events = Vec::new();

    for _ in 0..SOLVER_ITERATIONS {
        for index in 0..bodies.len() {
            for other in (index + 1)..bodies.len() {
                if bodies[index].is_direct_relative(&bodies[other]) {
                    continue;
                }

                let Some((normal, penetration, is_trigger)) =
                    contact_between(&bodies[index], &bodies[other])
                else {
                    continue;
                };

                push_event(
                    &mut events,
                    &bodies[index],
                    &bodies[other],
                    normal,
                    penetration,
                    is_trigger,
                );

                if !is_trigger {
                    let (left, right) = split_pair(bodies, index, other);
                    wake_on_contact(left, right);
                    wake_on_contact(right, left);
                    resolve_pair(left, right, normal, penetration);
                }
            }
        }
    }

    events
}

/// Wake a sleeping dynamic body when a moving body or platform touches it.
fn wake_on_contact(body: &mut BodyState, other: &BodyState) {
    if body.is_sleeping
        && (other.velocity.length() > body.sleep_threshold
            || other.kinematic_target_position.is_some())
    {
        body.is_sleeping = false;
        body.sleep_timer = 0.0;
    }
}

/// Borrow the two bodies of a pair simultaneously.
fn split_pair(
    bodies: &mut [BodyState],
    index: usize,
    other: usize,
) -> (&mut BodyState, &mut BodyState) {
    debug_assert!(index < other);
    let (head, tail) = bodies.split_at_mut(other);
    (&mut head[index], &mut tail[0])
}

/// Record one event per pair, keeping the first (deepest) contact of the step.
fn push_event(
    events: &mut Vec<CollisionEvent>,
    left: &BodyState,
    right: &BodyState,
    normal: Vec3,
    penetration: f32,
    is_trigger: bool,
) {
    if events
        .iter()
        .any(|event| event.entity_a == left.id && event.entity_b == right.id)
    {
        return;
    }

    events.push(CollisionEvent {
        entity_a: left.id,
        entity_b: right.id,
        normal,
        penetration,
        is_trigger,
        state: CollisionState::Enter,
        relative_velocity: right.velocity - left.velocity,
        impulse: (right.velocity - left.velocity).dot(normal).abs(),
    });
}

/// Contact data for a pair of bodies: `(normal, penetration, is_trigger)`.
fn contact_between(left: &BodyState, right: &BodyState) -> Option<(Vec3, f32, bool)> {
    if !left.detect_collisions || !right.detect_collisions {
        return None;
    }
    // Two immovable bodies never produce a contact or an event.
    if left.body_type.is_fixed() && right.body_type.is_fixed() {
        return None;
    }
    // Fixed triangle meshes are resolved exactly by `resolve_mesh_contacts`.
    if left.is_static_mesh() || right.is_static_mesh() {
        return None;
    }

    let left_bounds = left.current_bounds();
    let right_bounds = right.current_bounds();

    let contact = match (left_bounds.radius, right_bounds.radius) {
        (None, None) => aabb_aabb(&left_bounds, &right_bounds),
        (Some(left_radius), Some(right_radius)) => sphere_sphere(
            left_bounds.center,
            left_radius,
            right_bounds.center,
            right_radius,
        ),
        (Some(radius), None) => {
            sphere_aabb(left_bounds.center, radius, &right_bounds).map(|(normal, depth)| {
                // `sphere_aabb` points away from the box; the pair normal must
                // point from the left body towards the right one.
                (-normal, depth)
            })
        }
        (None, Some(radius)) => sphere_aabb(right_bounds.center, radius, &left_bounds),
    }?;

    Some((contact.0, contact.1, left.is_trigger || right.is_trigger))
}

/// Axis-aligned box against axis-aligned box, using the minimum overlap axis.
fn aabb_aabb(left: &ColliderBounds, right: &ColliderBounds) -> Option<(Vec3, f32)> {
    let delta = right.center - left.center;
    let overlap = left.half_extents + right.half_extents - delta.abs();
    if overlap.min_element() <= 0.0 {
        return None;
    }

    // Push along the axis with the smallest overlap; ties prefer Y so floors
    // win over walls and resting stacks stay stable.
    let mut axis = 1;
    if overlap.x < overlap[axis] {
        axis = 0;
    }
    if overlap.z < overlap[axis] {
        axis = 2;
    }

    let mut normal = Vec3::ZERO;
    normal[axis] = if delta[axis].abs() > f32::EPSILON {
        delta[axis].signum()
    } else {
        1.0
    };
    Some((normal, overlap[axis]))
}

/// Sphere against sphere.
fn sphere_sphere(
    left: Vec3,
    left_radius: f32,
    right: Vec3,
    right_radius: f32,
) -> Option<(Vec3, f32)> {
    let delta = right - left;
    let distance = delta.length();
    let penetration = left_radius + right_radius - distance;
    if penetration <= 0.0 {
        return None;
    }
    let normal = if distance > 1.0e-4 {
        delta / distance
    } else {
        Vec3::Y
    };
    Some((normal, penetration))
}

/// Sphere against an axis-aligned box; the normal points away from the box.
fn sphere_aabb(center: Vec3, radius: f32, bounds: &ColliderBounds) -> Option<(Vec3, f32)> {
    let min = bounds.min();
    let max = bounds.max();
    let closest = center.clamp(min, max);
    let delta = center - closest;
    let distance = delta.length();

    if distance > 1.0e-4 {
        let penetration = radius - distance;
        if penetration <= 0.0 {
            return None;
        }
        return Some((delta / distance, penetration));
    }

    // The sphere center is inside the box: exit through the closest face.
    let inside = center - bounds.center;
    let remaining = bounds.half_extents - inside.abs();
    if remaining.min_element() < 0.0 {
        return None;
    }

    let mut axis = 1;
    if remaining.x < remaining[axis] {
        axis = 0;
    }
    if remaining.z < remaining[axis] {
        axis = 2;
    }

    let mut normal = Vec3::ZERO;
    normal[axis] = if inside[axis] >= 0.0 { 1.0 } else { -1.0 };
    Some((normal, remaining[axis] + radius))
}

/// Positional projection plus friction/restitution impulse for one contact.
fn resolve_pair(left: &mut BodyState, right: &mut BodyState, normal: Vec3, penetration: f32) {
    let inverse_sum = left.inverse_mass + right.inverse_mass;
    if inverse_sum <= 0.0 {
        return;
    }

    // Positional projection weighted by inverse mass; fixed bodies never move.
    let max_correction = left
        .max_depenetration_velocity
        .max(right.max_depenetration_velocity)
        .max(0.0);
    let correction = normal * (penetration * POSITION_CORRECTION / inverse_sum).min(max_correction);
    left.offset -= correction * left.inverse_mass;
    right.offset += correction * right.inverse_mass;
    mask_constraint_offset(left);
    mask_constraint_offset(right);

    // Normal plus Coulomb friction impulses.
    let relative = right.velocity - left.velocity;
    let normal_speed = relative.dot(normal);
    if normal_speed < 0.0 {
        let restitution = left.restitution.max(right.restitution);
        let normal_impulse = -(1.0 + restitution) * normal_speed / inverse_sum;
        left.velocity -= normal * normal_impulse * left.inverse_mass;
        right.velocity += normal * normal_impulse * right.inverse_mass;

        let tangent = relative - normal * normal_speed;
        let tangent_speed = tangent.length();
        if tangent_speed > 1.0e-4 {
            let direction = tangent / tangent_speed;
            let friction = (left.friction + right.friction) * 0.5;
            let limit = (normal_impulse * friction).abs();
            let tangential_impulse = (-tangent_speed / inverse_sum).clamp(-limit, limit);
            left.velocity -= direction * tangential_impulse * left.inverse_mass;
            right.velocity += direction * tangential_impulse * right.inverse_mass;
        }
    }

    if normal.y.abs() >= FLOOR_NORMAL {
        settle_on_floor(left);
        settle_on_floor(right);
    }
    mask_constraint_velocity(left);
    mask_constraint_velocity(right);
}

fn mask_constraint_offset(body: &mut BodyState) {
    if body.constraints.freeze_position_x {
        body.offset.x = 0.0;
    }
    if body.constraints.freeze_position_y {
        body.offset.y = 0.0;
    }
    if body.constraints.freeze_position_z {
        body.offset.z = 0.0;
    }
}

fn mask_constraint_velocity(body: &mut BodyState) {
    if body.constraints.freeze_position_x {
        body.velocity.x = 0.0;
    }
    if body.constraints.freeze_position_y {
        body.velocity.y = 0.0;
    }
    if body.constraints.freeze_position_z {
        body.velocity.z = 0.0;
    }
    if body.constraints.freeze_rotation_x {
        body.angular_velocity.x = 0.0;
    }
    if body.constraints.freeze_rotation_y {
        body.angular_velocity.y = 0.0;
    }
    if body.constraints.freeze_rotation_z {
        body.angular_velocity.z = 0.0;
    }
}

/// Stop tiny resting jitter for dynamic bodies supported by a floor contact.
fn settle_on_floor(body: &mut BodyState) {
    if !body.is_dynamic() {
        return;
    }

    if body.velocity.y.abs() < RESTING_SPEED {
        body.velocity.y = 0.0;
    }
    let horizontal = Vec3::new(body.velocity.x, 0.0, body.velocity.z);
    if horizontal.length() < RESTING_SLIDE {
        body.velocity.x = 0.0;
        body.velocity.z = 0.0;
    }
}

/// Write body state back into scene transforms and rigid bodies.
fn write_back(world: &mut hecs::World, bodies: &mut [BodyState], finalize: bool) {
    for body in bodies.iter_mut() {
        let position = body.position + body.offset;
        // Static bodies keep their authored transform. Dynamic and kinematic
        // bodies always write back, so kinematic motion is not discarded.
        let moved = body.offset != Vec3::ZERO || body.body_type.integrates_motion();

        if moved {
            if let Ok(mut transform) = world.get::<&mut Transform>(body.entity) {
                transform.position = position;
                transform.rotation_euler_deg = body.rotation;
            }
            if let Ok(mut rigid) = world.get::<&mut RigidBody>(body.entity) {
                rigid.linear_velocity = body.velocity;
                rigid.angular_velocity = body.angular_velocity;
                rigid.is_sleeping = body.is_sleeping;
                rigid.sleep_timer = body.sleep_timer;
                if finalize {
                    rigid.accumulated_force = Vec3::ZERO;
                    rigid.accumulated_acceleration = Vec3::ZERO;
                    rigid.accumulated_torque = Vec3::ZERO;
                    rigid.accumulated_angular_accel = Vec3::ZERO;
                    rigid.kinematic_target_position = None;
                    rigid.kinematic_target_rotation = None;
                }
            }
        }

        body.offset = Vec3::ZERO;
    }
}

/// Clamp fast CCD-enabled bodies against the first collider hit along their
/// integrated displacement, preventing thin-wall tunnelling.
fn apply_ccd(bodies: &mut [BodyState]) {
    for index in 0..bodies.len() {
        let body = &bodies[index];
        if !body.collision_detection_mode.uses_ccd()
            || !body.body_type.integrates_motion()
            || body.is_sleeping
            || !body.detect_collisions
        {
            continue;
        }
        let displacement = body.position - body.previous_position;
        let distance = displacement.length();
        let min_extent = body.bounds.half_extents.min_element() * 2.0;
        if distance <= (min_extent * 0.4).max(0.001) {
            continue;
        }
        let Some(direction) = displacement.try_normalize() else {
            continue;
        };
        let ray = Ray::new(body.previous_position, direction);
        let moving_radius = body
            .bounds
            .radius
            .unwrap_or_else(|| body.bounds.half_extents.min_element());

        let mut closest: Option<(f32, Vec3)> = None;
        for other_index in 0..bodies.len() {
            if index == other_index {
                continue;
            }
            let other = &bodies[other_index];
            if body.is_direct_relative(other) || !other.detect_collisions || other.is_trigger {
                continue;
            }
            let (hit, normal) = match other.bounds.radius {
                Some(radius) => {
                    let expanded = radius + moving_radius;
                    match ray_sphere(&ray, other.bounds.center, expanded) {
                        Some(hit) => (hit, (ray.at(hit) - other.bounds.center).normalize_or_zero()),
                        None => continue,
                    }
                }
                None => {
                    let min = other.bounds.min() - Vec3::splat(moving_radius);
                    let max = other.bounds.max() + Vec3::splat(moving_radius);
                    match ray_aabb(&ray, min, max) {
                        Some(hit) => (hit, aabb_hit_normal(ray.at(hit), min, max)),
                        None => continue,
                    }
                }
            };
            if hit < 0.0 || hit > distance {
                continue;
            }
            if closest.map(|(best, _)| hit < best).unwrap_or(true) {
                closest = Some((hit, normal));
            }
        }

        if let Some((hit, normal)) = closest {
            let body = &mut bodies[index];
            body.position = ray.at((hit - 0.001).max(0.0));
            let normal_velocity = body.velocity.dot(normal);
            if body.body_type.is_dynamic() && normal_velocity < 0.0 {
                body.velocity -= normal * (1.0 + body.restitution) * normal_velocity;
            }
            body.sleep_timer = 0.0;
            body.is_sleeping = false;
        }
    }
}

fn layer_matches(scene: &Scene, id: EntityId, layer_mask: Option<u32>) -> bool {
    let Some(mask) = layer_mask.filter(|mask| *mask != 0) else {
        return true;
    };
    let layer = scene
        .game_object_info(id)
        .map(|info| info.layer)
        .unwrap_or_default();
    let bit = scene
        .layers
        .iter()
        .position(|candidate| candidate == &layer)
        .unwrap_or(0)
        .min(31);
    mask & (1u32 << bit) != 0
}

fn aabb_distance(point: Vec3, min: Vec3, max: Vec3) -> f32 {
    let closest = point.clamp(min, max);
    point.distance(closest)
}

/// Closest face normal for a point on an AABB surface.
fn aabb_hit_normal(point: Vec3, min: Vec3, max: Vec3) -> Vec3 {
    let mut normal = Vec3::ZERO;
    let mut best = f32::INFINITY;
    for axis in 0..3 {
        let to_min = (point[axis] - min[axis]).abs();
        if to_min < best {
            best = to_min;
            normal = Vec3::ZERO;
            normal[axis] = -1.0;
        }
        let to_max = (point[axis] - max[axis]).abs();
        if to_max < best {
            best = to_max;
            normal = Vec3::ZERO;
            normal[axis] = 1.0;
        }
    }
    normal
}

/// Slab-method ray against an axis-aligned box.
fn ray_aabb(ray: &Ray, min: Vec3, max: Vec3) -> Option<f32> {
    let mut near = 0.0_f32;
    let mut far = f32::INFINITY;

    for axis in 0..3 {
        if ray.direction[axis].abs() <= 1.0e-8 {
            if ray.origin[axis] < min[axis] || ray.origin[axis] > max[axis] {
                return None;
            }
            continue;
        }

        let inverse = 1.0 / ray.direction[axis];
        let mut axis_near = (min[axis] - ray.origin[axis]) * inverse;
        let mut axis_far = (max[axis] - ray.origin[axis]) * inverse;
        if axis_near > axis_far {
            std::mem::swap(&mut axis_near, &mut axis_far);
        }

        near = near.max(axis_near);
        far = far.min(axis_far);
        if near > far {
            return None;
        }
    }

    (far >= 0.0).then_some(near)
}

/// Ray against a local-space Y-aligned capsule, returning distance and normal.
fn ray_capsule_local(ray: &Ray, a: Vec3, b: Vec3, radius: f32) -> Option<(f32, Vec3)> {
    let ba = b - a;
    let oa = ray.origin - a;
    let baba = ba.dot(ba);
    let bard = ba.dot(ray.direction);
    let baoa = ba.dot(oa);
    let rdoa = ray.direction.dot(oa);
    let oaoa = oa.dot(oa);
    let quad_a = baba - bard * bard;
    let quad_b = baba * rdoa - baoa * bard;
    let quad_c = baba * oaoa - baoa * baoa - radius * radius * baba;
    let discriminant = quad_b * quad_b - quad_a * quad_c;
    if discriminant >= 0.0 && quad_a.abs() > 1.0e-8 {
        let root = discriminant.sqrt();
        for distance in [(-quad_b - root) / quad_a, (-quad_b + root) / quad_a] {
            let y = baoa + distance * bard;
            if distance >= 0.0 && y > 0.0 && y < baba {
                let point = ray.at(distance);
                let closest = a + ba * (y / baba);
                return Some((distance, (point - closest).normalize_or(Vec3::Y)));
            }
        }
    }
    let mut best: Option<(f32, Vec3)> = None;
    for center in [a, b] {
        if let Some(distance) = ray_sphere(ray, center, radius) {
            if best
                .as_ref()
                .map(|(best_distance, _)| distance < *best_distance)
                .unwrap_or(true)
            {
                let normal = (ray.at(distance) - center).normalize_or(Vec3::Y);
                best = Some((distance, normal));
            }
        }
    }
    best
}

fn capsule_query_hit(
    ray: &Ray,
    collider: &Collider,
    world: &Mat4,
    extra_radius: f32,
) -> Option<(f32, Vec3)> {
    let ColliderShape::Capsule {
        radius,
        half_height,
    } = collider.shape
    else {
        return None;
    };
    let local = ray.in_local_space(&world.inverse());
    let a = collider.offset - Vec3::Y * half_height.abs();
    let b = collider.offset + Vec3::Y * half_height.abs();
    let (distance, local_normal) = ray_capsule_local(&local, a, b, radius.abs() + extra_radius)?;
    Some((
        distance,
        world.transform_vector3(local_normal).normalize_or(Vec3::Y),
    ))
}

/// Quadratic ray against a sphere.
fn ray_sphere(ray: &Ray, center: Vec3, radius: f32) -> Option<f32> {
    let offset = ray.origin - center;
    let a = ray.direction.length_squared();
    if a <= f32::EPSILON {
        return None;
    }
    let b = 2.0 * offset.dot(ray.direction);
    let c = offset.length_squared() - radius * radius;
    let discriminant = b * b - 4.0 * a * c;
    if discriminant < 0.0 {
        return None;
    }

    let root = discriminant.sqrt();
    let near = (-b - root) / (2.0 * a);
    let far = (-b + root) / (2.0 * a);
    if near >= 0.0 {
        Some(near)
    } else if far >= 0.0 {
        Some(far)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{MeshRenderer, PrimitiveKind};

    #[test]
    fn dynamic_mesh_terrain_stops_a_dynamic_body_without_a_collision_mesh() {
        let mut scene = Scene::empty();
        scene.create_terrain("Dynamic Mesh Terrain", Transform::default());
        let cube = scene.create_entity(
            "Cube",
            Transform::from_translation(Vec3::new(0.0, 3.0, 0.0)),
        );
        scene.insert_component(cube, MeshRenderer::new(PrimitiveKind::Cube, [1.0; 4]));
        scene.insert_component(cube, RigidBody::dynamic());
        scene.insert_component(cube, Collider::box_collider(Vec3::splat(0.5)));
        scene.update_world_transforms();
        for _ in 0..300 {
            scene.step_physics(1.0 / 60.0, Vec3::new(0.0, -9.81, 0.0));
        }
        let y = position(&scene, cube).y;
        assert!(
            y > 0.25,
            "dynamic mesh collision must keep the body above ground, y={y}"
        );
        assert!(y < 2.0, "body should have settled on the ground, y={y}");
    }

    /// Static floor whose top surface is exactly `y = 0` plus a dynamic cube
    /// dropped at `y = 3`, both with box colliders.
    fn floor_scene() -> (Scene, EntityId, EntityId) {
        let mut scene = Scene::empty();

        let floor = scene.create_entity(
            "Floor",
            Transform {
                position: Vec3::new(0.0, -0.05, 0.0),
                rotation_euler_deg: Vec3::ZERO,
                scale: Vec3::new(20.0, 1.0, 20.0),
            },
        );
        scene.insert_component(floor, MeshRenderer::new(PrimitiveKind::Plane, [0.3; 4]));
        scene.insert_component(floor, RigidBody::fixed());
        scene.insert_component(floor, Collider::plane_surface(0.05));

        let cube = scene.create_entity(
            "Cube",
            Transform::from_translation(Vec3::new(0.0, 3.0, 0.0)),
        );
        scene.insert_component(cube, MeshRenderer::new(PrimitiveKind::Cube, [1.0; 4]));
        scene.insert_component(cube, RigidBody::dynamic());
        scene.insert_component(cube, Collider::box_collider(Vec3::splat(0.5)));

        scene.update_world_transforms();
        (scene, floor, cube)
    }

    fn position(scene: &Scene, id: EntityId) -> Vec3 {
        let entity = scene.find_by_id(id).expect("entity exists");
        scene
            .world()
            .get::<&Transform>(entity)
            .map(|value| value.position)
            .expect("transform")
    }

    fn rigid_body(scene: &Scene, id: EntityId) -> RigidBody {
        let entity = scene.find_by_id(id).expect("entity exists");
        scene
            .world()
            .get::<&RigidBody>(entity)
            .map(|value| *value)
            .expect("rigid body")
    }

    /// Peak height reached after the body first touches the floor.
    ///
    /// Both the cube and the floor get the same restitution so the measurement
    /// reflects the pair value the solver uses.
    fn bounce_peak(restitution: f32) -> f32 {
        let (mut scene, floor, cube) = floor_scene();
        scene.insert_component(cube, RigidBody::dynamic().with_restitution(restitution));
        scene.insert_component(floor, RigidBody::fixed().with_restitution(restitution));

        let gravity = Vec3::new(0.0, -9.81, 0.0);
        let mut contacted = false;
        let mut peak = 0.0_f32;
        for _ in 0..240 {
            if !scene.step_physics(1.0 / 60.0, gravity).is_empty() {
                contacted = true;
            }
            if contacted {
                peak = peak.max(position(&scene, cube).y);
            }
        }
        peak
    }

    #[test]
    fn dynamic_box_falls_bounces_and_settles_on_the_floor() {
        let (mut scene, floor, cube) = floor_scene();
        let gravity = Vec3::new(0.0, -9.81, 0.0);

        let mut contacts = 0;
        let mut bounce_peak = 0.0_f32;
        for _ in 0..240 {
            for event in scene.step_physics(1.0 / 60.0, gravity) {
                if event.entity_a == floor && event.entity_b == cube && !event.is_trigger {
                    contacts += 1;
                }
            }
            bounce_peak = bounce_peak.max(position(&scene, cube).y);
        }

        assert!(contacts > 0, "the falling cube must report contacts");
        let resting = position(&scene, cube).y;
        assert!(
            (0.49..0.51).contains(&resting),
            "the cube must rest on the floor instead of falling through, y was {resting}"
        );
        assert!(
            bounce_peak > 0.6,
            "restitution must produce a visible bounce, peak was {bounce_peak}"
        );

        // A resting body must not keep jittering or accelerating.
        for _ in 0..60 {
            scene.step_physics(1.0 / 60.0, gravity);
        }
        let settled = position(&scene, cube).y;
        assert!(
            (settled - resting).abs() < 0.01,
            "resting height drifted from {resting} to {settled}"
        );
        assert!(
            rigid_body(&scene, cube).linear_velocity.length() < 0.05,
            "resting velocity was {:?}",
            rigid_body(&scene, cube).linear_velocity
        );
    }

    #[test]
    fn restitution_changes_the_bounce_height() {
        let dead = bounce_peak(0.05);
        let bouncy = bounce_peak(0.75);

        assert!(
            dead < 0.55,
            "a dead body must barely bounce above the floor, peak was {dead}"
        );
        assert!(
            bouncy > dead + 0.3,
            "a bouncy body must reach higher: {bouncy} vs {dead}"
        );
    }

    #[test]
    fn trigger_colliders_report_overlaps_without_moving_bodies() {
        let mut scene = Scene::empty();
        let trigger = scene.create_entity(
            "Trigger",
            Transform::from_translation(Vec3::new(0.0, 2.0, 0.0)),
        );
        scene.insert_component(trigger, RigidBody::fixed());
        scene.insert_component(
            trigger,
            Collider::box_collider(Vec3::splat(1.0)).as_trigger(),
        );

        let velocity = Vec3::new(0.0, 0.0, 1.0);
        let cube = scene.create_entity(
            "Cube",
            Transform::from_translation(Vec3::new(0.0, 2.0, 0.0)),
        );
        scene.insert_component(cube, RigidBody::dynamic().with_velocity(velocity));
        scene.insert_component(cube, Collider::box_collider(Vec3::splat(0.5)));

        let tolerance = 1.0e-4;
        for step in 1..=5 {
            let events = scene.step_physics(1.0 / 60.0, Vec3::ZERO);
            assert_eq!(events.len(), 1, "one contact per step");
            let event = events[0];
            assert!(
                event.is_trigger,
                "the overlap must be reported as a trigger"
            );
            assert_eq!(event.other(cube), Some(trigger));

            let expected_y = 2.0;
            let expected_z = velocity.z * (step as f32) / 60.0;
            let current = position(&scene, cube);
            assert!(
                (current - Vec3::new(0.0, expected_y, expected_z)).length() < tolerance,
                "a trigger must not push bodies, position was {current:?}"
            );
            assert!(
                (rigid_body(&scene, cube).linear_velocity - velocity).length() < tolerance,
                "a trigger must not change velocity"
            );
        }
    }

    #[test]
    fn raycast_hit_and_overlap_support_capsules() {
        let mut scene = Scene::empty();
        let capsule = scene.create_entity("Capsule", Transform::default());
        scene.insert_component(capsule, Collider::capsule(1.0, 1.0));
        scene.update_world_transforms();

        let hit = scene
            .raycast_hit(
                Ray::new(Vec3::new(5.0, 0.0, 0.0), Vec3::NEG_X),
                10.0,
                None,
                None,
            )
            .expect("capsule ray hit");
        assert_eq!(hit.entity, capsule);
        assert!((hit.distance - 4.0).abs() < 1.0e-4);
        assert!(hit.normal.x > 0.99);
        assert!(scene
            .overlap_sphere_hits(Vec3::new(2.0, 0.0, 0.0), 1.1, None, None)
            .contains(&capsule));
    }

    #[test]
    fn raycast_physics_hits_the_nearest_collider() {
        let (scene, floor, cube) = floor_scene();

        let from_above = Ray::new(Vec3::new(0.0, 10.0, 0.0), Vec3::new(0.0, -1.0, 0.0));
        let (hit, distance, point) = scene
            .raycast_physics(from_above, 100.0)
            .expect("the cube is under the ray");
        assert_eq!(hit, cube);
        assert!((distance - 6.5).abs() < 0.01, "distance was {distance}");
        assert!(
            (point - Vec3::new(0.0, 3.5, 0.0)).length() < 0.01,
            "point was {point:?}"
        );

        let beside = Ray::new(Vec3::new(3.0, 10.0, 0.0), Vec3::new(0.0, -1.0, 0.0));
        let (hit, distance, _) = scene
            .raycast_physics(beside, 100.0)
            .expect("the floor is under the offset ray");
        assert_eq!(hit, floor);
        assert!((distance - 10.0).abs() < 0.05, "distance was {distance}");

        assert!(
            scene.raycast_physics(from_above, 1.0).is_none(),
            "a short ray must miss everything"
        );
    }

    #[test]
    fn raycast_physics_hits_spheres() {
        let mut scene = Scene::empty();
        let ball = scene.create_entity(
            "Ball",
            Transform::from_translation(Vec3::new(0.0, 2.0, 0.0)),
        );
        scene.insert_component(ball, MeshRenderer::new(PrimitiveKind::Cube, [1.0; 4]));
        scene.insert_component(ball, RigidBody::fixed());
        scene.insert_component(ball, Collider::sphere(0.75));
        scene.update_world_transforms();

        let ray = Ray::new(Vec3::new(0.0, 10.0, 0.0), Vec3::new(0.0, -1.0, 0.0));
        let (hit, distance, point) = scene.raycast_physics(ray, 100.0).expect("sphere hit");
        assert_eq!(hit, ball);
        assert!((distance - 7.25).abs() < 1.0e-3, "distance was {distance}");
        assert!((point.y - 2.75).abs() < 1.0e-3, "point was {point:?}");

        let miss = Ray::new(Vec3::new(4.0, 10.0, 0.0), Vec3::new(0.0, -1.0, 0.0));
        assert!(scene.raycast_physics(miss, 100.0).is_none());
    }

    #[test]
    fn lock_z_keeps_bodies_flat() {
        let (mut scene, _, cube) = floor_scene();
        let mut body = RigidBody::dynamic().with_velocity(Vec3::new(1.0, 0.0, 2.0));
        body.lock_z = true;
        body.angular_velocity = Vec3::new(30.0, 40.0, 10.0);
        scene.insert_component(cube, body);

        for _ in 0..30 {
            scene.step_physics(1.0 / 60.0, Vec3::new(0.0, -9.81, 0.0));
        }

        let position = position(&scene, cube);
        assert!(position.z.abs() < 1.0e-6, "z was {}", position.z);
        assert!(
            position.x > 0.1,
            "x motion must survive, x was {}",
            position.x
        );

        let entity = scene.find_by_id(cube).expect("cube exists");
        let transform = scene
            .world()
            .get::<&Transform>(entity)
            .map(|value| *value)
            .expect("transform");
        assert_eq!(transform.rotation_euler_deg.x, 0.0);
        assert_eq!(transform.rotation_euler_deg.y, 0.0);
        assert!((transform.rotation_euler_deg.z - 5.0).abs() < 0.5);
    }

    #[test]
    fn kinematic_bodies_ignore_gravity_but_push_dynamic_bodies() {
        let (mut scene, _, cube) = floor_scene();
        let platform = scene.create_entity(
            "Platform",
            Transform::from_translation(Vec3::new(0.0, 1.0, 0.0)),
        );
        scene.insert_component(platform, RigidBody::kinematic());
        scene.insert_component(platform, Collider::box_collider(Vec3::splat(0.5)));

        for _ in 0..240 {
            scene.step_physics(1.0 / 60.0, Vec3::new(0.0, -9.81, 0.0));
        }

        let platform_position = position(&scene, platform);
        assert!(
            (platform_position.y - 1.0).abs() < 1.0e-6,
            "kinematic bodies never fall, y was {}",
            platform_position.y
        );
        let cube_position = position(&scene, cube);
        assert!(
            (cube_position.y - 2.0).abs() < 0.02,
            "the cube must rest on the kinematic platform, y was {}",
            cube_position.y
        );
    }

    #[test]
    fn kinematic_bodies_follow_their_velocity() {
        let mut scene = Scene::empty();
        let platform = scene.create_entity(
            "Platform",
            Transform::from_translation(Vec3::new(0.0, 2.0, 0.0)),
        );
        let mut body = RigidBody::kinematic().with_velocity(Vec3::new(1.0, 0.0, 0.0));
        body.gravity_scale = 1.0;
        body.angular_velocity = Vec3::new(0.0, 30.0, 0.0);
        scene.insert_component(platform, body);
        scene.insert_component(platform, Collider::box_collider(Vec3::splat(0.5)));
        scene.update_world_transforms();

        for _ in 0..60 {
            scene.step_physics(1.0 / 60.0, Vec3::new(0.0, -9.81, 0.0));
        }

        let current = position(&scene, platform);
        assert!(
            (current.x - 1.0).abs() < 0.02,
            "a kinematic body must follow its velocity, position was {current:?}"
        );
        assert!(
            (current.y - 2.0).abs() < 0.02,
            "a kinematic body must ignore gravity, position was {current:?}"
        );

        let entity = scene.find_by_id(platform).expect("platform exists");
        let transform = scene
            .world()
            .get::<&Transform>(entity)
            .map(|value| *value)
            .expect("transform");
        assert!(
            (transform.rotation_euler_deg.y - 30.0).abs() < 0.05,
            "kinematic angular velocity must spin the body, rotation was {:?}",
            transform.rotation_euler_deg
        );
    }

    #[test]
    fn freeze_rotation_locks_selected_axes() {
        let mut scene = Scene::empty();
        let spinner = scene.create_entity(
            "Spinner",
            Transform {
                position: Vec3::ZERO,
                rotation_euler_deg: Vec3::new(10.0, 20.0, 30.0),
                scale: Vec3::ONE,
            },
        );
        let mut body = RigidBody::dynamic();
        body.angular_velocity = Vec3::new(90.0, 90.0, 90.0);
        body.angular_damping = 0.0;
        body.freeze_rotation = FreezeRotation {
            x: true,
            y: false,
            z: true,
        };
        scene.insert_component(spinner, body);
        scene.insert_component(spinner, Collider::box_collider(Vec3::splat(0.5)));
        scene.update_world_transforms();

        for _ in 0..60 {
            scene.step_physics(1.0 / 60.0, Vec3::ZERO);
        }

        let entity = scene.find_by_id(spinner).expect("spinner exists");
        let transform = scene
            .world()
            .get::<&Transform>(entity)
            .map(|value| *value)
            .expect("transform");
        assert!(
            (transform.rotation_euler_deg.x - 10.0).abs() < 1.0e-4,
            "frozen X must keep its authored angle, rotation was {:?}",
            transform.rotation_euler_deg
        );
        assert!(
            (transform.rotation_euler_deg.z - 30.0).abs() < 1.0e-4,
            "frozen Z must keep its authored angle, rotation was {:?}",
            transform.rotation_euler_deg
        );
        assert!(
            (transform.rotation_euler_deg.y - 110.0).abs() < 0.05,
            "the free Y axis must keep spinning, rotation was {:?}",
            transform.rotation_euler_deg
        );

        let body = rigid_body(&scene, spinner);
        assert_eq!(body.angular_velocity.x, 0.0);
        assert_eq!(body.angular_velocity.z, 0.0);
        assert!((body.angular_velocity.y - 90.0).abs() < 1.0e-4);
    }

    #[test]
    fn freeze_rotation_defaults_to_none() {
        assert_eq!(RigidBody::default().freeze_rotation, FreezeRotation::NONE);
        assert!(!FreezeRotation::NONE.any());
        assert!(FreezeRotation::ALL.any());
    }

    #[test]
    fn physics_step_is_deterministic() {
        let (mut first, _, _) = floor_scene();
        let (mut second, _, _) = floor_scene();
        let gravity = Vec3::new(0.0, -9.81, 0.0);

        let mut first_events = Vec::new();
        let mut second_events = Vec::new();
        for _ in 0..90 {
            first_events.extend(first.step_physics(1.0 / 60.0, gravity));
            second_events.extend(second.step_physics(1.0 / 60.0, gravity));
        }

        assert_eq!(first_events, second_events);
        assert_eq!(
            first.to_ron_pretty().expect("serialize first"),
            second.to_ron_pretty().expect("serialize second")
        );
    }

    #[test]
    fn colliders_without_rigid_bodies_act_as_static_geometry() {
        let mut scene = Scene::empty();
        let wall = scene.create_entity(
            "Wall",
            Transform::from_translation(Vec3::new(0.0, 0.0, 0.0)),
        );
        scene.insert_component(wall, MeshRenderer::new(PrimitiveKind::Cube, [1.0; 4]));
        scene.insert_component(wall, Collider::box_collider(Vec3::splat(0.5)));

        let ball = scene.create_entity(
            "Ball",
            Transform::from_translation(Vec3::new(0.0, 3.0, 0.0)),
        );
        scene.insert_component(ball, MeshRenderer::new(PrimitiveKind::Cube, [1.0; 4]));
        scene.insert_component(ball, RigidBody::dynamic());
        scene.insert_component(ball, Collider::sphere(0.5));

        for _ in 0..240 {
            scene.step_physics(1.0 / 60.0, Vec3::new(0.0, -9.81, 0.0));
        }

        assert!(
            (position(&scene, wall) - Vec3::ZERO).length() < 1.0e-6,
            "a collider without a rigid body never moves"
        );
        assert!(
            (position(&scene, ball).y - 1.0).abs() < 0.02,
            "the sphere must rest on the box, y was {}",
            position(&scene, ball).y
        );
    }

    #[test]
    fn force_modes_match_unity_velocity_rules() {
        for (mode, expected, step) in [
            (ForceMode::Force, 2.5, true),
            (ForceMode::Acceleration, 5.0, true),
            (ForceMode::Impulse, 5.0, false),
            (ForceMode::VelocityChange, 10.0, false),
        ] {
            let mut scene = Scene::empty();
            let body = scene.create_entity("Body", Transform::default());
            scene.insert_component(body, RigidBody::dynamic().with_mass(2.0));
            scene.insert_component(body, Collider::sphere(0.5));
            scene.add_force(body, Vec3::X * 10.0, mode);
            if step {
                scene.step_physics(0.5, Vec3::ZERO);
            }
            let rigid = rigid_body(&scene, body);
            assert!(
                (rigid.linear_velocity.x - expected).abs() < 1.0e-4,
                "{mode:?} expected {expected}, got {}",
                rigid.linear_velocity.x
            );
        }
    }

    #[test]
    fn off_center_force_adds_angular_velocity() {
        let mut scene = Scene::empty();
        let body = scene.create_entity("Body", Transform::default());
        let mut rigid = RigidBody::dynamic().with_mass(2.0);
        rigid.max_angular_velocity = 10_000.0;
        scene.insert_component(body, rigid);
        scene.insert_component(body, Collider::box_collider(Vec3::splat(0.5)));
        scene.add_force_at_position(
            body,
            Vec3::Y * 10.0,
            Vec3::new(1.0, 0.0, 0.0),
            ForceMode::Impulse,
        );
        let rigid = rigid_body(&scene, body);
        assert!((rigid.linear_velocity.y - 5.0).abs() < 1.0e-4);
        assert!(
            rigid.angular_velocity.z.abs() > 10.0,
            "off-center force must spin the body, angular velocity was {:?}",
            rigid.angular_velocity
        );
    }

    #[test]
    fn explosion_forces_fall_off_and_respect_radius() {
        let mut body = RigidBody::dynamic();
        body.mass = 1.0;
        body.max_linear_velocity = 1000.0;
        let transform = Transform::default();
        body.add_explosion_force(
            &transform,
            10.0,
            Vec3::new(1.0, 0.0, 0.0),
            10.0,
            5.0,
            ForceMode::VelocityChange,
        );
        assert!(body.linear_velocity.y > 0.0);
        assert!(body.linear_velocity.x < 0.0);

        let mut outside = RigidBody::dynamic();
        outside.add_explosion_force(
            &transform,
            10.0,
            Vec3::new(20.0, 0.0, 0.0),
            1.0,
            0.0,
            ForceMode::VelocityChange,
        );
        assert_eq!(outside.linear_velocity, Vec3::ZERO);
    }

    #[test]
    fn dof_constraints_block_position_and_rotation_axes() {
        let mut scene = Scene::empty();
        let body = scene.create_entity(
            "Constrained",
            Transform {
                position: Vec3::new(1.0, 2.0, 3.0),
                rotation_euler_deg: Vec3::new(10.0, 20.0, 30.0),
                scale: Vec3::ONE,
            },
        );
        let mut rigid = RigidBody::dynamic();
        rigid.linear_velocity = Vec3::new(5.0, 4.0, 5.0);
        rigid.angular_velocity = Vec3::new(15.0, 90.0, 25.0);
        rigid.constraints = RigidbodyConstraints {
            freeze_position_x: true,
            freeze_position_z: true,
            freeze_rotation_y: true,
            ..RigidbodyConstraints::default()
        };
        scene.insert_component(body, rigid);
        scene.insert_component(body, Collider::box_collider(Vec3::splat(0.5)));
        scene.step_physics(1.0 / 60.0, Vec3::ZERO);

        let position = position(&scene, body);
        assert!((position.x - 1.0).abs() < 1.0e-5);
        assert!((position.z - 3.0).abs() < 1.0e-5);
        assert!(position.y > 2.0);
        let rigid = rigid_body(&scene, body);
        assert_eq!(rigid.linear_velocity.x, 0.0);
        assert_eq!(rigid.linear_velocity.z, 0.0);
        assert_eq!(rigid.angular_velocity.y, 0.0);
        let transform = scene
            .world()
            .get::<&Transform>(scene.find_by_id(body).expect("body"))
            .expect("transform");
        assert!((transform.rotation_euler_deg.y - 20.0).abs() < 1.0e-5);
    }

    #[test]
    fn ccd_prevents_fast_projectiles_from_tunnelling() {
        let mut scene = Scene::empty();
        let wall = scene.create_entity(
            "Wall",
            Transform::from_translation(Vec3::new(2.0, 0.0, 0.0)),
        );
        scene.insert_component(wall, RigidBody::fixed());
        scene.insert_component(wall, Collider::box_collider(Vec3::new(0.05, 2.0, 2.0)));

        let projectile = scene.create_entity("Projectile", Transform::default());
        let mut rigid = RigidBody::dynamic();
        rigid.linear_velocity = Vec3::new(200.0, 0.0, 0.0);
        rigid.collision_detection_mode = CollisionDetectionMode::Continuous;
        scene.insert_component(projectile, rigid);
        scene.insert_component(projectile, Collider::sphere(0.5));
        scene.step_physics(0.05, Vec3::ZERO);

        let position = position(&scene, projectile);
        let rigid = rigid_body(&scene, projectile);
        assert!(
            position.x < 2.0,
            "CCD projectile tunnelled through the wall to x={}",
            position.x
        );
        assert!(
            rigid.linear_velocity.x <= 0.0,
            "CCD projectile must stop or bounce, velocity was {:?}",
            rigid.linear_velocity
        );
    }

    #[test]
    fn collisions_report_enter_stay_and_exit() {
        let mut scene = Scene::empty();
        let first = scene.create_entity("A", Transform::default());
        let second =
            scene.create_entity("B", Transform::from_translation(Vec3::new(0.5, 0.0, 0.0)));
        let mut a = RigidBody::dynamic();
        a.gravity_scale = 0.0;
        a.use_gravity = false;
        scene.insert_component(first, a);
        scene.insert_component(first, Collider::box_collider(Vec3::splat(0.6)).as_trigger());
        let mut b = RigidBody::dynamic();
        b.gravity_scale = 0.0;
        b.use_gravity = false;
        scene.insert_component(second, b);
        scene.insert_component(
            second,
            Collider::box_collider(Vec3::splat(0.6)).as_trigger(),
        );

        let enter = scene.step_physics(1.0 / 60.0, Vec3::ZERO);
        assert!(
            enter
                .iter()
                .any(|event| event.state == CollisionState::Enter),
            "first overlap must be Enter: {enter:?}"
        );
        let stay = scene.step_physics(1.0 / 60.0, Vec3::ZERO);
        assert!(
            stay.iter().any(|event| event.state == CollisionState::Stay),
            "second overlap must be Stay: {stay:?}"
        );

        if let Some(entity) = scene.find_by_id(second) {
            if let Ok(mut transform) = scene.world_mut().get::<&mut Transform>(entity) {
                transform.position = Vec3::new(10.0, 0.0, 0.0);
            }
        }
        scene.update_world_transforms();
        let exit = scene.step_physics(1.0 / 60.0, Vec3::ZERO);
        assert!(
            exit.iter().any(|event| event.state == CollisionState::Exit),
            "separation must emit Exit: {exit:?}"
        );
    }

    #[test]
    fn mesh_collider_is_non_editable_and_tracks_primitive_changes() {
        assert!(!Collider::mesh_collider().is_editable_bounds());
        assert!(Collider::box_collider(Vec3::ONE).is_editable_bounds());

        let mut scene = Scene::empty();
        let cube = scene.create_entity("Cube", Transform::default());
        scene.insert_component(cube, MeshRenderer::new(PrimitiveKind::Cube, [1.0; 4]));

        let first = scene
            .resolve_mesh_collider_geometry(cube)
            .expect("cube geometry");
        assert_eq!(first.triangle_count(), 12);
        assert_eq!(first.local_aabb_min, Vec3::splat(-0.5));
        assert_eq!(first.local_aabb_max, Vec3::splat(0.5));
        let second = scene
            .resolve_mesh_collider_geometry(cube)
            .expect("cached cube geometry");
        assert!(Arc::ptr_eq(&first, &second), "geometry must be cached");

        let entity = scene.find_by_id(cube).expect("cube entity");
        scene
            .world_mut()
            .get::<&mut MeshRenderer>(entity)
            .expect("mesh renderer")
            .primitive = PrimitiveKind::Plane;
        let plane = scene
            .resolve_mesh_collider_geometry(cube)
            .expect("plane geometry");
        assert_eq!(plane.triangle_count(), 2);
        assert_eq!(plane.local_aabb_min.y, 0.0);
        assert_eq!(plane.local_aabb_max.y, 0.0);
    }

    #[test]
    fn dynamic_sphere_rests_on_a_static_mesh_plane() {
        let mut scene = Scene::empty();
        let ground = scene.create_entity("Mesh Plane", Transform::default());
        scene.insert_component(ground, MeshRenderer::new(PrimitiveKind::Plane, [0.4; 4]));
        scene.insert_component(ground, Collider::mesh_collider());

        let ball = scene.create_entity(
            "Ball",
            Transform::from_translation(Vec3::new(0.0, 2.0, 0.0)),
        );
        scene.insert_component(ball, RigidBody::dynamic().with_restitution(0.0));
        scene.insert_component(ball, Collider::sphere(0.5));
        scene.update_world_transforms();

        let mut contacted = false;
        for _ in 0..120 {
            for event in scene.step_physics(1.0 / 60.0, Vec3::new(0.0, -9.81, 0.0)) {
                if event.entity_a == ground && event.entity_b == ball && !event.is_trigger {
                    contacted = true;
                }
            }
        }
        assert!(contacted, "mesh plane must report a collision event");
        let y = position(&scene, ball).y;
        assert!(
            (0.49..0.52).contains(&y),
            "sphere must rest above the mesh plane, y={y}"
        );
    }

    #[test]
    fn mesh_collider_raycast_hits_the_cube_top_exactly() {
        let mut scene = Scene::empty();
        let cube = scene.create_entity("Mesh Cube", Transform::default());
        scene.insert_component(cube, MeshRenderer::new(PrimitiveKind::Cube, [0.5; 4]));
        scene.insert_component(cube, Collider::mesh_collider());
        scene.update_world_transforms();

        let ray = Ray::new(Vec3::new(0.0, 2.0, 0.0), Vec3::NEG_Y);
        let (hit_entity, distance, point) = scene.raycast_physics(ray, 10.0).expect("mesh raycast");
        assert_eq!(hit_entity, cube);
        assert!((distance - 1.5).abs() < 1.0e-4, "distance={distance}");
        assert!((point.y - 0.5).abs() < 1.0e-4, "point={point:?}");

        let hits = scene.raycast_hit_all(ray, 10.0, None, None);
        let hit = hits
            .iter()
            .find(|hit| hit.entity == cube)
            .expect("mesh hit list");
        assert!(hit.normal.y > 0.999, "normal={:?}", hit.normal);
        assert!(scene
            .overlap_sphere_hits(Vec3::new(0.0, 1.0, 0.0), 0.6, None, None)
            .contains(&cube));

        let sweep = scene
            .sphere_cast_hit(ray, 0.25, 10.0, None)
            .expect("sphere cast against mesh");
        assert_eq!(sweep.entity, cube);
        assert!((sweep.distance - 1.25).abs() < 1.0e-4);
        assert!(
            (sweep.point.y - 0.75).abs() < 1.0e-4,
            "point={:?}",
            sweep.point
        );
        assert!(sweep.normal.y > 0.999, "normal={:?}", sweep.normal);
    }

    #[test]
    fn mesh_trigger_reports_enter_and_exit() {
        let mut scene = Scene::empty();
        let ground = scene.create_entity("Mesh Trigger", Transform::default());
        scene.insert_component(ground, MeshRenderer::new(PrimitiveKind::Plane, [0.4; 4]));
        scene.insert_component(ground, Collider::mesh_collider().as_trigger());

        let ball = scene.create_entity(
            "Ball",
            Transform::from_translation(Vec3::new(0.0, 0.25, 0.0)),
        );
        let mut rigid = RigidBody::dynamic();
        rigid.use_gravity = false;
        scene.insert_component(ball, rigid);
        scene.insert_component(ball, Collider::sphere(0.5));
        scene.update_world_transforms();

        let enter = scene.step_physics(1.0 / 60.0, Vec3::ZERO);
        assert!(
            enter.iter().any(|event| event.entity_a == ground
                && event.entity_b == ball
                && event.is_trigger),
            "mesh trigger must report an overlap: {enter:?}"
        );

        if let Some(entity) = scene.find_by_id(ball) {
            if let Ok(mut transform) = scene.world_mut().get::<&mut Transform>(entity) {
                transform.position = Vec3::new(0.0, 3.0, 0.0);
            }
        }
        scene.update_world_transforms();
        let exit = scene.step_physics(1.0 / 60.0, Vec3::ZERO);
        assert!(
            exit.iter()
                .any(|event| event.entity_a == ground && event.entity_b == ball),
            "mesh trigger must report an exit: {exit:?}"
        );
    }

    #[test]
    fn static_mesh_collider_respects_detect_collisions() {
        let mut scene = Scene::empty();
        let ground = scene.create_entity("Mesh Plane", Transform::default());
        scene.insert_component(ground, MeshRenderer::new(PrimitiveKind::Plane, [0.4; 4]));
        scene.insert_component(ground, Collider::mesh_collider());
        let mut ground_body = RigidBody::fixed();
        ground_body.detect_collisions = false;
        scene.insert_component(ground, ground_body);

        let ball = scene.create_entity(
            "Ball",
            Transform::from_translation(Vec3::new(0.0, 0.25, 0.0)),
        );
        let mut ball_body = RigidBody::dynamic();
        ball_body.use_gravity = false;
        scene.insert_component(ball, ball_body);
        scene.insert_component(ball, Collider::sphere(0.5));
        scene.update_world_transforms();

        let events = scene.step_physics(1.0 / 60.0, Vec3::ZERO);
        assert!(
            !events.iter().any(|event| event.entity_a == ground
                && event.entity_b == ball
                && !event.is_trigger),
            "a mesh with detect_collisions disabled must not contact: {events:?}"
        );
    }

    #[test]
    fn overlap_sphere_keeps_mesh_origin_without_a_renderer() {
        let mut scene = Scene::empty();
        let mesh = scene.create_entity(
            "Orphan Mesh",
            Transform::from_translation(Vec3::new(3.0, 1.0, -2.0)),
        );
        scene.insert_component(mesh, Collider::mesh_collider());
        scene.update_world_transforms();

        assert!(scene
            .overlap_sphere_hits(Vec3::new(3.0, 1.0, -2.0), 0.1, None, None)
            .contains(&mesh));
        assert!(!scene
            .overlap_sphere_hits(Vec3::new(30.0, 1.0, -2.0), 0.1, None, None)
            .contains(&mesh));
    }

    #[test]
    fn constraint_bitmasks_match_unity() {
        let all = RigidbodyConstraints::from_bits(RigidbodyConstraints::FREEZE_ALL);
        assert_eq!(all.to_bits(), 126);
        assert_eq!(
            RigidbodyConstraints::FREEZE_POSITION,
            RigidbodyConstraints::FREEZE_POSITION_X
                | RigidbodyConstraints::FREEZE_POSITION_Y
                | RigidbodyConstraints::FREEZE_POSITION_Z
        );
        assert_eq!(
            RigidbodyConstraints::FREEZE_ROTATION,
            RigidbodyConstraints::FREEZE_ROTATION_X
                | RigidbodyConstraints::FREEZE_ROTATION_Y
                | RigidbodyConstraints::FREEZE_ROTATION_Z
        );
        assert_eq!(
            RigidbodyConstraints::from_bits(0),
            RigidbodyConstraints::default()
        );
    }
}
