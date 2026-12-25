use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};

use glam::{EulerRot, Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::camera::{Camera, ProjectionMode};
use crate::character::CharacterComponent;
use crate::light::LightComponent;
use crate::mesh::MeshAsset;
use crate::mesh_collider::MeshColliderGeometry;
use crate::particles::{ParticleEmitter, ParticleStates};
use crate::physics::{Collider, RigidBody};
use crate::ui::{
    RectTransform, UiButton, UiCanvas, UiImage, UiInteractionState, UiLayoutElement, UiLayoutGroup,
    UiSlider, UiText, UiToggle,
};

pub use crate::render::{
    EnvironmentSettings, EnvironmentSettingsError, RenderSettings, ShadowFilterMode,
    TonemappingMode,
};

/// Relative path of the starter scene used by the editor and player.
pub const DEFAULT_SCENE_PATH: &str = "assets/scenes/default.nutscene";

/// Distance ahead of a camera entity used as its look-at target.
///
/// A look-at camera only needs a point along the view direction; this constant
/// keeps the resolved target stable and easy to reason about.
pub const CAMERA_TARGET_DISTANCE: f32 = 10.0;

/// Persistent identity assigned to every scene entity.
///
/// Unlike [`hecs::Entity`], this value survives serialization and can safely be
/// referenced by parent links and editor selections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EntityId(pub u64);

impl fmt::Display for EntityId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// Local transform of a scene entity.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Transform {
    pub position: Vec3,
    /// Euler rotation in degrees, stored this way for readable scene files and
    /// straightforward inspector editing.
    pub rotation_euler_deg: Vec3,
    pub scale: Vec3,
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation_euler_deg: Vec3::ZERO,
            scale: Vec3::ONE,
        }
    }
}

impl Transform {
    pub fn from_translation(position: Vec3) -> Self {
        Self {
            position,
            ..Self::default()
        }
    }

    /// Build a transform positioned at `eye` and rotated to face `target`.
    pub fn looking_at(eye: Vec3, target: Vec3) -> Self {
        let direction = (target - eye).normalize_or_zero();
        let rotation = if direction.length_squared() > f32::EPSILON {
            Quat::from_rotation_arc(Vec3::NEG_Z, direction)
        } else {
            Quat::IDENTITY
        };
        let (x, y, z) = rotation.to_euler(EulerRot::XYZ);

        Self {
            position: eye,
            rotation_euler_deg: Vec3::new(x.to_degrees(), y.to_degrees(), z.to_degrees()),
            scale: Vec3::ONE,
        }
    }

    pub fn rotation_quat(&self) -> Quat {
        Quat::from_euler(
            EulerRot::XYZ,
            self.rotation_euler_deg.x.to_radians(),
            self.rotation_euler_deg.y.to_radians(),
            self.rotation_euler_deg.z.to_radians(),
        )
    }

    /// Set a camera-friendly yaw/pitch orientation in degrees.
    ///
    /// The rotation is composed in `YXZ` order so yaw and pitch stay
    /// independent. `yaw = 0, pitch = 0` looks along the engine forward axis
    /// (`-Z`); positive pitch looks up. The result is stored back as the
    /// regular XYZ Euler angles used by scenes and the rest of the engine, so
    /// this is fully compatible with existing transform data.
    pub fn set_yaw_pitch_deg(&mut self, yaw_deg: f32, pitch_deg: f32) {
        let rotation = Quat::from_euler(
            EulerRot::YXZ,
            yaw_deg.to_radians(),
            pitch_deg.to_radians(),
            0.0,
        );
        let (x, y, z) = rotation.to_euler(EulerRot::XYZ);
        self.rotation_euler_deg = Vec3::new(x.to_degrees(), y.to_degrees(), z.to_degrees());
    }

    /// Read the camera-friendly yaw and pitch in degrees (YXZ decomposition).
    pub fn yaw_pitch_deg(&self) -> (f32, f32) {
        let (yaw, pitch, _roll) = self.rotation_quat().to_euler(EulerRot::YXZ);
        (yaw.to_degrees(), pitch.to_degrees())
    }

    /// Unit forward direction (`-Z`) of this transform's rotation.
    ///
    /// Camera entities look down their local `-Z` axis, matching the
    /// right-handed look-at convention used by [`Camera`].
    pub fn forward(&self) -> Vec3 {
        self.rotation_quat() * Vec3::NEG_Z
    }

    /// Unit up direction (`+Y`) of this transform's rotation.
    pub fn up(&self) -> Vec3 {
        self.rotation_quat() * Vec3::Y
    }

    pub fn local_matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation_quat(), self.position)
    }
}

/// Human-readable entity name used by the hierarchy panel.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Name(pub String);

impl Name {
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }
}

/// Default tags available to every scene.
pub const DEFAULT_TAGS: [&str; 6] = [
    "Untagged",
    "Player",
    "Enemy",
    "MainCamera",
    "Respawn",
    "Finish",
];

/// Default layers available to every scene.
pub const DEFAULT_LAYERS: [&str; 7] = [
    "Default",
    "TransparentFX",
    "Ignore Raycast",
    "Water",
    "UI",
    "Player",
    "Enemy",
];

fn default_tag() -> String {
    DEFAULT_TAGS[0].to_owned()
}

fn default_layer() -> String {
    DEFAULT_LAYERS[0].to_owned()
}

fn default_enabled() -> bool {
    true
}

/// GameObject identity metadata shown under the entity name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GameObjectInfo {
    #[serde(default = "default_tag")]
    pub tag: String,
    #[serde(default = "default_layer")]
    pub layer: String,
    #[serde(default = "default_enabled")]
    pub enabled: bool,
}

impl Default for GameObjectInfo {
    fn default() -> Self {
        Self {
            tag: default_tag(),
            layer: default_layer(),
            enabled: true,
        }
    }
}

impl GameObjectInfo {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

/// Parent link using the parent's stable [`EntityId`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Parent(pub EntityId);

/// Cached world-space matrix computed by [`Scene::update_world_transforms`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldTransform(pub Mat4);

/// Unit primitives understood by the scene renderer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum PrimitiveKind {
    /// A unit cube centered on its local origin.
    #[default]
    Cube,
    /// A unit quad on the local XZ plane, centered on its local origin.
    Plane,
    /// A unit quad on the local XY plane, centered on its local origin.
    SpriteQuad,
}

impl PrimitiveKind {
    pub const ALL: [Self; 3] = [Self::Cube, Self::Plane, Self::SpriteQuad];

    pub fn label(self) -> &'static str {
        match self {
            Self::Cube => "Cube",
            Self::Plane => "Plane",
            Self::SpriteQuad => "Sprite Quad",
        }
    }
}

/// Drawable mesh attached to an entity.
///
/// `texture_path` selects an image under `assets/`; `None` uses the renderer's
/// opaque white fallback so untextured materials keep working. `uv_rect` is
/// `[u_min, v_min, u_max, v_max]` and supports sprite sheets plus tiled
/// surfaces such as the default checkerboard floor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshRenderer {
    pub primitive: PrimitiveKind,
    pub color: [f32; 4],
    pub visible: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub texture_path: Option<String>,
    #[serde(default = "default_uv_rect")]
    pub uv_rect: [f32; 4],
    #[serde(default)]
    pub unlit: bool,
    /// Specular strength multiplier (`0.0..=1.0`).
    #[serde(default = "default_specular")]
    pub specular: f32,
    /// Surface roughness (`0.05..=1.0`); lower values produce tighter highlights.
    #[serde(default = "default_roughness")]
    pub roughness: f32,
    /// Optional tangent-space normal map under `assets/`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal_map_path: Option<String>,
    /// Strength of the normal-map perturbation.
    #[serde(default = "default_normal_strength")]
    pub normal_strength: f32,
    /// Optional Wavefront `.obj` mesh under `assets/`.
    ///
    /// `None` renders `primitive`; when the file is missing the renderer and
    /// picking fall back to the primitive so missing assets stay harmless.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh_path: Option<String>,
    /// Optional `.nutmat` PBR material under `assets/materials/`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material_path: Option<String>,
}

/// Default [`MeshRenderer::normal_strength`].
pub fn default_normal_strength() -> f32 {
    1.0
}

/// Default [`MeshRenderer::specular`].
pub fn default_specular() -> f32 {
    0.35
}

/// Default [`MeshRenderer::roughness`].
pub fn default_roughness() -> f32 {
    0.45
}

/// Default [`MeshRenderer::uv_rect`]: the full texture.
pub fn default_uv_rect() -> [f32; 4] {
    [0.0, 0.0, 1.0, 1.0]
}

impl Default for MeshRenderer {
    fn default() -> Self {
        Self {
            primitive: PrimitiveKind::Cube,
            color: [0.35, 0.62, 1.0, 1.0],
            visible: true,
            texture_path: None,
            uv_rect: default_uv_rect(),
            unlit: false,
            specular: default_specular(),
            roughness: default_roughness(),
            normal_map_path: None,
            normal_strength: default_normal_strength(),
            mesh_path: None,
            material_path: None,
        }
    }
}

impl MeshRenderer {
    /// Build a renderer for `primitive`; sprite quads default to unlit so 2D
    /// art keeps its authored colors instead of being shaded by scene lights.
    pub fn new(primitive: PrimitiveKind, color: [f32; 4]) -> Self {
        Self {
            primitive,
            color,
            visible: true,
            texture_path: None,
            uv_rect: default_uv_rect(),
            unlit: primitive == PrimitiveKind::SpriteQuad,
            specular: default_specular(),
            roughness: default_roughness(),
            normal_map_path: None,
            normal_strength: default_normal_strength(),
            mesh_path: None,
            material_path: None,
        }
    }

    /// Attach a texture path, e.g. `assets/textures/crate_box.png`.
    pub fn with_texture(mut self, path: impl Into<String>) -> Self {
        self.texture_path = Some(path.into());
        self
    }

    /// Attach a tangent-space normal map.
    pub fn with_normal_map(mut self, path: impl Into<String>) -> Self {
        self.normal_map_path = Some(path.into());
        self
    }

    /// Set the normal-map strength.
    pub fn with_normal_strength(mut self, strength: f32) -> Self {
        self.normal_strength = strength.clamp(0.0, 3.0);
        self
    }

    /// Render a Wavefront `.obj` model instead of the built-in primitive.
    pub fn with_mesh(mut self, path: impl Into<String>) -> Self {
        self.mesh_path = Some(path.into());
        self
    }

    /// Assign a `.nutmat` material asset.
    pub fn with_material_path(mut self, path: impl Into<String>) -> Self {
        self.material_path = Some(path.into());
        self
    }

    /// Tile the texture `tiles` times across the surface.
    pub fn with_uv_tiles(mut self, tiles: f32) -> Self {
        self.uv_rect = [0.0, 0.0, tiles, tiles];
        self
    }

    /// Force lit or unlit shading.
    pub fn with_unlit(mut self, unlit: bool) -> Self {
        self.unlit = unlit;
        self
    }
}

/// Camera data attached to a scene entity.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CameraComponent {
    pub projection: ProjectionMode,
    pub is_main: bool,
}

impl Default for CameraComponent {
    fn default() -> Self {
        Self {
            projection: ProjectionMode::default(),
            is_main: false,
        }
    }
}

/// Script attachment metadata consumed by `nuts_scripting`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LuaScript {
    pub script_path: String,
    pub enabled: bool,
    /// Inspector overrides for values declared in the script's `public` table.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub variables: BTreeMap<String, LuaScriptValue>,
}

impl Default for LuaScript {
    fn default() -> Self {
        Self {
            script_path: "assets/scripts/hero_controller.lua".to_owned(),
            enabled: true,
            variables: BTreeMap::new(),
        }
    }
}

/// One value configured from the Lua Script Inspector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LuaScriptValue {
    Bool(bool),
    Integer(i64),
    Number(f64),
    String(String),
    GameObject(Option<EntityId>),
    Component {
        entity: Option<EntityId>,
        component: String,
    },
}

impl LuaScriptValue {
    /// Update entity references after a subtree is duplicated or pasted.
    pub fn remap_entity(&mut self, map: &HashMap<EntityId, EntityId>) {
        match self {
            Self::GameObject(entity) => {
                if let Some(old) = *entity {
                    if let Some(mapped) = map.get(&old) {
                        *entity = Some(*mapped);
                    }
                }
            }
            Self::Component { entity, .. } => {
                if let Some(old) = *entity {
                    if let Some(mapped) = map.get(&old) {
                        *entity = Some(*mapped);
                    }
                }
            }
            Self::Bool(_) | Self::Integer(_) | Self::Number(_) | Self::String(_) => {}
        }
    }
}

/// Additional Lua scripts beyond the primary [`LuaScript`] component.
///
/// The primary component is kept for backwards compatibility with older scene
/// files; this list lets one entity run several scripts at once.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ExtraLuaScripts {
    #[serde(default)]
    pub scripts: Vec<LuaScript>,
}

/// Errors produced while reading or writing `.nutscene` files.
#[derive(Debug, Error)]
pub enum SceneError {
    #[error("failed to serialize scene: {0}")]
    Serialize(#[from] ron::Error),
    #[error("failed to parse scene: {0}")]
    Deserialize(#[from] ron::error::SpannedError),
    #[error("scene file I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("scene contains duplicate entity id {0}")]
    DuplicateEntityId(EntityId),
}

/// Remove top-level `terrain` fields from a RON scene source.
///
/// Used only as a compatibility fallback when a scene predates the dynamic-mesh
/// terrain rewrite and its retired heightfield payload no longer deserializes. Such
/// entities open as ordinary empty GameObjects instead of failing the load.
fn strip_terrain_fields(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut output = Vec::with_capacity(bytes.len());
    let mut index = 0;
    let is_identifier = |byte: u8| byte.is_ascii_alphanumeric() || byte == b'_';
    while index < bytes.len() {
        if bytes[index] == b'"' {
            let start = index;
            index += 1;
            while index < bytes.len() {
                if bytes[index] == b'\\' {
                    index = (index + 2).min(bytes.len());
                } else if bytes[index] == b'"' {
                    index += 1;
                    break;
                } else {
                    index += 1;
                }
            }
            output.extend_from_slice(&bytes[start..index]);
            continue;
        }
        let starts_terrain = bytes[index..].starts_with(b"terrain")
            && (index == 0 || !is_identifier(bytes[index - 1]))
            && (index + 7 >= bytes.len() || !is_identifier(bytes[index + 7]));
        if !starts_terrain {
            output.push(bytes[index]);
            index += 1;
            continue;
        }
        let mut cursor = index + 7;
        while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        if cursor >= bytes.len() || bytes[cursor] != b':' {
            output.extend_from_slice(&bytes[index..index + 1]);
            index += 1;
            continue;
        }
        cursor += 1;
        while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        let mut depth = 0i32;
        while cursor < bytes.len() {
            match bytes[cursor] {
                b'"' => {
                    cursor += 1;
                    while cursor < bytes.len() {
                        if bytes[cursor] == b'\\' {
                            cursor = (cursor + 2).min(bytes.len());
                        } else if bytes[cursor] == b'"' {
                            cursor += 1;
                            break;
                        } else {
                            cursor += 1;
                        }
                    }
                }
                b'(' | b'[' | b'{' => {
                    depth += 1;
                    cursor += 1;
                }
                b')' | b']' | b'}' => {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                    cursor += 1;
                }
                b',' if depth == 0 => break,
                _ => cursor += 1,
            }
        }
        while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        if cursor < bytes.len() && bytes[cursor] == b',' {
            cursor += 1;
            while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
                cursor += 1;
            }
        }
        index = cursor;
    }
    String::from_utf8_lossy(&output).into_owned()
}

/// Serialized representation of one entity and its optional components.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntityData {
    pub id: EntityId,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transform: Option<Transform>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<Parent>,
    /// Tag and layer identity; omitted while both are defaults.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub game_object: Option<GameObjectInfo>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh_renderer: Option<MeshRenderer>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub character: Option<CharacterComponent>,
    /// Unity-style animation state machine; omitted for legacy scenes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub animator: Option<crate::animator::AnimatorComponent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terrain: Option<crate::TerrainComponent>,
    /// Animated, depth-aware water surface.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub water: Option<crate::WaterComponent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<CameraComponent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lua_script: Option<LuaScript>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_scripts: Vec<LuaScript>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rigid_body: Option<RigidBody>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collider: Option<Collider>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub particle_emitter: Option<ParticleEmitter>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light: Option<LightComponent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canvas: Option<UiCanvas>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rect_transform: Option<RectTransform>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ui_image: Option<UiImage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ui_text: Option<UiText>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ui_button: Option<UiButton>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ui_slider: Option<UiSlider>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ui_toggle: Option<UiToggle>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ui_layout_group: Option<UiLayoutGroup>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ui_layout_element: Option<UiLayoutElement>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ui_interaction: Option<UiInteractionState>,
    /// Optional global/local post-processing volume component.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_process_volume: Option<crate::PostProcessVolume>,
}

/// Top-level `.nutscene` document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneData {
    pub entities: Vec<EntityData>,
    /// Scene-wide lighting/exposure controls; omitted while they are default.
    #[serde(
        default,
        alias = "render_settings",
        skip_serializing_if = "crate::EnvironmentSettings::is_default"
    )]
    pub environment: crate::EnvironmentSettings,
    /// Scene tag palette including the built-in defaults.
    #[serde(default, skip_serializing_if = "tags_are_default")]
    pub tags: Vec<String>,
    /// Scene layer palette including the built-in defaults.
    #[serde(default, skip_serializing_if = "layers_are_default")]
    pub layers: Vec<String>,
}

fn tags_are_default(tags: &[String]) -> bool {
    tags.len() == DEFAULT_TAGS.len()
        && tags
            .iter()
            .zip(DEFAULT_TAGS)
            .all(|(tag, default)| tag == default)
}

fn layers_are_default(layers: &[String]) -> bool {
    layers.len() == DEFAULT_LAYERS.len()
        && layers
            .iter()
            .zip(DEFAULT_LAYERS)
            .all(|(layer, default)| layer == default)
}

fn default_tags() -> Vec<String> {
    DEFAULT_TAGS.iter().map(|tag| (*tag).to_owned()).collect()
}

fn default_layers() -> Vec<String> {
    DEFAULT_LAYERS
        .iter()
        .map(|layer| (*layer).to_owned())
        .collect()
}

fn remap_script_values(script: &mut LuaScript, map: &HashMap<EntityId, EntityId>) {
    for value in script.variables.values_mut() {
        value.remap_entity(map);
    }
}

struct WorldNode {
    entity: hecs::Entity,
    local: Mat4,
    parent: Option<EntityId>,
}

/// The editor/runtime scene: a hecs world, stable IDs, and the editor camera.
///
/// `camera` remains the editor's free-orbit viewport camera. Camera entities
/// with [`CameraComponent`] are scene data and are serialized independently.
pub struct Scene {
    world: hecs::World,
    id_map: HashMap<EntityId, hecs::Entity>,
    next_id: u64,
    pub camera: Camera,
    /// Scene-wide shadows/exposure shared by the editor and the player.
    pub environment: crate::EnvironmentSettings,
    /// Tag palette available in the Inspector and to Lua.
    pub tags: Vec<String>,
    /// Layer palette available in the Inspector and to Lua.
    pub layers: Vec<String>,
    /// Lazily loaded OBJ meshes used by accurate picking.
    mesh_cache: Mutex<HashMap<String, Option<Arc<MeshAsset>>>>,
    /// Lazily resolved triangle geometry shared by mesh physics and previews.
    mesh_collider_cache: Mutex<HashMap<String, Option<Arc<MeshColliderGeometry>>>>,
    /// Transient live particle pools (never serialized).
    pub(crate) particle_states: ParticleStates,
    /// Contact pairs that touched during the previous physics step.
    pub(crate) active_contacts: HashSet<(EntityId, EntityId, bool)>,
    /// Interactive UI element currently held down by the pointer.
    pub(crate) ui_pressed_entity: Option<EntityId>,
    /// True only while the standalone player or editor Play Mode is running.
    pub(crate) character_playback_enabled: bool,
}

impl Default for Scene {
    fn default() -> Self {
        Self::default_scene()
    }
}

impl Scene {
    /// Create the four-entity starter scene used by the editor and player.
    pub fn default_scene() -> Self {
        let mut scene = Self::empty();
        scene.add_main_camera();

        let ground = scene.create_entity(
            "Ground Plane",
            Transform {
                position: Vec3::new(0.0, -0.05, 0.0),
                rotation_euler_deg: Vec3::ZERO,
                scale: Vec3::new(20.0, 1.0, 20.0),
            },
        );
        scene.insert_component(
            ground,
            MeshRenderer::new(PrimitiveKind::Plane, [0.72, 0.75, 0.80, 1.0])
                .with_texture("assets/textures/checker.png")
                .with_uv_tiles(8.0)
                .with_material_path("assets/materials/checker_floor.nutmat"),
        );
        scene.insert_component(ground, RigidBody::fixed());
        // The plane sits at `y = -0.05`; a 0.05 half-thick box collider keeps
        // its top surface exactly at `y = 0` after the 20x scale.
        scene.insert_component(ground, Collider::plane_surface(0.05));

        let hero = scene.create_entity(
            "Hero Cube",
            Transform::from_translation(Vec3::new(0.0, 0.5, 0.0)),
        );
        // A near-white tint lets the crate texture, not the vertex color,
        // define the look of the lit hero cube.
        scene.insert_component(
            hero,
            MeshRenderer::new(PrimitiveKind::Cube, [0.98, 0.94, 0.86, 1.0])
                .with_texture("assets/textures/crate_box.png")
                .with_material_path("assets/materials/wooden_crate.nutmat"),
        );
        scene.insert_component(
            hero,
            LuaScript {
                script_path: "assets/scripts/hero_controller.lua".to_owned(),
                enabled: true,
                ..Default::default()
            },
        );
        // The hero stays script-driven: a kinematic body keeps the controller
        // in charge of every move while still blocking dynamic bodies.
        scene.insert_component(hero, RigidBody::kinematic());
        scene.insert_component(hero, Collider::box_collider(Vec3::splat(0.5)));

        let badge = scene.create_entity(
            "Child Badge Sprite",
            Transform::from_translation(Vec3::new(0.0, 1.2, 0.0)),
        );
        scene.insert_component(
            badge,
            MeshRenderer::new(PrimitiveKind::SpriteQuad, [1.0, 1.0, 1.0, 1.0])
                .with_texture("assets/textures/badge_star.png")
                .with_unlit(true)
                .with_material_path("assets/materials/badge_sprite.nutmat"),
        );
        scene.insert_component(
            badge,
            LuaScript {
                script_path: "assets/scripts/badge_spinner.lua".to_owned(),
                enabled: true,
                ..Default::default()
            },
        );
        scene.set_parent(badge, Some(hero));

        scene.add_default_directional_light();
        scene.update_world_transforms();
        scene
    }

    /// Pristine starting scene for new projects.
    ///
    /// A blank scene starts with a main camera so Play Mode and the standalone
    /// player always have a valid view. Add lights, ground, gameplay objects
    /// and scripts as needed.
    pub fn blank_scene() -> Self {
        let mut scene = Self::empty();
        scene.add_main_camera();
        scene.update_world_transforms();
        scene
    }

    /// A small scene for `File > New Scene`.
    pub fn minimal_scene() -> Self {
        let mut scene = Self::empty();
        scene.add_main_camera();

        let cube = scene.create_entity(
            "Hero Cube",
            Transform::from_translation(Vec3::new(0.0, 0.5, 0.0)),
        );
        scene.insert_component(
            cube,
            MeshRenderer::new(PrimitiveKind::Cube, [0.32, 0.58, 1.0, 1.0])
                .with_material_path("assets/materials/wooden_crate.nutmat"),
        );

        scene.add_default_directional_light();
        scene.update_world_transforms();
        scene
    }

    pub fn new() -> Self {
        Self::default()
    }

    /// Create a scene with no entities and the default editor camera.
    pub fn empty() -> Self {
        Self {
            world: hecs::World::new(),
            id_map: HashMap::new(),
            next_id: 1,
            camera: Camera::default(),
            environment: crate::EnvironmentSettings::default(),
            tags: default_tags(),
            layers: default_layers(),
            mesh_cache: Mutex::new(HashMap::new()),
            mesh_collider_cache: Mutex::new(HashMap::new()),
            particle_states: ParticleStates::new(),
            active_contacts: HashSet::new(),
            ui_pressed_entity: None,
            character_playback_enabled: false,
        }
    }

    /// Add the default game camera used by new scenes.
    ///
    /// It frames the origin from a 3/4 angle and is marked as the main camera,
    /// so an empty scene created from the Assets browser is immediately usable
    /// in Play Mode.
    pub fn add_main_camera(&mut self) -> EntityId {
        // A game-friendly 3/4 framing of the hero. The editor keeps its own
        // wider free-orbit `Scene::camera`, so `Game Cam` previews the framing
        // the standalone player will actually show.
        let id = self.create_entity(
            "Main Camera",
            Transform::looking_at(Vec3::new(2.6, 2.0, 3.9), Vec3::new(0.0, 0.75, 0.0)),
        );
        self.insert_component(
            id,
            CameraComponent {
                projection: ProjectionMode::default(),
                is_main: true,
            },
        );
        let _ = self.set_main_camera(id);
        id
    }

    /// Resolve the active main camera entity, mirroring [`Self::resolve_main_camera`]:
    /// the active camera marked `is_main` wins, otherwise the lowest stable id.
    pub fn main_camera_id(&self) -> Option<EntityId> {
        let mut cameras: Vec<(EntityId, bool)> = self
            .world
            .query::<(&EntityId, &CameraComponent)>()
            .iter()
            .map(|(id, camera)| (*id, camera.is_main))
            .collect();
        cameras.sort_by_key(|(id, _)| *id);
        let active: Vec<(EntityId, bool)> = cameras
            .into_iter()
            .filter(|(id, _)| self.is_entity_active(*id))
            .collect();
        active
            .iter()
            .find(|(_, is_main)| *is_main)
            .or_else(|| active.first())
            .map(|(id, _)| *id)
    }

    /// Active camera entity used by the Game view.
    ///
    /// This mirrors [`Self::main_camera_id`]: an enabled entity with an enabled
    /// `CameraComponent`, preferring the one flagged `is_main`, then the lowest
    /// stable entity id.
    pub fn active_camera_entity(&self) -> Option<EntityId> {
        self.main_camera_id()
    }

    /// True when this entity has a camera component flagged as main.
    pub fn camera_is_main(&self, id: EntityId) -> bool {
        let Some(entity) = self.find_by_id(id) else {
            return false;
        };
        self.world
            .get::<&CameraComponent>(entity)
            .map(|camera| camera.is_main)
            .unwrap_or(false)
    }

    /// Make one active camera the main camera. All other camera flags are
    /// cleared so switching is deterministic. Returns false for missing,
    /// inactive or non-camera entities.
    pub fn set_main_camera(&mut self, id: EntityId) -> bool {
        if !self.is_entity_active(id) {
            return false;
        }
        let Some(entity) = self.find_by_id(id) else {
            return false;
        };
        if self.world.get::<&CameraComponent>(entity).is_err() {
            return false;
        }
        for camera in self.world.query::<&mut CameraComponent>().iter() {
            camera.is_main = false;
        }
        let Ok(mut camera) = self.world.get::<&mut CameraComponent>(entity) else {
            return false;
        };
        camera.is_main = true;
        true
    }

    /// Set or clear the main flag on one camera without touching other cameras.
    /// Setting `true` is equivalent to [`Self::set_main_camera`].
    pub fn set_camera_main(&mut self, id: EntityId, is_main: bool) -> bool {
        if is_main {
            return self.set_main_camera(id);
        }
        let Some(entity) = self.find_by_id(id) else {
            return false;
        };
        let Ok(mut camera) = self.world.get::<&mut CameraComponent>(entity) else {
            return false;
        };
        camera.is_main = false;
        true
    }

    /// Add the standard warm Directional Light used by new scenes.
    pub fn add_default_directional_light(&mut self) -> EntityId {
        let id = self.create_entity(
            "Directional Light",
            Transform {
                position: Vec3::new(2.0, 6.0, 4.0),
                rotation_euler_deg: Vec3::new(-45.0, -35.0, 0.0),
                scale: Vec3::ONE,
            },
        );
        self.insert_component(id, LightComponent::directional());
        id
    }

    pub fn entity_count(&self) -> usize {
        self.id_map.len()
    }

    pub fn world(&self) -> &hecs::World {
        &self.world
    }

    /// Mutable component access for the editor. Spawning through this world
    /// bypasses stable ID tracking; use [`Scene::create_entity`] instead.
    pub fn world_mut(&mut self) -> &mut hecs::World {
        &mut self.world
    }

    pub fn find_by_id(&self, id: EntityId) -> Option<hecs::Entity> {
        self.id_map.get(&id).copied()
    }

    pub fn find_by_name(&self, target: &str) -> Option<EntityId> {
        self.world
            .query::<(&EntityId, &Name)>()
            .iter()
            .find_map(|(id, name)| (name.0 == target).then_some(*id))
    }

    /// Legacy lookup returning the ephemeral hecs entity.
    pub fn find_entity(&self, target: &str) -> Option<hecs::Entity> {
        self.find_by_name(target).and_then(|id| self.find_by_id(id))
    }

    /// Build the game camera from the scene's main [`CameraComponent`].
    ///
    /// The first entity marked `is_main` wins; otherwise the camera with the
    /// lowest stable id is used, and a scene without cameras falls back to
    /// [`Camera::default`]. The position comes from the world transform and the
    /// look direction is the entity's forward axis (`-Z`), so a transform built
    /// with [`Transform::looking_at`] aims the camera at its target.
    pub fn resolve_main_camera(&self) -> Camera {
        let mut cameras: Vec<(EntityId, hecs::Entity, CameraComponent)> = self
            .world
            .query::<(hecs::Entity, &EntityId, &CameraComponent)>()
            .iter()
            .map(|(entity, id, camera)| (*id, entity, *camera))
            .collect();
        cameras.sort_by_key(|(id, _, _)| *id);

        cameras.retain(|(id, _, _)| self.is_entity_active(*id));
        let Some((_, entity, component)) = cameras
            .iter()
            .find(|(_, _, camera)| camera.is_main)
            .or_else(|| cameras.first())
        else {
            return Camera::default();
        };

        let transform = self
            .world
            .get::<&Transform>(*entity)
            .map(|value| *value)
            .unwrap_or_default();
        let position = self
            .world
            .get::<&WorldTransform>(*entity)
            .map(|world| world.0.w_axis.truncate())
            .unwrap_or(transform.position);

        // Prefer the world-space rotation so parented cameras aim correctly,
        // with the local transform as a fallback.
        let rotation = self
            .world
            .get::<&WorldTransform>(*entity)
            .ok()
            .map(|world| world.0.to_scale_rotation_translation().1)
            .unwrap_or_else(|| transform.rotation_quat());
        let forward = (rotation * Vec3::NEG_Z).normalize_or(Vec3::NEG_Z);
        let up = (rotation * Vec3::Y).normalize_or(Vec3::Y);

        Camera {
            position,
            target: position + forward * CAMERA_TARGET_DISTANCE,
            up,
            projection: component.projection,
        }
    }

    /// All stable IDs, sorted for deterministic UI and serialization.
    pub fn entity_ids(&self) -> Vec<EntityId> {
        let mut ids: Vec<EntityId> = self.id_map.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    /// Names of all named entities, sorted for stable listings.
    pub fn entity_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .world
            .query::<&Name>()
            .iter()
            .map(|name| name.0.clone())
            .collect();
        names.sort();
        names
    }

    pub fn name_of(&self, id: EntityId) -> Option<String> {
        let entity = self.find_by_id(id)?;
        self.world
            .get::<&Name>(entity)
            .ok()
            .map(|name| name.0.clone())
    }

    pub fn game_object_info(&self, id: EntityId) -> Option<GameObjectInfo> {
        let entity = self.find_by_id(id)?;
        self.world
            .get::<&GameObjectInfo>(entity)
            .ok()
            .map(|info| (*info).clone())
    }

    /// Local enabled flag. Disabled children of an enabled parent can still be
    /// individually re-enabled.
    pub fn entity_enabled(&self, id: EntityId) -> Option<bool> {
        self.game_object_info(id).map(|info| info.enabled)
    }

    /// Effective enabled state: the entity and all of its ancestors must be
    /// enabled. Broken parent links are treated as enabled.
    pub fn is_entity_active(&self, id: EntityId) -> bool {
        let Some(mut current) = self.find_by_id(id).map(|_| id) else {
            return false;
        };
        let mut visited = HashSet::new();
        loop {
            if !visited.insert(current) {
                return true;
            }
            let Some(info) = self.game_object_info(current) else {
                return current != id;
            };
            if !info.enabled {
                return false;
            }
            let Some(parent) = self.parent_of(current) else {
                return true;
            };
            current = parent;
        }
    }

    pub fn set_entity_enabled(&mut self, id: EntityId, enabled: bool) -> bool {
        let Some(entity) = self.find_by_id(id) else {
            return false;
        };
        let mut info = self.game_object_info(id).unwrap_or_default();
        info.enabled = enabled;
        self.world.insert_one(entity, info).is_ok()
    }

    /// Set the local enabled flag on an entity and all of its descendants.
    /// Returns the number of affected entities.
    pub fn set_entity_enabled_recursive(&mut self, id: EntityId, enabled: bool) -> usize {
        let mut stack = vec![id];
        let mut visited = HashSet::new();
        let mut changed = 0;
        while let Some(current) = stack.pop() {
            if !visited.insert(current) || self.find_by_id(current).is_none() {
                continue;
            }
            if self.set_entity_enabled(current, enabled) {
                changed += 1;
            }
            stack.extend(self.children_of(current));
        }
        changed
    }

    pub fn set_tag(&mut self, id: EntityId, tag: impl Into<String>) -> bool {
        let tag = tag.into();
        let tag = tag.trim();
        if tag.is_empty() {
            return false;
        }
        let Some(entity) = self.find_by_id(id) else {
            return false;
        };
        if !self.tags.iter().any(|existing| existing == tag) {
            self.tags.push(tag.to_owned());
        }
        let mut info = self.game_object_info(id).unwrap_or_default();
        info.tag = tag.to_owned();
        self.world.insert_one(entity, info).is_ok()
    }

    pub fn set_layer(&mut self, id: EntityId, layer: impl Into<String>) -> bool {
        let layer = layer.into();
        let layer = layer.trim();
        if layer.is_empty() {
            return false;
        }
        let Some(entity) = self.find_by_id(id) else {
            return false;
        };
        if !self.layers.iter().any(|existing| existing == layer) {
            self.layers.push(layer.to_owned());
        }
        let mut info = self.game_object_info(id).unwrap_or_default();
        info.layer = layer.to_owned();
        self.world.insert_one(entity, info).is_ok()
    }

    pub fn add_tag(&mut self, tag: impl Into<String>) -> bool {
        let tag = tag.into();
        let tag = tag.trim();
        if tag.is_empty() || self.tags.iter().any(|existing| existing == tag) {
            return false;
        }
        self.tags.push(tag.to_owned());
        true
    }

    pub fn add_layer(&mut self, layer: impl Into<String>) -> bool {
        let layer = layer.into();
        let layer = layer.trim();
        if layer.is_empty() || self.layers.iter().any(|existing| existing == layer) {
            return false;
        }
        self.layers.push(layer.to_owned());
        true
    }

    pub fn compare_tag(&self, id: EntityId, tag: &str) -> bool {
        self.game_object_info(id)
            .map(|info| info.tag == tag)
            .unwrap_or(false)
    }

    pub fn compare_layer(&self, id: EntityId, layer: &str) -> bool {
        self.game_object_info(id)
            .map(|info| info.layer == layer)
            .unwrap_or(false)
    }

    /// World-space position of an entity, if it still exists.
    pub fn world_position(&self, id: EntityId) -> Option<Vec3> {
        let entity = self.find_by_id(id)?;
        self.world
            .get::<&WorldTransform>(entity)
            .map(|world| world.0.w_axis.truncate())
            .ok()
            .or_else(|| {
                self.world
                    .get::<&Transform>(entity)
                    .map(|transform| transform.position)
                    .ok()
            })
    }

    /// Make an entity's local `-Z` axis face a world-space point.
    ///
    /// The rotation is converted back into parent-relative Euler angles so
    /// LookAt works correctly for parented GameObjects. A zero-length target
    /// leaves the transform unchanged.
    pub fn look_at(&mut self, id: EntityId, target: Vec3) -> bool {
        let Some(entity) = self.find_by_id(id) else {
            return false;
        };
        let Some(eye) = self.world_position(id) else {
            return false;
        };
        let direction = target - eye;
        if direction.length_squared() <= f32::EPSILON {
            return false;
        }
        let world_rotation = Quat::from_rotation_arc(Vec3::NEG_Z, direction.normalize());
        let parent_rotation = self
            .parent_of(id)
            .and_then(|parent| {
                self.find_by_id(parent).and_then(|parent_entity| {
                    self.world
                        .get::<&WorldTransform>(parent_entity)
                        .ok()
                        .map(|world| world.0.to_scale_rotation_translation().1)
                })
            })
            .unwrap_or(Quat::IDENTITY);
        let local_rotation = parent_rotation.inverse() * world_rotation;
        let (x, y, z) = local_rotation.to_euler(EulerRot::XYZ);
        let mut transform = self
            .world
            .get::<&Transform>(entity)
            .map(|transform| *transform)
            .unwrap_or_default();
        transform.rotation_euler_deg = Vec3::new(x.to_degrees(), y.to_degrees(), z.to_degrees());
        self.insert_component(id, transform);
        self.update_world_transforms();
        true
    }

    /// True when an entity has the named component, using the same friendly
    /// names as the Lua `GetComponent` API.
    pub fn has_component_named(&self, id: EntityId, name: &str) -> bool {
        let Some(entity) = self.find_by_id(id) else {
            return false;
        };
        let name = name.trim().to_ascii_lowercase();
        match name.as_str() {
            "transform" => true,
            "gameobject" | "game object" => true,
            "rigidbody" | "rigid body" => self.world.get::<&RigidBody>(entity).is_ok(),
            "collider" => self.world.get::<&Collider>(entity).is_ok(),
            "meshrenderer" | "mesh renderer" | "mesh" => {
                self.world.get::<&MeshRenderer>(entity).is_ok()
            }
            "character" => self.world.get::<&CharacterComponent>(entity).is_ok(),
            "terrain" => self.world.get::<&crate::TerrainComponent>(entity).is_ok(),
            "light" => self.world.get::<&LightComponent>(entity).is_ok(),
            "camera" => self.world.get::<&CameraComponent>(entity).is_ok(),
            "luascript" | "lua script" => {
                self.world.get::<&LuaScript>(entity).is_ok()
                    || self.world.get::<&ExtraLuaScripts>(entity).is_ok()
            }
            "particleemitter" | "particle emitter" => {
                self.world.get::<&ParticleEmitter>(entity).is_ok()
            }
            "canvas" | "uicanvas" | "ui canvas" => self.world.get::<&UiCanvas>(entity).is_ok(),
            "postprocessvolume" | "post process volume" => {
                self.world.get::<&crate::PostProcessVolume>(entity).is_ok()
            }
            "text" | "ui text" | "uitext" => self.world.get::<&UiText>(entity).is_ok(),
            "image" | "ui image" | "uiimage" => self.world.get::<&UiImage>(entity).is_ok(),
            "button" | "ui button" | "uibutton" => self.world.get::<&UiButton>(entity).is_ok(),
            "slider" | "ui slider" | "uislider" => self.world.get::<&UiSlider>(entity).is_ok(),
            "toggle" | "checkbox" | "ui toggle" | "uitoggle" => {
                self.world.get::<&UiToggle>(entity).is_ok()
            }
            "recttransform" | "rect transform" => self.world.get::<&RectTransform>(entity).is_ok(),
            _ => false,
        }
    }

    pub fn parent_of(&self, id: EntityId) -> Option<EntityId> {
        let entity = self.find_by_id(id)?;
        self.world
            .get::<&Parent>(entity)
            .ok()
            .map(|parent| parent.0)
    }

    /// Sorted child IDs of an entity.
    pub fn children_of(&self, id: EntityId) -> Vec<EntityId> {
        let mut children: Vec<EntityId> = self
            .world
            .query::<(&EntityId, &Parent)>()
            .iter()
            .filter_map(|(child, parent)| (parent.0 == id).then_some(*child))
            .collect();
        children.sort_unstable();
        children
    }

    /// Entities with no parent or a missing parent link.
    pub fn root_entities(&self) -> Vec<EntityId> {
        let mut roots: Vec<EntityId> = self
            .entity_ids()
            .into_iter()
            .filter(|id| match self.parent_of(*id) {
                Some(parent) => parent == *id || self.find_by_id(parent).is_none(),
                None => true,
            })
            .collect();
        roots.sort_unstable();
        roots
    }

    /// Returns true when `candidate` is `ancestor` or one of its descendants.
    pub fn is_descendant_of(&self, candidate: EntityId, ancestor: EntityId) -> bool {
        let mut current = Some(candidate);
        let mut visited = HashSet::new();

        while let Some(id) = current {
            if id == ancestor {
                return true;
            }
            if !visited.insert(id) {
                return false;
            }
            current = self.parent_of(id);
        }

        false
    }

    /// Spawn an entity with an identity WorldTransform placeholder.
    pub fn create_entity(&mut self, name: impl Into<String>, transform: Transform) -> EntityId {
        let id = EntityId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);

        let entity = self.world.spawn((
            id,
            Name::new(name),
            transform,
            GameObjectInfo::default(),
            WorldTransform(transform.local_matrix()),
        ));
        self.id_map.insert(id, entity);
        id
    }

    /// Spawn a mesh entity in one call.
    pub fn create_primitive(
        &mut self,
        name: impl Into<String>,
        primitive: PrimitiveKind,
        color: [f32; 4],
        transform: Transform,
    ) -> EntityId {
        let id = self.create_entity(name, transform);
        self.insert_component(id, MeshRenderer::new(primitive, color));
        id
    }

    pub fn create_terrain(&mut self, name: impl Into<String>, transform: Transform) -> EntityId {
        let id = self.create_entity(name, transform);
        self.insert_component(
            id,
            crate::TerrainComponent::new_flat(
                crate::DEFAULT_TERRAIN_SIZE,
                crate::DEFAULT_TERRAIN_SIZE,
                crate::DEFAULT_TERRAIN_SUBDIVISIONS,
                crate::DEFAULT_TERRAIN_SUBDIVISIONS,
            ),
        );
        id
    }

    pub fn insert_component<T: hecs::Component>(&mut self, id: EntityId, component: T) {
        if let Some(entity) = self.find_by_id(id) {
            let _ = self.world.insert_one(entity, component);
        }
    }

    /// Every Lua script attached to an entity: the primary component first,
    /// followed by any additional scripts.
    pub fn scripts_of(&self, id: EntityId) -> Vec<LuaScript> {
        let Some(entity) = self.find_by_id(id) else {
            return Vec::new();
        };
        let mut scripts = Vec::new();
        if let Ok(script) = self.world.get::<&LuaScript>(entity) {
            scripts.push((*script).clone());
        }
        if let Ok(extra) = self.world.get::<&ExtraLuaScripts>(entity) {
            scripts.extend(extra.scripts.iter().cloned());
        }
        scripts
    }

    /// Replace all scripts on an entity while preserving the legacy primary
    /// `LuaScript` component for the first entry.
    pub fn set_entity_scripts(&mut self, id: EntityId, mut scripts: Vec<LuaScript>) -> bool {
        let Some(entity) = self.find_by_id(id) else {
            return false;
        };
        if scripts.is_empty() {
            let _ = self.world.remove_one::<LuaScript>(entity);
            let _ = self.world.remove_one::<ExtraLuaScripts>(entity);
            return true;
        }
        let primary = scripts.remove(0);
        let _ = self.world.insert_one(entity, primary);
        if scripts.is_empty() {
            let _ = self.world.remove_one::<ExtraLuaScripts>(entity);
        } else {
            let _ = self.world.insert_one(entity, ExtraLuaScripts { scripts });
        }
        true
    }

    /// Change a parent link while rejecting self-parenting and cycles.
    pub fn set_parent(&mut self, child: EntityId, parent: Option<EntityId>) -> bool {
        let Some(entity) = self.find_by_id(child) else {
            return false;
        };

        if let Some(parent_id) = parent {
            if parent_id == child
                || self.find_by_id(parent_id).is_none()
                || self.is_descendant_of(parent_id, child)
            {
                return false;
            }
        }

        match parent {
            Some(parent_id) => {
                let _ = self.world.insert_one(entity, Parent(parent_id));
            }
            None => {
                let _ = self.world.remove_one::<Parent>(entity);
            }
        }

        true
    }

    /// Delete an entity and its descendants. Returns false for unknown IDs.
    pub fn delete_entity(&mut self, root: EntityId) -> bool {
        if self.find_by_id(root).is_none() {
            return false;
        }

        for id in self.subtree_ids(root) {
            if let Some(entity) = self.id_map.remove(&id) {
                let _ = self.world.despawn(entity);
            }
        }

        true
    }

    /// Deep-copy an entity and its descendants, assigning fresh stable IDs.
    pub fn duplicate_entity(&mut self, root: EntityId) -> Option<EntityId> {
        let snapshot = self.subtree_snapshot(root)?;
        let parent = self.parent_of(root);
        self.insert_subtree(snapshot, parent, Some(" Copy"))
    }

    /// Serialize one entity and its descendants into standalone scene data.
    ///
    /// The root's parent link is cleared so the snapshot can be inserted
    /// anywhere (the editor uses this as its entity clipboard).
    pub fn subtree_snapshot(&self, root: EntityId) -> Option<SceneData> {
        if self.find_by_id(root).is_none() {
            return None;
        }
        let mut entities: Vec<EntityData> = self
            .subtree_ids(root)
            .into_iter()
            .filter_map(|id| self.entity_data(id))
            .collect();
        if entities.is_empty() {
            return None;
        }
        if let Some(root_data) = entities.iter_mut().find(|entity| entity.id == root) {
            root_data.parent = None;
        }
        Some(SceneData {
            entities,
            environment: crate::EnvironmentSettings::default(),
            tags: Vec::new(),
            layers: Vec::new(),
        })
    }

    /// Insert a subtree snapshot with fresh stable IDs.
    ///
    /// `parent` attaches the new root to an existing entity; `name_suffix` is
    /// appended to the root's name (Duplicate uses `" Copy"`).
    pub fn insert_subtree(
        &mut self,
        snapshot: SceneData,
        parent: Option<EntityId>,
        name_suffix: Option<&str>,
    ) -> Option<EntityId> {
        let root_old = snapshot
            .entities
            .iter()
            .find(|entity| entity.parent.is_none())
            .map(|entity| entity.id)?;

        let mut id_map = HashMap::new();
        for entity in &snapshot.entities {
            id_map.insert(entity.id, EntityId(self.next_id));
            self.next_id = self.next_id.saturating_add(1);
        }
        let new_root = id_map.get(&root_old).copied()?;

        for data in snapshot.entities {
            let Some(new_id) = id_map.get(&data.id).copied() else {
                continue;
            };
            let mut name = data.name;
            if data.id == root_old {
                if let Some(suffix) = name_suffix {
                    name.push_str(suffix);
                }
            }
            let entity = self.world.spawn((
                new_id,
                Name::new(name),
                GameObjectInfo::default(),
                WorldTransform(Mat4::IDENTITY),
            ));
            self.id_map.insert(new_id, entity);

            if let Some(transform) = data.transform {
                let _ = self.world.insert_one(entity, transform);
            }
            if let Some(info) = data.game_object {
                self.add_tag(info.tag.clone());
                self.add_layer(info.layer.clone());
                let _ = self.world.insert_one(entity, info);
            }
            if let Some(parent_link) = data.parent {
                let mapped = id_map.get(&parent_link.0).copied().unwrap_or(parent_link.0);
                let _ = self.world.insert_one(entity, Parent(mapped));
            }
            if let Some(mesh_renderer) = data.mesh_renderer {
                let _ = self.world.insert_one(entity, mesh_renderer);
            }
            if let Some(character) = data.character {
                let _ = self.world.insert_one(entity, character);
            }
            if let Some(animator) = data.animator {
                let _ = self.world.insert_one(entity, animator);
            }
            if let Some(mut terrain) = data.terrain {
                terrain.ensure_valid();
                let _ = self.world.insert_one(entity, terrain);
            }
            if let Some(mut water) = data.water {
                water.ensure_valid();
                let _ = self.world.insert_one(entity, water);
            }
            if let Some(camera) = data.camera {
                let _ = self.world.insert_one(entity, camera);
            }
            if let Some(mut lua_script) = data.lua_script {
                remap_script_values(&mut lua_script, &id_map);
                let _ = self.world.insert_one(entity, lua_script);
            }
            if !data.extra_scripts.is_empty() {
                let mut scripts = data.extra_scripts.clone();
                for script in &mut scripts {
                    remap_script_values(script, &id_map);
                }
                let _ = self.world.insert_one(entity, ExtraLuaScripts { scripts });
            }
            if let Some(rigid_body) = data.rigid_body {
                let _ = self.world.insert_one(entity, rigid_body);
            }
            if let Some(collider) = data.collider {
                let _ = self.world.insert_one(entity, collider);
            }
            if let Some(particle_emitter) = data.particle_emitter {
                let _ = self.world.insert_one(entity, particle_emitter);
            }
            if let Some(light) = data.light {
                let _ = self.world.insert_one(entity, light);
            }
            if let Some(canvas) = data.canvas {
                let _ = self.world.insert_one(entity, canvas);
            }
            if let Some(rect) = data.rect_transform {
                let _ = self.world.insert_one(entity, rect);
            }
            if let Some(image) = data.ui_image {
                let _ = self.world.insert_one(entity, image);
            }
            if let Some(text) = data.ui_text {
                let _ = self.world.insert_one(entity, text);
            }
            if let Some(button) = data.ui_button {
                let _ = self.world.insert_one(entity, button);
            }
            if let Some(slider) = data.ui_slider {
                let _ = self.world.insert_one(entity, slider);
            }
            if let Some(toggle) = data.ui_toggle {
                let _ = self.world.insert_one(entity, toggle);
            }
            if let Some(layout) = data.ui_layout_group {
                let _ = self.world.insert_one(entity, layout);
            }
            if let Some(element) = data.ui_layout_element {
                let _ = self.world.insert_one(entity, element);
            }
            if let Some(interaction) = data.ui_interaction {
                let _ = self.world.insert_one(entity, interaction);
            }
            if let Some(volume) = data.post_process_volume {
                let _ = self.world.insert_one(entity, volume);
            }
        }

        if let Some(parent) = parent.filter(|parent| self.find_by_id(*parent).is_some()) {
            if let Some(root_entity) = self.find_by_id(new_root) {
                let _ = self.world.insert_one(root_entity, Parent(parent));
            }
        }

        self.update_world_transforms();
        Some(new_root)
    }

    fn subtree_ids(&self, root: EntityId) -> Vec<EntityId> {
        let mut result = Vec::new();
        let mut visited = HashSet::new();
        let mut stack = vec![root];

        while let Some(id) = stack.pop() {
            if !visited.insert(id) || self.find_by_id(id).is_none() {
                continue;
            }
            result.push(id);
            stack.extend(self.children_of(id));
        }

        result
    }

    /// Load and cache a Wavefront mesh by project-relative path.
    ///
    /// Failed loads are cached as `None` so a missing file is only reported
    /// once; picking and rendering then fall back to the entity's primitive.
    pub fn mesh_asset(&self, path: &str) -> Option<Arc<MeshAsset>> {
        let mut cache = self
            .mesh_cache
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if let Some(entry) = cache.get(path) {
            return entry.clone();
        }

        let loaded = MeshAsset::load_from_file(Path::new(path))
            .ok()
            .map(Arc::new);
        cache.insert(path.to_owned(), loaded.clone());
        loaded
    }

    /// Resolve the exact triangle geometry for an entity's mesh collider.
    ///
    /// The renderer's primitive or imported mesh is converted once and cached
    /// by path/primitive, so physics, raycasts and editor wireframes share the
    /// same vertices and triangles without re-parsing the asset every frame.
    pub fn resolve_mesh_collider_geometry(
        &self,
        id: EntityId,
    ) -> Option<Arc<MeshColliderGeometry>> {
        let entity = self.find_by_id(id)?;
        let renderer = self.world().get::<&MeshRenderer>(entity).ok()?;
        let primitive = renderer.primitive;
        let path = renderer
            .mesh_path
            .as_deref()
            .map(str::trim)
            .filter(|path| !path.is_empty());
        let key = match path {
            Some(path) => format!("mesh:{path}"),
            None => format!("primitive:{}", primitive.label()),
        };

        {
            let cache = self
                .mesh_collider_cache
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if let Some(entry) = cache.get(&key) {
                return entry.clone();
            }
        }

        let geometry = match path {
            Some(path) => self
                .mesh_asset(path)
                .filter(|asset| !asset.indices.is_empty())
                .map(|asset| MeshColliderGeometry::from_mesh_asset(&asset))
                .or_else(|| MeshColliderGeometry::for_primitive(primitive)),
            None => MeshColliderGeometry::for_primitive(primitive),
        }
        .filter(|geometry| !geometry.triangles.is_empty())
        .map(Arc::new);

        let mut cache = self
            .mesh_collider_cache
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        cache.insert(key, geometry.clone());
        geometry
    }

    /// Drop cached OBJ meshes so re-imported models are reloaded.
    pub fn reload_meshes(&mut self) -> usize {
        let mut cache = self
            .mesh_cache
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let count = cache.len();
        cache.clear();
        if let Ok(mut collider_cache) = self.mesh_collider_cache.lock() {
            collider_cache.clear();
        }
        count
    }

    /// Resolve parent-child chains into world-space matrices.
    ///
    /// Missing parents and cycles are handled without panicking; a cycle is
    /// broken at an arbitrary point and those entities still receive a finite
    /// world matrix.
    pub fn update_world_transforms(&mut self) {
        let entries: Vec<(hecs::Entity, EntityId)> = self
            .world
            .query::<(hecs::Entity, &EntityId)>()
            .iter()
            .map(|(entity, id)| (entity, *id))
            .collect();

        let mut nodes = HashMap::with_capacity(entries.len());
        for (entity, id) in entries {
            let local = self
                .world
                .get::<&Transform>(entity)
                .map(|transform| transform.local_matrix())
                .unwrap_or(Mat4::IDENTITY);
            let parent = self
                .world
                .get::<&Parent>(entity)
                .ok()
                .map(|parent| parent.0);
            nodes.insert(
                id,
                WorldNode {
                    entity,
                    local,
                    parent,
                },
            );
        }

        let mut worlds: HashMap<EntityId, Mat4> = HashMap::with_capacity(nodes.len());

        for start in nodes.keys().copied() {
            if worlds.contains_key(&start) {
                continue;
            }

            let mut chain = Vec::new();
            let mut visited = HashSet::new();
            let mut current = Some(start);

            while let Some(id) = current {
                if worlds.contains_key(&id) || !visited.insert(id) {
                    break;
                }
                let Some(node) = nodes.get(&id) else {
                    break;
                };
                chain.push(id);
                current = node.parent;
            }

            let mut parent_world = current
                .and_then(|id| worlds.get(&id).copied())
                .unwrap_or(Mat4::IDENTITY);

            for id in chain.into_iter().rev() {
                let Some(node) = nodes.get(&id) else {
                    continue;
                };
                let world = parent_world * node.local;
                worlds.insert(id, world);
                parent_world = world;
            }
        }

        for (id, world) in worlds {
            if let Some(node) = nodes.get(&id) {
                let _ = self.world.insert_one(node.entity, WorldTransform(world));
            }
        }
    }

    fn entity_data(&self, id: EntityId) -> Option<EntityData> {
        let entity = self.find_by_id(id)?;
        let name = self
            .world
            .get::<&Name>(entity)
            .map(|name| name.0.clone())
            .unwrap_or_else(|_| format!("Entity {id}"));
        let transform = self
            .world
            .get::<&Transform>(entity)
            .ok()
            .map(|value| *value);
        let parent = self.world.get::<&Parent>(entity).ok().map(|value| *value);
        let mesh_renderer = self
            .world
            .get::<&MeshRenderer>(entity)
            .ok()
            .map(|value| (*value).clone());
        let character = self
            .world
            .get::<&CharacterComponent>(entity)
            .ok()
            .map(|value| (*value).clone());
        let animator = self
            .world
            .get::<&crate::animator::AnimatorComponent>(entity)
            .ok()
            .map(|value| (*value).clone());
        let terrain = self
            .world
            .get::<&crate::TerrainComponent>(entity)
            .ok()
            .map(|value| (*value).clone());
        let water = self
            .world
            .get::<&crate::WaterComponent>(entity)
            .ok()
            .map(|value| *value);
        let camera = self
            .world
            .get::<&CameraComponent>(entity)
            .ok()
            .map(|value| *value);
        let lua_script = self
            .world
            .get::<&LuaScript>(entity)
            .ok()
            .map(|value| (*value).clone());
        let extra_scripts = self
            .world
            .get::<&ExtraLuaScripts>(entity)
            .ok()
            .map(|value| value.scripts.clone())
            .unwrap_or_default();
        let rigid_body = self
            .world
            .get::<&RigidBody>(entity)
            .ok()
            .map(|value| *value);
        let collider = self.world.get::<&Collider>(entity).ok().map(|value| *value);
        let particle_emitter = self
            .world
            .get::<&ParticleEmitter>(entity)
            .ok()
            .map(|value| (*value).clone());
        let light = self
            .world
            .get::<&LightComponent>(entity)
            .ok()
            .map(|value| *value);
        let canvas = self
            .world
            .get::<&UiCanvas>(entity)
            .ok()
            .map(|value| (*value).clone());
        let rect_transform = self
            .world
            .get::<&RectTransform>(entity)
            .ok()
            .map(|value| (*value).clone());
        let ui_image = self
            .world
            .get::<&UiImage>(entity)
            .ok()
            .map(|value| (*value).clone());
        let ui_text = self
            .world
            .get::<&UiText>(entity)
            .ok()
            .map(|value| (*value).clone());
        let ui_button = self
            .world
            .get::<&UiButton>(entity)
            .ok()
            .map(|value| (*value).clone());
        let ui_slider = self
            .world
            .get::<&UiSlider>(entity)
            .ok()
            .map(|value| (*value).clone());
        let ui_toggle = self
            .world
            .get::<&UiToggle>(entity)
            .ok()
            .map(|value| (*value).clone());
        let ui_layout_group = self
            .world
            .get::<&UiLayoutGroup>(entity)
            .ok()
            .map(|value| (*value).clone());
        let ui_layout_element = self
            .world
            .get::<&UiLayoutElement>(entity)
            .ok()
            .map(|value| (*value).clone());
        let ui_interaction = self
            .world
            .get::<&UiInteractionState>(entity)
            .ok()
            .map(|value| *value);
        let post_process_volume = self
            .world
            .get::<&crate::PostProcessVolume>(entity)
            .ok()
            .map(|value| *value);
        let game_object = self
            .world
            .get::<&GameObjectInfo>(entity)
            .ok()
            .map(|value| (*value).clone())
            .filter(|value| !value.is_default());
        Some(EntityData {
            id,
            name,
            transform,
            parent,
            game_object,
            mesh_renderer,
            character,
            animator,
            terrain,
            water,
            camera,
            lua_script,
            extra_scripts,
            rigid_body,
            collider,
            particle_emitter,
            light,
            canvas,
            rect_transform,
            ui_image,
            ui_text,
            ui_button,
            ui_slider,
            ui_toggle,
            ui_layout_group,
            ui_layout_element,
            ui_interaction,
            post_process_volume,
        })
    }

    pub fn to_data(&self) -> SceneData {
        SceneData {
            entities: self
                .entity_ids()
                .into_iter()
                .filter_map(|id| self.entity_data(id))
                .collect(),
            environment: self.environment,
            tags: self.tags.clone(),
            layers: self.layers.clone(),
        }
    }

    /// Capture a complete in-memory snapshot without touching the disk.
    pub fn snapshot(&self) -> SceneData {
        self.to_data()
    }

    /// Restore a scene from an in-memory snapshot.
    ///
    /// Snapshots produced by [`Scene::snapshot`] are always valid. Malformed
    /// external data falls back to an empty scene instead of panicking.
    pub fn from_snapshot(snapshot: SceneData) -> Self {
        Self::from_data(snapshot).unwrap_or_else(|_| Self::empty())
    }

    pub fn to_ron_pretty(&self) -> Result<String, SceneError> {
        let data = self.to_data();
        Ok(ron::ser::to_string_pretty(
            &data,
            ron::ser::PrettyConfig::default(),
        )?)
    }

    pub fn from_ron_str(source: &str) -> Result<Self, SceneError> {
        let data: SceneData = match ron::from_str(source) {
            Ok(data) => data,
            Err(error) => {
                let sanitized = strip_terrain_fields(source);
                if sanitized == source {
                    return Err(error.into());
                }
                match ron::from_str(&sanitized) {
                    Ok(data) => data,
                    Err(_) => return Err(error.into()),
                }
            }
        };
        Self::from_data(data)
    }

    pub fn from_data(data: SceneData) -> Result<Self, SceneError> {
        let mut scene = Self::empty();
        scene.environment = data.environment.clamped();
        scene.tags = default_tags();
        for tag in data.tags {
            if !tag.trim().is_empty() && !scene.tags.contains(&tag) {
                scene.tags.push(tag);
            }
        }
        scene.layers = default_layers();
        for layer in data.layers {
            if !layer.trim().is_empty() && !scene.layers.contains(&layer) {
                scene.layers.push(layer);
            }
        }
        let mut seen = HashSet::new();

        for entity_data in data.entities {
            if !seen.insert(entity_data.id) {
                return Err(SceneError::DuplicateEntityId(entity_data.id));
            }

            let entity = scene.world.spawn((
                entity_data.id,
                Name::new(entity_data.name),
                GameObjectInfo::default(),
                WorldTransform(Mat4::IDENTITY),
            ));
            scene.id_map.insert(entity_data.id, entity);
            scene.next_id = scene.next_id.max(entity_data.id.0.saturating_add(1));

            if let Some(info) = entity_data.game_object {
                let _ = scene.world.insert_one(entity, info);
            }
            if let Some(transform) = entity_data.transform {
                let _ = scene.world.insert_one(entity, transform);
            }
            if let Some(parent) = entity_data.parent {
                let _ = scene.world.insert_one(entity, parent);
            }
            if let Some(mesh_renderer) = entity_data.mesh_renderer {
                let _ = scene.world.insert_one(entity, mesh_renderer);
            }
            if let Some(character) = entity_data.character {
                let _ = scene.world.insert_one(entity, character);
            }
            if let Some(animator) = entity_data.animator {
                let _ = scene.world.insert_one(entity, animator);
            }
            if let Some(mut terrain) = entity_data.terrain {
                terrain.ensure_valid();
                let _ = scene.world.insert_one(entity, terrain);
            }
            if let Some(mut water) = entity_data.water {
                water.ensure_valid();
                let _ = scene.world.insert_one(entity, water);
            }
            if let Some(camera) = entity_data.camera {
                let _ = scene.world.insert_one(entity, camera);
            }
            if let Some(lua_script) = entity_data.lua_script {
                let _ = scene.world.insert_one(entity, lua_script);
            }
            if !entity_data.extra_scripts.is_empty() {
                let _ = scene.world.insert_one(
                    entity,
                    ExtraLuaScripts {
                        scripts: entity_data.extra_scripts.clone(),
                    },
                );
            }
            if let Some(rigid_body) = entity_data.rigid_body {
                let _ = scene.world.insert_one(entity, rigid_body);
            }
            if let Some(collider) = entity_data.collider {
                let _ = scene.world.insert_one(entity, collider);
            }
            if let Some(particle_emitter) = entity_data.particle_emitter {
                let _ = scene.world.insert_one(entity, particle_emitter);
            }
            if let Some(light) = entity_data.light {
                let _ = scene.world.insert_one(entity, light);
            }
            if let Some(canvas) = entity_data.canvas {
                let _ = scene.world.insert_one(entity, canvas);
            }
            if let Some(rect) = entity_data.rect_transform {
                let _ = scene.world.insert_one(entity, rect);
            }
            if let Some(image) = entity_data.ui_image {
                let _ = scene.world.insert_one(entity, image);
            }
            if let Some(text) = entity_data.ui_text {
                let _ = scene.world.insert_one(entity, text);
            }
            if let Some(button) = entity_data.ui_button {
                let _ = scene.world.insert_one(entity, button);
            }
            if let Some(slider) = entity_data.ui_slider {
                let _ = scene.world.insert_one(entity, slider);
            }
            if let Some(toggle) = entity_data.ui_toggle {
                let _ = scene.world.insert_one(entity, toggle);
            }
            if let Some(layout) = entity_data.ui_layout_group {
                let _ = scene.world.insert_one(entity, layout);
            }
            if let Some(element) = entity_data.ui_layout_element {
                let _ = scene.world.insert_one(entity, element);
            }
            if let Some(interaction) = entity_data.ui_interaction {
                let _ = scene.world.insert_one(entity, interaction);
            }
            if let Some(volume) = entity_data.post_process_volume {
                let _ = scene.world.insert_one(entity, volume);
            }
        }

        scene.update_world_transforms();
        Ok(scene)
    }

    pub fn save_to_file(&self, path: impl AsRef<Path>) -> Result<(), SceneError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, self.to_ron_pretty()?)?;
        Ok(())
    }

    pub fn load_from_file(path: impl AsRef<Path>) -> Result<Self, SceneError> {
        let source = fs::read_to_string(path)?;
        Self::from_ron_str(&source)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::{BodyType, ColliderShape};

    #[test]
    fn scenes_with_retired_terrain_payloads_still_open() {
        let mut scene = Scene::empty();
        scene.create_entity("Legacy Terrain Entity", Transform::default());
        let source = scene.to_ron_pretty().expect("serialize scene");
        let broken = source.replacen(
            "name: \"Legacy Terrain Entity\",",
            "name: \"Legacy Terrain Entity\", terrain: Some(\"retired heightfield\"),",
            1,
        );
        assert_ne!(broken, source);
        assert!(Scene::from_ron_str(&source).is_ok());
        assert!(Scene::from_ron_str(&broken).is_ok());
        let loaded = Scene::from_ron_str(&broken).expect("compatibility load");
        assert!(loaded.find_by_name("Legacy Terrain Entity").is_some());
    }

    #[test]
    fn legacy_terrain_payloads_can_be_stripped_before_parsing() {
        let source = "(
            entities: [(
                id: EntityId(7),
                name: \"Old Heightfield\",
                terrain: Some(RetiredTerrain(
                    heightmap: [1, 2, 3, 4],
                    settings: (size: 64, nested: [Some(1), None]),
                )),
                camera: None,
            )],
        )";
        let stripped = strip_terrain_fields(source);
        assert!(!stripped.contains("RetiredTerrain"));
        assert!(stripped.contains("name: \"Old Heightfield\""));
        assert!(stripped.contains("camera: None"));
    }

    fn assert_matrix_close(actual: Mat4, expected: [[f32; 4]; 4]) {
        let actual = actual.to_cols_array_2d();
        for column in 0..4 {
            for row in 0..4 {
                let difference = (actual[column][row] - expected[column][row]).abs();
                assert!(
                    difference < 1.0e-5,
                    "matrix element [{column}][{row}] differs: {} vs {}",
                    actual[column][row],
                    expected[column][row]
                );
            }
        }
    }

    #[test]
    fn blank_scene_starts_with_only_a_main_camera() {
        let scene = Scene::blank_scene();
        assert_eq!(scene.entity_count(), 1);
        assert!(scene.find_by_name("Hero Cube").is_none());
        assert_eq!(scene.world().query::<&LuaScript>().iter().count(), 0);
        assert_eq!(scene.world().query::<&CameraComponent>().iter().count(), 1);
        assert_eq!(scene.world().query::<&LightComponent>().iter().count(), 0);
        let camera = scene.main_camera_id().expect("blank scene has a camera");
        assert!(scene.camera_is_main(camera));

        let ron = scene.to_ron_pretty().expect("serialize blank scene");
        let loaded = Scene::from_ron_str(&ron).expect("parse blank scene");
        assert_eq!(loaded.entity_count(), 1);
        assert!(loaded.main_camera_id().is_some());
        assert_eq!(loaded.to_ron_pretty().expect("serialize loaded"), ron);
    }

    #[test]
    fn set_main_camera_switches_the_active_camera() {
        let mut scene = Scene::minimal_scene();
        let original = scene.main_camera_id().expect("starter main camera");
        let alternative = scene.create_entity(
            "Alternative Camera",
            Transform::looking_at(Vec3::new(8.0, 3.0, 8.0), Vec3::ZERO),
        );
        scene.insert_component(alternative, CameraComponent::default());
        assert!(scene.set_camera_main(alternative, true));
        assert_eq!(scene.main_camera_id(), Some(alternative));
        assert!(scene.camera_is_main(alternative));
        assert!(!scene.camera_is_main(original));
        assert!(!scene.set_main_camera(scene.find_by_name("Hero Cube").unwrap()));

        assert!(scene.set_main_camera(original));
        assert_eq!(scene.main_camera_id(), Some(original));
        assert!(!scene.camera_is_main(alternative));
        assert!(scene.set_camera_main(original, false));
        assert!(!scene.camera_is_main(original));
        // With no explicit main flag the lowest active camera remains usable.
        assert!(scene.main_camera_id().is_some());
    }

    #[test]
    fn default_scene_file_matches_the_built_in_scene() {
        let built_in = Scene::default_scene();
        // Tests run with the crate root as the working directory.
        let scene_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join(DEFAULT_SCENE_PATH);
        let on_disk = Scene::load_from_file(&scene_path).expect("load default scene file");
        assert_eq!(
            built_in.to_ron_pretty().expect("serialize built-in scene"),
            on_disk.to_ron_pretty().expect("serialize scene from disk"),
            "{DEFAULT_SCENE_PATH} must stay in sync with Scene::default_scene()"
        );
    }

    #[test]
    fn legacy_scene_files_load_without_physics_or_texture_fields() {
        let legacy = r#"(
    entities: [
        (
            id: 7,
            name: "Legacy Cube",
            transform: Some((
                position: (1.0, 2.0, 3.0),
                rotation_euler_deg: (0.0, 0.0, 0.0),
                scale: (1.0, 1.0, 1.0),
            )),
            mesh_renderer: Some((
                primitive: Cube,
                color: (0.5, 0.5, 0.5, 1.0),
                visible: true,
            )),
            lua_script: Some((
                script_path: "assets/scripts/hero_controller.lua",
                enabled: true,
            )),
        ),
    ],
)"#;

        let scene = Scene::from_ron_str(legacy).expect("legacy scenes must keep loading");
        let entity = scene.find_by_id(EntityId(7)).expect("legacy entity");
        assert!(scene.world().get::<&RigidBody>(entity).is_err());
        assert!(scene.world().get::<&Collider>(entity).is_err());

        let mesh = scene
            .world()
            .get::<&MeshRenderer>(entity)
            .map(|value| (*value).clone())
            .expect("mesh");
        assert_eq!(mesh.texture_path, None);
        assert_eq!(mesh.uv_rect, [0.0, 0.0, 1.0, 1.0]);
        assert!(!mesh.unlit);
        assert_eq!(mesh.mesh_path, None);
        assert_eq!(mesh.normal_map_path, None);
        assert!((mesh.normal_strength - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn ron_round_trip_preserves_mesh_paths() {
        let mut scene = Scene::minimal_scene();
        let hero = scene.find_by_name("Hero Cube").expect("hero");
        let entity = scene.find_by_id(hero).expect("hero entity");
        let mut mesh = scene
            .world()
            .get::<&MeshRenderer>(entity)
            .map(|value| (*value).clone())
            .expect("mesh");
        mesh.mesh_path = Some("assets/models/spaceship.obj".to_owned());
        mesh.normal_map_path = Some("assets/textures/crate_box_normal.png".to_owned());
        mesh.normal_strength = 1.75;
        mesh.material_path = Some("assets/materials/brushed_gold.nutmat".to_owned());
        scene.insert_component(hero, mesh);

        let ron = scene.to_ron_pretty().expect("serialize");
        assert!(ron.contains("assets/models/spaceship.obj"));
        assert!(ron.contains("assets/textures/crate_box_normal.png"));
        assert!(ron.contains("assets/materials/brushed_gold.nutmat"));
        let loaded = Scene::from_ron_str(&ron).expect("parse");
        let entity = loaded.find_by_id(hero).expect("hero entity");
        let mesh = loaded.world().get::<&MeshRenderer>(entity).expect("mesh");
        assert_eq!(
            mesh.mesh_path.as_deref(),
            Some("assets/models/spaceship.obj")
        );
        assert_eq!(
            mesh.normal_map_path.as_deref(),
            Some("assets/textures/crate_box_normal.png")
        );
        assert_eq!(
            mesh.material_path.as_deref(),
            Some("assets/materials/brushed_gold.nutmat")
        );
        assert!((mesh.normal_strength - 1.75).abs() < 1.0e-6);
    }

    #[test]
    fn legacy_render_settings_load_into_environment() {
        let scene = Scene::from_ron_str(
            r#"(
                entities: [],
                render_settings: (
                    shadows: false,
                    shadow_distance: 12.5,
                    exposure: 1.8
                )
            )"#,
        )
        .expect("legacy scene settings");
        assert!(!scene.environment.shadows_enabled);
        assert_eq!(scene.environment.shadow_distance, 12.5);
        assert_eq!(scene.environment.exposure, 1.8);
        assert_eq!(scene.environment.shadow_resolution, 2048);
    }

    #[test]
    fn environment_round_trip_with_the_scene() {
        let mut scene = Scene::minimal_scene();
        scene.environment = crate::EnvironmentSettings {
            shadows_enabled: false,
            shadow_distance: 12.5,
            exposure: 1.8,
            ..crate::EnvironmentSettings::default()
        };
        let ron = scene.to_ron_pretty().expect("serialize");
        assert!(ron.contains("environment"));
        let loaded = Scene::from_ron_str(&ron).expect("parse");
        assert_eq!(loaded.environment, scene.environment);
    }

    #[test]
    fn tags_and_layers_round_trip() {
        let mut scene = Scene::minimal_scene();
        let hero = scene.find_by_name("Hero Cube").expect("hero");
        assert!(scene.set_tag(hero, "Player"));
        assert!(scene.set_layer(hero, "Enemy"));
        assert!(scene.add_tag("Boss"));
        assert!(scene.add_layer("FX"));
        let ron = scene.to_ron_pretty().expect("serialize");
        assert!(ron.contains("game_object: Some"));
        assert!(ron.contains("Boss"));
        assert!(ron.contains("FX"));
        let loaded = Scene::from_ron_str(&ron).expect("parse");
        assert!(loaded.compare_tag(hero, "Player"));
        assert!(loaded.compare_layer(hero, "Enemy"));
        assert!(loaded.tags.iter().any(|tag| tag == "Boss"));
        assert!(loaded.layers.iter().any(|layer| layer == "FX"));
    }

    #[test]
    fn lua_script_public_variables_round_trip() {
        let mut scene = Scene::minimal_scene();
        let hero = scene.find_by_name("Hero Cube").expect("hero");
        let target = scene.find_by_name("Main Camera").expect("camera");
        let mut scripts = vec![LuaScript {
            script_path: "assets/scripts/test.lua".to_owned(),
            enabled: true,
            ..Default::default()
        }];
        scripts[0]
            .variables
            .insert("speed".to_owned(), LuaScriptValue::Number(4.5));
        scripts[0]
            .variables
            .insert("count".to_owned(), LuaScriptValue::Integer(7));
        scripts[0].variables.insert(
            "label".to_owned(),
            LuaScriptValue::String("Player".to_owned()),
        );
        scripts[0]
            .variables
            .insert("active".to_owned(), LuaScriptValue::Bool(true));
        scripts[0].variables.insert(
            "target".to_owned(),
            LuaScriptValue::GameObject(Some(target)),
        );
        scripts[0].variables.insert(
            "body".to_owned(),
            LuaScriptValue::Component {
                entity: Some(hero),
                component: "Rigidbody".to_owned(),
            },
        );
        scene.set_entity_scripts(hero, scripts);

        let ron = scene.to_ron_pretty().expect("serialize");
        assert!(ron.contains("variables:"));
        let loaded = Scene::from_ron_str(&ron).expect("parse");
        let scripts = loaded.scripts_of(hero);
        assert_eq!(scripts.len(), 1);
        assert_eq!(scripts[0].variables.len(), 6);
        assert_eq!(
            scripts[0].variables.get("speed"),
            Some(&LuaScriptValue::Number(4.5))
        );
        assert_eq!(
            scripts[0].variables.get("target"),
            Some(&LuaScriptValue::GameObject(Some(target)))
        );
        assert_eq!(
            scripts[0].variables.get("body"),
            Some(&LuaScriptValue::Component {
                entity: Some(hero),
                component: "Rigidbody".to_owned()
            })
        );
    }

    #[test]
    fn post_process_volume_round_trips_with_the_scene() {
        let mut scene = Scene::minimal_scene();
        let id = scene.create_entity(
            "Post FX",
            Transform::from_translation(Vec3::new(1.0, 2.0, 3.0)),
        );
        let mut volume = crate::PostProcessVolume::local();
        volume.settings.bloom.enabled = true;
        volume.settings.bloom.intensity = 2.0;
        scene.insert_component(id, volume);
        let ron = scene.to_ron_pretty().expect("serialize");
        assert!(ron.contains("post_process_volume"));
        let loaded = Scene::from_ron_str(&ron).expect("parse");
        let entity = loaded.find_by_id(id).expect("post volume entity");
        let loaded_volume = loaded
            .world()
            .get::<&crate::PostProcessVolume>(entity)
            .expect("post volume");
        assert_eq!(*loaded_volume, volume);
    }

    #[test]
    fn sprite_quads_default_to_unlit() {
        let sprite = MeshRenderer::new(PrimitiveKind::SpriteQuad, [1.0; 4]);
        assert!(sprite.unlit, "2D sprites must ignore scene lighting");

        let cube = MeshRenderer::new(PrimitiveKind::Cube, [1.0; 4]);
        assert!(!cube.unlit);
        let plane = MeshRenderer::new(PrimitiveKind::Plane, [1.0; 4]);
        assert!(!plane.unlit);
    }

    #[test]
    fn default_scene_wires_phase5_physics_and_textures() {
        let scene = Scene::default_scene();
        let ground = scene.find_by_name("Ground Plane").expect("ground");
        let hero = scene.find_by_name("Hero Cube").expect("hero");
        let badge = scene.find_by_name("Child Badge Sprite").expect("badge");

        let ground_entity = scene.find_by_id(ground).expect("ground entity");
        let ground_body = scene
            .world()
            .get::<&RigidBody>(ground_entity)
            .map(|value| *value)
            .expect("ground rigid body");
        assert_eq!(ground_body.body_type, BodyType::Static);
        let ground_collider = scene
            .world()
            .get::<&Collider>(ground_entity)
            .map(|value| *value)
            .expect("ground collider");
        assert_eq!(
            ground_collider.shape,
            ColliderShape::box_with(Vec3::new(0.5, 0.05, 0.5)),
            "the ground collider must match the plane surface"
        );
        let ground_mesh = scene
            .world()
            .get::<&MeshRenderer>(ground_entity)
            .map(|value| (*value).clone())
            .expect("ground mesh");
        assert_eq!(
            ground_mesh.texture_path.as_deref(),
            Some("assets/textures/checker.png")
        );
        assert_eq!(ground_mesh.uv_rect, [0.0, 0.0, 8.0, 8.0]);

        let hero_entity = scene.find_by_id(hero).expect("hero entity");
        let hero_body = scene
            .world()
            .get::<&RigidBody>(hero_entity)
            .map(|value| *value)
            .expect("hero rigid body");
        assert!(
            hero_body.body_type != BodyType::Static,
            "the hero must participate in collisions"
        );
        assert!(scene
            .world()
            .get::<&Collider>(hero_entity)
            .map(|value| value.shape)
            .is_ok());
        let hero_mesh = scene
            .world()
            .get::<&MeshRenderer>(hero_entity)
            .map(|value| (*value).clone())
            .expect("hero mesh");
        assert_eq!(
            hero_mesh.texture_path.as_deref(),
            Some("assets/textures/crate_box.png")
        );
        assert!(!hero_mesh.unlit);

        let badge_entity = scene.find_by_id(badge).expect("badge entity");
        let badge_mesh = scene
            .world()
            .get::<&MeshRenderer>(badge_entity)
            .map(|value| (*value).clone())
            .expect("badge mesh");
        assert_eq!(
            badge_mesh.texture_path.as_deref(),
            Some("assets/textures/badge_star.png")
        );
        assert!(
            badge_mesh.unlit,
            "the badge sprite must keep its alpha cutout"
        );
    }

    #[test]
    fn all_starter_scenes_include_an_active_directional_light() {
        for scene in [Scene::minimal_scene(), Scene::default_scene()] {
            let light = scene
                .find_by_name("Directional Light")
                .expect("every starter scene needs a directional light");
            let entity = scene.find_by_id(light).expect("light entity");
            let component = scene
                .world()
                .get::<&LightComponent>(entity)
                .map(|value| *value)
                .expect("light component");
            assert!(component.enabled);
            assert_eq!(component.kind, crate::light::LightKind::Directional);
            let transform = scene
                .world()
                .get::<&Transform>(entity)
                .map(|value| *value)
                .expect("light transform");
            assert_eq!(transform.position, Vec3::new(2.0, 6.0, 4.0));
            assert_eq!(transform.rotation_euler_deg, Vec3::new(-45.0, -35.0, 0.0));

            let lights = scene.collect_active_lights();
            assert!(lights.iter().any(|resolved| {
                resolved.entity_id == light && resolved.kind == crate::light::LightKind::Directional
            }));
        }
    }

    #[test]
    fn default_scene_has_hierarchy_and_camera() {
        let scene = Scene::default_scene();
        assert_eq!(scene.entity_count(), 5);
        assert_eq!(
            scene.entity_names(),
            vec![
                "Child Badge Sprite".to_owned(),
                "Directional Light".to_owned(),
                "Ground Plane".to_owned(),
                "Hero Cube".to_owned(),
                "Main Camera".to_owned(),
            ]
        );
        assert!(scene.find_by_name("Directional Light").is_some());

        let hero = scene.find_by_name("Hero Cube").expect("hero exists");
        let badge = scene
            .find_by_name("Child Badge Sprite")
            .expect("badge exists");
        assert_eq!(scene.parent_of(badge), Some(hero));
        assert_eq!(scene.children_of(hero), vec![badge]);

        let badge_entity = scene.find_by_id(badge).expect("badge entity");
        let world = scene
            .world()
            .get::<&WorldTransform>(badge_entity)
            .expect("world transform");
        assert!((world.0.w_axis.truncate() - Vec3::new(0.0, 1.7, 0.0)).length() < 1.0e-5);
    }

    #[test]
    fn multiple_scripts_per_entity_round_trip() {
        let mut scene = Scene::minimal_scene();
        let hero = scene.find_by_name("Hero Cube").expect("hero");
        let scripts = vec![
            LuaScript {
                script_path: "assets/scripts/hero_controller.lua".to_owned(),
                enabled: true,
                ..Default::default()
            },
            LuaScript {
                script_path: "assets/scripts/badge_spinner.lua".to_owned(),
                enabled: false,
                ..Default::default()
            },
        ];
        assert!(scene.set_entity_scripts(hero, scripts.clone()));
        assert_eq!(scene.scripts_of(hero), scripts);

        let ron = scene.to_ron_pretty().expect("serialize");
        assert!(ron.contains("assets/scripts/badge_spinner.lua"));
        let loaded = Scene::from_ron_str(&ron).expect("parse");
        assert_eq!(loaded.scripts_of(hero), scripts);
    }

    #[test]
    fn transform_forward_and_up_follow_the_rotation() {
        let looking = Transform::looking_at(Vec3::new(0.0, 1.0, 5.0), Vec3::new(0.0, 1.0, 0.0));
        assert!((looking.forward() - Vec3::NEG_Z).length() < 1.0e-5);
        assert!((looking.up() - Vec3::Y).length() < 1.0e-5);

        let turned = Transform {
            rotation_euler_deg: Vec3::new(0.0, 90.0, 0.0),
            ..Transform::default()
        };
        assert!((turned.forward() - Vec3::NEG_X).length() < 1.0e-5);
    }

    #[test]
    fn camera_yaw_pitch_uses_independent_yxz_composition() {
        let yaw = 37.0_f32.to_radians();
        let pitch = 20.0_f32.to_radians();
        let mut transform = Transform::default();
        transform.set_yaw_pitch_deg(37.0, 20.0);

        let expected = Vec3::new(
            -yaw.sin() * pitch.cos(),
            pitch.sin(),
            -yaw.cos() * pitch.cos(),
        );
        assert!(
            (transform.forward() - expected).length() < 1.0e-5,
            "forward={:?} expected={expected:?}",
            transform.forward()
        );
        let (read_yaw, read_pitch) = transform.yaw_pitch_deg();
        assert!((read_yaw - 37.0).abs() < 1.0e-4);
        assert!((read_pitch - 20.0).abs() < 1.0e-4);
    }

    #[test]
    fn resolve_main_camera_frames_the_hero_cube() {
        let scene = Scene::default_scene();
        let camera = scene.resolve_main_camera();

        let main = scene.find_by_name("Main Camera").expect("main camera");
        let entity = scene.find_by_id(main).expect("camera entity");
        let world = scene
            .world()
            .get::<&WorldTransform>(entity)
            .expect("camera world transform");
        assert!((camera.position - world.0.w_axis.truncate()).length() < 1.0e-5);
        assert!(camera.projection.is_perspective());

        let hero = scene.find_by_name("Hero Cube").expect("hero");
        let hero_entity = scene.find_by_id(hero).expect("hero entity");
        let hero_world = scene
            .world()
            .get::<&WorldTransform>(hero_entity)
            .expect("hero world transform");
        let hero_position = hero_world.0.w_axis.truncate();

        // The hero sits in front of the camera, near the centre of the frame.
        let clip = camera.view_proj(16.0 / 9.0) * hero_position.extend(1.0);
        assert!(clip.w > 0.0, "the hero must be in front of the camera");
        let ndc = clip.truncate() / clip.w;
        assert!(ndc.x.abs() < 0.35, "hero ndc.x was {}", ndc.x);
        assert!(ndc.y.abs() < 0.35, "hero ndc.y was {}", ndc.y);

        let to_hero = (hero_position - camera.position).normalize();
        assert!(
            camera.forward().dot(to_hero) > 0.95,
            "the resolved camera must look towards the hero"
        );
    }

    #[test]
    fn resolve_main_camera_prefers_the_main_flag_then_the_first_camera() {
        let mut scene = Scene::empty();
        let first = scene.create_entity(
            "First Camera",
            Transform::looking_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO),
        );
        scene.insert_component(
            first,
            CameraComponent {
                projection: ProjectionMode::default(),
                is_main: false,
            },
        );
        let second = scene.create_entity(
            "Second Camera",
            Transform::looking_at(Vec3::new(4.0, 0.0, 0.0), Vec3::ZERO),
        );
        let orthographic = ProjectionMode::Orthographic {
            size: 7.0,
            near: 0.1,
            far: 100.0,
        };
        scene.insert_component(
            second,
            CameraComponent {
                projection: orthographic,
                is_main: false,
            },
        );
        scene.update_world_transforms();

        // Without a main flag the lowest stable id wins.
        let camera = scene.resolve_main_camera();
        assert!((camera.position - Vec3::new(0.0, 0.0, 4.0)).length() < 1.0e-5);
        assert!(camera.projection.is_perspective());

        // Marking the second camera main switches the resolved projection.
        scene.insert_component(
            second,
            CameraComponent {
                projection: orthographic,
                is_main: true,
            },
        );
        let camera = scene.resolve_main_camera();
        assert!((camera.position - Vec3::new(4.0, 0.0, 0.0)).length() < 1.0e-5);
        assert!(!camera.projection.is_perspective());
    }

    #[test]
    fn resolve_main_camera_without_cameras_returns_the_default_camera() {
        let camera = Scene::empty().resolve_main_camera();
        let default = Camera::default();
        assert!((camera.position - default.position).length() < 1.0e-6);
        assert!((camera.target - default.target).length() < 1.0e-6);
        assert_eq!(camera.projection, default.projection);
    }

    #[test]
    fn default_scene_attaches_phase3_scripts() {
        let scene = Scene::default_scene();
        let hero = scene.find_by_name("Hero Cube").expect("hero exists");
        let badge = scene
            .find_by_name("Child Badge Sprite")
            .expect("badge exists");

        let hero_entity = scene.find_by_id(hero).expect("hero entity");
        let hero_script = scene
            .world()
            .get::<&LuaScript>(hero_entity)
            .expect("hero script");
        assert_eq!(
            hero_script.script_path,
            "assets/scripts/hero_controller.lua"
        );
        assert!(hero_script.enabled);

        let badge_entity = scene.find_by_id(badge).expect("badge entity");
        let badge_script = scene
            .world()
            .get::<&LuaScript>(badge_entity)
            .expect("badge script");
        assert_eq!(badge_script.script_path, "assets/scripts/badge_spinner.lua");
        assert!(badge_script.enabled);
    }

    #[test]
    fn snapshot_restores_scene_without_touching_disk() {
        let mut scene = Scene::default_scene();
        let hero = scene.find_by_name("Hero Cube").expect("hero exists");
        let badge = scene
            .find_by_name("Child Badge Sprite")
            .expect("badge exists");
        let changed_transform = Transform {
            position: Vec3::new(4.0, 2.5, -1.0),
            rotation_euler_deg: Vec3::new(10.0, 20.0, 30.0),
            scale: Vec3::new(1.5, 1.5, 1.5),
        };
        scene.insert_component(hero, changed_transform);

        let snapshot = scene.snapshot();
        assert!(scene.delete_entity(hero));
        assert!(scene.find_by_id(hero).is_none());
        assert!(scene.find_by_id(badge).is_none());

        let restored = Scene::from_snapshot(snapshot);
        assert_eq!(restored.entity_count(), 5);
        let restored_hero = restored.find_by_id(hero).expect("restored hero");
        assert_eq!(
            *restored
                .world()
                .get::<&Transform>(restored_hero)
                .expect("hero transform"),
            changed_transform
        );
        assert_eq!(restored.parent_of(badge), Some(hero));
        assert!(restored.find_by_name("Hero Cube").is_some());
    }

    #[test]
    fn transform_matrix_applies_translation() {
        let transform = Transform::from_translation(Vec3::new(1.0, 2.0, 3.0));
        let point = transform.local_matrix().transform_point3(Vec3::ZERO);
        assert_eq!(point, Vec3::new(1.0, 2.0, 3.0));
    }

    #[test]
    fn parent_rotation_scale_and_translation_propagate_exactly() {
        let mut scene = Scene::empty();
        let parent = scene.create_entity(
            "Parent",
            Transform {
                position: Vec3::new(10.0, 0.0, 0.0),
                rotation_euler_deg: Vec3::new(0.0, 90.0, 0.0),
                scale: Vec3::splat(2.0),
            },
        );
        let child = scene.create_entity(
            "Child",
            Transform::from_translation(Vec3::new(1.0, 0.0, 0.0)),
        );
        assert!(scene.set_parent(child, Some(parent)));

        scene.update_world_transforms();

        let child_entity = scene.find_by_id(child).expect("child exists");
        let world = scene
            .world()
            .get::<&WorldTransform>(child_entity)
            .expect("world transform");

        // Parent: T(10,0,0) * R_y(90deg) * S(2). Child offset (1,0,0)
        // becomes parent-space (2,0,0), rotates to (0,0,-2), then translates.
        assert_matrix_close(
            world.0,
            [
                [0.0, 0.0, -2.0, 0.0],
                [0.0, 2.0, 0.0, 0.0],
                [2.0, 0.0, 0.0, 0.0],
                [10.0, 0.0, -2.0, 1.0],
            ],
        );
    }

    #[test]
    fn hierarchy_guards_cycles_and_missing_parents() {
        let mut scene = Scene::empty();
        let a = scene.create_entity("A", Transform::default());
        let b = scene.create_entity("B", Transform::default());

        assert!(scene.set_parent(a, Some(b)));
        assert!(!scene.set_parent(b, Some(a)));

        let orphan = scene.create_entity("Orphan", Transform::default());
        let orphan_entity = scene.find_by_id(orphan).expect("orphan exists");
        scene
            .world
            .insert_one(orphan_entity, Parent(EntityId(999)))
            .expect("insert missing parent link");

        scene.update_world_transforms();
        for id in scene.entity_ids() {
            let entity = scene.find_by_id(id).expect("entity exists");
            assert!(scene
                .world()
                .get::<&WorldTransform>(entity)
                .expect("world transform")
                .0
                .is_finite());
        }
    }

    #[test]
    fn world_transform_update_survives_a_malformed_cycle() {
        let mut scene = Scene::empty();
        let a = scene.create_entity("A", Transform::from_translation(Vec3::new(1.0, 0.0, 0.0)));
        let b = scene.create_entity("B", Transform::from_translation(Vec3::new(2.0, 0.0, 0.0)));

        // Bypass set_parent's guard to model a hand-edited/corrupt file.
        let a_entity = scene.find_by_id(a).expect("a exists");
        let b_entity = scene.find_by_id(b).expect("b exists");
        scene
            .world
            .insert_one(a_entity, Parent(b))
            .expect("insert a parent");
        scene
            .world
            .insert_one(b_entity, Parent(a))
            .expect("insert b parent");

        scene.update_world_transforms();

        for id in [a, b] {
            let entity = scene.find_by_id(id).expect("entity exists");
            let world = scene
                .world()
                .get::<&WorldTransform>(entity)
                .expect("world transform");
            assert!(world.0.is_finite());
        }
    }

    #[test]
    fn ron_round_trip_preserves_ids_hierarchy_and_components() {
        let mut scene = Scene::default_scene();
        let hero = scene.find_by_name("Hero Cube").expect("hero exists");
        scene.insert_component(
            hero,
            LuaScript {
                script_path: "scripts/spin.lua".to_owned(),
                enabled: false,
                ..Default::default()
            },
        );
        scene.update_world_transforms();

        let source = scene.to_ron_pretty().expect("serialize scene");
        assert!(source.contains("Child Badge Sprite"));
        let loaded = Scene::from_ron_str(&source).expect("deserialize scene");

        assert_eq!(loaded.entity_count(), scene.entity_count());
        assert_eq!(loaded.entity_ids(), scene.entity_ids());

        for id in scene.entity_ids() {
            let original_entity = scene.find_by_id(id).expect("original entity");
            let loaded_entity = loaded.find_by_id(id).expect("loaded entity");

            assert_eq!(
                scene.world().get::<&Name>(original_entity).expect("name").0,
                loaded.world().get::<&Name>(loaded_entity).expect("name").0
            );
            assert_eq!(scene.parent_of(id), loaded.parent_of(id));

            let original_transform = *scene
                .world()
                .get::<&Transform>(original_entity)
                .expect("transform");
            let loaded_transform = *loaded
                .world()
                .get::<&Transform>(loaded_entity)
                .expect("transform");
            assert_eq!(original_transform, loaded_transform);

            let original_mesh = scene
                .world()
                .get::<&MeshRenderer>(original_entity)
                .ok()
                .map(|value| (*value).clone());
            let loaded_mesh = loaded
                .world()
                .get::<&MeshRenderer>(loaded_entity)
                .ok()
                .map(|value| (*value).clone());
            assert_eq!(original_mesh, loaded_mesh);

            let original_camera = scene
                .world()
                .get::<&CameraComponent>(original_entity)
                .ok()
                .map(|value| *value);
            let loaded_camera = loaded
                .world()
                .get::<&CameraComponent>(loaded_entity)
                .ok()
                .map(|value| *value);
            assert_eq!(original_camera, loaded_camera);

            let original_script = scene
                .world()
                .get::<&LuaScript>(original_entity)
                .ok()
                .map(|value| (*value).clone());
            let loaded_script = loaded
                .world()
                .get::<&LuaScript>(loaded_entity)
                .ok()
                .map(|value| (*value).clone());
            assert_eq!(original_script, loaded_script);
        }
    }

    #[test]
    fn duplicated_subtrees_keep_tags_and_layers() {
        let mut scene = Scene::minimal_scene();
        let hero = scene.find_by_name("Hero Cube").expect("hero");
        scene.set_tag(hero, "Player");
        scene.set_layer(hero, "Enemy");

        let duplicate = scene.duplicate_entity(hero).expect("duplicate");
        assert_ne!(duplicate, hero);
        assert!(scene.compare_tag(duplicate, "Player"));
        assert!(scene.compare_layer(duplicate, "Enemy"));
    }

    #[test]
    fn duplicate_deep_copies_subtree_with_new_ids() {
        let mut scene = Scene::default_scene();
        let hero = scene.find_by_name("Hero Cube").expect("hero exists");
        let duplicate = scene.duplicate_entity(hero).expect("duplicate");

        assert_ne!(hero, duplicate);
        assert_eq!(scene.children_of(duplicate).len(), 1);
        let duplicate_child = scene.children_of(duplicate)[0];
        assert_ne!(duplicate_child, hero);
        assert_eq!(scene.parent_of(duplicate_child), Some(duplicate));
        assert_eq!(scene.entity_count(), 7);
    }

    #[test]
    fn subtree_snapshots_can_be_pasted_under_another_parent() {
        let mut scene = Scene::default_scene();
        let hero = scene.find_by_name("Hero Cube").expect("hero exists");
        let ground = scene.find_by_name("Ground Plane").expect("ground exists");

        let snapshot = scene.subtree_snapshot(hero).expect("snapshot");
        assert_eq!(snapshot.entities.len(), 2);
        assert!(
            snapshot
                .entities
                .iter()
                .find(|entity| entity.id == hero)
                .expect("root")
                .parent
                .is_none(),
            "the snapshot root must be standalone"
        );

        // Paste the copied subtree as a child of the ground plane.
        let pasted = scene
            .insert_subtree(snapshot.clone(), Some(ground), None)
            .expect("paste");
        assert_ne!(pasted, hero);
        assert_eq!(scene.parent_of(pasted), Some(ground));
        assert_eq!(scene.children_of(pasted).len(), 1);
        assert_eq!(scene.name_of(pasted).as_deref(), Some("Hero Cube"));
        // The copied child is reparented to the pasted root, not the original.
        let child = scene.children_of(pasted)[0];
        assert_eq!(scene.parent_of(child), Some(pasted));
        assert_ne!(child, snapshot.entities[1].id);

        // The same clipboard can be pasted repeatedly at the root.
        let second = scene
            .insert_subtree(snapshot, None, Some(" Copy"))
            .expect("paste again");
        assert_eq!(scene.name_of(second).as_deref(), Some("Hero Cube Copy"));
        assert_eq!(scene.parent_of(second), None);
    }

    #[test]
    fn look_at_faces_a_world_position() {
        let mut scene = Scene::empty();
        let looker = scene.create_entity("Looker", Transform::default());
        assert!(scene.look_at(looker, Vec3::new(10.0, 0.0, 0.0)));
        let entity = scene.find_by_id(looker).expect("looker");
        let transform = scene
            .world()
            .get::<&Transform>(entity)
            .map(|value| *value)
            .expect("transform");
        assert!((transform.forward() - Vec3::X).length() < 1.0e-5);
        assert!(!scene.look_at(looker, Vec3::ZERO));
    }

    #[test]
    fn gameobjects_can_be_disabled_and_children_inherit_state() {
        let mut scene = Scene::empty();
        let parent = scene.create_entity("Parent", Transform::default());
        let child = scene.create_entity("Child", Transform::default());
        assert!(scene.set_parent(child, Some(parent)));
        assert!(scene.is_entity_active(parent));
        assert!(scene.is_entity_active(child));

        assert!(scene.set_entity_enabled(parent, false));
        assert!(!scene.is_entity_active(parent));
        assert!(!scene.is_entity_active(child));
        assert_eq!(scene.entity_enabled(child), Some(true));

        assert!(scene.set_entity_enabled(child, false));
        assert!(scene.set_entity_enabled(parent, true));
        assert!(!scene.is_entity_active(child));

        assert_eq!(scene.set_entity_enabled_recursive(parent, true), 2);
        assert!(scene.is_entity_active(parent));
        assert!(scene.is_entity_active(child));

        assert!(scene.set_entity_enabled(parent, false));
        let ron = scene.to_ron_pretty().expect("serialize");
        assert!(ron.contains("enabled: false"));
        let loaded = Scene::from_ron_str(&ron).expect("parse");
        assert!(!loaded.is_entity_active(parent));
        assert!(!loaded.is_entity_active(child));
    }

    #[test]
    fn character_component_round_trips_through_scene_ron() {
        let mut scene = Scene::empty();
        let id = scene.create_entity("Robot", Transform::default());
        scene.insert_component(
            id,
            crate::CharacterComponent {
                character_path: "assets/characters/robot.nutchar".to_owned(),
                active_animation_index: 2,
                playing: false,
                playback_speed: 1.5,
                ..crate::CharacterComponent::default()
            },
        );
        let ron = scene.to_ron_pretty().expect("serialize");
        assert!(ron.contains("character: Some"));
        let loaded = Scene::from_ron_str(&ron).expect("parse");
        let entity = loaded.find_by_id(id).expect("entity");
        let character = loaded
            .world()
            .get::<&crate::CharacterComponent>(entity)
            .expect("character");
        assert_eq!(character.character_path, "assets/characters/robot.nutchar");
        assert_eq!(character.active_animation_index, 2);
        assert!(!character.playing);
        assert!((character.playback_speed - 1.5).abs() < f32::EPSILON);
    }
}
