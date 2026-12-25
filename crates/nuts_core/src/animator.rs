//! Unity-style animation state machines: serializable `.nutanim` controllers,
//! 1D blend trees, bone-masked layers and smooth crossfading.
//!
//! A controller asset is authored data. [`AnimatorComponent`] stores the
//! per-entity runtime that drives four pieces of state:
//!
//! * parameter values (float / int / bool / trigger),
//! * one [`AnimatorLayerRuntime`] per [`AnimatorLayer`],
//! * the currently active transition, and
//! * the controller revision used to initialize the runtime.
//!
//! [`Scene::step_animators`](crate::Scene::step_animators) advances the state
//! machines during Play Mode and writes the final blended pose into the
//! entity's [`CharacterComponent`] skinning pose. Entities without an
//! `AnimatorComponent` keep using the legacy `CharacterComponent` playback
//! path, so existing scenes and scripts are unchanged.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

use glam::{EulerRot, Quat, Vec3};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::character::{CharacterAsset, CharacterComponent};
use crate::scene::Transform;

fn default_true() -> bool {
    true
}

fn default_one() -> f32 {
    1.0
}

fn default_transition_duration() -> f32 {
    0.2
}

fn default_exit_time() -> f32 {
    0.85
}

fn default_speed() -> f32 {
    1.0
}

/// One authored parameter value.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum AnimatorParamValue {
    Float(f32),
    Int(i32),
    Bool(bool),
    /// Auto-resets to `false` as soon as a transition consumes it.
    Trigger(bool),
}

impl AnimatorParamValue {
    pub fn as_f32(self) -> f32 {
        match self {
            Self::Float(value) => value,
            Self::Int(value) => value as f32,
            Self::Bool(value) => f32::from(u8::from(value)),
            Self::Trigger(value) => f32::from(u8::from(value)),
        }
    }

    pub fn as_i32(self) -> i32 {
        match self {
            Self::Float(value) => value as i32,
            Self::Int(value) => value,
            Self::Bool(value) => i32::from(value),
            Self::Trigger(value) => i32::from(value),
        }
    }

    pub fn as_bool(self) -> bool {
        match self {
            Self::Float(value) => value.abs() > f32::EPSILON,
            Self::Int(value) => value != 0,
            Self::Bool(value) => value,
            Self::Trigger(value) => value,
        }
    }

    /// Short type badge used by the node-graph parameter list.
    pub fn badge(self) -> &'static str {
        match self {
            Self::Float(_) => "F",
            Self::Int(_) => "I",
            Self::Bool(_) => "B",
            Self::Trigger(_) => "T",
        }
    }
}

/// A named controller parameter and its default value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimatorParameter {
    pub name: String,
    pub default_value: AnimatorParamValue,
}

/// Comparison operator for one transition condition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConditionOp {
    Greater,
    Less,
    Equals,
    NotEquals,
    IfTrue,
    IfFalse,
    Trigger,
}

impl ConditionOp {
    pub const ALL: [Self; 7] = [
        Self::Greater,
        Self::Less,
        Self::Equals,
        Self::NotEquals,
        Self::IfTrue,
        Self::IfFalse,
        Self::Trigger,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Greater => "Greater",
            Self::Less => "Less",
            Self::Equals => "Equals",
            Self::NotEquals => "Not Equals",
            Self::IfTrue => "If True",
            Self::IfFalse => "If False",
            Self::Trigger => "Trigger",
        }
    }
}

/// One condition in a transition. All conditions must pass.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimatorCondition {
    pub param_name: String,
    pub op: ConditionOp,
    #[serde(default)]
    pub threshold: f32,
}

/// One motion in a 1D blend tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Blend1DEntry {
    pub threshold: f32,
    pub clip_name: String,
    #[serde(default = "default_speed")]
    pub speed: f32,
}

/// Playback motion for a state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AnimatorMotion {
    Clip {
        clip_name: String,
        #[serde(default = "default_speed")]
        speed: f32,
        #[serde(default = "default_true")]
        looping: bool,
    },
    BlendTree1D {
        param_name: String,
        #[serde(default)]
        entries: Vec<Blend1DEntry>,
        #[serde(default = "default_true")]
        looping: bool,
    },
}

impl AnimatorMotion {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Clip { .. } => "Clip",
            Self::BlendTree1D { .. } => "1D Blend Tree",
        }
    }
}

/// An animation event fired while a state plays.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimationEventMarker {
    pub normalized_time: f32,
    pub event_name: String,
}

/// One node in a controller layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimatorState {
    pub name: String,
    pub motion: AnimatorMotion,
    #[serde(default)]
    pub node_pos: [f32; 2],
    #[serde(default)]
    pub events: Vec<AnimationEventMarker>,
}

impl AnimatorState {
    pub fn clip(name: &str, clip_name: &str, node_pos: [f32; 2]) -> Self {
        Self {
            name: name.to_owned(),
            motion: AnimatorMotion::Clip {
                clip_name: clip_name.to_owned(),
                speed: 1.0,
                looping: true,
            },
            node_pos,
            events: Vec::new(),
        }
    }
}

/// A directed transition between states. `from_state = None` is Any State.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimatorTransition {
    #[serde(default)]
    pub from_state: Option<String>,
    pub to_state: String,
    #[serde(default)]
    pub conditions: Vec<AnimatorCondition>,
    #[serde(default = "default_transition_duration")]
    pub duration: f32,
    #[serde(default)]
    pub has_exit_time: bool,
    #[serde(default = "default_exit_time")]
    pub exit_time: f32,
    #[serde(default)]
    pub can_transition_to_self: bool,
}

/// One animation layer with an optional bone mask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimatorLayer {
    pub name: String,
    #[serde(default = "default_one")]
    pub weight: f32,
    /// `None` blends the whole skeleton; `Some(bone)` applies the layer only
    /// to that bone and every descendant bone in the `.nutchar` hierarchy.
    #[serde(default)]
    pub mask_root_bone: Option<String>,
    pub default_state: String,
    #[serde(default)]
    pub states: Vec<AnimatorState>,
    #[serde(default)]
    pub transitions: Vec<AnimatorTransition>,
    #[serde(default)]
    pub entry_node_pos: [f32; 2],
    #[serde(default)]
    pub any_state_node_pos: [f32; 2],
}

impl AnimatorLayer {
    pub fn new(name: &str, default_state: &str) -> Self {
        Self {
            name: name.to_owned(),
            weight: 1.0,
            mask_root_bone: None,
            default_state: default_state.to_owned(),
            states: Vec::new(),
            transitions: Vec::new(),
            entry_node_pos: [60.0, 60.0],
            any_state_node_pos: [60.0, 190.0],
        }
    }

    pub fn find_state(&self, name: &str) -> Option<&AnimatorState> {
        self.states
            .iter()
            .find(|state| state.name.eq_ignore_ascii_case(name))
    }

    pub fn find_state_mut(&mut self, name: &str) -> Option<&mut AnimatorState> {
        self.states
            .iter_mut()
            .find(|state| state.name.eq_ignore_ascii_case(name))
    }
}

/// A complete serializable `.nutanim` controller.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimatorControllerAsset {
    pub name: String,
    #[serde(default)]
    pub parameters: Vec<AnimatorParameter>,
    #[serde(default)]
    pub layers: Vec<AnimatorLayer>,
}

impl Default for AnimatorControllerAsset {
    fn default() -> Self {
        Self::default_starter("New Animator")
    }
}

impl AnimatorControllerAsset {
    /// A Base Layer with an `Idle` default state and a `speed` float parameter.
    pub fn default_starter(name: &str) -> Self {
        let mut base = AnimatorLayer::new("Base Layer", "Idle");
        base.states
            .push(AnimatorState::clip("Idle", "Idle", [330.0, 110.0]));
        Self {
            name: name.to_owned(),
            parameters: vec![AnimatorParameter {
                name: "speed".to_owned(),
                default_value: AnimatorParamValue::Float(0.0),
            }],
            layers: vec![base],
        }
    }

    pub fn save_to_file(&self, path: &Path) -> Result<(), AnimatorError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let text = ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
            .map_err(|error| AnimatorError::Ron(error.to_string()))?;
        fs::write(path, text)?;
        Ok(())
    }

    pub fn load_from_file(path: &Path) -> Result<Self, AnimatorError> {
        let text = fs::read_to_string(path)?;
        let mut controller: Self =
            ron::from_str(&text).map_err(|error| AnimatorError::Ron(error.to_string()))?;
        controller.ensure_valid();
        Ok(controller)
    }

    /// Clamp authored values and guarantee a usable layer/state set.
    pub fn ensure_valid(&mut self) {
        if self.layers.is_empty() {
            self.layers.push(AnimatorLayer::new("Base Layer", "Idle"));
        }
        for layer in &mut self.layers {
            layer.weight = layer.weight.clamp(0.0, 1.0);
            if layer.states.is_empty() {
                layer
                    .states
                    .push(AnimatorState::clip("Idle", "Idle", [330.0, 110.0]));
            }
            if layer.find_state(&layer.default_state).is_none() {
                layer.default_state = layer.states[0].name.clone();
            }
            for state in &mut layer.states {
                for event in &mut state.events {
                    event.normalized_time = event.normalized_time.clamp(0.0, 1.0);
                }
            }
            for transition in &mut layer.transitions {
                transition.duration = transition.duration.clamp(0.0, 10.0);
                transition.exit_time = transition.exit_time.clamp(0.0, 1.0);
            }
        }
    }

    pub fn layer(&self, index: usize) -> Option<&AnimatorLayer> {
        self.layers.get(index)
    }

    pub fn layer_index(&self, name: &str) -> Option<usize> {
        self.layers
            .iter()
            .position(|layer| layer.name.eq_ignore_ascii_case(name))
    }

    pub fn parameter(&self, name: &str) -> Option<&AnimatorParameter> {
        self.parameters
            .iter()
            .find(|parameter| parameter.name.eq_ignore_ascii_case(name))
    }
}

/// Runtime state for a single layer.
#[derive(Debug, Clone, PartialEq)]
pub struct AnimatorLayerRuntime {
    pub current_state: String,
    pub state_time: f32,
    pub prev_normalized_time: f32,
    pub normalized_time: f32,
    pub active_transition: Option<ActiveTransition>,
}

impl AnimatorLayerRuntime {
    pub fn new(default_state: &str) -> Self {
        Self {
            current_state: default_state.to_owned(),
            state_time: 0.0,
            prev_normalized_time: 0.0,
            normalized_time: 0.0,
            active_transition: None,
        }
    }
}

/// An in-progress crossfade.
#[derive(Debug, Clone, PartialEq)]
pub struct ActiveTransition {
    pub from_state: String,
    pub from_time: f32,
    pub to_state: String,
    pub elapsed: f32,
    pub duration: f32,
}

impl ActiveTransition {
    /// Blend weight of the destination state, `0..=1`.
    pub fn alpha(&self) -> f32 {
        if self.duration <= f32::EPSILON {
            1.0
        } else {
            (self.elapsed / self.duration).clamp(0.0, 1.0)
        }
    }
}

/// Serializable animator component attached to a scene entity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimatorComponent {
    pub controller_path: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_one")]
    pub speed: f32,
    #[serde(skip)]
    pub params: HashMap<String, AnimatorParamValue>,
    #[serde(skip)]
    pub layer_states: Vec<AnimatorLayerRuntime>,
    #[serde(skip)]
    pub loaded_controller_revision: u64,
}

impl Default for AnimatorComponent {
    fn default() -> Self {
        Self {
            controller_path: String::new(),
            enabled: true,
            speed: 1.0,
            params: HashMap::new(),
            layer_states: Vec::new(),
            loaded_controller_revision: 0,
        }
    }
}

impl AnimatorComponent {
    pub fn with_controller(path: &str) -> Self {
        Self {
            controller_path: path.to_owned(),
            ..Self::default()
        }
    }

    pub fn param(&self, name: &str) -> Option<AnimatorParamValue> {
        self.params
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| *value)
    }

    pub fn set_param(&mut self, name: &str, value: AnimatorParamValue) {
        if let Some((key, _)) = self
            .params
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
        {
            let key = key.clone();
            self.params.insert(key, value);
        } else {
            self.params.insert(name.to_owned(), value);
        }
    }

    pub fn set_float(&mut self, name: &str, value: f32) {
        self.set_param(name, AnimatorParamValue::Float(value));
    }

    pub fn set_int(&mut self, name: &str, value: i32) {
        self.set_param(name, AnimatorParamValue::Int(value));
    }

    pub fn set_bool(&mut self, name: &str, value: bool) {
        self.set_param(name, AnimatorParamValue::Bool(value));
    }

    pub fn set_trigger(&mut self, name: &str) {
        self.set_param(name, AnimatorParamValue::Trigger(true));
    }

    pub fn reset_trigger(&mut self, name: &str) {
        self.set_param(name, AnimatorParamValue::Trigger(false));
    }

    pub fn layer_state(&self, layer: usize) -> Option<&AnimatorLayerRuntime> {
        self.layer_states.get(layer)
    }

    pub fn layer_state_mut(&mut self, layer: usize) -> Option<&mut AnimatorLayerRuntime> {
        self.layer_states.get_mut(layer)
    }

    /// Immediate jump to a state, clearing any active crossfade.
    pub fn play(&mut self, controller: &AnimatorControllerAsset, state: &str, layer: usize) {
        let Some(authored) = controller.layer(layer) else {
            return;
        };
        if authored.find_state(state).is_none() {
            return;
        }
        if self.layer_states.len() <= layer {
            self.sync_runtime(controller, 0, true);
        }
        if let Some(runtime) = self.layer_states.get_mut(layer) {
            runtime.current_state = state.to_owned();
            runtime.state_time = 0.0;
            runtime.prev_normalized_time = 0.0;
            runtime.normalized_time = 0.0;
            runtime.active_transition = None;
        }
    }

    /// Smooth crossfade to any state in the layer.
    pub fn cross_fade(
        &mut self,
        controller: &AnimatorControllerAsset,
        state: &str,
        duration: f32,
        layer: usize,
    ) {
        let Some(authored) = controller.layer(layer) else {
            return;
        };
        if authored.find_state(state).is_none() {
            return;
        }
        if self.layer_states.len() <= layer {
            self.sync_runtime(controller, 0, true);
        }
        let Some(runtime) = self.layer_states.get_mut(layer) else {
            return;
        };
        if runtime.current_state.eq_ignore_ascii_case(state) {
            return;
        }
        runtime.active_transition = Some(ActiveTransition {
            from_state: runtime.current_state.clone(),
            from_time: runtime.state_time,
            to_state: state.to_owned(),
            elapsed: 0.0,
            duration: duration.max(0.0),
        });
        runtime.current_state = state.to_owned();
        runtime.state_time = 0.0;
        runtime.prev_normalized_time = 0.0;
        runtime.normalized_time = 0.0;
    }

    /// Initialize parameters and per-layer state from a loaded controller.
    pub fn sync_runtime(
        &mut self,
        controller: &AnimatorControllerAsset,
        revision: u64,
        force: bool,
    ) {
        for parameter in &controller.parameters {
            if !self
                .params
                .keys()
                .any(|key| key.eq_ignore_ascii_case(&parameter.name))
            {
                self.params
                    .insert(parameter.name.clone(), parameter.default_value);
            }
        }
        if force
            || self.loaded_controller_revision != revision
            || self.layer_states.len() != controller.layers.len()
        {
            self.layer_states = controller
                .layers
                .iter()
                .map(|layer| AnimatorLayerRuntime::new(&layer.default_state))
                .collect();
            self.loaded_controller_revision = revision;
        }
        for (index, layer) in controller.layers.iter().enumerate() {
            let Some(runtime) = self.layer_states.get_mut(index) else {
                continue;
            };
            if layer.find_state(&runtime.current_state).is_none() {
                runtime.current_state = layer.default_state.clone();
                runtime.state_time = 0.0;
                runtime.prev_normalized_time = 0.0;
                runtime.normalized_time = 0.0;
                runtime.active_transition = None;
            }
        }
    }
}

/// Errors for `.nutanim` persistence and caching.
#[derive(Debug, Error)]
pub enum AnimatorError {
    #[error("animator I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid animator RON: {0}")]
    Ron(String),
}

struct CachedController {
    controller: Arc<AnimatorControllerAsset>,
    revision: u64,
    modified: Option<SystemTime>,
}

static CONTROLLER_CACHE: OnceLock<Mutex<HashMap<String, CachedController>>> = OnceLock::new();
static CONTROLLER_REVISION: AtomicU64 = AtomicU64::new(1);

fn normalize_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

fn controller_key(project_root: &Path, rel_path: &str) -> String {
    let requested = Path::new(rel_path);
    if requested.is_absolute() {
        normalize_path(requested)
    } else {
        normalize_path(&project_root.join(requested))
    }
}

fn modified_time(path: &Path) -> Option<SystemTime> {
    fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
}

/// Load a `.nutanim` controller and return it with the revision that produced
/// it. The cache reloads the file when its modification time changes.
pub fn load_animator_cached(
    project_root: &Path,
    rel_path: &str,
) -> Result<(Arc<AnimatorControllerAsset>, u64), AnimatorError> {
    let key = controller_key(project_root, rel_path);
    let modified = modified_time(Path::new(&key));
    let cache = CONTROLLER_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut cache = cache
        .lock()
        .map_err(|error| AnimatorError::Ron(error.to_string()))?;
    if let Some(entry) = cache.get(&key) {
        if entry.modified == modified {
            return Ok((entry.controller.clone(), entry.revision));
        }
    }
    let mut controller = AnimatorControllerAsset::load_from_file(Path::new(&key))?;
    controller.ensure_valid();
    let revision = CONTROLLER_REVISION.fetch_add(1, Ordering::Relaxed);
    let controller = Arc::new(controller);
    cache.insert(
        key,
        CachedController {
            controller: controller.clone(),
            revision,
            modified,
        },
    );
    Ok((controller, revision))
}

/// Drop one controller from the process-wide cache.
pub fn invalidate_animator_cache(path: impl AsRef<Path>) {
    let needle = normalize_path(path.as_ref());
    let Some(cache) = CONTROLLER_CACHE.get() else {
        CONTROLLER_REVISION.fetch_add(1, Ordering::Relaxed);
        return;
    };
    if let Ok(mut cache) = cache.lock() {
        cache.retain(|key, _| {
            key != &needle && !key.ends_with(&format!("/{needle}")) && !needle.ends_with(key)
        });
    }
    CONTROLLER_REVISION.fetch_add(1, Ordering::Relaxed);
}

/// Drop every cached controller (asset refresh / import).
pub fn clear_animator_cache() {
    if let Some(cache) = CONTROLLER_CACHE.get() {
        if let Ok(mut cache) = cache.lock() {
            cache.clear();
        }
    }
    CONTROLLER_REVISION.fetch_add(1, Ordering::Relaxed);
}

/// Current global controller revision; useful for editor previews.
pub fn animator_revision() -> u64 {
    CONTROLLER_REVISION.load(Ordering::Relaxed)
}

fn sample_clip(asset: &CharacterAsset, name: &str, time_sec: f32, looping: bool) -> Vec<Transform> {
    let Some(clip) = asset
        .animations
        .iter()
        .find(|clip| clip.name.eq_ignore_ascii_case(name))
    else {
        return asset.skeleton.bind_pose_local_transforms();
    };
    let duration = clip.duration.max(0.1);
    let time = if looping {
        time_sec.rem_euclid(duration)
    } else {
        time_sec.clamp(0.0, duration)
    };
    clip.sample_pose(&asset.skeleton, time)
}

fn motion_duration(asset: &CharacterAsset, motion: &AnimatorMotion) -> f32 {
    match motion {
        AnimatorMotion::Clip { clip_name, .. } => asset
            .animations
            .iter()
            .find(|clip| clip.name.eq_ignore_ascii_case(clip_name))
            .map(|clip| clip.duration.max(0.1))
            .unwrap_or(1.0),
        AnimatorMotion::BlendTree1D { entries, .. } => entries
            .iter()
            .filter_map(|entry| {
                asset
                    .animations
                    .iter()
                    .find(|clip| clip.name.eq_ignore_ascii_case(&entry.clip_name))
                    .map(|clip| clip.duration.max(0.1))
            })
            .fold(0.0, f32::max)
            .max(0.1),
    }
}

fn blend_transform(left: &Transform, right: &Transform, t: f32) -> Transform {
    let t = t.clamp(0.0, 1.0);
    let left_rotation = Quat::from_euler(
        EulerRot::XYZ,
        left.rotation_euler_deg.x.to_radians(),
        left.rotation_euler_deg.y.to_radians(),
        left.rotation_euler_deg.z.to_radians(),
    );
    let right_rotation = Quat::from_euler(
        EulerRot::XYZ,
        right.rotation_euler_deg.x.to_radians(),
        right.rotation_euler_deg.y.to_radians(),
        right.rotation_euler_deg.z.to_radians(),
    );
    let rotation = left_rotation.slerp(right_rotation, t);
    let (x, y, z) = rotation.to_euler(EulerRot::XYZ);
    Transform {
        position: left.position.lerp(right.position, t),
        rotation_euler_deg: Vec3::new(x.to_degrees(), y.to_degrees(), z.to_degrees()),
        scale: left.scale.lerp(right.scale, t),
    }
}

fn blend_pose(from: &[Transform], to: &[Transform], t: f32) -> Vec<Transform> {
    let mut pose = to.to_vec();
    for (index, target) in pose.iter_mut().enumerate() {
        if let Some(source) = from.get(index) {
            *target = blend_transform(source, target, t);
        }
    }
    pose
}

/// Evaluate a state motion at `time_sec`. Blend trees read their float
/// parameter and blend synchronised normalized clip phases.
pub fn evaluate_motion_pose(
    asset: &CharacterAsset,
    motion: &AnimatorMotion,
    time_sec: f32,
    params: &HashMap<String, AnimatorParamValue>,
) -> Vec<Transform> {
    match motion {
        AnimatorMotion::Clip {
            clip_name,
            speed,
            looping,
        } => sample_clip(asset, clip_name, time_sec * speed, *looping),
        AnimatorMotion::BlendTree1D {
            param_name,
            entries,
            looping,
        } => {
            if entries.is_empty() {
                return asset.skeleton.bind_pose_local_transforms();
            }
            let mut sorted: Vec<&Blend1DEntry> = entries.iter().collect();
            sorted.sort_by(|left, right| left.threshold.total_cmp(&right.threshold));
            let value = params
                .iter()
                .find(|(key, _)| key.eq_ignore_ascii_case(param_name))
                .map(|(_, value)| value.as_f32())
                .unwrap_or(0.0);
            let last = sorted[sorted.len() - 1];
            let first = sorted[0];
            let (left, right, blend) = if value <= first.threshold {
                (first, first, 0.0)
            } else if value >= last.threshold {
                (last, last, 0.0)
            } else {
                let mut pair = (first, last, 0.0);
                for pair_entries in sorted.windows(2) {
                    let a = pair_entries[0];
                    let b = pair_entries[1];
                    if value >= a.threshold && value <= b.threshold {
                        let span = (b.threshold - a.threshold).max(f32::EPSILON);
                        pair = (a, b, ((value - a.threshold) / span).clamp(0.0, 1.0));
                        break;
                    }
                }
                pair
            };
            let control_duration = motion_duration(asset, motion);
            let phase = if *looping {
                (time_sec / control_duration).rem_euclid(1.0)
            } else {
                (time_sec / control_duration).clamp(0.0, 1.0)
            };
            let left_pose = sample_blend_entry(asset, left, phase, *looping);
            if (left.clip_name == right.clip_name) && (blend <= f32::EPSILON) {
                return left_pose;
            }
            let right_pose = sample_blend_entry(asset, right, phase, *looping);
            blend_pose(&left_pose, &right_pose, blend)
        }
    }
}

fn sample_blend_entry(
    asset: &CharacterAsset,
    entry: &Blend1DEntry,
    phase: f32,
    looping: bool,
) -> Vec<Transform> {
    let speed = if entry.speed.abs() <= f32::EPSILON {
        1.0
    } else {
        entry.speed
    };
    let phase = if looping {
        (phase * speed).rem_euclid(1.0)
    } else {
        (phase * speed).clamp(0.0, 1.0)
    };
    let Some(clip) = asset
        .animations
        .iter()
        .find(|clip| clip.name.eq_ignore_ascii_case(&entry.clip_name))
    else {
        return asset.skeleton.bind_pose_local_transforms();
    };
    clip.sample_pose(&asset.skeleton, phase * clip.duration.max(0.1))
}

/// Mask of bones affected by a layer. `None` means the entire skeleton.
pub fn layer_bone_mask(asset: &CharacterAsset, mask_root_bone: Option<&str>) -> Vec<bool> {
    let bones = &asset.skeleton.bones;
    let Some(root_name) = mask_root_bone.filter(|name| !name.trim().is_empty()) else {
        return vec![true; bones.len()];
    };
    let Some(root) = bones
        .iter()
        .position(|bone| bone.name.eq_ignore_ascii_case(root_name))
    else {
        return vec![false; bones.len()];
    };
    let mut mask = vec![false; bones.len()];
    for index in 0..bones.len() {
        let mut cursor = Some(index);
        let mut guard = 0;
        while let Some(current) = cursor {
            if current == root {
                mask[index] = true;
                break;
            }
            cursor = bones.get(current).and_then(|bone| bone.parent_index);
            guard += 1;
            if guard > bones.len() {
                break;
            }
        }
    }
    mask
}

fn condition_matches(
    condition: &AnimatorCondition,
    params: &HashMap<String, AnimatorParamValue>,
) -> bool {
    let Some((_, value)) = params
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case(&condition.param_name))
    else {
        return false;
    };
    match condition.op {
        ConditionOp::Greater => value.as_f32() > condition.threshold,
        ConditionOp::Less => value.as_f32() < condition.threshold,
        ConditionOp::Equals => match value {
            AnimatorParamValue::Int(current) => *current == condition.threshold as i32,
            AnimatorParamValue::Bool(current) => *current == (condition.threshold != 0.0),
            AnimatorParamValue::Trigger(current) => *current == (condition.threshold != 0.0),
            AnimatorParamValue::Float(current) => (*current - condition.threshold).abs() <= 1.0e-4,
        },
        ConditionOp::NotEquals => !condition_matches(
            &AnimatorCondition {
                op: ConditionOp::Equals,
                ..condition.clone()
            },
            params,
        ),
        ConditionOp::IfTrue => value.as_bool(),
        ConditionOp::IfFalse => !value.as_bool(),
        ConditionOp::Trigger => matches!(value, AnimatorParamValue::Trigger(true)),
    }
}

fn transition_matches(
    transition: &AnimatorTransition,
    layer: &AnimatorLayer,
    runtime: &AnimatorLayerRuntime,
    params: &HashMap<String, AnimatorParamValue>,
) -> bool {
    let from_ok = match &transition.from_state {
        Some(from) => runtime.current_state.eq_ignore_ascii_case(from),
        None => true,
    };
    if !from_ok {
        return false;
    }
    if !transition.can_transition_to_self
        && runtime
            .current_state
            .eq_ignore_ascii_case(&transition.to_state)
    {
        return false;
    }
    if layer.find_state(&transition.to_state).is_none() {
        return false;
    }
    if transition.has_exit_time && runtime.normalized_time + 1.0e-5 < transition.exit_time {
        return false;
    }
    if transition.conditions.is_empty() {
        // Empty Any State transitions would loop forever; only exit-time
        // transitions are automatic.
        return transition.has_exit_time;
    }
    transition
        .conditions
        .iter()
        .all(|condition| condition_matches(condition, params))
}

fn crossed_events(state: &AnimatorState, prev: f32, now: f32, looping: bool) -> Vec<String> {
    let mut events = Vec::new();
    for event in &state.events {
        let time = event.normalized_time.clamp(0.0, 1.0);
        let crossed = if looping && now < prev {
            (time > prev && time <= 1.0) || (time >= 0.0 && time <= now)
        } else {
            time > prev && time <= now
        };
        if crossed && !event.event_name.trim().is_empty() {
            events.push(event.event_name.clone());
        }
    }
    events
}

/// Advance every layer state machine by `dt` and return event names that fired.
pub fn step_animator_runtime(
    component: &mut AnimatorComponent,
    controller: &AnimatorControllerAsset,
    asset: &CharacterAsset,
    dt: f32,
) -> Vec<(usize, String)> {
    let dt = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
    let speed = component.speed.max(0.0);
    let mut events = Vec::new();
    for (layer_index, layer) in controller.layers.iter().enumerate() {
        let Some(runtime) = component.layer_states.get_mut(layer_index) else {
            continue;
        };
        let Some(state) = layer.find_state(&runtime.current_state) else {
            runtime.current_state = layer.default_state.clone();
            continue;
        };
        let duration = motion_duration(asset, &state.motion).max(0.1);
        let looping = match state.motion {
            AnimatorMotion::Clip { looping, .. } => looping,
            AnimatorMotion::BlendTree1D { looping, .. } => looping,
        };
        runtime.prev_normalized_time = runtime.normalized_time;
        runtime.state_time += dt * speed;
        if let Some(transition) = &mut runtime.active_transition {
            transition.elapsed = (transition.elapsed + dt * speed).min(transition.duration);
        }
        runtime.normalized_time = if looping {
            (runtime.state_time / duration).rem_euclid(1.0)
        } else {
            (runtime.state_time / duration).clamp(0.0, 1.0)
        };

        let mut fired = crossed_events(
            state,
            runtime.prev_normalized_time,
            runtime.normalized_time,
            looping,
        );
        events.extend(fired.drain(..).map(|name| (layer_index, name)));

        if runtime
            .active_transition
            .as_ref()
            .is_some_and(|transition| transition.elapsed >= transition.duration)
        {
            runtime.active_transition = None;
        }

        let mut chosen: Option<&AnimatorTransition> = None;
        // Any State transitions win over local transitions.
        for transition in &layer.transitions {
            if transition.from_state.is_none()
                && transition_matches(transition, layer, runtime, &component.params)
            {
                chosen = Some(transition);
                break;
            }
        }
        if chosen.is_none() {
            for transition in &layer.transitions {
                if transition.from_state.is_some()
                    && transition_matches(transition, layer, runtime, &component.params)
                {
                    chosen = Some(transition);
                    break;
                }
            }
        }

        if let Some(transition) = chosen {
            let to_state = transition.to_state.clone();
            let consumed: Vec<String> = transition
                .conditions
                .iter()
                .filter(|condition| condition.op == ConditionOp::Trigger)
                .map(|condition| condition.param_name.clone())
                .collect();
            let from_state = runtime.current_state.clone();
            let from_time = runtime.state_time;
            runtime.active_transition = Some(ActiveTransition {
                from_state,
                from_time,
                to_state: to_state.clone(),
                elapsed: 0.0,
                duration: transition.duration.max(0.0),
            });
            runtime.current_state = to_state;
            runtime.state_time = 0.0;
            runtime.prev_normalized_time = 0.0;
            runtime.normalized_time = 0.0;
            for name in consumed {
                component.set_trigger(&name);
                component.reset_trigger(&name);
            }
        } else if !looping && runtime.normalized_time >= 1.0 {
            runtime.prev_normalized_time = runtime.normalized_time;
        }
    }
    events
}

/// Evaluate the final multi-layer pose for a component.
pub fn evaluate_animator_pose(
    component: &AnimatorComponent,
    controller: &AnimatorControllerAsset,
    asset: &CharacterAsset,
) -> Vec<Transform> {
    let mut pose = asset.skeleton.bind_pose_local_transforms();
    for (layer_index, layer) in controller.layers.iter().enumerate() {
        let Some(runtime) = component.layer_states.get(layer_index) else {
            continue;
        };
        let Some(state) = layer.find_state(&runtime.current_state) else {
            continue;
        };
        let mut layer_pose =
            evaluate_motion_pose(asset, &state.motion, runtime.state_time, &component.params);
        if let Some(transition) = &runtime.active_transition {
            if let Some(from_state) = layer.find_state(&transition.from_state) {
                let from_pose = evaluate_motion_pose(
                    asset,
                    &from_state.motion,
                    transition.from_time + transition.elapsed,
                    &component.params,
                );
                layer_pose = blend_pose(&from_pose, &layer_pose, transition.alpha());
            }
        }
        if layer_index == 0 {
            pose = layer_pose;
        } else {
            let mask = layer_bone_mask(asset, layer.mask_root_bone.as_deref());
            let weight = layer.weight.clamp(0.0, 1.0);
            for (index, target) in pose.iter_mut().enumerate() {
                if mask.get(index).copied().unwrap_or(false) {
                    if let Some(source) = layer_pose.get(index) {
                        *target = blend_transform(target, source, weight);
                    }
                }
            }
        }
    }
    pose
}

/// Write an evaluated animator pose into a character component.
pub fn apply_animator_pose(character: &mut CharacterComponent, pose: Vec<Transform>) {
    character.current_local_pose = pose;
    character.playing = true;
    character.animation_initialized = true;
}

/// Convenience helper used by tests and lightweight hosts: step and evaluate
/// one controller in a single call. Returns fired event names.
pub fn step_animator_component(
    component: &mut AnimatorComponent,
    controller: &AnimatorControllerAsset,
    asset: &CharacterAsset,
    dt: f32,
) -> Vec<String> {
    component.sync_runtime(controller, component.loaded_controller_revision, false);
    let mut names: Vec<String> = step_animator_runtime(component, controller, asset, dt)
        .into_iter()
        .map(|(_, name)| name)
        .collect();
    names.dedup();
    names
}

/// The natural path used by the Assets browser for a new controller.
pub fn default_controller_path(folder: &str, stem: &str) -> PathBuf {
    Path::new(folder).join(format!("{stem}.nutanim"))
}

impl crate::scene::Scene {
    /// Advance every enabled animator and write its blended pose into the
    /// paired character. Returns `(entity, event_name)` pairs for scripts.
    ///
    /// This is a no-op unless gameplay playback is enabled (Play Mode / the
    /// runtime player), so the editor viewport stays on the authored pose.
    pub fn step_animators(&mut self, dt: f32) -> Vec<(crate::scene::EntityId, String)> {
        if !self.character_playback_enabled {
            return Vec::new();
        }
        let entries = self
            .world()
            .query::<(
                &crate::scene::EntityId,
                &AnimatorComponent,
                &CharacterComponent,
            )>()
            .iter()
            .map(|(id, animator, character)| {
                (*id, animator.clone(), character.character_path.clone())
            })
            .collect::<Vec<_>>();
        let mut events = Vec::new();
        for (id, mut animator, character_path) in entries {
            if !animator.enabled || animator.controller_path.trim().is_empty() {
                continue;
            }
            let Ok((controller, revision)) =
                load_animator_cached(Path::new("."), &animator.controller_path)
            else {
                continue;
            };
            let Ok(asset) =
                crate::character::load_character_cached(Path::new("."), &character_path)
            else {
                continue;
            };
            animator.sync_runtime(&controller, revision, false);
            let fired = step_animator_runtime(&mut animator, &controller, &asset, dt);
            let pose = evaluate_animator_pose(&animator, &controller, &asset);
            let Some(entity) = self.find_by_id(id) else {
                continue;
            };
            let _ = self.world_mut().insert_one(entity, animator);
            if let Ok(mut character) = self.world_mut().get::<&mut CharacterComponent>(entity) {
                apply_animator_pose(&mut character, pose);
            }
            events.extend(fired.into_iter().map(|(_, name)| (id, name)));
        }
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::character::{
        AnimationClip, Bone, BoneTrack, Skeleton, SkinnedMeshData, TransformKey,
    };
    use crate::scene::Scene;
    use glam::Vec3;

    fn skeleton() -> Skeleton {
        let mut skeleton = Skeleton {
            bones: vec![
                Bone {
                    name: "root".to_owned(),
                    parent_index: None,
                    local_bind_transform: Transform::default(),
                    inverse_bind_matrix: glam::Mat4::IDENTITY,
                },
                Bone {
                    name: "torso".to_owned(),
                    parent_index: Some(0),
                    local_bind_transform: Transform::default(),
                    inverse_bind_matrix: glam::Mat4::IDENTITY,
                },
                Bone {
                    name: "arm-right".to_owned(),
                    parent_index: Some(1),
                    local_bind_transform: Transform::default(),
                    inverse_bind_matrix: glam::Mat4::IDENTITY,
                },
                Bone {
                    name: "leg-left".to_owned(),
                    parent_index: Some(0),
                    local_bind_transform: Transform::default(),
                    inverse_bind_matrix: glam::Mat4::IDENTITY,
                },
            ],
        };
        skeleton.recompute_inverse_bind_matrices();
        skeleton
    }

    fn clip(name: &str, duration: f32, distance: f32) -> AnimationClip {
        AnimationClip {
            name: name.to_owned(),
            duration,
            fps: 30.0,
            looping: true,
            tracks: vec![BoneTrack {
                bone_index: 1,
                bone_name: "torso".to_owned(),
                keys: vec![
                    TransformKey {
                        time: 0.0,
                        local_transform: Transform::default(),
                    },
                    TransformKey {
                        time: duration,
                        local_transform: Transform::from_translation(Vec3::new(distance, 0.0, 0.0)),
                    },
                ],
            }],
        }
    }

    fn character() -> CharacterAsset {
        CharacterAsset {
            name: "Hero".to_owned(),
            source_fbx_path: None,
            material_path: None,
            skeleton: skeleton(),
            mesh: SkinnedMeshData::default(),
            animations: vec![
                clip("Idle", 1.0, 0.0),
                clip("Run", 1.0, 2.0),
                clip("Attack", 0.5, 4.0),
            ],
        }
    }

    fn controller() -> AnimatorControllerAsset {
        let mut controller = AnimatorControllerAsset::default_starter("Hero");
        controller.parameters = vec![
            AnimatorParameter {
                name: "speed".to_owned(),
                default_value: AnimatorParamValue::Float(0.0),
            },
            AnimatorParameter {
                name: "attack".to_owned(),
                default_value: AnimatorParamValue::Trigger(false),
            },
            AnimatorParameter {
                name: "arm_weight".to_owned(),
                default_value: AnimatorParamValue::Float(1.0),
            },
        ];
        let base = &mut controller.layers[0];
        base.states.push(AnimatorState {
            name: "Locomotion".to_owned(),
            motion: AnimatorMotion::BlendTree1D {
                param_name: "speed".to_owned(),
                entries: vec![
                    Blend1DEntry {
                        threshold: 0.0,
                        clip_name: "Idle".to_owned(),
                        speed: 1.0,
                    },
                    Blend1DEntry {
                        threshold: 1.0,
                        clip_name: "Run".to_owned(),
                        speed: 1.0,
                    },
                ],
                looping: true,
            },
            node_pos: [520.0, 110.0],
            events: Vec::new(),
        });
        base.states.push(AnimatorState {
            name: "Attack".to_owned(),
            motion: AnimatorMotion::Clip {
                clip_name: "Attack".to_owned(),
                speed: 1.0,
                looping: false,
            },
            node_pos: [330.0, 280.0],
            events: vec![AnimationEventMarker {
                normalized_time: 0.5,
                event_name: "attack_hit".to_owned(),
            }],
        });
        base.transitions.push(AnimatorTransition {
            from_state: Some("Idle".to_owned()),
            to_state: "Locomotion".to_owned(),
            conditions: vec![AnimatorCondition {
                param_name: "speed".to_owned(),
                op: ConditionOp::Greater,
                threshold: 0.1,
            }],
            duration: 0.2,
            has_exit_time: false,
            exit_time: 0.85,
            can_transition_to_self: false,
        });
        base.transitions.push(AnimatorTransition {
            from_state: None,
            to_state: "Attack".to_owned(),
            conditions: vec![AnimatorCondition {
                param_name: "attack".to_owned(),
                op: ConditionOp::Trigger,
                threshold: 0.0,
            }],
            duration: 0.1,
            has_exit_time: false,
            exit_time: 0.85,
            can_transition_to_self: false,
        });
        base.events_for_tests();
        controller
    }

    impl AnimatorLayer {
        fn events_for_tests(&mut self) {
            if let Some(state) = self.find_state_mut("Idle") {
                state.events.push(AnimationEventMarker {
                    normalized_time: 0.5,
                    event_name: "footstep".to_owned(),
                });
            }
        }
    }

    #[test]
    fn nutanim_round_trips_through_ron() {
        let mut controller = controller();
        let mut layer = AnimatorLayer::new("Upper Body", "Attack");
        layer.weight = 0.75;
        layer.mask_root_bone = Some("torso".to_owned());
        layer.states.push(AnimatorState {
            name: "Attack".to_owned(),
            motion: AnimatorMotion::Clip {
                clip_name: "Attack".to_owned(),
                speed: 1.5,
                looping: false,
            },
            node_pos: [10.0, 20.0],
            events: vec![AnimationEventMarker {
                normalized_time: 0.25,
                event_name: "swing".to_owned(),
            }],
        });
        controller.layers.push(layer);
        let directory = std::env::temp_dir().join(format!(
            "nuts_animator_roundtrip_{}_{}",
            std::process::id(),
            crate::hub::unix_now()
        ));
        let path = directory.join("hero.nutanim");
        controller.save_to_file(&path).expect("save controller");
        let loaded = AnimatorControllerAsset::load_from_file(&path).expect("load controller");
        assert_eq!(loaded, controller);
        assert_eq!(
            loaded.parameters[0].default_value,
            AnimatorParamValue::Float(0.0)
        );
        assert_eq!(loaded.layers[1].mask_root_bone.as_deref(), Some("torso"));
        std::fs::remove_dir_all(directory).ok();
    }

    #[test]
    fn legacy_scenes_without_animator_still_load() {
        let mut scene = Scene::empty();
        let entity = scene.create_entity("Hero", Transform::default());
        scene.insert_component(
            entity,
            CharacterComponent {
                character_path: "assets/characters/hero.nutchar".to_owned(),
                ..CharacterComponent::default()
            },
        );
        let ron = scene.to_ron_pretty().expect("serialize scene");
        assert!(!ron.contains("animator:"));
        let loaded = Scene::from_ron_str(&ron).expect("legacy scene loads");
        assert!(loaded.find_by_name("Hero").is_some());
    }

    #[test]
    fn idle_transitions_to_locomotion_and_consumes_trigger() {
        let controller = controller();
        let asset = character();
        let mut component = AnimatorComponent::default();
        component.sync_runtime(&controller, 1, true);
        assert_eq!(component.layer_state(0).unwrap().current_state, "Idle");

        // speed stays 0: Idle remains active.
        component.set_float("speed", 0.0);
        step_animator_runtime(&mut component, &controller, &asset, 0.1);
        assert_eq!(component.layer_state(0).unwrap().current_state, "Idle");

        // speed 1.5 fires Idle -> Locomotion with a 0.2 s crossfade.
        component.set_float("speed", 1.5);
        step_animator_runtime(&mut component, &controller, &asset, 0.02);
        let runtime = component.layer_state(0).unwrap();
        assert_eq!(runtime.current_state, "Locomotion");
        assert!(runtime.active_transition.is_some());
        assert!(runtime
            .active_transition
            .as_ref()
            .is_some_and(|transition| transition.alpha() < 0.5));
        step_animator_runtime(&mut component, &controller, &asset, 0.25);
        assert!(component
            .layer_state(0)
            .unwrap()
            .active_transition
            .is_none());

        // Any State attack trigger fires and resets to false.
        component.set_trigger("attack");
        step_animator_runtime(&mut component, &controller, &asset, 0.02);
        assert_eq!(component.layer_state(0).unwrap().current_state, "Attack");
        assert_eq!(
            component.param("attack"),
            Some(AnimatorParamValue::Trigger(false))
        );
    }

    #[test]
    fn blend_tree_midpoint_and_bone_masked_layer() {
        let controller = controller();
        let asset = character();
        let mut component = AnimatorComponent::default();
        component.sync_runtime(&controller, 1, true);
        component.play(&controller, "Locomotion", 0);
        component.set_float("speed", 0.5);
        // Move to normalized 0.5 so Idle torso is at 0 and Run torso is at 1.0
        // in local space, giving a midpoint of 0.5.
        component.layer_state_mut(0).unwrap().state_time = 0.5;
        let base_pose = evaluate_animator_pose(&component, &controller, &asset);
        assert!((base_pose[1].position.x - 0.5).abs() < 1.0e-4);

        // Add a masked second layer that plays Run at full weight. Only torso
        // and its descendant arm-right may change; leg-left stays untouched.
        let mut masked = controller.clone();
        masked.layers.push(AnimatorLayer {
            name: "Upper Body".to_owned(),
            weight: 0.5,
            mask_root_bone: Some("torso".to_owned()),
            default_state: "Run".to_owned(),
            states: vec![AnimatorState {
                name: "Run".to_owned(),
                motion: AnimatorMotion::Clip {
                    clip_name: "Run".to_owned(),
                    speed: 1.0,
                    looping: true,
                },
                node_pos: [0.0, 0.0],
                events: Vec::new(),
            }],
            transitions: Vec::new(),
            entry_node_pos: [0.0, 0.0],
            any_state_node_pos: [0.0, 0.0],
        });
        let mut masked_component = AnimatorComponent::default();
        masked_component.sync_runtime(&masked, 2, true);
        masked_component.play(&masked, "Locomotion", 0);
        masked_component.set_float("speed", 0.5);
        masked_component.layer_state_mut(0).unwrap().state_time = 0.5;
        // Sample the masked layer at t = 0 so its torso is at the bind pose
        // while the base pose torso is at 0.5. The blend result is 0.25.
        let masked_pose = evaluate_animator_pose(&masked_component, &masked, &asset);
        assert!((masked_pose[1].position.x - 0.25).abs() < 1.0e-4);
        assert_eq!(masked_pose[3], base_pose[3]);
    }

    #[test]
    fn events_fire_when_crossing_a_marker_including_loop_wrap() {
        let controller = controller();
        let asset = character();
        let mut component = AnimatorComponent::default();
        component.sync_runtime(&controller, 1, true);
        // Idle has a footstep marker at normalized 0.5.
        component.layer_state_mut(0).unwrap().state_time = 0.4;
        component.layer_state_mut(0).unwrap().normalized_time = 0.4;
        let events = step_animator_runtime(&mut component, &controller, &asset, 0.15);
        assert!(events.iter().any(|(_, name)| name == "footstep"));
        // Cross the wrap boundary: marker 0.5 must fire again when time wraps
        // from 0.9 back through 0.0 and up to 0.6.
        component.layer_state_mut(0).unwrap().state_time = 0.9;
        component.layer_state_mut(0).unwrap().normalized_time = 0.9;
        let events = step_animator_runtime(&mut component, &controller, &asset, 0.7);
        assert!(events.iter().any(|(_, name)| name == "footstep"));
    }
}
