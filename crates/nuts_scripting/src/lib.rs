//! Lua 5.4 scripting runtime for NUTSSTUDIO scenes.
//!
//! Each entity with an enabled [`LuaScript`] receives its own Lua environment
//! table whose `__index` falls back to the real globals. The global `nuts` table
//! is implemented in Rust and accesses the active [`Scene`] and [`InputState`]
//! through `mlua` application data while callbacks run. No raw pointers or
//! unsafe casts are used to cross the Rust/Lua boundary.

#![forbid(unsafe_code)]

mod public;

pub use public::{
    defaults_for, discover_public_variables, parse_public_variables, PublicVariable,
    PublicVariableKind,
};

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use glam::{Mat4, Quat, Vec3};
use mlua::{Function, Lua, Table, Value};
use nuts_core::{
    generate_normal_map_for_asset, load_animator_cached, load_character_cached, AnimatorComponent,
    AnimatorControllerAsset, AnimatorParamValue, BodyType, CameraComponent, CharacterAsset,
    CharacterComponent, Collider, ColliderShape, CollisionDetectionMode, CollisionEvent,
    CollisionState, DebugLine, EntityId, EnvironmentSettings, ExtraLuaScripts, ForceMode,
    FreezeRotation, InputState, LightComponent, LightKind, LuaScript, LuaScriptValue,
    MaterialAsset, MeshRenderer, MouseButton, Name, NormalGenParams, ParticleConfig,
    ParticleEmitter, PhysicsHit, PostProcessVolume, Prefab, PrimitiveKind, ProjectionMode,
    RectTransform, RigidBody, RigidbodyConstraints, RigidbodyInterpolation, Scene,
    ShadowFilterMode, TonemappingMode, Transform, UiButton, UiCanvas, UiEvent, UiFillMethod,
    UiImage, UiImageType, UiSlider, UiText, UiToggle, WorldTransform, DEFAULT_ANIMATION_TRANSITION,
};
use serde::{Deserialize, Serialize};

/// Severity of a message emitted by the scripting runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScriptLogLevel {
    Info,
    Warn,
    Error,
}

/// One message produced by Lua or by script loading/reloading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptLog {
    pub level: ScriptLogLevel,
    pub message: String,
}

impl ScriptLog {
    pub fn info(message: impl Into<String>) -> Self {
        Self {
            level: ScriptLogLevel::Info,
            message: message.into(),
        }
    }

    pub fn warn(message: impl Into<String>) -> Self {
        Self {
            level: ScriptLogLevel::Warn,
            message: message.into(),
        }
    }

    pub fn error(message: impl Into<String>) -> Self {
        Self {
            level: ScriptLogLevel::Error,
            message: message.into(),
        }
    }
}

/// Script state shown by the editor's Inspector badge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScriptStatus {
    Ready,
    Running,
    Error(String),
}

impl ScriptStatus {
    pub fn label(&self) -> String {
        match self {
            Self::Ready => "Ready".to_owned(),
            Self::Running => "Running".to_owned(),
            Self::Error(message) => format!("Error: {message}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PendingLifecycle {
    Start,
    Reload,
}

/// A safe scene transition requested by Lua; hosts apply it after the frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SceneRequest {
    Load(String),
    Reload,
}

#[derive(Debug, Clone, Copy)]
struct DebugLineEntry {
    line: DebugLine,
    remaining: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
enum StorageValue {
    Bool(bool),
    Number(f64),
    String(String),
}

fn default_storage_path() -> PathBuf {
    std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join("user_save_data.ron")
}

fn storage_value_from_lua(value: &Value) -> Option<StorageValue> {
    match value {
        Value::Boolean(value) => Some(StorageValue::Bool(*value)),
        Value::Integer(value) => Some(StorageValue::Number(*value as f64)),
        Value::Number(value) => Some(StorageValue::Number(*value)),
        Value::String(value) => value
            .to_str()
            .ok()
            .map(|text| StorageValue::String(text.to_owned())),
        _ => None,
    }
}

fn storage_value_to_lua(lua: &Lua, value: StorageValue) -> mlua::Result<Value> {
    Ok(match value {
        StorageValue::Bool(value) => Value::Boolean(value),
        StorageValue::Number(value) => Value::Number(value),
        StorageValue::String(value) => Value::String(lua.create_string(value)?),
    })
}

fn storage_table(lua: &Lua) -> mlua::Result<Table> {
    lua.globals().get::<Table>("_NUTS_STORAGE")
}

struct LoadedScript {
    environment: Table,
    on_start: Option<Function>,
    on_update: Option<Function>,
    on_late_update: Option<Function>,
    on_fixed_update: Option<Function>,
    on_reload: Option<Function>,
    on_destroy: Option<Function>,
    on_enable: Option<Function>,
    on_disable: Option<Function>,
    on_collision: Option<Function>,
    on_collision_enter: Option<Function>,
    on_collision_stay: Option<Function>,
    on_collision_exit: Option<Function>,
    on_trigger_enter: Option<Function>,
    on_trigger_stay: Option<Function>,
    on_trigger_exit: Option<Function>,
    on_ui_click: Option<Function>,
    on_click: Option<Function>,
    on_ui_value_changed: Option<Function>,
    on_ui_toggle_changed: Option<Function>,
    on_animation_event: Option<Function>,
}

struct ScriptInstance {
    entity: EntityId,
    path: String,
    variables: BTreeMap<String, LuaScriptValue>,
    environment: Option<Table>,
    on_start: Option<Function>,
    on_update: Option<Function>,
    on_late_update: Option<Function>,
    on_fixed_update: Option<Function>,
    on_reload: Option<Function>,
    on_destroy: Option<Function>,
    on_enable: Option<Function>,
    on_disable: Option<Function>,
    on_collision: Option<Function>,
    on_collision_enter: Option<Function>,
    on_collision_stay: Option<Function>,
    on_collision_exit: Option<Function>,
    on_trigger_enter: Option<Function>,
    on_trigger_stay: Option<Function>,
    on_trigger_exit: Option<Function>,
    on_ui_click: Option<Function>,
    on_click: Option<Function>,
    on_ui_value_changed: Option<Function>,
    on_ui_toggle_changed: Option<Function>,
    on_animation_event: Option<Function>,
    modified: Option<SystemTime>,
    fault: Option<String>,
    started: bool,
    pending: Option<PendingLifecycle>,
}

impl ScriptInstance {
    fn new(entity: EntityId, path: String, variables: BTreeMap<String, LuaScriptValue>) -> Self {
        Self {
            entity,
            path,
            variables,
            environment: None,
            on_start: None,
            on_update: None,
            on_late_update: None,
            on_fixed_update: None,
            on_reload: None,
            on_destroy: None,
            on_enable: None,
            on_disable: None,
            on_collision: None,
            on_collision_enter: None,
            on_collision_stay: None,
            on_collision_exit: None,
            on_trigger_enter: None,
            on_trigger_stay: None,
            on_trigger_exit: None,
            on_ui_click: None,
            on_click: None,
            on_ui_value_changed: None,
            on_ui_toggle_changed: None,
            on_animation_event: None,
            modified: None,
            fault: None,
            started: false,
            pending: Some(PendingLifecycle::Start),
        }
    }

    fn apply_loaded(&mut self, loaded: LoadedScript, lifecycle: PendingLifecycle) {
        self.environment = Some(loaded.environment);
        self.on_start = loaded.on_start;
        self.on_update = loaded.on_update;
        self.on_late_update = loaded.on_late_update;
        self.on_fixed_update = loaded.on_fixed_update;
        self.on_reload = loaded.on_reload;
        self.on_destroy = loaded.on_destroy;
        self.on_enable = loaded.on_enable;
        self.on_disable = loaded.on_disable;
        self.on_collision = loaded.on_collision;
        self.on_collision_enter = loaded.on_collision_enter;
        self.on_collision_stay = loaded.on_collision_stay;
        self.on_collision_exit = loaded.on_collision_exit;
        self.on_trigger_enter = loaded.on_trigger_enter;
        self.on_trigger_stay = loaded.on_trigger_stay;
        self.on_trigger_exit = loaded.on_trigger_exit;
        self.on_ui_click = loaded.on_ui_click;
        self.on_click = loaded.on_click;
        self.on_ui_value_changed = loaded.on_ui_value_changed;
        self.on_ui_toggle_changed = loaded.on_ui_toggle_changed;
        self.on_animation_event = loaded.on_animation_event;
        self.fault = None;
        self.pending = Some(lifecycle);
    }
}

/// Mutable data shared with the `nuts` API while Lua callbacks execute.
///
/// The entity-script [`ScriptRuntime`] installs one instance for the duration
/// of every Lua callback. Custom hosts (such as the editor's Lua Tool windows)
/// can install their own instance on their own [`Lua`] state to reuse the
/// identical `nuts.*` scene API without depending on `egui`.
pub struct RuntimeData {
    scene: Option<Scene>,
    input: InputState,
    elapsed_time: f32,
    unscaled_time: f32,
    delta_time: f32,
    unscaled_delta_time: f32,
    fixed_delta_time: f32,
    frame_count: u64,
    time_scale: f32,
    scene_name: String,
    viewport_size: [f32; 2],
    cursor_locked: bool,
    cursor_visible: bool,
    pending_scene: Option<SceneRequest>,
    debug_lines: Vec<DebugLineEntry>,
    storage_path: PathBuf,
    logs: Vec<ScriptLog>,
}

impl RuntimeData {
    /// Prepare the API data for one callback batch.
    pub fn new(scene: Scene, input: InputState) -> Self {
        Self {
            scene: Some(scene),
            input,
            elapsed_time: 0.0,
            unscaled_time: 0.0,
            delta_time: 0.0,
            unscaled_delta_time: 0.0,
            fixed_delta_time: 1.0 / 60.0,
            frame_count: 0,
            time_scale: 1.0,
            scene_name: "Untitled Scene".to_owned(),
            viewport_size: [1280.0, 720.0],
            cursor_locked: false,
            cursor_visible: true,
            pending_scene: None,
            debug_lines: Vec::new(),
            storage_path: default_storage_path(),
            logs: Vec::new(),
        }
    }

    /// The active scene, or an error when no callback batch is running.
    pub fn scene(&self) -> mlua::Result<&Scene> {
        self.scene
            .as_ref()
            .ok_or_else(|| mlua::Error::runtime("scene is unavailable during this script call"))
    }

    /// Mutable access to the active scene.
    pub fn scene_mut(&mut self) -> mlua::Result<&mut Scene> {
        self.scene
            .as_mut()
            .ok_or_else(|| mlua::Error::runtime("scene is unavailable during this script call"))
    }

    /// Take the scene back out of the application data.
    pub fn take_scene(&mut self) -> Option<Scene> {
        self.scene.take()
    }

    /// Put a scene back into the application data.
    pub fn set_scene(&mut self, scene: Scene) {
        self.scene = Some(scene);
    }

    /// Drain the messages produced through `nuts.log` / `nuts.warn`.
    pub fn take_logs(&mut self) -> Vec<ScriptLog> {
        std::mem::take(&mut self.logs)
    }

    /// Seconds accumulated by the host since the API data was created.
    pub fn elapsed_time(&self) -> f32 {
        self.elapsed_time
    }

    /// Set the value reported by `nuts.elapsed_time()`.
    pub fn set_elapsed_time(&mut self, elapsed_time: f32) {
        self.elapsed_time = elapsed_time;
    }
}

/// The Lua runtime that owns every active entity script.
pub struct ScriptRuntime {
    lua: Lua,
    instances: Vec<ScriptInstance>,
    elapsed_time: f32,
    unscaled_time: f32,
    delta_time: f32,
    unscaled_delta_time: f32,
    fixed_delta_time: f32,
    frame_count: u64,
    time_scale: f32,
    scene_name: String,
    viewport_size: [f32; 2],
    cursor_locked: bool,
    cursor_visible: bool,
    debug_lines: Vec<DebugLineEntry>,
    pending_scene: Option<SceneRequest>,
    storage_path: PathBuf,
    init_error: Option<String>,
}

impl ScriptRuntime {
    /// Create a Lua state and install the global `nuts` API.
    pub fn new() -> Self {
        let lua = Lua::new();
        let init_error = install_api(&lua)
            .err()
            .map(|error| format!("[Lua Error] Failed to initialize the nuts API: {error}"));

        Self {
            lua,
            instances: Vec::new(),
            elapsed_time: 0.0,
            unscaled_time: 0.0,
            delta_time: 0.0,
            unscaled_delta_time: 0.0,
            fixed_delta_time: 1.0 / 60.0,
            frame_count: 0,
            time_scale: 1.0,
            scene_name: "Untitled Scene".to_owned(),
            viewport_size: [1280.0, 720.0],
            cursor_locked: false,
            cursor_visible: true,
            debug_lines: Vec::new(),
            pending_scene: None,
            storage_path: default_storage_path(),
            init_error,
        }
    }

    /// Load every enabled scene script and run its `on_start` callback.
    pub fn start(&mut self, scene: &mut Scene, input: &InputState) -> Vec<ScriptLog> {
        self.elapsed_time = 0.0;
        self.unscaled_time = 0.0;
        self.delta_time = 0.0;
        self.unscaled_delta_time = 0.0;
        self.fixed_delta_time = 1.0 / 60.0;
        self.frame_count = 0;
        self.time_scale = 1.0;
        self.cursor_locked = false;
        self.cursor_visible = true;
        self.debug_lines.clear();
        self.pending_scene = None;
        self.instances.clear();
        // Gameplay starts default character animation before any on_start
        // callback, even when Lua initialization fails.
        scene.start_character_animations();

        let mut logs = Vec::new();
        if let Some(error) = self.init_error.clone() {
            logs.push(ScriptLog::error(error));
            return logs;
        }
        self.reset_lua_runtime_state();
        logs.extend(self.sync_scripts(scene));
        logs.extend(self.execute(scene, input, 0.0, false));
        scene.update_world_transforms();
        logs
    }

    /// Advance scripts by `dt` seconds. Changed script files are hot-reloaded
    /// before callbacks run, and newly attached scripts receive `on_start`.
    pub fn update(&mut self, scene: &mut Scene, input: &InputState, dt: f32) -> Vec<ScriptLog> {
        if self.init_error.is_some() {
            return Vec::new();
        }

        let raw_dt = dt.max(0.0);
        let scaled_dt = raw_dt * self.time_scale;
        self.unscaled_delta_time = raw_dt;
        self.delta_time = scaled_dt;
        self.unscaled_time += raw_dt;
        self.elapsed_time += scaled_dt;
        self.frame_count = self.frame_count.wrapping_add(1);
        self.age_debug_lines(scaled_dt);

        let mut logs = self.sync_scripts(scene);
        logs.extend(self.reload_changed_scripts());
        logs.extend(self.execute(scene, input, scaled_dt, true));
        scene.update_world_transforms();
        logs
    }

    /// Run `on_fixed_update(self_id, fixed_dt)` / `FixedUpdate` callbacks.
    ///
    /// Call this immediately before [`Scene::step_physics`] so forces and
    /// torques queued by scripts are integrated in the same fixed step.
    pub fn fixed_update(
        &mut self,
        scene: &mut Scene,
        input: &InputState,
        fixed_dt: f32,
    ) -> Vec<ScriptLog> {
        if self.init_error.is_some() {
            return Vec::new();
        }

        self.fixed_delta_time = fixed_dt.max(0.0);
        self.delta_time = fixed_dt.max(0.0);
        let mut logs = self.sync_scripts(scene);
        logs.extend(self.reload_changed_scripts());
        // Deliver pending starts/new scripts before fixed update callbacks.
        logs.extend(self.execute(scene, input, 0.0, false));
        if self.instances.is_empty() {
            return logs;
        }

        self.install_runtime_data(scene, input);
        let mut callback_logs = Vec::new();
        for index in 0..self.instances.len() {
            if self.instances[index].fault.is_some() {
                continue;
            }
            let Some(function) = self.instances[index].on_fixed_update.clone() else {
                continue;
            };
            let entity = self.instances[index].entity;
            let path = self.instances[index].path.clone();
            if let Err(error) = function.call::<()>((entity.0, fixed_dt.max(0.0))) {
                let message = runtime_error_message(entity, &path, &error);
                self.instances[index].fault = Some(message.clone());
                callback_logs.push(ScriptLog::error(message));
            }
        }

        logs.extend(self.take_runtime_data(scene));
        logs.extend(callback_logs);
        scene.update_world_transforms();
        logs
    }

    /// Run `on_late_update(self_id, dt)` callbacks after update, physics and
    /// character/particle simulation have finished for the frame.
    pub fn late_update(
        &mut self,
        scene: &mut Scene,
        input: &InputState,
        dt: f32,
    ) -> Vec<ScriptLog> {
        if self.init_error.is_some() || self.instances.is_empty() {
            return Vec::new();
        }
        self.install_runtime_data(scene, input);
        let mut callback_logs = Vec::new();
        for index in 0..self.instances.len() {
            if self.instances[index].fault.is_some() {
                continue;
            }
            let Some(function) = self.instances[index].on_late_update.clone() else {
                continue;
            };
            let entity = self.instances[index].entity;
            let path = self.instances[index].path.clone();
            if let Err(error) = function.call::<()>((entity.0, dt.max(0.0))) {
                let message = runtime_error_message(entity, &path, &error);
                self.instances[index].fault = Some(message.clone());
                callback_logs.push(ScriptLog::error(message));
            }
        }
        let mut logs = self.take_runtime_data(scene);
        logs.extend(callback_logs);
        scene.update_world_transforms();
        logs
    }

    /// Force a reload of one entity's script from disk. This clears a fault
    /// lock and runs `on_reload` (or `on_start` when no reload hook exists).
    pub fn reload_entity(
        &mut self,
        entity: EntityId,
        scene: &mut Scene,
        input: &InputState,
    ) -> Vec<ScriptLog> {
        let mut logs = self.sync_scripts(scene);
        let indices: Vec<usize> = self
            .instances
            .iter()
            .enumerate()
            .filter(|(_, item)| item.entity == entity)
            .map(|(index, _)| index)
            .collect();
        if indices.is_empty() {
            logs.push(ScriptLog::warn(format!(
                "No active Lua script for entity #{entity}"
            )));
            return logs;
        }

        for index in indices {
            let path = self.instances[index].path.clone();
            match self.reload_instance(index, PendingLifecycle::Reload) {
                Ok(()) => logs.push(ScriptLog::info(format!("Reloaded script: {path}"))),
                Err(error) => logs.push(ScriptLog::error(error)),
            }
        }

        logs.extend(self.execute(scene, input, 0.0, false));
        scene.update_world_transforms();
        logs
    }

    /// Force every active script to reload. Useful for a future "Reload All"
    /// command and for clearing fault locks after external edits.
    pub fn reload_all(&mut self, scene: &mut Scene, input: &InputState) -> Vec<ScriptLog> {
        let mut logs = self.sync_scripts(scene);
        for index in 0..self.instances.len() {
            let path = self.instances[index].path.clone();
            match self.reload_instance(index, PendingLifecycle::Reload) {
                Ok(()) => logs.push(ScriptLog::info(format!("Reloaded script: {path}"))),
                Err(error) => logs.push(ScriptLog::error(error)),
            }
        }
        logs.extend(self.execute(scene, input, 0.0, false));
        scene.update_world_transforms();
        logs
    }

    /// Current Inspector badge state for an entity.
    pub fn status(&self, entity: EntityId) -> ScriptStatus {
        let mut started = false;
        for instance in self.instances.iter().filter(|item| item.entity == entity) {
            if let Some(message) = &instance.fault {
                return ScriptStatus::Error(message.clone());
            }
            started |= instance.started;
        }
        if started {
            ScriptStatus::Running
        } else {
            ScriptStatus::Ready
        }
    }

    /// Status for one specific script attached to an entity.
    pub fn status_for_script(&self, entity: EntityId, path: &str) -> ScriptStatus {
        let Some(instance) = self
            .instances
            .iter()
            .find(|item| item.entity == entity && item.path == path)
        else {
            return ScriptStatus::Ready;
        };
        if let Some(message) = &instance.fault {
            ScriptStatus::Error(message.clone())
        } else if instance.started {
            ScriptStatus::Running
        } else {
            ScriptStatus::Ready
        }
    }

    pub fn active_script_count(&self) -> usize {
        self.instances.len()
    }

    pub fn elapsed_time(&self) -> f32 {
        self.elapsed_time
    }

    /// Current scaled play time (`Time.time`).
    pub fn time(&self) -> f32 {
        self.elapsed_time
    }

    /// Current unscaled real play time (`Time.unscaledTime`).
    pub fn unscaled_time(&self) -> f32 {
        self.unscaled_time
    }

    /// Multiplier applied by hosts to physics and animation deltas.
    pub fn time_scale(&self) -> f32 {
        self.time_scale
    }

    pub fn set_time_scale(&mut self, scale: f32) {
        self.time_scale = scale.clamp(0.0, 10.0);
    }

    /// Convert a raw frame delta into the scaled simulation delta.
    pub fn scaled_delta(&self, dt: f32) -> f32 {
        dt.max(0.0) * self.time_scale
    }

    pub fn set_scene_name(&mut self, name: impl Into<String>) {
        self.scene_name = name.into();
    }

    pub fn scene_name(&self) -> &str {
        &self.scene_name
    }

    pub fn set_viewport_size(&mut self, width: f32, height: f32) {
        self.viewport_size = [width.max(1.0), height.max(1.0)];
    }

    pub fn set_storage_path(&mut self, path: impl Into<PathBuf>) {
        self.storage_path = path.into();
    }

    pub fn cursor_locked(&self) -> bool {
        self.cursor_locked
    }

    pub fn cursor_visible(&self) -> bool {
        self.cursor_visible
    }

    pub fn set_cursor_locked(&mut self, locked: bool) {
        self.cursor_locked = locked;
    }

    pub fn set_cursor_visible(&mut self, visible: bool) {
        self.cursor_visible = visible;
    }

    /// Take a pending `Scene.load` / `Scene.reload` request.
    pub fn take_scene_request(&mut self) -> Option<SceneRequest> {
        self.pending_scene.take()
    }

    /// Lines queued by `Debug.draw_line` / `Debug.draw_ray`.
    pub fn debug_lines(&self) -> Vec<DebugLine> {
        self.debug_lines.iter().map(|entry| entry.line).collect()
    }

    fn install_runtime_data(&mut self, scene: &mut Scene, input: &InputState) {
        let owned_scene = std::mem::replace(scene, Scene::empty());
        self.lua.set_app_data(RuntimeData {
            scene: Some(owned_scene),
            input: input.clone(),
            elapsed_time: self.elapsed_time,
            unscaled_time: self.unscaled_time,
            delta_time: self.delta_time,
            unscaled_delta_time: self.unscaled_delta_time,
            fixed_delta_time: self.fixed_delta_time,
            frame_count: self.frame_count,
            time_scale: self.time_scale,
            scene_name: self.scene_name.clone(),
            viewport_size: self.viewport_size,
            cursor_locked: self.cursor_locked,
            cursor_visible: self.cursor_visible,
            pending_scene: None,
            debug_lines: Vec::new(),
            storage_path: self.storage_path.clone(),
            logs: Vec::new(),
        });
    }

    fn take_runtime_data(&mut self, scene: &mut Scene) -> Vec<ScriptLog> {
        let mut logs = Vec::new();
        if let Some(mut data) = self.lua.app_data_mut::<RuntimeData>() {
            if let Some(owned_scene) = data.scene.take() {
                *scene = owned_scene;
            }
            self.elapsed_time = data.elapsed_time;
            self.time_scale = data.time_scale.clamp(0.0, 10.0);
            self.cursor_locked = data.cursor_locked;
            self.cursor_visible = data.cursor_visible;
            if data.pending_scene.is_some() {
                self.pending_scene = data.pending_scene.take();
            }
            self.debug_lines.extend(data.debug_lines.drain(..));
            logs = std::mem::take(&mut data.logs);
        }
        let _ = self.lua.remove_app_data::<RuntimeData>();
        // `nuts.destroy` removes the scene entity immediately. Drop its script
        // instances before late update so no callback runs after on_destroy.
        let scene_entities: HashSet<EntityId> = scene.entity_ids().into_iter().collect();
        self.instances
            .retain(|instance| scene_entities.contains(&instance.entity));
        self.refresh_script_registry();
        logs
    }

    fn age_debug_lines(&mut self, dt: f32) {
        let dt = dt.max(0.0);
        for entry in &mut self.debug_lines {
            entry.remaining -= dt;
        }
        self.debug_lines.retain(|entry| entry.remaining > 0.0);
    }

    fn reset_lua_runtime_state(&mut self) {
        let _ = self
            .lua
            .load("if _NUTS_RESET_RUNTIME then _NUTS_RESET_RUNTIME() end")
            .exec();
    }

    fn refresh_script_registry(&self) {
        let globals = self.lua.globals();
        let Ok(registry) = globals.get::<Table>("_NUTS_SCRIPT_ENVS") else {
            return;
        };
        let old_keys: Vec<Value> = registry
            .clone()
            .pairs::<Value, Value>()
            .filter_map(|pair| pair.ok().map(|(key, _)| key))
            .collect();
        for key in old_keys {
            let _ = registry.set(key, Value::Nil);
        }
        for instance in &self.instances {
            let Some(environment) = &instance.environment else {
                continue;
            };
            let Ok(entity_list) = registry.get::<Option<Table>>(instance.entity.0) else {
                continue;
            };
            let entity_list = match entity_list {
                Some(list) => list,
                None => {
                    let Ok(new_list) = self.lua.create_table() else {
                        continue;
                    };
                    let _ = registry.set(instance.entity.0, new_list.clone());
                    new_list
                }
            };
            let index = entity_list.raw_len() + 1;
            let _ = entity_list.set(index, environment.clone());
        }
    }

    fn sync_scripts(&mut self, scene: &Scene) -> Vec<ScriptLog> {
        let mut desired: Vec<(EntityId, LuaScript)> = Vec::new();
        for (entity, script) in scene.world().query::<(&EntityId, &LuaScript)>().iter() {
            if scene.is_entity_active(*entity)
                && script.enabled
                && !script.script_path.trim().is_empty()
            {
                desired.push((*entity, script.clone()));
            }
        }
        for (entity, scripts) in scene
            .world()
            .query::<(&EntityId, &ExtraLuaScripts)>()
            .iter()
        {
            for script in &scripts.scripts {
                if scene.is_entity_active(*entity)
                    && script.enabled
                    && !script.script_path.trim().is_empty()
                {
                    desired.push((*entity, script.clone()));
                }
            }
        }
        let mut seen = HashSet::new();
        desired.retain(|(entity, script)| seen.insert((*entity, script.script_path.clone())));
        desired.sort_by(|left, right| {
            left.0
                .cmp(&right.0)
                .then_with(|| left.1.script_path.cmp(&right.1.script_path))
        });

        let mut old_instances = std::mem::take(&mut self.instances);
        let mut next_instances = Vec::with_capacity(desired.len());
        let mut logs = Vec::new();

        for (entity, script) in desired {
            let path = script.script_path.clone();
            let existing = old_instances
                .iter()
                .position(|item| item.entity == entity && item.path == path)
                .map(|index| old_instances.swap_remove(index));

            if let Some(mut instance) = existing {
                if instance.variables == script.variables {
                    next_instances.push(instance);
                    continue;
                }
                // Values changed in the Inspector. Re-run the loaded script so
                // its callbacks see the new `public` table.
                instance = ScriptInstance::new(entity, path, script.variables);
                let modified = script_mtime(&instance.path);
                instance.modified = modified;
                match load_script(&self.lua, entity, &instance.path, &instance.variables) {
                    Ok(loaded) => instance.apply_loaded(loaded, PendingLifecycle::Reload),
                    Err(error) => {
                        instance.fault = Some(error.clone());
                        logs.push(ScriptLog::error(error));
                    }
                }
                next_instances.push(instance);
            } else {
                let mut instance = ScriptInstance::new(entity, path, script.variables);
                instance.modified = script_mtime(&instance.path);
                match load_script(&self.lua, entity, &instance.path, &instance.variables) {
                    Ok(loaded) => instance.apply_loaded(loaded, PendingLifecycle::Start),
                    Err(error) => {
                        instance.fault = Some(error.clone());
                        logs.push(ScriptLog::error(error));
                    }
                }
                next_instances.push(instance);
            }
        }

        self.instances = next_instances;
        logs
    }

    fn reload_changed_scripts(&mut self) -> Vec<ScriptLog> {
        let mut logs = Vec::new();
        for index in 0..self.instances.len() {
            let current = script_mtime(&self.instances[index].path);
            if current == self.instances[index].modified {
                continue;
            }

            let path = self.instances[index].path.clone();
            self.instances[index].modified = current;
            match self.reload_instance(index, PendingLifecycle::Reload) {
                Ok(()) => logs.push(ScriptLog::info(format!("Hot-reloaded script: {path}"))),
                Err(error) => logs.push(ScriptLog::error(error)),
            }
        }
        logs
    }

    fn reload_instance(&mut self, index: usize, lifecycle: PendingLifecycle) -> Result<(), String> {
        let entity = self.instances[index].entity;
        let path = self.instances[index].path.clone();
        let variables = self.instances[index].variables.clone();
        self.instances[index].modified = script_mtime(&path);

        match load_script(&self.lua, entity, &path, &variables) {
            Ok(loaded) => {
                self.instances[index].apply_loaded(loaded, lifecycle);
                Ok(())
            }
            Err(error) => {
                self.instances[index].fault = Some(error.clone());
                self.instances[index].environment = None;
                self.instances[index].on_start = None;
                self.instances[index].on_update = None;
                self.instances[index].on_late_update = None;
                self.instances[index].on_fixed_update = None;
                self.instances[index].on_reload = None;
                self.instances[index].on_destroy = None;
                self.instances[index].on_enable = None;
                self.instances[index].on_disable = None;
                self.instances[index].on_collision = None;
                self.instances[index].on_collision_enter = None;
                self.instances[index].on_collision_stay = None;
                self.instances[index].on_collision_exit = None;
                self.instances[index].on_trigger_enter = None;
                self.instances[index].on_trigger_stay = None;
                self.instances[index].on_trigger_exit = None;
                self.instances[index].on_ui_click = None;
                self.instances[index].on_click = None;
                self.instances[index].on_ui_value_changed = None;
                self.instances[index].on_ui_toggle_changed = None;
                Err(error)
            }
        }
    }

    fn execute(
        &mut self,
        scene: &mut Scene,
        input: &InputState,
        dt: f32,
        run_update: bool,
    ) -> Vec<ScriptLog> {
        self.refresh_script_registry();
        if self.instances.is_empty() {
            return Vec::new();
        }

        self.install_runtime_data(scene, input);
        let mut callback_logs = Vec::new();

        for index in 0..self.instances.len() {
            if self.instances[index].fault.is_some() {
                continue;
            }

            let entity = self.instances[index].entity;
            let path = self.instances[index].path.clone();
            let pending = self.instances[index].pending.take();

            if let Some(lifecycle) = pending {
                let function = match lifecycle {
                    PendingLifecycle::Start => self.instances[index].on_start.clone(),
                    PendingLifecycle::Reload => self.instances[index]
                        .on_reload
                        .clone()
                        .or_else(|| self.instances[index].on_start.clone()),
                };

                if let Some(function) = function {
                    if let Err(error) = function.call::<()>((entity.0,)) {
                        let message = runtime_error_message(entity, &path, &error);
                        self.instances[index].fault = Some(message.clone());
                        callback_logs.push(ScriptLog::error(message));
                        continue;
                    }
                }

                self.instances[index].started = true;
            }

            if !run_update {
                continue;
            }

            let Some(function) = self.instances[index].on_update.clone() else {
                continue;
            };
            if let Err(error) = function.call::<()>((entity.0, dt)) {
                let message = runtime_error_message(entity, &path, &error);
                self.instances[index].fault = Some(message.clone());
                callback_logs.push(ScriptLog::error(message));
            }
        }

        if run_update {
            if let Ok(Some(tick)) = self
                .lua
                .globals()
                .get::<Option<Function>>("_NUTS_TICK_RUNTIME")
            {
                if let Err(error) = tick.call::<()>(dt) {
                    callback_logs.push(ScriptLog::error(format!(
                        "[Lua Error] Timer/Tween tick: {error}"
                    )));
                }
            }
        }

        let mut logs = self.take_runtime_data(scene);
        logs.extend(callback_logs);
        logs
    }

    /// Notify scripts about physics contacts produced by [`Scene::step_physics`].
    ///
    /// Each event calls `on_collision(self_id, other_id, nx, ny, nz, is_trigger)`
    /// on both entities, with the normal inverted for `entity_b` so it always
    /// points away from the entity running the callback. Faults are reported
    /// once and lock the offending script until it is reloaded.
    pub fn dispatch_collisions(
        &mut self,
        scene: &mut Scene,
        input: &InputState,
        events: &[CollisionEvent],
    ) -> Vec<ScriptLog> {
        if self.instances.is_empty() || events.is_empty() || self.init_error.is_some() {
            return Vec::new();
        }

        self.install_runtime_data(scene, input);
        let mut callback_logs = Vec::new();

        for event in events {
            let calls = [
                (event.entity_a, event.entity_b, event.normal),
                (event.entity_b, event.entity_a, -event.normal),
            ];

            for (entity, other, normal) in calls {
                let indices: Vec<usize> = self
                    .instances
                    .iter()
                    .enumerate()
                    .filter(|(_, item)| item.entity == entity)
                    .map(|(index, _)| index)
                    .collect();
                for index in indices {
                    if self.instances[index].fault.is_some() {
                        continue;
                    }
                    let path = self.instances[index].path.clone();
                    let other_object = create_gameobject_proxy(&self.lua, other)
                        .map(mlua::Value::Table)
                        .unwrap_or(mlua::Value::Nil);

                    // Backwards-compatible callback: Enter/Stay only.
                    if event.state != CollisionState::Exit {
                        if let Some(function) = self.instances[index].on_collision.clone() {
                            let arguments = (
                                entity.0,
                                other.0,
                                normal.x,
                                normal.y,
                                normal.z,
                                event.is_trigger,
                                other_object.clone(),
                            );
                            if let Err(error) = function.call::<()>(arguments) {
                                let message = runtime_error_message(entity, &path, &error);
                                self.instances[index].fault = Some(message.clone());
                                callback_logs.push(ScriptLog::error(message));
                                continue;
                            }
                        }
                    }

                    let callback = if event.is_trigger {
                        match event.state {
                            CollisionState::Enter => self.instances[index].on_trigger_enter.clone(),
                            CollisionState::Stay => self.instances[index].on_trigger_stay.clone(),
                            CollisionState::Exit => self.instances[index].on_trigger_exit.clone(),
                        }
                    } else {
                        match event.state {
                            CollisionState::Enter => {
                                self.instances[index].on_collision_enter.clone()
                            }
                            CollisionState::Stay => self.instances[index].on_collision_stay.clone(),
                            CollisionState::Exit => self.instances[index].on_collision_exit.clone(),
                        }
                    };
                    let Some(function) = callback else {
                        continue;
                    };
                    let result = if event.state == CollisionState::Exit {
                        function.call::<()>((entity.0, other.0, other_object.clone()))
                    } else if event.is_trigger {
                        function.call::<()>((entity.0, other.0, other_object.clone()))
                    } else {
                        function.call::<()>((
                            entity.0,
                            other.0,
                            normal.x,
                            normal.y,
                            normal.z,
                            event.impulse,
                            other_object.clone(),
                        ))
                    };
                    if let Err(error) = result {
                        let message = runtime_error_message(entity, &path, &error);
                        self.instances[index].fault = Some(message.clone());
                        callback_logs.push(ScriptLog::error(message));
                    }
                }
            }
        }

        let mut logs = self.take_runtime_data(scene);
        logs.extend(callback_logs);
        logs
    }

    /// Deliver UI events to `on_ui_click`, `on_click`,
    /// `on_ui_value_changed` and `on_ui_toggle_changed` callbacks.
    pub fn dispatch_ui_events(
        &mut self,
        scene: &mut Scene,
        input: &InputState,
        events: &[UiEvent],
    ) -> Vec<ScriptLog> {
        if self.instances.is_empty() || events.is_empty() || self.init_error.is_some() {
            return Vec::new();
        }

        self.install_runtime_data(scene, input);
        let mut callback_logs = Vec::new();

        for event in events {
            match event {
                UiEvent::ButtonClicked {
                    entity_id,
                    name,
                    action,
                } => {
                    for index in 0..self.instances.len() {
                        if self.instances[index].fault.is_some() {
                            continue;
                        }
                        let self_id = self.instances[index].entity;
                        let path = self.instances[index].path.clone();
                        let callback = self.instances[index].on_ui_click.clone();
                        if let Some(function) = callback {
                            let result = function.call::<()>((
                                self_id.0,
                                entity_id.0,
                                name.clone(),
                                action.clone(),
                            ));
                            if let Err(error) = result {
                                let message = runtime_error_message(self_id, &path, &error);
                                self.instances[index].fault = Some(message.clone());
                                callback_logs.push(ScriptLog::error(message));
                                continue;
                            }
                        }
                        if self.instances[index].entity == *entity_id {
                            if let Some(function) = self.instances[index].on_click.clone() {
                                if let Err(error) = function.call::<()>((self_id.0,)) {
                                    let message = runtime_error_message(self_id, &path, &error);
                                    self.instances[index].fault = Some(message.clone());
                                    callback_logs.push(ScriptLog::error(message));
                                }
                            }
                        }
                    }
                }
                UiEvent::SliderChanged {
                    entity_id,
                    name,
                    value,
                } => {
                    for index in 0..self.instances.len() {
                        if self.instances[index].fault.is_some() {
                            continue;
                        }
                        let Some(function) = self.instances[index].on_ui_value_changed.clone()
                        else {
                            continue;
                        };
                        let self_id = self.instances[index].entity;
                        let path = self.instances[index].path.clone();
                        if let Err(error) =
                            function.call::<()>((self_id.0, entity_id.0, *value, name.clone()))
                        {
                            let message = runtime_error_message(self_id, &path, &error);
                            self.instances[index].fault = Some(message.clone());
                            callback_logs.push(ScriptLog::error(message));
                        }
                    }
                }
                UiEvent::ToggleChanged {
                    entity_id,
                    name,
                    is_on,
                } => {
                    for index in 0..self.instances.len() {
                        if self.instances[index].fault.is_some() {
                            continue;
                        }
                        let self_id = self.instances[index].entity;
                        let path = self.instances[index].path.clone();
                        if let Some(function) = self.instances[index].on_ui_value_changed.clone() {
                            if let Err(error) =
                                function.call::<()>((self_id.0, entity_id.0, *is_on, name.clone()))
                            {
                                let message = runtime_error_message(self_id, &path, &error);
                                self.instances[index].fault = Some(message.clone());
                                callback_logs.push(ScriptLog::error(message));
                                continue;
                            }
                        }
                        if let Some(function) = self.instances[index].on_ui_toggle_changed.clone() {
                            if let Err(error) =
                                function.call::<()>((self_id.0, entity_id.0, *is_on, name.clone()))
                            {
                                let message = runtime_error_message(self_id, &path, &error);
                                self.instances[index].fault = Some(message.clone());
                                callback_logs.push(ScriptLog::error(message));
                            }
                        }
                    }
                }
            }
        }

        let mut logs = self.take_runtime_data(scene);
        logs.extend(callback_logs);
        logs
    }

    /// Deliver animation events to `on_animation_event(id, event_name)` on
    /// scripts attached to the emitting entity.
    pub fn dispatch_animation_events(
        &mut self,
        scene: &mut Scene,
        events: &[(EntityId, String)],
    ) -> Vec<ScriptLog> {
        if self.instances.is_empty() || events.is_empty() || self.init_error.is_some() {
            return Vec::new();
        }

        self.install_runtime_data(scene, &InputState::default());
        let mut callback_logs = Vec::new();
        for (entity, event_name) in events {
            let indices: Vec<usize> = self
                .instances
                .iter()
                .enumerate()
                .filter(|(_, instance)| instance.entity == *entity)
                .map(|(index, _)| index)
                .collect();
            for index in indices {
                if self.instances[index].fault.is_some() {
                    continue;
                }
                let Some(function) = self.instances[index].on_animation_event.clone() else {
                    continue;
                };
                let self_id = self.instances[index].entity;
                let path = self.instances[index].path.clone();
                if let Err(error) = function.call::<()>((self_id.0, event_name.clone())) {
                    let message = runtime_error_message(self_id, &path, &error);
                    self.instances[index].fault = Some(message.clone());
                    callback_logs.push(ScriptLog::error(message));
                }
            }
        }

        let mut logs = self.take_runtime_data(scene);
        logs.extend(callback_logs);
        logs
    }
}

/// Editor AI Agent sandbox callback factory.
pub fn agent_sandbox_runner() -> nuts_core::AgentSandboxRunner {
    std::sync::Arc::new(|scene, script_path, target, frames| {
        run_script_sandbox(scene, script_path, target, frames)
    })
}

/// Run a Lua script against a cloned scene for a finite number of frames.
///
/// This is the AI Agent's headless dry-run path. It isolates the script from
/// the active scene, disables every other script, and returns the first Lua
/// runtime error with the frame number and original `:line:` information.
pub fn run_script_sandbox(
    scene: &Scene,
    script_path: &str,
    target_entity_id_or_name: Option<&str>,
    frames: u32,
) -> Result<String, String> {
    if !Path::new(script_path).is_file() {
        return Err(format!("? Sandbox script not found: {script_path}"));
    }

    let mut sandbox = Scene::from_snapshot(scene.snapshot());
    let target = target_entity_id_or_name
        .and_then(|value| {
            value
                .parse::<u64>()
                .ok()
                .map(EntityId)
                .filter(|id| sandbox.find_by_id(*id).is_some())
                .or_else(|| sandbox.find_by_name(value))
        })
        .unwrap_or_else(|| {
            sandbox.create_entity(
                "__AI_SandboxTarget",
                Transform::from_translation(Vec3::ZERO),
            )
        });

    // Keep unrelated project scripts out of the dry run.
    for id in sandbox.entity_ids() {
        let mut scripts = sandbox.scripts_of(id);
        if scripts.is_empty() {
            continue;
        }
        for script in &mut scripts {
            script.enabled = false;
        }
        sandbox.set_entity_scripts(id, scripts);
    }

    let mut scripts = sandbox.scripts_of(target);
    scripts.push(LuaScript {
        script_path: script_path.to_owned(),
        enabled: true,
        ..LuaScript::default()
    });
    sandbox.set_entity_scripts(target, scripts);
    sandbox.update_world_transforms();

    let input = InputState::new();
    let mut runtime = ScriptRuntime::new();
    let mut info_logs: Vec<String> = Vec::new();
    let start_logs = runtime.start(&mut sandbox, &input);
    if let Some(error) = start_logs
        .iter()
        .find(|log| log.level == ScriptLogLevel::Error)
    {
        return Err(format!(
            "? SANDBOX RUNTIME ERROR on frame 0: {}",
            error.message
        ));
    }
    info_logs.extend(
        start_logs
            .into_iter()
            .filter(|log| log.level != ScriptLogLevel::Error)
            .map(|log| log.message),
    );

    let frame_count = frames.max(1).min(120);
    for frame in 1..=frame_count {
        let mut frame_logs = Vec::new();
        // Match the requested sandbox order: update, fixed, late.
        frame_logs.extend(runtime.update(&mut sandbox, &input, 0.016));
        frame_logs.extend(runtime.fixed_update(&mut sandbox, &input, 0.02));
        frame_logs.extend(runtime.late_update(&mut sandbox, &input, 0.016));
        if let Some(error) = frame_logs
            .iter()
            .find(|log| log.level == ScriptLogLevel::Error)
        {
            return Err(format!(
                "? SANDBOX RUNTIME ERROR on frame {frame}: {}",
                error.message
            ));
        }
        info_logs.extend(
            frame_logs
                .into_iter()
                .filter(|log| log.level != ScriptLogLevel::Error)
                .map(|log| format!("frame {frame}: {}", log.message)),
        );
    }

    let tail = info_logs
        .into_iter()
        .rev()
        .take(8)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect::<Vec<_>>()
        .join(" | ");
    Ok(format!(
        "? Sandbox simulation passed ({frame_count} frames executed with 0 runtime errors). Logs: [{tail}]"
    ))
}

impl Default for ScriptRuntime {
    fn default() -> Self {
        Self::new()
    }
}

fn runtime_error_message(entity: EntityId, path: &str, error: &mlua::Error) -> String {
    format!("[Lua Error] Entity #{entity} ({path}): {error}")
}

fn script_mtime(path: &str) -> Option<SystemTime> {
    fs::metadata(Path::new(path))
        .and_then(|metadata| metadata.modified())
        .ok()
}

fn load_script(
    lua: &Lua,
    entity: EntityId,
    path: &str,
    variables: &BTreeMap<String, LuaScriptValue>,
) -> Result<LoadedScript, String> {
    let source = fs::read_to_string(path)
        .map_err(|error| format!("[Lua Error] Failed to read script {path}: {error}"))?;

    let globals = lua.globals();
    let environment = lua
        .create_table()
        .map_err(|error| format!("[Lua Error] Failed to create script environment: {error}"))?;
    let metatable = lua
        .create_table()
        .map_err(|error| format!("[Lua Error] Failed to create script metatable: {error}"))?;
    metatable
        .set("__index", globals)
        .map_err(|error| format!("[Lua Error] Failed to configure script environment: {error}"))?;
    environment.set_metatable(Some(metatable));
    environment
        .set("self_id", entity.0)
        .map_err(|error| format!("[Lua Error] Failed to inject self_id: {error}"))?;

    let self_table = lua
        .create_table()
        .map_err(|error| format!("[Lua Error] Failed to create self table: {error}"))?;
    self_table
        .set("id", entity.0)
        .map_err(|error| format!("[Lua Error] Failed to configure self table: {error}"))?;
    let get_rigidbody = lua
        .create_function(move |lua, _: mlua::Value| create_rigidbody_proxy(lua, entity))
        .map_err(|error| format!("[Lua Error] Failed to create GetRigidbody: {error}"))?;
    self_table
        .set("get_rigidbody", get_rigidbody.clone())
        .map_err(|error| format!("[Lua Error] Failed to bind get_rigidbody: {error}"))?;
    self_table
        .set("GetRigidbody", get_rigidbody)
        .map_err(|error| format!("[Lua Error] Failed to bind GetRigidbody: {error}"))?;
    let get_component = lua
        .create_function(
            move |lua, (_this, name): (mlua::Value, String)| -> mlua::Result<mlua::Value> {
                Ok(component_proxy(lua, entity, &name)?.unwrap_or(mlua::Value::Nil))
            },
        )
        .map_err(|error| format!("[Lua Error] Failed to create GetComponent: {error}"))?;
    self_table
        .set("GetComponent", get_component)
        .map_err(|error| format!("[Lua Error] Failed to bind GetComponent: {error}"))?;
    let look_at = lua
        .create_function(
            move |lua, (_this, target): (mlua::Value, mlua::Value)| -> mlua::Result<bool> {
                let Some(target) = lua_target_position(lua, &target)? else {
                    return Ok(false);
                };
                with_data(lua, |data| Ok(data.scene_mut()?.look_at(entity, target)))
            },
        )
        .map_err(|error| format!("[Lua Error] Failed to create LookAt: {error}"))?;
    self_table
        .set("LookAt", look_at.clone())
        .map_err(|error| format!("[Lua Error] Failed to bind self LookAt: {error}"))?;
    self_table
        .set("look_at", look_at)
        .map_err(|error| format!("[Lua Error] Failed to bind self look_at: {error}"))?;
    let self_gameobject = create_gameobject_proxy(lua, entity)
        .map_err(|error| format!("[Lua Error] Failed to create self GameObject: {error}"))?;
    for key in ["gameobject", "gameObject", "GameObject"] {
        self_table
            .set(key, self_gameobject.clone())
            .map_err(|error| format!("[Lua Error] Failed to bind self GameObject: {error}"))?;
    }

    environment
        .set("self", self_table.clone())
        .map_err(|error| format!("[Lua Error] Failed to inject self: {error}"))?;

    lua.load(&source)
        .set_name(path)
        .set_environment(environment.clone())
        .exec()
        .map_err(|error| format!("[Lua Error] Failed to load script {path}: {error}"))?;

    let public = environment
        .get::<Option<mlua::Table>>("public")
        .map_err(|error| format!("[Lua Error] Invalid public table in {path}: {error}"))?;
    if let Some(public) = public {
        for variable in parse_public_variables(&source) {
            let name = variable.name.as_str();
            let current = public
                .get::<Option<mlua::Value>>(name)
                .map_err(|error| format!("[Lua Error] Invalid public value '{name}': {error}"))?;
            let stored = variables.get(name);
            let replacement = match (&variable.kind, stored) {
                (
                    PublicVariableKind::GameObject | PublicVariableKind::Component(_),
                    Some(value),
                ) if public_value_matches(value, current.as_ref()) => {
                    Some(script_value_to_lua(lua, entity, value).map_err(|error| {
                        format!("[Lua Error] Failed to apply public value '{name}': {error}")
                    })?)
                }
                (PublicVariableKind::GameObject | PublicVariableKind::Component(_), _) => {
                    Some(mlua::Value::Nil)
                }
                (_, Some(value)) if public_value_matches(value, current.as_ref()) => {
                    Some(script_value_to_lua(lua, entity, value).map_err(|error| {
                        format!("[Lua Error] Failed to apply public value '{name}': {error}")
                    })?)
                }
                _ => None,
            };
            if let Some(value) = replacement {
                public.set(name, value).map_err(|error| {
                    format!("[Lua Error] Failed to set public value '{name}': {error}")
                })?;
            }
        }
        self_table
            .set("public", public)
            .map_err(|error| format!("[Lua Error] Failed to bind self.public: {error}"))?;
    }

    let on_start = environment
        .get::<Option<Function>>("on_start")
        .map_err(|error| format!("[Lua Error] Invalid on_start in {path}: {error}"))?;
    let on_update = environment
        .get::<Option<Function>>("on_update")
        .map_err(|error| format!("[Lua Error] Invalid on_update in {path}: {error}"))?;
    let on_late_update = environment
        .get::<Option<Function>>("on_late_update")
        .map_err(|error| format!("[Lua Error] Invalid on_late_update in {path}: {error}"))?;
    let on_fixed_update = environment
        .get::<Option<Function>>("on_fixed_update")
        .map_err(|error| format!("[Lua Error] Invalid on_fixed_update in {path}: {error}"))?;
    let on_fixed_update = if on_fixed_update.is_some() {
        on_fixed_update
    } else {
        environment
            .get::<Option<Function>>("FixedUpdate")
            .map_err(|error| format!("[Lua Error] Invalid FixedUpdate in {path}: {error}"))?
    };
    let on_reload = environment
        .get::<Option<Function>>("on_reload")
        .map_err(|error| format!("[Lua Error] Invalid on_reload in {path}: {error}"))?;
    let on_destroy = environment
        .get::<Option<Function>>("on_destroy")
        .map_err(|error| format!("[Lua Error] Invalid on_destroy in {path}: {error}"))?;
    let on_enable = environment
        .get::<Option<Function>>("on_enable")
        .map_err(|error| format!("[Lua Error] Invalid on_enable in {path}: {error}"))?;
    let on_disable = environment
        .get::<Option<Function>>("on_disable")
        .map_err(|error| format!("[Lua Error] Invalid on_disable in {path}: {error}"))?;
    let on_collision = environment
        .get::<Option<Function>>("on_collision")
        .map_err(|error| format!("[Lua Error] Invalid on_collision in {path}: {error}"))?;
    let on_collision_enter = environment
        .get::<Option<Function>>("on_collision_enter")
        .map_err(|error| format!("[Lua Error] Invalid on_collision_enter in {path}: {error}"))?;
    let on_collision_stay = environment
        .get::<Option<Function>>("on_collision_stay")
        .map_err(|error| format!("[Lua Error] Invalid on_collision_stay in {path}: {error}"))?;
    let on_collision_exit = environment
        .get::<Option<Function>>("on_collision_exit")
        .map_err(|error| format!("[Lua Error] Invalid on_collision_exit in {path}: {error}"))?;
    let on_trigger_enter = environment
        .get::<Option<Function>>("on_trigger_enter")
        .map_err(|error| format!("[Lua Error] Invalid on_trigger_enter in {path}: {error}"))?;
    let on_trigger_stay = environment
        .get::<Option<Function>>("on_trigger_stay")
        .map_err(|error| format!("[Lua Error] Invalid on_trigger_stay in {path}: {error}"))?;
    let on_trigger_exit = environment
        .get::<Option<Function>>("on_trigger_exit")
        .map_err(|error| format!("[Lua Error] Invalid on_trigger_exit in {path}: {error}"))?;
    let on_ui_click = environment
        .get::<Option<Function>>("on_ui_click")
        .map_err(|error| format!("[Lua Error] Invalid on_ui_click in {path}: {error}"))?;
    let on_click = environment
        .get::<Option<Function>>("on_click")
        .map_err(|error| format!("[Lua Error] Invalid on_click in {path}: {error}"))?;
    let on_ui_value_changed = environment
        .get::<Option<Function>>("on_ui_value_changed")
        .map_err(|error| format!("[Lua Error] Invalid on_ui_value_changed in {path}: {error}"))?;
    let on_ui_toggle_changed = environment
        .get::<Option<Function>>("on_ui_toggle_changed")
        .map_err(|error| format!("[Lua Error] Invalid on_ui_toggle_changed in {path}: {error}"))?;
    let on_animation_event = environment
        .get::<Option<Function>>("on_animation_event")
        .map_err(|error| format!("[Lua Error] Invalid on_animation_event in {path}: {error}"))?;

    Ok(LoadedScript {
        environment,
        on_start,
        on_update,
        on_late_update,
        on_fixed_update,
        on_reload,
        on_destroy,
        on_enable,
        on_disable,
        on_collision,
        on_collision_enter,
        on_collision_stay,
        on_collision_exit,
        on_trigger_enter,
        on_trigger_stay,
        on_trigger_exit,
        on_ui_click,
        on_click,
        on_ui_value_changed,
        on_ui_toggle_changed,
        on_animation_event,
    })
}

fn with_data<R>(
    lua: &Lua,
    action: impl FnOnce(&mut RuntimeData) -> mlua::Result<R>,
) -> mlua::Result<R> {
    let mut data = lua.app_data_mut::<RuntimeData>().ok_or_else(|| {
        mlua::Error::runtime("nuts API is only available while a script is running")
    })?;
    action(&mut data)
}

fn checked_entity(scene: &Scene, id: u64) -> mlua::Result<EntityId> {
    let entity = EntityId(id);
    if scene.find_by_id(entity).is_none() {
        return Err(mlua::Error::runtime(format!("entity #{id} does not exist")));
    }
    Ok(entity)
}

fn get_transform(scene: &Scene, entity: EntityId) -> Transform {
    let Some(hecs_entity) = scene.find_by_id(entity) else {
        return Transform::default();
    };
    scene
        .world()
        .get::<&Transform>(hecs_entity)
        .map(|transform| *transform)
        .unwrap_or_default()
}

fn set_transform(scene: &mut Scene, entity: EntityId, transform: Transform) {
    scene.insert_component(entity, transform);
    scene.update_world_transforms();
}

fn get_mesh(scene: &Scene, entity: EntityId) -> Option<MeshRenderer> {
    let hecs_entity = scene.find_by_id(entity)?;
    scene
        .world()
        .get::<&MeshRenderer>(hecs_entity)
        .ok()
        .map(|mesh| (*mesh).clone())
}

fn get_rigid_body(scene: &Scene, entity: EntityId) -> Option<RigidBody> {
    let hecs_entity = scene.find_by_id(entity)?;
    scene
        .world()
        .get::<&RigidBody>(hecs_entity)
        .ok()
        .map(|body| *body)
}

fn get_collider(scene: &Scene, entity: EntityId) -> Option<Collider> {
    let hecs_entity = scene.find_by_id(entity)?;
    scene
        .world()
        .get::<&Collider>(hecs_entity)
        .ok()
        .map(|collider| *collider)
}

fn ui_text_of(scene: &Scene, entity: EntityId) -> Option<UiText> {
    let hecs_entity = scene.find_by_id(entity)?;
    scene
        .world()
        .get::<&UiText>(hecs_entity)
        .ok()
        .map(|value| (*value).clone())
}

fn ui_image_of(scene: &Scene, entity: EntityId) -> Option<UiImage> {
    let hecs_entity = scene.find_by_id(entity)?;
    scene
        .world()
        .get::<&UiImage>(hecs_entity)
        .ok()
        .map(|value| (*value).clone())
}

fn ui_slider_of(scene: &Scene, entity: EntityId) -> Option<UiSlider> {
    let hecs_entity = scene.find_by_id(entity)?;
    scene
        .world()
        .get::<&UiSlider>(hecs_entity)
        .ok()
        .map(|value| (*value).clone())
}

fn ui_toggle_of(scene: &Scene, entity: EntityId) -> Option<UiToggle> {
    let hecs_entity = scene.find_by_id(entity)?;
    scene
        .world()
        .get::<&UiToggle>(hecs_entity)
        .ok()
        .map(|value| (*value).clone())
}

fn ui_button_of(scene: &Scene, entity: EntityId) -> Option<UiButton> {
    let hecs_entity = scene.find_by_id(entity)?;
    scene
        .world()
        .get::<&UiButton>(hecs_entity)
        .ok()
        .map(|value| (*value).clone())
}

fn set_ui_button_interactable_of(scene: &mut Scene, entity: EntityId, interactable: bool) {
    if let Some(mut button) = ui_button_of(scene, entity) {
        button.interactable = interactable;
        scene.insert_component(entity, button);
    }
}

fn ui_rect_of(scene: &Scene, entity: EntityId) -> Option<RectTransform> {
    let hecs_entity = scene.find_by_id(entity)?;
    scene
        .world()
        .get::<&RectTransform>(hecs_entity)
        .ok()
        .map(|value| (*value).clone())
}

fn set_ui_text_of(scene: &mut Scene, entity: EntityId, value: String) {
    if let Some(mut text) = ui_text_of(scene, entity) {
        text.text = value;
        scene.insert_component(entity, text);
    }
}

fn set_ui_text_color_of(scene: &mut Scene, entity: EntityId, color: [f32; 4]) {
    if let Some(mut text) = ui_text_of(scene, entity) {
        text.color = color;
        scene.insert_component(entity, text);
    }
}

fn set_ui_image_color_of(scene: &mut Scene, entity: EntityId, color: [f32; 4]) {
    if let Some(mut image) = ui_image_of(scene, entity) {
        image.color = color;
        scene.insert_component(entity, image);
    }
}

fn set_ui_image_texture_of(scene: &mut Scene, entity: EntityId, path: Option<String>) {
    if let Some(mut image) = ui_image_of(scene, entity) {
        image.texture_path = path.filter(|path| !path.trim().is_empty());
        scene.insert_component(entity, image);
    }
}

fn ui_fill_amount_of(scene: &Scene, entity: EntityId) -> Option<f32> {
    let image = ui_image_of(scene, entity)?;
    match image.image_type {
        UiImageType::Filled { fill_amount, .. } => Some(fill_amount.clamp(0.0, 1.0)),
        _ => None,
    }
}

fn set_ui_fill_amount_of(scene: &mut Scene, entity: EntityId, amount: f32) {
    if let Some(mut image) = ui_image_of(scene, entity) {
        match &mut image.image_type {
            UiImageType::Filled { fill_amount, .. } => *fill_amount = amount.clamp(0.0, 1.0),
            _ => {
                image.image_type = UiImageType::Filled {
                    fill_method: UiFillMethod::Horizontal,
                    fill_amount: amount.clamp(0.0, 1.0),
                }
            }
        }
        scene.insert_component(entity, image);
    }
}

fn set_ui_slider_value_of(scene: &mut Scene, entity: EntityId, value: f32) {
    if let Some(mut slider) = ui_slider_of(scene, entity) {
        let min = slider.min_value.min(slider.max_value);
        let max = slider.min_value.max(slider.max_value);
        let mut value = value.clamp(min, max);
        if slider.whole_numbers {
            value = value.round();
        }
        slider.value = value;
        scene.insert_component(entity, slider);
    }
}

fn set_ui_toggle_state_of(scene: &mut Scene, entity: EntityId, is_on: bool) {
    if let Some(mut toggle) = ui_toggle_of(scene, entity) {
        toggle.is_on = is_on;
        scene.insert_component(entity, toggle);
    }
}

fn set_ui_anchored_position_of(scene: &mut Scene, entity: EntityId, value: glam::Vec2) {
    if let Some(mut rect) = ui_rect_of(scene, entity) {
        rect.anchored_position = value;
        scene.insert_component(entity, rect);
    }
}

fn set_ui_size_delta_of(scene: &mut Scene, entity: EntityId, value: glam::Vec2) {
    if let Some(mut rect) = ui_rect_of(scene, entity) {
        rect.size_delta = value;
        scene.insert_component(entity, rect);
    }
}

fn set_ui_visible_of(scene: &mut Scene, entity: EntityId, visible: bool) {
    if let Some(mut rect) = ui_rect_of(scene, entity) {
        rect.visible = visible;
        scene.insert_component(entity, rect);
    }
}

fn get_particle_emitter(scene: &Scene, entity: EntityId) -> Option<ParticleEmitter> {
    let hecs_entity = scene.find_by_id(entity)?;
    scene
        .world()
        .get::<&ParticleEmitter>(hecs_entity)
        .ok()
        .map(|emitter| (*emitter).clone())
}

fn get_light(scene: &Scene, entity: EntityId) -> Option<LightComponent> {
    let hecs_entity = scene.find_by_id(entity)?;
    scene
        .world()
        .get::<&LightComponent>(hecs_entity)
        .ok()
        .map(|light| *light)
}

fn update_light(
    scene: &mut Scene,
    entity: EntityId,
    id: u64,
    update: impl FnOnce(&mut LightComponent),
) -> mlua::Result<()> {
    let mut light = get_light(scene, entity)
        .ok_or_else(|| mlua::Error::runtime(format!("entity #{id} has no LightComponent")))?;
    update(&mut light);
    scene.insert_component(entity, light);
    Ok(())
}

/// Parse a mouse button name (`"left"`, `"right"`, ...) or 0-based index.
fn mouse_button_from_value(value: &mlua::Value) -> Option<MouseButton> {
    if let Some(name) = value.as_string() {
        if let Ok(name) = name.to_str() {
            return match name.trim().to_ascii_lowercase().as_str() {
                "left" | "primary" | "lmb" | "0" => Some(MouseButton::Left),
                "right" | "secondary" | "rmb" | "1" => Some(MouseButton::Right),
                "middle" | "mmb" | "2" => Some(MouseButton::Middle),
                "back" | "3" => Some(MouseButton::Back),
                "forward" | "4" => Some(MouseButton::Forward),
                _ => None,
            };
        }
    }
    match value.as_integer()? {
        0 => Some(MouseButton::Left),
        1 => Some(MouseButton::Right),
        2 => Some(MouseButton::Middle),
        3 => Some(MouseButton::Back),
        4 => Some(MouseButton::Forward),
        _ => None,
    }
}

/// Parse an Inspector body type name used by `nuts.add_rigidbody`.
fn body_type_from_name(name: &str) -> Option<BodyType> {
    match name.trim().to_ascii_lowercase().as_str() {
        "static" => Some(BodyType::Static),
        "dynamic" => Some(BodyType::Dynamic),
        "kinematic" => Some(BodyType::Kinematic),
        _ => None,
    }
}

fn primitive_from_name(name: &str) -> Option<PrimitiveKind> {
    match name.trim().to_ascii_lowercase().as_str() {
        "cube" => Some(PrimitiveKind::Cube),
        "plane" => Some(PrimitiveKind::Plane),
        "spritequad" | "sprite_quad" | "sprite quad" => Some(PrimitiveKind::SpriteQuad),
        _ => None,
    }
}

fn primitive_color(primitive: PrimitiveKind) -> [f32; 4] {
    match primitive {
        PrimitiveKind::Cube => [0.35, 0.62, 1.0, 1.0],
        PrimitiveKind::Plane => [0.36, 0.40, 0.46, 1.0],
        PrimitiveKind::SpriteQuad => [1.0, 0.55, 0.2, 1.0],
    }
}

fn quality_key(key: &str) -> String {
    key.chars()
        .filter(|character| *character != '_')
        .flat_map(char::to_lowercase)
        .collect()
}

fn quality_get(lua: &Lua, key: &str) -> mlua::Result<mlua::Value> {
    with_data(lua, |data| {
        let environment = data.scene()?.environment;
        let value = match quality_key(key).as_str() {
            "shadowsenabled" => mlua::Value::Boolean(environment.shadows_enabled),
            "shadowdistance" => mlua::Value::Number(environment.shadow_distance as f64),
            "shadowresolution" => mlua::Value::Integer(environment.shadow_resolution as i64),
            "shadowfilter" => {
                mlua::Value::String(lua.create_string(environment.shadow_filter.name())?)
            }
            "shadowbias" => mlua::Value::Number(environment.shadow_bias as f64),
            "shadownormalbias" => mlua::Value::Number(environment.shadow_normal_bias as f64),
            "shadowcascadecount" => mlua::Value::Integer(environment.shadow_cascade_count as i64),
            "shadowcascadesplitlambda" => {
                mlua::Value::Number(environment.shadow_cascade_split_lambda as f64)
            }
            "shadowcascadeblend" => mlua::Value::Number(environment.shadow_cascade_blend as f64),
            "debugvisualizecascades" => mlua::Value::Boolean(environment.debug_visualize_cascades),
            "bloom" | "bloomenabled" => mlua::Value::Boolean(environment.bloom_enabled),
            "bloomthreshold" => mlua::Value::Number(environment.bloom_threshold as f64),
            "bloomsoftknee" => mlua::Value::Number(environment.bloom_soft_knee as f64),
            "bloomintensity" => mlua::Value::Number(environment.bloom_intensity as f64),
            "bloomradius" => mlua::Value::Number(environment.bloom_radius as f64),
            "bloommipcount" => mlua::Value::Integer(environment.bloom_mip_count as i64),
            "maxactivelights" => mlua::Value::Integer(environment.max_active_lights as i64),
            "maxlightdistance" => mlua::Value::Number(environment.max_light_distance as f64),
            "iblreflections" | "iblreflectionsenabled" => {
                mlua::Value::Boolean(environment.ibl_reflections_enabled)
            }
            "reflectionintensity" => mlua::Value::Number(environment.reflection_intensity as f64),
            "ambientintensity" => mlua::Value::Number(environment.ambient_intensity as f64),
            "renderscale" => mlua::Value::Number(environment.render_scale as f64),
            "detaildistancemultiplier" => {
                mlua::Value::Number(environment.detail_distance_multiplier as f64)
            }
            "tonemapping" => {
                mlua::Value::String(lua.create_string(environment.tonemapping.name())?)
            }
            "exposure" => mlua::Value::Number(environment.exposure as f64),
            "contrast" => mlua::Value::Number(environment.contrast as f64),
            "saturation" => mlua::Value::Number(environment.saturation as f64),
            "fogenabled" => mlua::Value::Boolean(environment.fog_enabled),
            "fogdensity" => mlua::Value::Number(environment.fog_density as f64),
            _ => mlua::Value::Nil,
        };
        Ok(value)
    })
}

fn quality_set(lua: &Lua, key: &str, value: mlua::Value) -> mlua::Result<()> {
    with_data(lua, |data| {
        let scene = data.scene_mut()?;
        let mut environment = scene.environment;
        let normalized = quality_key(key);
        let number = value_number(&value);
        let boolean = value_bool(&value);
        let text = value
            .as_string()
            .and_then(|value| value.to_str().ok().map(|value| value.to_string()));
        match normalized.as_str() {
            "shadowsenabled" => {
                environment.shadows_enabled = boolean.ok_or_else(|| {
                    mlua::Error::runtime("QualitySettings.shadowsEnabled expects a boolean")
                })?;
            }
            "shadowdistance" => {
                environment.shadow_distance = number.ok_or_else(|| {
                    mlua::Error::runtime("QualitySettings.shadowDistance expects a number")
                })?;
            }
            "shadowresolution" => {
                environment.shadow_resolution = number.ok_or_else(|| {
                    mlua::Error::runtime("QualitySettings.shadowResolution expects a number")
                })? as u32;
            }
            "shadowfilter" => {
                environment.shadow_filter = text
                    .as_deref()
                    .and_then(ShadowFilterMode::from_name)
                    .or_else(|| {
                        number.and_then(|value| match value as u32 {
                            0 => Some(ShadowFilterMode::Hard),
                            1 => Some(ShadowFilterMode::MediumPoisson),
                            2 => Some(ShadowFilterMode::SoftPcf),
                            _ => None,
                        })
                    })
                    .ok_or_else(|| {
                        mlua::Error::runtime(
                            "QualitySettings.shadowFilter expects Hard, MediumPoisson or SoftPcf",
                        )
                    })?;
            }
            "shadowbias" => {
                environment.shadow_bias = number.ok_or_else(|| {
                    mlua::Error::runtime("QualitySettings.shadowBias expects a number")
                })?;
            }
            "shadownormalbias" => {
                environment.shadow_normal_bias = number.ok_or_else(|| {
                    mlua::Error::runtime("QualitySettings.shadowNormalBias expects a number")
                })?;
            }
            "shadowcascadecount" => {
                environment.shadow_cascade_count = number.ok_or_else(|| {
                    mlua::Error::runtime("QualitySettings.shadowCascadeCount expects a number")
                })? as u32;
            }
            "shadowcascadesplitlambda" => {
                environment.shadow_cascade_split_lambda = number.ok_or_else(|| {
                    mlua::Error::runtime(
                        "QualitySettings.shadowCascadeSplitLambda expects a number",
                    )
                })?;
            }
            "shadowcascadeblend" => {
                environment.shadow_cascade_blend = number.ok_or_else(|| {
                    mlua::Error::runtime("QualitySettings.shadowCascadeBlend expects a number")
                })?;
            }
            "debugvisualizecascades" => {
                environment.debug_visualize_cascades = boolean.ok_or_else(|| {
                    mlua::Error::runtime("QualitySettings.debugVisualizeCascades expects a boolean")
                })?;
            }
            "bloom" | "bloomenabled" => {
                environment.bloom_enabled = boolean.ok_or_else(|| {
                    mlua::Error::runtime("QualitySettings.bloomEnabled expects a boolean")
                })?;
            }
            "bloomthreshold" => {
                environment.bloom_threshold = number.ok_or_else(|| {
                    mlua::Error::runtime("QualitySettings.bloomThreshold expects a number")
                })?;
            }
            "bloomsoftknee" => {
                environment.bloom_soft_knee = number.ok_or_else(|| {
                    mlua::Error::runtime("QualitySettings.bloomSoftKnee expects a number")
                })?;
            }
            "bloomintensity" => {
                environment.bloom_intensity = number.ok_or_else(|| {
                    mlua::Error::runtime("QualitySettings.bloomIntensity expects a number")
                })?;
            }
            "bloomradius" => {
                environment.bloom_radius = number.ok_or_else(|| {
                    mlua::Error::runtime("QualitySettings.bloomRadius expects a number")
                })?;
            }
            "bloommipcount" => {
                environment.bloom_mip_count = number.ok_or_else(|| {
                    mlua::Error::runtime("QualitySettings.bloomMipCount expects a number")
                })? as u32;
            }
            "maxactivelights" => {
                environment.max_active_lights = number.ok_or_else(|| {
                    mlua::Error::runtime("QualitySettings.maxActiveLights expects a number")
                })? as u32;
            }
            "maxlightdistance" => {
                environment.max_light_distance = number.ok_or_else(|| {
                    mlua::Error::runtime("QualitySettings.maxLightDistance expects a number")
                })?;
            }
            "iblreflections" | "iblreflectionsenabled" => {
                environment.ibl_reflections_enabled = boolean.ok_or_else(|| {
                    mlua::Error::runtime("QualitySettings.iblReflections expects a boolean")
                })?;
            }
            "reflectionintensity" => {
                environment.reflection_intensity = number.ok_or_else(|| {
                    mlua::Error::runtime("QualitySettings.reflectionIntensity expects a number")
                })?;
            }
            "ambientintensity" => {
                environment.ambient_intensity = number.ok_or_else(|| {
                    mlua::Error::runtime("QualitySettings.ambientIntensity expects a number")
                })?;
            }
            "renderscale" => {
                environment.render_scale = number.ok_or_else(|| {
                    mlua::Error::runtime("QualitySettings.renderScale expects a number")
                })?;
            }
            "detaildistancemultiplier" => {
                environment.detail_distance_multiplier = number.ok_or_else(|| {
                    mlua::Error::runtime(
                        "QualitySettings.detailDistanceMultiplier expects a number",
                    )
                })?;
            }
            "tonemapping" => {
                environment.tonemapping = text
                    .as_deref()
                    .and_then(TonemappingMode::from_name)
                    .or_else(|| {
                        number.and_then(|value| match value as u32 {
                            0 => Some(TonemappingMode::None),
                            1 => Some(TonemappingMode::Reinhard),
                            2 => Some(TonemappingMode::AcesFilmic),
                            _ => None,
                        })
                    })
                    .ok_or_else(|| {
                        mlua::Error::runtime(
                            "QualitySettings.tonemapping expects None, Reinhard or AcesFilmic",
                        )
                    })?;
            }
            "exposure" => {
                environment.exposure = number.ok_or_else(|| {
                    mlua::Error::runtime("QualitySettings.exposure expects a number")
                })?;
            }
            "contrast" => {
                environment.contrast = number.ok_or_else(|| {
                    mlua::Error::runtime("QualitySettings.contrast expects a number")
                })?;
            }
            "saturation" => {
                environment.saturation = number.ok_or_else(|| {
                    mlua::Error::runtime("QualitySettings.saturation expects a number")
                })?;
            }
            "fogenabled" => {
                environment.fog_enabled = boolean.ok_or_else(|| {
                    mlua::Error::runtime("QualitySettings.fogEnabled expects a boolean")
                })?;
            }
            "fogdensity" => {
                environment.fog_density = number.ok_or_else(|| {
                    mlua::Error::runtime("QualitySettings.fogDensity expects a number")
                })?;
            }
            _ => {
                return Err(mlua::Error::runtime(format!(
                    "unknown QualitySettings field '{key}'"
                )));
            }
        }
        scene.environment = environment.clamped();
        Ok(())
    })
}

fn quality_preset(lua: &Lua, name: String) -> mlua::Result<()> {
    with_data(lua, |data| {
        let scene = data.scene_mut()?;
        let mut environment = scene.environment;
        environment.apply_preset(&name);
        scene.environment = environment.clamped();
        Ok(())
    })
}

fn quality_save(lua: &Lua, path: Option<String>) -> mlua::Result<bool> {
    let path = path.unwrap_or_else(|| "user_graphics_settings.ron".to_owned());
    with_data(lua, |data| {
        data.scene()?
            .environment
            .save_user_settings(Path::new(&path))
            .map_err(|error| mlua::Error::runtime(error.to_string()))?;
        Ok(true)
    })
}

fn quality_load(lua: &Lua, path: Option<String>) -> mlua::Result<bool> {
    let path = path.unwrap_or_else(|| "user_graphics_settings.ron".to_owned());
    let environment = EnvironmentSettings::load_user_settings(Path::new(&path))
        .map_err(|error| mlua::Error::runtime(error.to_string()))?;
    with_data(lua, |data| {
        data.scene_mut()?.environment = environment;
        Ok(true)
    })
}

fn lua_animation_index(asset: &CharacterAsset, value: &mlua::Value) -> Option<usize> {
    if let Some(name) = value.as_string().and_then(|name| name.to_str().ok()) {
        return asset.find_animation_index(&name);
    }
    value_number(value)
        .map(|index| index.max(0.0) as usize)
        .filter(|index| *index < asset.animations.len())
}

fn play_character_animation(
    lua: &Lua,
    id: u64,
    animation: mlua::Value,
    transition_time: Option<f32>,
    loop_override: Option<mlua::Value>,
) -> mlua::Result<i64> {
    with_data(lua, |data| {
        let (path, mut component) = {
            let scene = data.scene()?;
            let Some(entity) = scene.find_by_id(EntityId(id)) else {
                return Ok(-1);
            };
            let Ok(component) = scene.world().get::<&CharacterComponent>(entity) else {
                return Ok(-1);
            };
            (component.character_path.clone(), (*component).clone())
        };
        if path.trim().is_empty() {
            return Ok(-1);
        }
        let asset = load_character_cached(Path::new("."), &path)
            .map_err(|error| mlua::Error::runtime(error.to_string()))?;
        let index = if animation.is_nil() {
            if component.active_animation_index < asset.animations.len() {
                Some(component.active_animation_index)
            } else {
                asset.default_animation_index()
            }
        } else {
            lua_animation_index(&asset, &animation)
        };
        let Some(index) = index else {
            return Ok(-1);
        };
        let loop_override = loop_override.and_then(|value| {
            value_bool(&value).or_else(|| value_number(&value).map(|number| number > 0.5))
        });
        let Some(index) = component.play_animation_by_index(
            &asset,
            index,
            transition_time.unwrap_or(DEFAULT_ANIMATION_TRANSITION),
            loop_override,
        ) else {
            return Ok(-1);
        };
        data.scene_mut()?.insert_component(EntityId(id), component);
        Ok(index as i64)
    })
}

fn stop_character_animation(lua: &Lua, id: u64) -> mlua::Result<bool> {
    with_data(lua, |data| {
        let (path, mut component) = {
            let scene = data.scene()?;
            let Some(entity) = scene.find_by_id(EntityId(id)) else {
                return Ok(false);
            };
            let Ok(component) = scene.world().get::<&CharacterComponent>(entity) else {
                return Ok(false);
            };
            (component.character_path.clone(), (*component).clone())
        };
        if path.trim().is_empty() {
            return Ok(false);
        }
        let asset = load_character_cached(Path::new("."), &path)
            .map_err(|error| mlua::Error::runtime(error.to_string()))?;
        component.stop_animation(&asset);
        data.scene_mut()?.insert_component(EntityId(id), component);
        Ok(true)
    })
}

fn character_animation_names(lua: &Lua, id: u64) -> mlua::Result<mlua::Table> {
    let path = with_data(lua, |data| {
        let scene = data.scene()?;
        let Some(entity) = scene.find_by_id(EntityId(id)) else {
            return Ok(None);
        };
        let Ok(component) = scene.world().get::<&CharacterComponent>(entity) else {
            return Ok(None);
        };
        Ok(Some(component.character_path.clone()))
    })?;
    let table = lua.create_table()?;
    let Some(path) = path.filter(|path| !path.trim().is_empty()) else {
        return Ok(table);
    };
    let asset = load_character_cached(Path::new("."), &path)
        .map_err(|error| mlua::Error::runtime(error.to_string()))?;
    for (index, clip) in asset.animations.iter().enumerate() {
        table.set(index + 1, clip.name.clone())?;
    }
    Ok(table)
}

fn current_character_animation(lua: &Lua, id: u64) -> mlua::Result<mlua::Value> {
    let current = with_data(lua, |data| {
        let scene = data.scene()?;
        let Some(entity) = scene.find_by_id(EntityId(id)) else {
            return Ok(None);
        };
        let Ok(component) = scene.world().get::<&CharacterComponent>(entity) else {
            return Ok(None);
        };
        Ok(Some((
            component.character_path.clone(),
            component.active_animation_index,
        )))
    })?;
    let Some((path, index)) = current.filter(|(path, _)| !path.trim().is_empty()) else {
        return Ok(mlua::Value::Nil);
    };
    let asset = load_character_cached(Path::new("."), &path)
        .map_err(|error| mlua::Error::runtime(error.to_string()))?;
    match asset.animations.get(index) {
        Some(clip) => Ok(mlua::Value::String(lua.create_string(&clip.name)?)),
        None => Ok(mlua::Value::Nil),
    }
}

fn character_animation_finished(lua: &Lua, id: u64) -> mlua::Result<bool> {
    with_data(lua, |data| {
        let scene = data.scene()?;
        let Some(entity) = scene.find_by_id(EntityId(id)) else {
            return Ok(false);
        };
        let Ok(component) = scene.world().get::<&CharacterComponent>(entity) else {
            return Ok(false);
        };
        Ok(component.is_animation_finished())
    })
}

fn install_character_animation_api(lua: &Lua, nuts: &mlua::Table) -> mlua::Result<()> {
    let play = lua.create_function(
        |lua,
         (id, animation, transition, looping): (
            u64,
            mlua::Value,
            Option<f32>,
            Option<mlua::Value>,
        )| { play_character_animation(lua, id, animation, transition, looping) },
    )?;
    nuts.set("play_animation", play.clone())?;
    nuts.set("playanimation", play)?;
    nuts.set(
        "stop_animation",
        lua.create_function(|lua, id: u64| stop_character_animation(lua, id))?,
    )?;
    nuts.set(
        "get_animation_names",
        lua.create_function(|lua, id: u64| character_animation_names(lua, id))?,
    )?;
    nuts.set(
        "get_current_animation",
        lua.create_function(|lua, id: u64| current_character_animation(lua, id))?,
    )?;
    nuts.set(
        "is_animation_finished",
        lua.create_function(|lua, id: u64| character_animation_finished(lua, id))?,
    )?;
    Ok(())
}

fn install_quality_api(lua: &Lua, nuts: &mlua::Table) -> mlua::Result<()> {
    let quality = lua.create_table()?;
    let apply_preset =
        lua.create_function(|lua, (_this, name): (mlua::Value, String)| quality_preset(lua, name))?;
    quality.set("ApplyPreset", apply_preset.clone())?;
    quality.set("apply_preset", apply_preset)?;
    let save = lua.create_function(|lua, (_this, path): (mlua::Value, Option<String>)| {
        quality_save(lua, path)
    })?;
    quality.set("SaveUserSettings", save.clone())?;
    quality.set("save_user_settings", save)?;
    let load = lua.create_function(|lua, (_this, path): (mlua::Value, Option<String>)| {
        quality_load(lua, path)
    })?;
    quality.set("LoadUserSettings", load.clone())?;
    quality.set("load_user_settings", load)?;
    let meta = lua.create_table()?;
    meta.set(
        "__index",
        lua.create_function(|lua, (_this, key): (mlua::Value, String)| quality_get(lua, &key))?,
    )?;
    meta.set(
        "__newindex",
        lua.create_function(
            |lua, (_this, key, value): (mlua::Value, String, mlua::Value)| {
                quality_set(lua, &key, value)
            },
        )?,
    )?;
    quality.set_metatable(Some(meta));
    lua.globals().set("QualitySettings", quality)?;

    nuts.set(
        "apply_graphics_preset",
        lua.create_function(|lua, name: String| quality_preset(lua, name))?,
    )?;
    nuts.set(
        "save_user_graphics_settings",
        lua.create_function(|lua, path: Option<String>| quality_save(lua, path))?,
    )?;
    nuts.set(
        "load_user_graphics_settings",
        lua.create_function(|lua, path: Option<String>| quality_load(lua, path))?,
    )?;
    nuts.set(
        "get_shadow_distance",
        lua.create_function(|lua, ()| quality_get(lua, "shadowDistance"))?,
    )?;
    nuts.set(
        "set_shadow_distance",
        lua.create_function(|lua, value: f32| {
            quality_set(lua, "shadowDistance", mlua::Value::Number(value as f64))
        })?,
    )?;
    nuts.set(
        "get_shadow_resolution",
        lua.create_function(|lua, ()| quality_get(lua, "shadowResolution"))?,
    )?;
    nuts.set(
        "set_shadow_resolution",
        lua.create_function(|lua, value: u32| {
            quality_set(lua, "shadowResolution", mlua::Value::Integer(value as i64))
        })?,
    )?;
    nuts.set(
        "get_shadow_filter",
        lua.create_function(|lua, ()| quality_get(lua, "shadowFilter"))?,
    )?;
    nuts.set(
        "set_shadow_filter",
        lua.create_function(|lua, value: String| {
            quality_set(
                lua,
                "shadowFilter",
                mlua::Value::String(lua.create_string(&value)?),
            )
        })?,
    )?;
    nuts.set(
        "get_max_active_lights",
        lua.create_function(|lua, ()| quality_get(lua, "maxActiveLights"))?,
    )?;
    nuts.set(
        "set_max_active_lights",
        lua.create_function(|lua, value: u32| {
            quality_set(lua, "maxActiveLights", mlua::Value::Integer(value as i64))
        })?,
    )?;
    nuts.set(
        "get_max_light_distance",
        lua.create_function(|lua, ()| quality_get(lua, "maxLightDistance"))?,
    )?;
    nuts.set(
        "set_max_light_distance",
        lua.create_function(|lua, value: f32| {
            quality_set(lua, "maxLightDistance", mlua::Value::Number(value as f64))
        })?,
    )?;
    nuts.set(
        "get_render_scale",
        lua.create_function(|lua, ()| quality_get(lua, "renderScale"))?,
    )?;
    nuts.set(
        "set_render_scale",
        lua.create_function(|lua, value: f32| {
            quality_set(lua, "renderScale", mlua::Value::Number(value as f64))
        })?,
    )?;
    nuts.set(
        "get_detail_distance_multiplier",
        lua.create_function(|lua, ()| quality_get(lua, "detailDistanceMultiplier"))?,
    )?;
    nuts.set(
        "set_detail_distance_multiplier",
        lua.create_function(|lua, value: f32| {
            quality_set(
                lua,
                "detailDistanceMultiplier",
                mlua::Value::Number(value as f64),
            )
        })?,
    )?;
    nuts.set(
        "set_ibl_reflections",
        lua.create_function(|lua, (enabled, intensity): (bool, Option<f32>)| {
            quality_set(lua, "iblReflections", mlua::Value::Boolean(enabled))?;
            if let Some(intensity) = intensity {
                quality_set(
                    lua,
                    "reflectionIntensity",
                    mlua::Value::Number(intensity as f64),
                )?;
            }
            Ok(())
        })?,
    )?;
    nuts.set(
        "set_tonemapping",
        lua.create_function(|lua, value: String| {
            quality_set(
                lua,
                "tonemapping",
                mlua::Value::String(lua.create_string(&value)?),
            )
        })?,
    )?;
    nuts.set(
        "set_color_grading",
        lua.create_function(|lua, (exposure, contrast, saturation): (f32, f32, f32)| {
            quality_set(lua, "exposure", mlua::Value::Number(exposure as f64))?;
            quality_set(lua, "contrast", mlua::Value::Number(contrast as f64))?;
            quality_set(lua, "saturation", mlua::Value::Number(saturation as f64))?;
            Ok(())
        })?,
    )?;
    Ok(())
}

/// Install the global `nuts` table on a Lua state.
///
/// Every function reads and writes the active [`Scene`] through
/// [`RuntimeData`] application data, so hosts set that data before invoking
/// Lua callbacks (see [`RuntimeData::new`]).
fn scene_world_matrix(scene: &Scene, id: EntityId) -> Option<Mat4> {
    let entity = scene.find_by_id(id)?;
    scene
        .world()
        .get::<&WorldTransform>(entity)
        .ok()
        .map(|world| world.0)
}

fn scene_world_rotation(scene: &Scene, id: EntityId) -> Quat {
    scene_world_matrix(scene, id)
        .map(|matrix| matrix.to_scale_rotation_translation().1)
        .unwrap_or_else(|| get_transform(scene, id).rotation_quat())
}

fn set_world_position(scene: &mut Scene, id: EntityId, world_position: Vec3) {
    let local = scene
        .parent_of(id)
        .and_then(|parent| scene_world_matrix(scene, parent))
        .map(|parent_world| parent_world.inverse().transform_point3(world_position))
        .unwrap_or(world_position);
    let mut transform = get_transform(scene, id);
    transform.position = local;
    set_transform(scene, id, transform);
    scene.update_world_transforms();
}

fn set_parent_preserving_world(
    scene: &mut Scene,
    child: EntityId,
    parent: Option<EntityId>,
    keep_world: bool,
) -> bool {
    let previous_world = keep_world
        .then(|| scene_world_matrix(scene, child))
        .flatten();
    if !scene.set_parent(child, parent) {
        return false;
    }
    scene.update_world_transforms();
    if let Some(world) = previous_world {
        let local = parent
            .and_then(|parent| scene_world_matrix(scene, parent))
            .map(|parent_world| parent_world.inverse() * world)
            .unwrap_or(world);
        let (scale, rotation, position) = local.to_scale_rotation_translation();
        let (x, y, z) = rotation.to_euler(glam::EulerRot::XYZ);
        scene.insert_component(
            child,
            Transform {
                position,
                rotation_euler_deg: Vec3::new(x.to_degrees(), y.to_degrees(), z.to_degrees()),
                scale,
            },
        );
        scene.update_world_transforms();
    }
    true
}

fn lua_entity_array(lua: &Lua, ids: &[EntityId]) -> mlua::Result<Table> {
    let table = lua.create_table()?;
    for (index, id) in ids.iter().enumerate() {
        table.set(index + 1, id.0)?;
    }
    Ok(table)
}

fn lua_physics_hit(lua: &Lua, scene: &Scene, hit: PhysicsHit) -> mlua::Result<Value> {
    let table = lua.create_table()?;
    let info = scene.game_object_info(hit.entity);
    table.set("hit", true)?;
    table.set("entity_id", hit.entity.0)?;
    table.set("name", scene.name_of(hit.entity).unwrap_or_default())?;
    table.set(
        "tag",
        info.as_ref()
            .map(|info| info.tag.clone())
            .unwrap_or_default(),
    )?;
    table.set("distance", hit.distance)?;
    table.set("point", lua_vec3(lua, hit.point)?)?;
    table.set("normal", lua_vec3(lua, hit.normal)?)?;
    table.set("is_terrain", hit.is_terrain)?;
    table.set("is_trigger", hit.is_trigger)?;
    Ok(Value::Table(table))
}

fn parse_ray_arguments(args: &[Value]) -> Option<(Vec3, Vec3, usize)> {
    if args.len() >= 2 {
        if let (Some(origin), Some(direction)) = (value_vec3(&args[0]), value_vec3(&args[1])) {
            return Some((origin, direction, 2));
        }
    }
    if args.len() >= 6 {
        return Some((
            Vec3::new(
                value_number(&args[0])?,
                value_number(&args[1])?,
                value_number(&args[2])?,
            ),
            Vec3::new(
                value_number(&args[3])?,
                value_number(&args[4])?,
                value_number(&args[5])?,
            ),
            6,
        ));
    }
    None
}

fn parse_sphere_cast_arguments(args: &[Value]) -> Option<(Vec3, f32, Vec3, usize)> {
    if args.len() >= 3 {
        if let (Some(origin), Some(radius), Some(direction)) = (
            value_vec3(&args[0]),
            value_number(&args[1]),
            value_vec3(&args[2]),
        ) {
            return Some((origin, radius, direction, 3));
        }
    }
    if args.len() >= 7 {
        return Some((
            Vec3::new(
                value_number(&args[0])?,
                value_number(&args[1])?,
                value_number(&args[2])?,
            ),
            value_number(&args[3])?,
            Vec3::new(
                value_number(&args[4])?,
                value_number(&args[5])?,
                value_number(&args[6])?,
            ),
            7,
        ));
    }
    None
}

fn optional_entity_argument(args: &[Value], index: usize) -> Option<EntityId> {
    args.get(index)
        .filter(|value| !matches!(value, Value::Nil))
        .and_then(lua_value_entity_id)
}

fn optional_number_argument(args: &[Value], index: usize) -> Option<f32> {
    args.get(index)
        .filter(|value| !matches!(value, Value::Nil))
        .and_then(value_number)
}

fn optional_layer_mask(args: &[Value], index: usize) -> Option<u32> {
    args.get(index)
        .filter(|value| !matches!(value, Value::Nil))
        .and_then(|value| match value {
            Value::Integer(mask) => Some((*mask).clamp(0, u32::MAX as i64) as u32),
            Value::Number(mask) => Some(mask.clamp(0.0, u32::MAX as f64) as u32),
            _ => None,
        })
}

fn install_phase27_api(lua: &Lua, nuts: &Table) -> mlua::Result<()> {
    lua.globals()
        .set("_NUTS_SCRIPT_ENVS", lua.create_table()?)?;
    lua.globals().set("_NUTS_STORAGE", lua.create_table()?)?;
    install_time_api(lua)?;
    nuts.set(
        "add_capsule_collider",
        lua.create_function(
            |lua, (id, radius, half_height, is_trigger): (u64, f32, f32, Option<bool>)| {
                with_data(lua, |data| {
                    let scene = data.scene_mut()?;
                    let entity = checked_entity(scene, id)?;
                    let mut collider = get_collider(scene, entity).unwrap_or_default();
                    collider.shape =
                        ColliderShape::capsule_with(radius.max(0.0), half_height.max(0.0));
                    collider.is_trigger = is_trigger.unwrap_or(false);
                    scene.insert_component(entity, collider);
                    Ok(())
                })
            },
        )?,
    )?;
    install_cursor_api(lua, nuts)?;
    install_transform_phase27_api(lua, nuts)?;
    install_physics_phase27_api(lua, nuts)?;
    install_camera_phase27_api(lua, nuts)?;
    install_scene_phase27_api(lua, nuts)?;
    install_storage_phase27_api(lua)?;
    install_terrain_phase27_api(lua, nuts)?;
    install_debug_phase27_api(lua, nuts)?;
    if let Ok(Some(function)) = nuts.get::<Option<Function>>("was_key_released") {
        nuts.set("is_key_released", function)?;
    }
    if let Ok(Some(function)) = nuts.get::<Option<Function>>("was_mouse_button_pressed") {
        nuts.set("is_mouse_pressed", function.clone())?;
        nuts.set("is_mouse_button_pressed", function)?;
    }
    if let Ok(Some(function)) = nuts.get::<Option<Function>>("was_mouse_button_released") {
        nuts.set("is_mouse_released", function.clone())?;
        nuts.set("is_mouse_button_released", function)?;
    }
    lua.load(PHASE27_LUA_BOOTSTRAP).exec()?;
    Ok(())
}

fn install_time_api(lua: &Lua) -> mlua::Result<()> {
    let time = lua.create_table()?;
    let meta = lua.create_table()?;
    meta.set(
        "__index",
        lua.create_function(|lua, (_this, key): (Table, String)| {
            with_data(lua, |data| {
                Ok(match key.as_str() {
                    "time" => Value::Number(data.elapsed_time as f64),
                    "unscaledTime" => Value::Number(data.unscaled_time as f64),
                    "deltaTime" => Value::Number(data.delta_time as f64),
                    "unscaledDeltaTime" => Value::Number(data.unscaled_delta_time as f64),
                    "fixedDeltaTime" => Value::Number(data.fixed_delta_time as f64),
                    "timeScale" => Value::Number(data.time_scale as f64),
                    "frameCount" => Value::Integer(data.frame_count as i64),
                    _ => Value::Nil,
                })
            })
        })?,
    )?;
    meta.set(
        "__newindex",
        lua.create_function(|lua, (this, key, value): (Table, String, Value)| {
            if key == "timeScale" {
                let Some(value) = value_number(&value) else {
                    return Ok(());
                };
                return with_data(lua, |data| {
                    data.time_scale = value.clamp(0.0, 10.0);
                    Ok(())
                });
            }
            this.raw_set(key, value)
        })?,
    )?;
    time.set_metatable(Some(meta));
    lua.globals().set("Time", time)
}

fn install_cursor_api(lua: &Lua, nuts: &Table) -> mlua::Result<()> {
    let cursor = lua.create_table()?;
    let set_locked = lua.create_function(|lua, locked: bool| {
        with_data(lua, |data| {
            data.cursor_locked = locked;
            Ok(())
        })
    })?;
    let set_visible = lua.create_function(|lua, visible: bool| {
        with_data(lua, |data| {
            data.cursor_visible = visible;
            Ok(())
        })
    })?;
    let get_locked =
        lua.create_function(|lua, ()| with_data(lua, |data| Ok(data.cursor_locked)))?;
    let get_visible =
        lua.create_function(|lua, ()| with_data(lua, |data| Ok(data.cursor_visible)))?;
    for names in [["set_locked", "SetLocked"], ["set_visible", "SetVisible"]] {
        cursor.set(
            names[0],
            if names[0] == "set_locked" {
                set_locked.clone()
            } else {
                set_visible.clone()
            },
        )?;
        cursor.set(
            names[1],
            if names[0] == "set_locked" {
                set_locked.clone()
            } else {
                set_visible.clone()
            },
        )?;
    }
    cursor.set("get_locked", get_locked.clone())?;
    cursor.set("GetLocked", get_locked.clone())?;
    cursor.set("get_visible", get_visible.clone())?;
    cursor.set("GetVisible", get_visible.clone())?;
    lua.globals().set("Cursor", cursor)?;
    nuts.set("set_cursor_locked", set_locked)?;
    nuts.set("set_cursor_visible", set_visible)?;
    nuts.set("is_cursor_locked", get_locked)?;
    nuts.set("is_cursor_visible", get_visible)?;
    Ok(())
}

fn install_transform_phase27_api(lua: &Lua, nuts: &Table) -> mlua::Result<()> {
    let direction = |lua: &Lua, id: u64, axis: Vec3| -> mlua::Result<(f32, f32, f32)> {
        with_data(lua, |data| {
            let scene = data.scene()?;
            let entity = checked_entity(scene, id)?;
            let vector = scene_world_rotation(scene, entity) * axis;
            Ok((vector.x, vector.y, vector.z))
        })
    };
    for (name, axis) in [
        ("get_forward", Vec3::NEG_Z),
        ("get_right", Vec3::X),
        ("get_up", Vec3::Y),
    ] {
        let axis = axis;
        nuts.set(
            name,
            lua.create_function(move |lua, id: u64| direction(lua, id, axis))?,
        )?;
    }
    nuts.set(
        "get_local_position",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                let transform = get_transform(data.scene()?, checked_entity(data.scene()?, id)?);
                Ok((
                    transform.position.x,
                    transform.position.y,
                    transform.position.z,
                ))
            })
        })?,
    )?;
    nuts.set(
        "set_local_position",
        lua.create_function(|lua, (id, x, y, z): (u64, f32, f32, f32)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                let mut transform = get_transform(scene, entity);
                transform.position = Vec3::new(x, y, z);
                set_transform(scene, entity, transform);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "get_local_rotation",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                let transform = get_transform(data.scene()?, checked_entity(data.scene()?, id)?);
                let rotation = transform.rotation_euler_deg;
                Ok((rotation.x, rotation.y, rotation.z))
            })
        })?,
    )?;
    nuts.set(
        "set_local_rotation",
        lua.create_function(|lua, (id, x, y, z): (u64, f32, f32, f32)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                let mut transform = get_transform(scene, entity);
                transform.rotation_euler_deg = Vec3::new(x, y, z);
                set_transform(scene, entity, transform);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "transform_point",
        lua.create_function(|lua, (id, x, y, z): (u64, f32, f32, f32)| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                let entity = checked_entity(scene, id)?;
                let point = scene_world_matrix(scene, entity)
                    .unwrap_or(Mat4::IDENTITY)
                    .transform_point3(Vec3::new(x, y, z));
                Ok((point.x, point.y, point.z))
            })
        })?,
    )?;
    nuts.set(
        "inverse_transform_point",
        lua.create_function(|lua, (id, x, y, z): (u64, f32, f32, f32)| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                let entity = checked_entity(scene, id)?;
                let point = scene_world_matrix(scene, entity)
                    .unwrap_or(Mat4::IDENTITY)
                    .inverse()
                    .transform_point3(Vec3::new(x, y, z));
                Ok((point.x, point.y, point.z))
            })
        })?,
    )?;
    nuts.set(
        "rotate_around",
        lua.create_function(
            |lua, (id, px, py, pz, ax, ay, az, angle): (u64, f32, f32, f32, f32, f32, f32, f32)| {
                with_data(lua, |data| {
                    let scene = data.scene_mut()?;
                    let entity = checked_entity(scene, id)?;
                    let axis = Vec3::new(ax, ay, az);
                    if axis.length_squared() <= f32::EPSILON {
                        return Ok(false);
                    }
                    let center = Vec3::new(px, py, pz);
                    let current = scene.world_position(entity).unwrap_or_default();
                    let rotated = center
                        + Quat::from_axis_angle(axis.normalize(), angle.to_radians())
                            * (current - center);
                    set_world_position(scene, entity, rotated);
                    Ok(true)
                })
            },
        )?,
    )?;
    nuts.set(
        "get_parent",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                let entity = checked_entity(scene, id)?;
                Ok(scene.parent_of(entity).map(|parent| parent.0))
            })
        })?,
    )?;
    nuts.set(
        "set_parent",
        lua.create_function(
            |lua, (id, parent, keep_world): (u64, Value, Option<bool>)| {
                with_data(lua, |data| {
                    let scene = data.scene_mut()?;
                    let entity = checked_entity(scene, id)?;
                    let parent = match parent {
                        Value::Nil => None,
                        Value::String(name) => name
                            .to_str()
                            .ok()
                            .and_then(|name| scene.find_by_name(&name)),
                        value => lua_value_entity_id(&value),
                    };
                    Ok(set_parent_preserving_world(
                        scene,
                        entity,
                        parent,
                        keep_world.unwrap_or(false),
                    ))
                })
            },
        )?,
    )?;
    nuts.set(
        "get_children",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                let entity = checked_entity(scene, id)?;
                Ok(Value::Table(lua_entity_array(
                    lua,
                    &scene.children_of(entity),
                )?))
            })
        })?,
    )?;
    nuts.set(
        "find_child",
        lua.create_function(|lua, (id, child_name): (u64, String)| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                let entity = checked_entity(scene, id)?;
                Ok(scene
                    .children_of(entity)
                    .into_iter()
                    .find(|child| scene.name_of(*child).as_deref() == Some(child_name.as_str()))
                    .map(|child| child.0))
            })
        })?,
    )?;
    nuts.set(
        "clone_entity",
        lua.create_function(
            |lua, (id, x, y, z): (u64, Option<f32>, Option<f32>, Option<f32>)| {
                with_data(lua, |data| {
                    let scene = data.scene_mut()?;
                    let entity = checked_entity(scene, id)?;
                    let Some(clone) = scene.duplicate_entity(entity) else {
                        return Ok(None);
                    };
                    if let (Some(x), Some(y), Some(z)) = (x, y, z) {
                        let mut transform = get_transform(scene, clone);
                        transform.position = Vec3::new(x, y, z);
                        set_transform(scene, clone, transform);
                        scene.update_world_transforms();
                    }
                    Ok(Some(clone.0))
                })
            },
        )?,
    )?;
    nuts.set(
        "spawn_prefab",
        lua.create_function(
            |lua,
             (path, x, y, z, rx, ry, rz): (
                String,
                Option<f32>,
                Option<f32>,
                Option<f32>,
                Option<f32>,
                Option<f32>,
                Option<f32>,
            )| {
                with_data(lua, |data| {
                    let prefab = match Prefab::load_from_file(&path) {
                        Ok(prefab) => prefab,
                        Err(error) => {
                            data.logs.push(ScriptLog::warn(format!(
                                "[Lua Warn] Could not load prefab '{path}': {error}"
                            )));
                            return Ok(None);
                        }
                    };
                    let position = match (x, y, z) {
                        (Some(x), Some(y), Some(z)) => Some(Vec3::new(x, y, z)),
                        _ => None,
                    };
                    let scene = data.scene_mut()?;
                    let Some(root) = prefab.instantiate(scene, None, position) else {
                        return Ok(None);
                    };
                    if let (Some(rx), Some(ry), Some(rz)) = (rx, ry, rz) {
                        let mut transform = get_transform(scene, root);
                        transform.rotation_euler_deg = Vec3::new(rx, ry, rz);
                        set_transform(scene, root, transform);
                        scene.update_world_transforms();
                    }
                    Ok(Some(root.0))
                })
            },
        )?,
    )?;
    Ok(())
}

fn install_physics_phase27_api(lua: &Lua, nuts: &Table) -> mlua::Result<()> {
    let physics = lua.create_table()?;
    let raycast = lua.create_function(|lua, args: mlua::Variadic<Value>| {
        let args: Vec<Value> = args.into_iter().collect();
        with_data(lua, |data| {
            let (origin, direction, index) = parse_ray_arguments(&args)
                .ok_or_else(|| mlua::Error::runtime("Raycast expects origin and direction"))?;
            if direction.length_squared() <= f32::EPSILON {
                return Err(mlua::Error::runtime("raycast direction must not be zero"));
            }
            let max_distance = optional_number_argument(&args, index).unwrap_or(1000.0);
            let ignore = optional_entity_argument(&args, index + 1);
            let layer_mask = optional_layer_mask(&args, index + 2);
            let scene = data.scene()?;
            Ok(scene
                .raycast_hit(
                    nuts_core::Ray::new(origin, direction),
                    max_distance,
                    ignore,
                    layer_mask,
                )
                .map(|hit| lua_physics_hit(lua, scene, hit))
                .transpose()?
                .unwrap_or(Value::Nil))
        })
    })?;
    physics.set("Raycast", raycast.clone())?;
    physics.set("raycast", raycast.clone())?;
    nuts.set("physics_raycast", raycast.clone())?;
    nuts.set("raycast_hit", raycast)?;

    let raycast_all = lua.create_function(|lua, args: mlua::Variadic<Value>| {
        let args: Vec<Value> = args.into_iter().collect();
        with_data(lua, |data| {
            let (origin, direction, index) = parse_ray_arguments(&args)
                .ok_or_else(|| mlua::Error::runtime("RaycastAll expects origin and direction"))?;
            let max_distance = optional_number_argument(&args, index).unwrap_or(1000.0);
            let ignore = optional_entity_argument(&args, index + 1);
            let scene = data.scene()?;
            let hits = scene.raycast_hit_all(
                nuts_core::Ray::new(origin, direction),
                max_distance,
                ignore,
                None,
            );
            let table = lua.create_table()?;
            for (index, hit) in hits.into_iter().enumerate() {
                table.set(index + 1, lua_physics_hit(lua, scene, hit)?)?;
            }
            Ok(Value::Table(table))
        })
    })?;
    physics.set("RaycastAll", raycast_all.clone())?;
    physics.set("raycast_all", raycast_all.clone())?;
    nuts.set("physics_raycast_all", raycast_all.clone())?;
    nuts.set("raycast_all", raycast_all)?;

    let sphere_cast = lua.create_function(|lua, args: mlua::Variadic<Value>| {
        let args: Vec<Value> = args.into_iter().collect();
        with_data(lua, |data| {
            let (origin, radius, direction, index) = parse_sphere_cast_arguments(&args)
                .ok_or_else(|| {
                    mlua::Error::runtime("SphereCast expects origin, radius and direction")
                })?;
            let max_distance = optional_number_argument(&args, index).unwrap_or(1000.0);
            let ignore = optional_entity_argument(&args, index + 1);
            let scene = data.scene()?;
            Ok(scene
                .sphere_cast_hit(
                    nuts_core::Ray::new(origin, direction),
                    radius,
                    max_distance,
                    ignore,
                )
                .map(|hit| lua_physics_hit(lua, scene, hit))
                .transpose()?
                .unwrap_or(Value::Nil))
        })
    })?;
    physics.set("SphereCast", sphere_cast.clone())?;
    physics.set("sphere_cast", sphere_cast.clone())?;
    nuts.set("physics_sphere_cast", sphere_cast.clone())?;
    nuts.set("sphere_cast", sphere_cast)?;

    let overlap = lua.create_function(|lua, args: mlua::Variadic<Value>| {
        let args: Vec<Value> = args.into_iter().collect();
        with_data(lua, |data| {
            let (position, used) = parse_vec3_prefix(&args)
                .ok_or_else(|| mlua::Error::runtime("OverlapSphere expects a position"))?;
            let radius = args.get(used).and_then(value_number).unwrap_or(0.0);
            let tag = args
                .get(used + 1)
                .and_then(|value| value.as_string())
                .and_then(|value| value.to_str().ok().map(|text| text.to_owned()));
            let tag = tag.as_deref();
            let scene = data.scene()?;
            let ids = scene.overlap_sphere_hits(position, radius, tag, None);
            Ok(Value::Table(lua_entity_array(lua, &ids)?))
        })
    })?;
    physics.set("OverlapSphere", overlap.clone())?;
    physics.set("overlap_sphere", overlap.clone())?;
    nuts.set("physics_overlap_sphere", overlap.clone())?;
    nuts.set("overlap_sphere", overlap)?;

    let check = lua.create_function(|lua, args: mlua::Variadic<Value>| {
        let args: Vec<Value> = args.into_iter().collect();
        with_data(lua, |data| {
            let (position, used) = parse_vec3_prefix(&args)
                .ok_or_else(|| mlua::Error::runtime("CheckSphere expects a position"))?;
            let radius = args.get(used).and_then(value_number).unwrap_or(0.0);
            let ignore = optional_entity_argument(&args, used + 1);
            let scene = data.scene()?;
            Ok(!scene
                .overlap_sphere_hits(position, radius, None, ignore)
                .is_empty())
        })
    })?;
    physics.set("CheckSphere", check.clone())?;
    physics.set("check_sphere", check.clone())?;
    nuts.set("physics_check_sphere", check.clone())?;
    nuts.set("check_sphere", check)?;

    physics.set(
        "SetGravity",
        lua.create_function(|lua, (x, y, z): (f32, f32, f32)| {
            with_data(lua, |data| {
                data.scene_mut()?.environment.gravity = [x, y, z];
                Ok(())
            })
        })?,
    )?;
    physics.set(
        "GetGravity",
        lua.create_function(|lua, ()| {
            with_data(lua, |data| {
                let gravity = data.scene()?.environment.gravity;
                Ok((gravity[0], gravity[1], gravity[2]))
            })
        })?,
    )?;
    nuts.set("set_gravity", physics.get::<Function>("SetGravity")?)?;
    nuts.set("get_gravity", physics.get::<Function>("GetGravity")?)?;
    lua.globals().set("Physics", physics)
}

fn install_camera_phase27_api(lua: &Lua, nuts: &Table) -> mlua::Result<()> {
    let camera_table = lua.create_table()?;
    let screen_to_ray = lua.create_function(|lua, (screen_x, screen_y): (f32, f32)| {
        with_data(lua, |data| {
            let scene = data.scene()?;
            let camera = scene.resolve_main_camera();
            let [width, height] = data.viewport_size;
            let uv = glam::Vec2::new(screen_x / width.max(1.0), screen_y / height.max(1.0));
            let ray = camera.viewport_ray(uv, width / height.max(1.0));
            let table = lua.create_table()?;
            table.set("origin", lua_vec3(lua, ray.origin)?)?;
            table.set("direction", lua_vec3(lua, ray.direction)?)?;
            Ok(Value::Table(table))
        })
    })?;
    camera_table.set("screen_to_ray", screen_to_ray.clone())?;
    camera_table.set("ScreenToRay", screen_to_ray.clone())?;
    nuts.set("camera_screen_to_ray", screen_to_ray)?;
    let world_to_screen = lua.create_function(|lua, (x, y, z): (f32, f32, f32)| {
        with_data(lua, |data| {
            let scene = data.scene()?;
            let camera = scene.resolve_main_camera();
            let [width, height] = data.viewport_size;
            let aspect = width / height.max(1.0);
            let clip = camera.view_proj(aspect) * Vec3::new(x, y, z).extend(1.0);
            let in_front = clip.w > 0.0 && clip.z / clip.w >= 0.0 && clip.z / clip.w <= 1.0;
            let inv_w = if clip.w.abs() > f32::EPSILON {
                1.0 / clip.w
            } else {
                0.0
            };
            let ndc = glam::Vec3::new(clip.x * inv_w, clip.y * inv_w, clip.z * inv_w);
            let sx = (ndc.x * 0.5 + 0.5) * width;
            let sy = (1.0 - (ndc.y * 0.5 + 0.5)) * height;
            Ok((sx, sy, in_front))
        })
    })?;
    camera_table.set("world_to_screen", world_to_screen.clone())?;
    camera_table.set("WorldToScreen", world_to_screen.clone())?;
    nuts.set("camera_world_to_screen", world_to_screen)?;
    let look_at = lua.create_function(|lua, (id, target): (u64, Value)| {
        let Some(target) = lua_target_position(lua, &target)? else {
            return Ok(false);
        };
        with_data(lua, |data| {
            let scene = data.scene_mut()?;
            let entity = checked_entity(scene, id)?;
            Ok(scene.look_at(entity, target))
        })
    })?;
    camera_table.set("look_at", look_at.clone())?;
    camera_table.set("LookAt", look_at.clone())?;
    camera_table.set("lookat", look_at.clone())?;
    nuts.set("camera_look_at", look_at)?;

    let set_yaw_pitch = lua.create_function(|lua, (id, yaw_deg, pitch_deg): (u64, f32, f32)| {
        with_data(lua, |data| {
            let scene = data.scene_mut()?;
            let entity = checked_entity(scene, id)?;
            let mut transform = get_transform(scene, entity);
            transform.set_yaw_pitch_deg(yaw_deg, pitch_deg);
            set_transform(scene, entity, transform);
            Ok(())
        })
    })?;
    camera_table.set("set_yaw_pitch", set_yaw_pitch.clone())?;
    camera_table.set("SetYawPitch", set_yaw_pitch.clone())?;
    nuts.set("set_yaw_pitch", set_yaw_pitch.clone())?;
    nuts.set("set_camera_yaw_pitch", set_yaw_pitch)?;

    let get_yaw_pitch = lua.create_function(|lua, id: u64| {
        with_data(lua, |data| {
            let scene = data.scene()?;
            let entity = checked_entity(scene, id)?;
            Ok(get_transform(scene, entity).yaw_pitch_deg())
        })
    })?;
    camera_table.set("get_yaw_pitch", get_yaw_pitch.clone())?;
    camera_table.set("GetYawPitch", get_yaw_pitch.clone())?;
    nuts.set("get_yaw_pitch", get_yaw_pitch.clone())?;
    nuts.set("get_camera_yaw_pitch", get_yaw_pitch)?;

    let set_fov = lua.create_function(|lua, (id, fov_deg): (u64, f32)| {
        with_data(lua, |data| {
            let scene = data.scene_mut()?;
            let entity = checked_entity(scene, id)?;
            let hecs = scene.find_by_id(entity).unwrap();
            let mut camera = scene
                .world()
                .get::<&CameraComponent>(hecs)
                .map(|camera| *camera)
                .map_err(|_| mlua::Error::runtime(format!("entity #{id} has no Camera")))?;
            camera.projection = ProjectionMode::Perspective {
                fov_y: fov_deg.clamp(1.0, 179.0).to_radians(),
                near: match camera.projection {
                    ProjectionMode::Perspective { near, .. }
                    | ProjectionMode::Orthographic { near, .. } => near,
                },
                far: match camera.projection {
                    ProjectionMode::Perspective { far, .. }
                    | ProjectionMode::Orthographic { far, .. } => far,
                },
            };
            scene.insert_component(entity, camera);
            Ok(())
        })
    })?;
    camera_table.set("set_fov", set_fov.clone())?;
    camera_table.set("SetFov", set_fov.clone())?;
    nuts.set("set_camera_fov", set_fov)?;
    let get_fov = lua.create_function(|lua, id: u64| {
        with_data(lua, |data| {
            let scene = data.scene()?;
            let entity = checked_entity(scene, id)?;
            let hecs = scene.find_by_id(entity).unwrap();
            let camera = scene
                .world()
                .get::<&CameraComponent>(hecs)
                .map(|camera| *camera)
                .map_err(|_| mlua::Error::runtime(format!("entity #{id} has no Camera")))?;
            Ok(match camera.projection {
                ProjectionMode::Perspective { fov_y, .. } => fov_y.to_degrees(),
                ProjectionMode::Orthographic { .. } => 0.0,
            })
        })
    })?;
    camera_table.set("get_fov", get_fov.clone())?;
    camera_table.set("GetFov", get_fov.clone())?;
    nuts.set("get_camera_fov", get_fov)?;
    lua.globals().set("Camera", camera_table)
}

fn install_scene_phase27_api(lua: &Lua, nuts: &Table) -> mlua::Result<()> {
    let scene_table = lua.create_table()?;
    let load = lua.create_function(|lua, path: String| {
        with_data(lua, |data| {
            data.pending_scene = Some(SceneRequest::Load(path));
            Ok(())
        })
    })?;
    let reload = lua.create_function(|lua, ()| {
        with_data(lua, |data| {
            data.pending_scene = Some(SceneRequest::Reload);
            Ok(())
        })
    })?;
    let get_name =
        lua.create_function(|lua, ()| with_data(lua, |data| Ok(data.scene_name.clone())))?;
    scene_table.set("load", load.clone())?;
    scene_table.set("Load", load.clone())?;
    scene_table.set("reload", reload.clone())?;
    scene_table.set("Reload", reload.clone())?;
    scene_table.set("get_name", get_name.clone())?;
    scene_table.set("GetName", get_name.clone())?;
    nuts.set("scene_load", load)?;
    nuts.set("scene_reload", reload)?;
    nuts.set("scene_get_name", get_name)?;
    lua.globals().set("Scene", scene_table)
}

fn install_storage_phase27_api(lua: &Lua) -> mlua::Result<()> {
    let storage_table_global = lua.create_table()?;
    let set = lua.create_function(|lua, (key, value): (String, Value)| {
        let storage = storage_table(lua)?;
        storage.set(key, value)?;
        Ok(())
    })?;
    let get = lua.create_function(|lua, (key, default): (String, Option<Value>)| {
        let storage = storage_table(lua)?;
        let value = storage.get::<Value>(key)?;
        Ok(if matches!(value, Value::Nil) {
            default.unwrap_or(Value::Nil)
        } else {
            value
        })
    })?;
    let has = lua.create_function(|lua, key: String| {
        let storage = storage_table(lua)?;
        Ok(!matches!(storage.get::<Value>(key)?, Value::Nil))
    })?;
    let delete = lua.create_function(|lua, key: String| {
        let storage = storage_table(lua)?;
        storage.set(key, Value::Nil)
    })?;
    let save = lua.create_function(|lua, ()| {
        let storage = storage_table(lua)?;
        let mut values = BTreeMap::new();
        for pair in storage.pairs::<String, Value>() {
            let Ok((key, value)) = pair else {
                continue;
            };
            if let Some(value) = storage_value_from_lua(&value) {
                values.insert(key, value);
            }
        }
        let Ok(path) = with_data(lua, |data| Ok(data.storage_path.clone())) else {
            return Ok(false);
        };
        let Some(parent) = path.parent() else {
            return Ok(false);
        };
        if let Err(error) = fs::create_dir_all(parent).and_then(|_| {
            let text = ron::ser::to_string_pretty(&values, ron::ser::PrettyConfig::default())
                .map_err(|error| std::io::Error::other(error.to_string()))?;
            fs::write(&path, text)
        }) {
            let _ = with_data(lua, |data| {
                data.logs.push(ScriptLog::warn(format!(
                    "[Lua Warn] Could not save {}: {error}",
                    path.display()
                )));
                Ok(())
            });
            return Ok(false);
        }
        Ok(true)
    })?;
    let load_storage = lua.create_function(|lua, ()| {
        let Ok(path) = with_data(lua, |data| Ok(data.storage_path.clone())) else {
            return Ok(false);
        };
        let Ok(text) = fs::read_to_string(&path) else {
            return Ok(false);
        };
        let Ok(values) = ron::from_str::<BTreeMap<String, StorageValue>>(&text) else {
            return Ok(false);
        };
        let storage = storage_table(lua)?;
        let keys: Vec<Value> = storage
            .clone()
            .pairs::<Value, Value>()
            .filter_map(|pair| pair.ok().map(|(key, _)| key))
            .collect();
        for key in keys {
            storage.set(key, Value::Nil)?;
        }
        for (key, value) in values {
            storage.set(key, storage_value_to_lua(lua, value)?)?;
        }
        Ok(true)
    })?;
    storage_table_global.set("set", set.clone())?;
    storage_table_global.set("Set", set.clone())?;
    storage_table_global.set("get", get.clone())?;
    storage_table_global.set("Get", get.clone())?;
    storage_table_global.set("has", has.clone())?;
    storage_table_global.set("Has", has.clone())?;
    storage_table_global.set("delete", delete.clone())?;
    storage_table_global.set("Delete", delete.clone())?;
    storage_table_global.set("save", save.clone())?;
    storage_table_global.set("Save", save.clone())?;
    storage_table_global.set("load", load_storage.clone())?;
    storage_table_global.set("Load", load_storage.clone())?;
    lua.globals().set("Storage", storage_table_global.clone())?;
    lua.globals().set("PlayerPrefs", storage_table_global)?;
    Ok(())
}

fn install_terrain_phase27_api(lua: &Lua, nuts: &Table) -> mlua::Result<()> {
    let terrain_table = lua.create_table()?;
    let carve = lua.create_function(
        |lua, (x, y, z, radius, strength): (f32, f32, f32, f32, Option<f32>)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let center = Vec3::new(x, y, z);
                let strength = strength.unwrap_or(1.0);
                let ids: Vec<EntityId> = scene
                    .world()
                    .query::<(&EntityId, &nuts_core::TerrainComponent, &WorldTransform)>()
                    .iter()
                    .filter(|(id, _, _)| scene.is_entity_active(**id))
                    .map(|(id, _, _)| *id)
                    .collect();
                let mut changed = false;
                for id in ids {
                    let Some(entity) = scene.find_by_id(id) else {
                        continue;
                    };
                    let Some(world) = scene_world_matrix(scene, id) else {
                        continue;
                    };
                    let scale = world.to_scale_rotation_translation().0;
                    let local = world.inverse().transform_point3(center);
                    let local_radius = radius / scale.max_element().max(1.0e-4);
                    if let Ok(mut terrain) = scene
                        .world_mut()
                        .get::<&mut nuts_core::TerrainComponent>(entity)
                    {
                        if terrain.carve_sphere(local, local_radius, strength) {
                            changed = true;
                        }
                    }
                }
                Ok(changed)
            })
        },
    )?;
    let add = lua.create_function(
        |lua, (x, y, z, radius, strength): (f32, f32, f32, f32, Option<f32>)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let center = Vec3::new(x, y, z);
                let strength = strength.unwrap_or(1.0);
                let ids: Vec<EntityId> = scene
                    .world()
                    .query::<(&EntityId, &nuts_core::TerrainComponent, &WorldTransform)>()
                    .iter()
                    .filter(|(id, _, _)| scene.is_entity_active(**id))
                    .map(|(id, _, _)| *id)
                    .collect();
                let mut changed = false;
                for id in ids {
                    let Some(entity) = scene.find_by_id(id) else {
                        continue;
                    };
                    let Some(world) = scene_world_matrix(scene, id) else {
                        continue;
                    };
                    let scale = world.to_scale_rotation_translation().0;
                    let local = world.inverse().transform_point3(center);
                    let local_radius = radius / scale.max_element().max(1.0e-4);
                    if let Ok(mut terrain) = scene
                        .world_mut()
                        .get::<&mut nuts_core::TerrainComponent>(entity)
                    {
                        if terrain.add_sphere(local, local_radius, strength) {
                            changed = true;
                        }
                    }
                }
                Ok(changed)
            })
        },
    )?;
    let raycast = lua.create_function(|lua, args: mlua::Variadic<Value>| {
        let args: Vec<Value> = args.into_iter().collect();
        with_data(lua, |data| {
            let (origin, direction, index) = parse_ray_arguments(&args).ok_or_else(|| {
                mlua::Error::runtime("Terrain.raycast expects origin and direction")
            })?;
            let max_distance = optional_number_argument(&args, index).unwrap_or(1000.0);
            let scene = data.scene()?;
            let ray = nuts_core::Ray::new(origin, direction);
            let mut closest: Option<PhysicsHit> = None;
            for (id, terrain, world) in scene
                .world()
                .query::<(&EntityId, &nuts_core::TerrainComponent, &WorldTransform)>()
                .iter()
            {
                if !scene.is_entity_active(*id) {
                    continue;
                }
                let Some((distance, _, local_normal)) =
                    terrain.raycast_local(ray.in_local_space(&world.0.inverse()))
                else {
                    continue;
                };
                if distance < 0.0 || distance > max_distance {
                    continue;
                }
                let hit = PhysicsHit {
                    entity: *id,
                    distance,
                    point: ray.at(distance),
                    normal: world
                        .0
                        .transform_vector3(local_normal)
                        .normalize_or(Vec3::Y),
                    is_terrain: true,
                    is_trigger: false,
                };
                if closest
                    .as_ref()
                    .map(|best| hit.distance < best.distance)
                    .unwrap_or(true)
                {
                    closest = Some(hit);
                }
            }
            Ok(closest
                .map(|hit| lua_physics_hit(lua, scene, hit))
                .transpose()?
                .unwrap_or(Value::Nil))
        })
    })?;
    terrain_table.set("carve_sphere", carve.clone())?;
    terrain_table.set("CarveSphere", carve.clone())?;
    terrain_table.set("add_sphere", add.clone())?;
    terrain_table.set("AddSphere", add.clone())?;
    terrain_table.set("raycast", raycast.clone())?;
    terrain_table.set("Raycast", raycast.clone())?;
    nuts.set("terrain_carve_sphere", carve)?;
    nuts.set("terrain_add_sphere", add)?;
    nuts.set("terrain_raycast", raycast)?;
    lua.globals().set("Terrain", terrain_table)
}

fn install_debug_phase27_api(lua: &Lua, nuts: &Table) -> mlua::Result<()> {
    let debug = lua.create_table()?;
    let draw_line = lua.create_function(
        |lua,
         (x1, y1, z1, x2, y2, z2, r, g, b, duration): (
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            Option<f32>,
            Option<f32>,
            Option<f32>,
            Option<f32>,
        )| {
            with_data(lua, |data| {
                data.debug_lines.push(DebugLineEntry {
                    line: DebugLine {
                        start: Vec3::new(x1, y1, z1),
                        end: Vec3::new(x2, y2, z2),
                        color: [r.unwrap_or(1.0), g.unwrap_or(1.0), b.unwrap_or(0.0), 1.0],
                    },
                    remaining: duration.unwrap_or(0.0).max(0.0),
                });
                Ok(())
            })
        },
    )?;
    let draw_ray = lua.create_function(
        |lua,
         (ox, oy, oz, dx, dy, dz, r, g, b, duration): (
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            Option<f32>,
            Option<f32>,
            Option<f32>,
            Option<f32>,
        )| {
            with_data(lua, |data| {
                let origin = Vec3::new(ox, oy, oz);
                let direction = Vec3::new(dx, dy, dz).normalize_or_zero();
                data.debug_lines.push(DebugLineEntry {
                    line: DebugLine {
                        start: origin,
                        end: origin + direction * 10.0,
                        color: [r.unwrap_or(1.0), g.unwrap_or(1.0), b.unwrap_or(0.0), 1.0],
                    },
                    remaining: duration.unwrap_or(0.0).max(0.0),
                });
                Ok(())
            })
        },
    )?;
    debug.set("draw_line", draw_line.clone())?;
    debug.set("DrawLine", draw_line.clone())?;
    debug.set("draw_ray", draw_ray.clone())?;
    debug.set("DrawRay", draw_ray.clone())?;
    nuts.set("debug_draw_line", draw_line)?;
    nuts.set("debug_draw_ray", draw_ray)?;
    lua.globals().set("Debug", debug)
}

const PHASE27_LUA_BOOTSTRAP: &str = r#"
-- Phase 27 Lua-side standard library, signals, timers and tweens.
local _events = {}
local _timers = {}
local _tweens = {}
local _next_listener = 1
local _next_timer = 1
local _next_tween = 1

local Vector3 = {}
Vector3.__index = Vector3
function Vector3.new(x, y, z)
    return setmetatable({ x = x or 0, y = y or 0, z = z or 0 }, Vector3)
end
function Vector3.__add(a, b)
    return Vector3.new(a.x + b.x, a.y + b.y, a.z + b.z)
end
function Vector3.__sub(a, b)
    return Vector3.new(a.x - b.x, a.y - b.y, a.z - b.z)
end
function Vector3.__mul(a, b)
    if type(a) == "number" then
        return Vector3.new(a * b.x, a * b.y, a * b.z)
    elseif type(b) == "number" then
        return Vector3.new(a.x * b, a.y * b, a.z * b)
    end
    return Vector3.new(a.x * b.x, a.y * b.y, a.z * b.z)
end
function Vector3.__div(a, b)
    if type(b) == "number" then
        if b == 0 then return Vector3.new(0, 0, 0) end
        return Vector3.new(a.x / b, a.y / b, a.z / b)
    end
    return Vector3.new(a.x / b.x, a.y / b.y, a.z / b.z)
end
function Vector3.__unm(a)
    return Vector3.new(-a.x, -a.y, -a.z)
end
function Vector3.__eq(a, b)
    return a.x == b.x and a.y == b.y and a.z == b.z
end
function Vector3.__tostring(a)
    return "(" .. tostring(a.x) .. ", " .. tostring(a.y) .. ", " .. tostring(a.z) .. ")"
end
function Vector3:Length()
    return math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)
end
function Vector3:Normalized()
    local length = self:Length()
    if length <= 1.0e-8 then return Vector3.new(0, 0, 0) end
    return Vector3.new(self.x / length, self.y / length, self.z / length)
end
function Vector3.Dot(a, b)
    return a.x * b.x + a.y * b.y + a.z * b.z
end
function Vector3.Cross(a, b)
    return Vector3.new(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
end
function Vector3.Distance(a, b)
    return (a - b):Length()
end
function Vector3.Angle(a, b)
    local denominator = a:Length() * b:Length()
    if denominator <= 1.0e-8 then return 0 end
    return math.deg(math.acos(math.max(-1, math.min(1, Vector3.Dot(a, b) / denominator))))
end
function Vector3.Lerp(a, b, t)
    t = math.max(0, math.min(1, t or 0))
    return Vector3.new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t)
end
function Vector3.MoveTowards(current, target, max_delta)
    local delta = target - current
    local distance = delta:Length()
    if distance <= max_delta or distance <= 1.0e-8 then return target end
    return current + delta * (max_delta / distance)
end
function Vector3.Reflect(direction, normal)
    local n = normal:Normalized()
    return direction - n * (2 * Vector3.Dot(direction, n))
end
function Vector3.ProjectOnPlane(vector, plane_normal)
    local n = plane_normal:Normalized()
    return vector - n * Vector3.Dot(vector, n)
end
Vector3.zero = Vector3.new(0, 0, 0)
Vector3.one = Vector3.new(1, 1, 1)
Vector3.up = Vector3.new(0, 1, 0)
Vector3.forward = Vector3.new(0, 0, -1)
Vector3.right = Vector3.new(1, 0, 0)
_G.Vector3 = Vector3

local Mathf = {}
function Mathf.Clamp(value, minimum, maximum)
    return math.max(minimum, math.min(maximum, value))
end
function Mathf.Clamp01(value)
    return math.max(0, math.min(1, value))
end
function Mathf.Lerp(a, b, t)
    return a + (b - a) * Mathf.Clamp01(t)
end
function Mathf.InverseLerp(a, b, value)
    if math.abs(b - a) <= 1.0e-8 then return 0 end
    return Mathf.Clamp01((value - a) / (b - a))
end
function Mathf.MoveTowards(current, target, max_delta)
    local delta = target - current
    if math.abs(delta) <= max_delta then return target end
    return current + (delta > 0 and max_delta or -max_delta)
end
function Mathf.SmoothStep(a, b, t)
    t = Mathf.Clamp01(t)
    t = t * t * (3 - 2 * t)
    return a + (b - a) * t
end
function Mathf.DeltaAngle(a, b)
    local delta = (b - a) % 360
    if delta > 180 then delta = delta - 360 end
    return delta
end
function Mathf.LerpAngle(a, b, t)
    return a + Mathf.DeltaAngle(a, b) * Mathf.Clamp01(t)
end
function Mathf.Sign(value)
    if value > 0 then return 1 elseif value < 0 then return -1 else return 0 end
end
local function perlin_hash(x, y)
    local value = math.sin(x * 127.1 + y * 311.7) * 43758.5453123
    return value - math.floor(value)
end
function Mathf.PerlinNoise(x, y)
    local x0, y0 = math.floor(x), math.floor(y)
    local tx, ty = x - x0, y - y0
    tx = tx * tx * (3 - 2 * tx)
    ty = ty * ty * (3 - 2 * ty)
    local a = perlin_hash(x0, y0)
    local b = perlin_hash(x0 + 1, y0)
    local c = perlin_hash(x0, y0 + 1)
    local d = perlin_hash(x0 + 1, y0 + 1)
    return (a + (b - a) * tx) * (1 - ty) + (c + (d - c) * tx) * ty
end
function Mathf.RandomRange(minimum, maximum)
    if minimum == maximum then return minimum end
    return minimum + (maximum - minimum) * math.random()
end
_G.Mathf = Mathf

local Events = {}
function Events.on(name, callback)
    local list = _events[name]
    if not list then list = {}; _events[name] = list end
    local id = _next_listener
    _next_listener = _next_listener + 1
    list[#list + 1] = { id = id, callback = callback }
    return id
end
function Events.off(name, listener_id)
    local list = _events[name]
    if not list then return end
    if listener_id == nil then
        _events[name] = nil
        return
    end
    for index = #list, 1, -1 do
        if list[index].id == listener_id then table.remove(list, index) end
    end
end
function Events.emit(name, ...)
    local list = _events[name]
    if not list then return end
    local snapshot = {}
    for index = 1, #list do snapshot[index] = list[index].callback end
    for index = 1, #snapshot do
        local ok, error_message = pcall(snapshot[index], ...)
        if not ok then nuts.warn("[Events] " .. tostring(error_message)) end
    end
end
function Events.clear()
    _events = {}
    _next_listener = 1
end
_G.Events = Events

local Input = {}
function Input.get_axis(negative, positive)
    return nuts.axis(negative, positive)
end
function Input.GetAxis(name)
    local key = string.lower(name or "")
    local value = 0
    if key == "horizontal" then
        value = nuts.axis("A", "D")
        local arrows = nuts.axis("LEFT", "RIGHT")
        if value == 0 then value = arrows elseif arrows ~= 0 and arrows ~= value then value = 0 end
    elseif key == "vertical" then
        value = nuts.axis("S", "W")
        local arrows = nuts.axis("DOWN", "UP")
        if value == 0 then value = arrows elseif arrows ~= 0 and arrows ~= value then value = 0 end
    end
    return value
end
function Input.GetAxisRaw(name)
    return Input.GetAxis(name)
end
function Input.get_vector(negative_x, positive_x, negative_y, positive_y)
    local x = nuts.axis(negative_x, positive_x)
    local y = nuts.axis(negative_y, positive_y)
    local length = math.sqrt(x * x + y * y)
    if length > 1 then x, y = x / length, y / length end
    return x, y
end
Input.get_vector2 = Input.get_vector
_G.Input = Input

local function resolve_target(target)
    if type(target) == "number" then return target end
    if type(target) == "string" then return nuts.find_entity(target) end
    if type(target) == "table" then return target.id or target.entity_id end
    return nil
end
function nuts.get_script(target)
    local id = resolve_target(target)
    if not id then return nil end
    local environments = _NUTS_SCRIPT_ENVS[id]
    if not environments then return nil end
    return environments[1]
end
function nuts.call_script(target, function_name, ...)
    local id = resolve_target(target)
    if not id then return nil end
    local environment = nuts.get_script(id)
    if not environment then return nil end
    local fn = environment[function_name]
    if type(fn) ~= "function" then return nil end
    return fn(id, ...)
end

local function invoke_lifecycle(id, callback_name)
    local environments = _NUTS_SCRIPT_ENVS[id]
    if not environments then return end
    for index = 1, #environments do
        local fn = environments[index][callback_name]
        if type(fn) == "function" then fn(id) end
    end
end
local function subtree_ids(root)
    local ids = { root }
    local function walk(id)
        local children = nuts.get_children(id)
        for index = 1, #children do
            ids[#ids + 1] = children[index]
            walk(children[index])
        end
    end
    walk(root)
    return ids
end
local raw_set_enabled = nuts.set_enabled
local raw_despawn = nuts.despawn
nuts.set_enabled = function(id, enabled, recursive)
    local ids = {}
    if recursive then ids = subtree_ids(id) else ids = { id } end
    local changed = {}
    for index = 1, #ids do
        local before = nuts.is_active(ids[index])
        if before ~= enabled then changed[#changed + 1] = ids[index] end
    end
    local result = raw_set_enabled(id, enabled, recursive)
    local callback_name = enabled and "on_enable" or "on_disable"
    for index = 1, #changed do
        local ok, error_message = pcall(invoke_lifecycle, changed[index], callback_name)
        if not ok then nuts.warn("[Lifecycle] " .. tostring(error_message)) end
    end
    return result
end
nuts.set_active = nuts.set_enabled
nuts.destroy = function(id)
    local ids = subtree_ids(id)
    for index = 1, #ids do
        if Tween and Tween.cancel then Tween.cancel(ids[index]) end
        local ok, error_message = pcall(invoke_lifecycle, ids[index], "on_destroy")
        if not ok then nuts.warn("[Lifecycle] " .. tostring(error_message)) end
    end
    return raw_despawn(id)
end
nuts.despawn = nuts.destroy

nuts.after = function(seconds, callback)
    local id = _next_timer
    _next_timer = _next_timer + 1
    _timers[id] = {
        remaining = math.max(0, seconds or 0),
        interval = nil,
        callback = callback,
    }
    return id
end
nuts.every = function(seconds, callback)
    local id = _next_timer
    _next_timer = _next_timer + 1
    local interval = math.max(0.0001, seconds or 0)
    _timers[id] = {
        remaining = interval,
        interval = interval,
        callback = callback,
    }
    return id
end
nuts.cancel_timer = function(timer_id)
    _timers[timer_id] = nil
end

local easing = {
    Linear = function(t) return t end,
    EaseInQuad = function(t) return t * t end,
    EaseOutQuad = function(t) return 1 - (1 - t) * (1 - t) end,
    EaseInOutCubic = function(t)
        if t < 0.5 then return 4 * t * t * t end
        return 1 - ((-2 * t + 2) ^ 3) / 2
    end,
    Bounce = function(t)
        if t < 1 / 2.75 then return 7.5625 * t * t end
        if t < 2 / 2.75 then t = t - 1.5 / 2.75; return 7.5625 * t * t + 0.75 end
        if t < 2.5 / 2.75 then t = t - 2.25 / 2.75; return 7.5625 * t * t + 0.9375 end
        t = t - 2.625 / 2.75
        return 7.5625 * t * t + 0.984375
    end,
}
local function easing_function(name)
    return easing[name or "Linear"] or easing.Linear
end
local Tween = {}
local function add_tween(entity, kind, start_value, target_value, duration, easing_name, on_complete)
    local id = _next_tween
    _next_tween = _next_tween + 1
    _tweens[id] = {
        id = id,
        entity = entity,
        kind = kind,
        start = start_value,
        target = target_value,
        elapsed = 0,
        duration = math.max(0.0001, duration or 0.0001),
        easing = easing_function(easing_name),
        on_complete = on_complete,
    }
    return id
end
local function vector3(x, y, z) return Vector3.new(x, y, z) end
function Tween.position(entity, x, y, z, duration, easing_name, on_complete)
    local sx, sy, sz = nuts.get_position(entity)
    return add_tween(entity, "position", vector3(sx, sy, sz), vector3(x, y, z), duration, easing_name, on_complete)
end
function Tween.local_position(entity, x, y, z, duration, easing_name, on_complete)
    local sx, sy, sz = nuts.get_local_position(entity)
    return add_tween(entity, "local_position", vector3(sx, sy, sz), vector3(x, y, z), duration, easing_name, on_complete)
end
function Tween.rotation(entity, x, y, z, duration, easing_name, on_complete)
    local sx, sy, sz = nuts.get_rotation(entity)
    return add_tween(entity, "rotation", vector3(sx, sy, sz), vector3(x, y, z), duration, easing_name, on_complete)
end
function Tween.scale(entity, x, y, z, duration, easing_name, on_complete)
    local sx, sy, sz = nuts.get_scale(entity)
    return add_tween(entity, "scale", vector3(sx, sy, sz), vector3(x, y, z), duration, easing_name, on_complete)
end
function Tween.ui_position(entity, x, y, duration, easing_name, on_complete)
    local sx, sy = nuts.get_anchored_position(entity)
    return add_tween(entity, "ui_position", vector3(sx, sy, 0), vector3(x, y, 0), duration, easing_name, on_complete)
end
function Tween.cancel(value)
    for id, tween in pairs(_tweens) do
        if id == value or tween.entity == value then _tweens[id] = nil end
    end
end
Tween.Position = Tween.position
Tween.LocalPosition = Tween.local_position
Tween.Rotation = Tween.rotation
Tween.Scale = Tween.scale
Tween.UiPosition = Tween.ui_position
Tween.Cancel = Tween.cancel
_G.Tween = Tween

local function tick_timers(dt)
    local due = {}
    for id, timer in pairs(_timers) do
        timer.remaining = timer.remaining - dt
        if timer.remaining <= 0 then due[#due + 1] = id end
    end
    for index = 1, #due do
        local id = due[index]
        local timer = _timers[id]
        if timer then
            if timer.interval then
                timer.remaining = timer.remaining + timer.interval
            else
                _timers[id] = nil
            end
            local ok, error_message = pcall(timer.callback)
            if not ok then nuts.warn("[Timer] " .. tostring(error_message)) end
        end
    end
end
local function tick_tweens(dt)
    local finished = {}
    for id, tween in pairs(_tweens) do
        tween.elapsed = tween.elapsed + dt
        local progress = math.min(1, tween.elapsed / tween.duration)
        local factor = tween.easing(progress)
        local value = Vector3.Lerp(tween.start, tween.target, factor)
        if tween.kind == "position" then
            nuts.set_position(tween.entity, value.x, value.y, value.z)
        elseif tween.kind == "local_position" then
            nuts.set_local_position(tween.entity, value.x, value.y, value.z)
        elseif tween.kind == "rotation" then
            nuts.set_rotation(tween.entity, value.x, value.y, value.z)
        elseif tween.kind == "scale" then
            nuts.set_scale(tween.entity, value.x, value.y, value.z)
        elseif tween.kind == "ui_position" then
            nuts.set_anchored_position(tween.entity, value.x, value.y)
        end
        if progress >= 1 then finished[#finished + 1] = id end
    end
    for index = 1, #finished do
        local id = finished[index]
        local tween = _tweens[id]
        _tweens[id] = nil
        if tween and tween.on_complete then
            local ok, error_message = pcall(tween.on_complete)
            if not ok then nuts.warn("[Tween] " .. tostring(error_message)) end
        end
    end
end
function _NUTS_TICK_RUNTIME(dt)
    if dt > 0 then
        tick_timers(dt)
        tick_tweens(dt)
    end
end
function _NUTS_RESET_RUNTIME()
    _events = {}
    _timers = {}
    _tweens = {}
    _next_listener = 1
    _next_timer = 1
    _next_tween = 1
end
"#;

pub fn install_api(lua: &Lua) -> mlua::Result<()> {
    let nuts = lua.create_table()?;

    let force_mode = lua.create_table()?;
    force_mode.set("Force", "Force")?;
    force_mode.set("Acceleration", "Acceleration")?;
    force_mode.set("Impulse", "Impulse")?;
    force_mode.set("VelocityChange", "VelocityChange")?;
    lua.globals().set("ForceMode", force_mode)?;

    let interpolation = lua.create_table()?;
    interpolation.set("None", "None")?;
    interpolation.set("Interpolate", "Interpolate")?;
    interpolation.set("Extrapolate", "Extrapolate")?;
    lua.globals().set("RigidbodyInterpolation", interpolation)?;

    let detection = lua.create_table()?;
    detection.set("Discrete", "Discrete")?;
    detection.set("Continuous", "Continuous")?;
    detection.set("ContinuousDynamic", "ContinuousDynamic")?;
    detection.set("ContinuousSpeculative", "ContinuousSpeculative")?;
    lua.globals().set("CollisionDetectionMode", detection)?;

    let mouse_buttons = lua.create_table()?;
    mouse_buttons.set("Left", "left")?;
    mouse_buttons.set("Right", "right")?;
    mouse_buttons.set("Middle", "middle")?;
    mouse_buttons.set("Back", "back")?;
    mouse_buttons.set("Forward", "forward")?;
    lua.globals().set("MouseButton", mouse_buttons)?;

    let constraints = lua.create_table()?;
    constraints.set("None", 0)?;
    constraints.set("FreezePositionX", 2)?;
    constraints.set("FreezePositionY", 4)?;
    constraints.set("FreezePositionZ", 8)?;
    constraints.set("FreezePosition", 14)?;
    constraints.set("FreezeRotationX", 16)?;
    constraints.set("FreezeRotationY", 32)?;
    constraints.set("FreezeRotationZ", 64)?;
    constraints.set("FreezeRotation", 112)?;
    constraints.set("FreezeAll", 126)?;
    lua.globals().set("RigidbodyConstraints", constraints)?;

    nuts.set(
        "log",
        lua.create_function(|lua, message: String| {
            with_data(lua, |data| {
                data.logs.push(ScriptLog::info(format!("[Lua] {message}")));
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "warn",
        lua.create_function(|lua, message: String| {
            with_data(lua, |data| {
                data.logs
                    .push(ScriptLog::warn(format!("[Lua Warn] {message}")));
                Ok(())
            })
        })?,
    )?;

    nuts.set(
        "find_entity",
        lua.create_function(|lua, name: String| {
            with_data(lua, |data| {
                Ok(data.scene()?.find_by_name(&name).map(|id| id.0))
            })
        })?,
    )?;
    nuts.set(
        "get_name",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                let entity = checked_entity(scene, id)?;
                Ok(scene.name_of(entity))
            })
        })?,
    )?;
    nuts.set(
        "set_name",
        lua.create_function(|lua, (id, name): (u64, String)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                scene.insert_component(entity, Name::new(name));
                Ok(())
            })
        })?,
    )?;

    let get_main_camera = lua.create_function(|lua, ()| {
        with_data(lua, |data| {
            Ok(data.scene()?.main_camera_id().map(|id| id.0))
        })
    })?;
    nuts.set("get_main_camera", get_main_camera.clone())?;
    nuts.set("get_main_camera_id", get_main_camera)?;
    nuts.set(
        "get_main_camera_name",
        lua.create_function(|lua, ()| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                Ok(scene.main_camera_id().and_then(|id| scene.name_of(id)))
            })
        })?,
    )?;
    let set_main_camera = lua.create_function(|lua, value: mlua::Value| {
        with_data(lua, |data| {
            let scene = data.scene_mut()?;
            let id = match &value {
                mlua::Value::String(name) => name
                    .to_str()
                    .ok()
                    .and_then(|name| scene.find_by_name(name.as_ref())),
                _ => lua_value_entity_id(&value),
            };
            Ok(id.is_some_and(|id| scene.set_main_camera(id)))
        })
    })?;
    nuts.set("set_main_camera", set_main_camera.clone())?;
    nuts.set("set_main_camera_by_name", set_main_camera)?;

    nuts.set(
        "get_gameobject",
        lua.create_function(|lua, id: u64| {
            let exists = with_data(lua, |data| {
                Ok(data.scene()?.find_by_id(EntityId(id)).is_some())
            })?;
            if !exists {
                return Ok(mlua::Value::Nil);
            }
            Ok(mlua::Value::Table(create_gameobject_proxy(
                lua,
                EntityId(id),
            )?))
        })?,
    )?;
    nuts.set(
        "find_gameobject",
        lua.create_function(|lua, name: String| {
            let id = with_data(lua, |data| Ok(data.scene()?.find_by_name(&name)))?;
            match id {
                Some(id) => Ok(mlua::Value::Table(create_gameobject_proxy(lua, id)?)),
                None => Ok(mlua::Value::Nil),
            }
        })?,
    )?;
    let get_game_object = nuts.get::<Function>("get_gameobject")?;
    nuts.set("get_game_object", get_game_object)?;
    let find_game_object = nuts.get::<Function>("find_gameobject")?;
    nuts.set("find_game_object", find_game_object)?;
    let get_component = lua.create_function(|lua, (id, name): (u64, String)| {
        let exists = with_data(lua, |data| {
            Ok(data.scene()?.find_by_id(EntityId(id)).is_some())
        })?;
        if !exists {
            return Ok(mlua::Value::Nil);
        }
        Ok(component_proxy(lua, EntityId(id), &name)?.unwrap_or(mlua::Value::Nil))
    })?;
    nuts.set("GetComponent", get_component.clone())?;
    nuts.set("get_component", get_component)?;
    nuts.set(
        "get_tag",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                let entity = checked_entity(scene, id)?;
                Ok(scene.game_object_info(entity).map(|info| info.tag))
            })
        })?,
    )?;
    nuts.set(
        "set_tag",
        lua.create_function(|lua, (id, tag): (u64, String)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                Ok(scene.set_tag(entity, tag))
            })
        })?,
    )?;
    nuts.set(
        "get_layer",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                let entity = checked_entity(scene, id)?;
                Ok(scene.game_object_info(entity).map(|info| info.layer))
            })
        })?,
    )?;
    nuts.set(
        "set_layer",
        lua.create_function(|lua, (id, layer): (u64, String)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                Ok(scene.set_layer(entity, layer))
            })
        })?,
    )?;
    nuts.set(
        "compare_tag",
        lua.create_function(|lua, (id, tag): (u64, String)| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                let entity = checked_entity(scene, id)?;
                Ok(scene.compare_tag(entity, &tag))
            })
        })?,
    )?;
    nuts.set(
        "compare_layer",
        lua.create_function(|lua, (id, layer): (u64, String)| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                let entity = checked_entity(scene, id)?;
                Ok(scene.compare_layer(entity, &layer))
            })
        })?,
    )?;

    nuts.set(
        "look_at",
        lua.create_function(|lua, (id, target): (u64, mlua::Value)| {
            let Some(target) = lua_target_position(lua, &target)? else {
                return Ok(false);
            };
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                Ok(scene.look_at(entity, target))
            })
        })?,
    )?;

    nuts.set(
        "set_enabled",
        lua.create_function(|lua, (id, enabled, recursive): (u64, bool, Option<bool>)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                if recursive.unwrap_or(false) {
                    scene.set_entity_enabled_recursive(entity, enabled);
                } else {
                    scene.set_entity_enabled(entity, enabled);
                }
                Ok(enabled)
            })
        })?,
    )?;
    let set_active = nuts.get::<Function>("set_enabled")?;
    nuts.set("set_active", set_active)?;
    nuts.set(
        "is_enabled",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                let entity = checked_entity(scene, id)?;
                Ok(scene.entity_enabled(entity).unwrap_or(false))
            })
        })?,
    )?;
    nuts.set(
        "is_active",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                let entity = checked_entity(scene, id)?;
                Ok(scene.is_entity_active(entity))
            })
        })?,
    )?;

    nuts.set(
        "get_position",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                let entity = checked_entity(scene, id)?;
                let position = get_transform(scene, entity).position;
                Ok((position.x, position.y, position.z))
            })
        })?,
    )?;
    nuts.set(
        "set_position",
        lua.create_function(|lua, (id, x, y, z): (u64, f32, f32, f32)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                let mut transform = get_transform(scene, entity);
                transform.position = glam::Vec3::new(x, y, z);
                set_transform(scene, entity, transform);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "translate",
        lua.create_function(|lua, (id, dx, dy, dz): (u64, f32, f32, f32)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                let mut transform = get_transform(scene, entity);
                transform.position += glam::Vec3::new(dx, dy, dz);
                set_transform(scene, entity, transform);
                Ok(())
            })
        })?,
    )?;

    nuts.set(
        "get_rotation",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                let entity = checked_entity(scene, id)?;
                let rotation = get_transform(scene, entity).rotation_euler_deg;
                Ok((rotation.x, rotation.y, rotation.z))
            })
        })?,
    )?;
    nuts.set(
        "set_rotation",
        lua.create_function(|lua, (id, rx, ry, rz): (u64, f32, f32, f32)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                let mut transform = get_transform(scene, entity);
                transform.rotation_euler_deg = glam::Vec3::new(rx, ry, rz);
                set_transform(scene, entity, transform);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "rotate",
        lua.create_function(|lua, (id, drx, dry, drz): (u64, f32, f32, f32)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                let mut transform = get_transform(scene, entity);
                transform.rotation_euler_deg += glam::Vec3::new(drx, dry, drz);
                set_transform(scene, entity, transform);
                Ok(())
            })
        })?,
    )?;

    nuts.set(
        "get_scale",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                let entity = checked_entity(scene, id)?;
                let scale = get_transform(scene, entity).scale;
                Ok((scale.x, scale.y, scale.z))
            })
        })?,
    )?;
    nuts.set(
        "set_scale",
        lua.create_function(|lua, (id, sx, sy, sz): (u64, f32, f32, f32)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                let mut transform = get_transform(scene, entity);
                transform.scale = glam::Vec3::new(sx, sy, sz);
                set_transform(scene, entity, transform);
                Ok(())
            })
        })?,
    )?;

    nuts.set(
        "get_color",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                let entity = checked_entity(scene, id)?;
                let mesh = get_mesh(scene, entity).ok_or_else(|| {
                    mlua::Error::runtime(format!("entity #{id} has no MeshRenderer"))
                })?;
                Ok((mesh.color[0], mesh.color[1], mesh.color[2], mesh.color[3]))
            })
        })?,
    )?;
    nuts.set(
        "set_color",
        lua.create_function(|lua, (id, r, g, b, a): (u64, f32, f32, f32, f32)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                let mut mesh = get_mesh(scene, entity).ok_or_else(|| {
                    mlua::Error::runtime(format!("entity #{id} has no MeshRenderer"))
                })?;
                mesh.color = [r, g, b, a];
                scene.insert_component(entity, mesh);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "set_visible",
        lua.create_function(|lua, (id, visible): (u64, bool)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                let mut mesh = get_mesh(scene, entity).ok_or_else(|| {
                    mlua::Error::runtime(format!("entity #{id} has no MeshRenderer"))
                })?;
                mesh.visible = visible;
                scene.insert_component(entity, mesh);
                Ok(())
            })
        })?,
    )?;

    nuts.set(
        "spawn_empty",
        lua.create_function(|lua, name: String| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = scene.create_entity(name, Transform::default());
                Ok(entity.0)
            })
        })?,
    )?;
    nuts.set(
        "spawn_primitive",
        lua.create_function(
            |lua, (name, kind, x, y, z): (String, String, f32, f32, f32)| {
                with_data(lua, |data| {
                    let primitive = primitive_from_name(&kind).ok_or_else(|| {
                        mlua::Error::runtime(format!(
                            "unknown primitive '{kind}' (expected Cube, Plane or SpriteQuad)"
                        ))
                    })?;
                    let scene = data.scene_mut()?;
                    let transform = Transform::from_translation(glam::Vec3::new(x, y, z));
                    let entity = scene.create_primitive(
                        name,
                        primitive,
                        primitive_color(primitive),
                        transform,
                    );
                    Ok(entity.0)
                })
            },
        )?,
    )?;
    nuts.set(
        "despawn",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                Ok(scene.delete_entity(EntityId(id)))
            })
        })?,
    )?;

    nuts.set(
        "get_velocity",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                let entity = checked_entity(scene, id)?;
                let body = get_rigid_body(scene, entity).ok_or_else(|| {
                    mlua::Error::runtime(format!("entity #{id} has no RigidBody"))
                })?;
                let velocity = body.linear_velocity;
                Ok((velocity.x, velocity.y, velocity.z))
            })
        })?,
    )?;
    nuts.set(
        "set_velocity",
        lua.create_function(|lua, (id, x, y, z): (u64, f32, f32, f32)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                let mut body = get_rigid_body(scene, entity).ok_or_else(|| {
                    mlua::Error::runtime(format!("entity #{id} has no RigidBody"))
                })?;
                body.linear_velocity = glam::Vec3::new(x, y, z);
                scene.insert_component(entity, body);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "apply_impulse",
        lua.create_function(|lua, (id, x, y, z): (u64, f32, f32, f32)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                let mut body = get_rigid_body(scene, entity).ok_or_else(|| {
                    mlua::Error::runtime(format!("entity #{id} has no RigidBody"))
                })?;
                let inverse_mass = if body.mass > f32::EPSILON {
                    1.0 / body.mass
                } else {
                    0.0
                };
                body.linear_velocity += glam::Vec3::new(x, y, z) * inverse_mass;
                scene.insert_component(entity, body);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "add_rigidbody",
        lua.create_function(
            |lua, (id, body_type, restitution): (u64, String, Option<f32>)| {
                with_data(lua, |data| {
                    let scene = data.scene_mut()?;
                    let entity = checked_entity(scene, id)?;
                    let body_type = body_type_from_name(&body_type).ok_or_else(|| {
                        mlua::Error::runtime(format!(
                            "unknown body type '{body_type}' (expected Static, Dynamic or Kinematic)"
                        ))
                    })?;

                    let mut body = get_rigid_body(scene, entity).unwrap_or_else(|| {
                        RigidBody::new(body_type)
                    });
                    body.body_type = body_type;
                    if let Some(restitution) = restitution {
                        body.restitution = restitution;
                    }
                    scene.insert_component(entity, body);
                    Ok(())
                })
            },
        )?,
    )?;
    nuts.set(
        "add_box_collider",
        lua.create_function(
            |lua, (id, hx, hy, hz, is_trigger): (u64, f32, f32, f32, Option<bool>)| {
                with_data(lua, |data| {
                    let scene = data.scene_mut()?;
                    let entity = checked_entity(scene, id)?;
                    let mut collider = get_collider(scene, entity).unwrap_or_default();
                    collider.shape = ColliderShape::box_with(glam::Vec3::new(hx, hy, hz).abs());
                    collider.is_trigger = is_trigger.unwrap_or(false);
                    scene.insert_component(entity, collider);
                    Ok(())
                })
            },
        )?,
    )?;
    nuts.set(
        "add_sphere_collider",
        lua.create_function(|lua, (id, radius, is_trigger): (u64, f32, Option<bool>)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                let mut collider = get_collider(scene, entity).unwrap_or_default();
                collider.shape = ColliderShape::sphere_with(radius.max(0.0));
                collider.is_trigger = is_trigger.unwrap_or(false);
                scene.insert_component(entity, collider);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "raycast",
        lua.create_function(
            |lua, (ox, oy, oz, dx, dy, dz, max_distance): (f32, f32, f32, f32, f32, f32, f32)| {
                with_data(lua, |data| {
                    let scene = data.scene()?;
                    let direction = glam::Vec3::new(dx, dy, dz);
                    if direction.length_squared() <= f32::EPSILON {
                        return Err(mlua::Error::runtime("raycast direction must not be zero"));
                    }

                    let ray =
                        nuts_core::Ray::new(glam::Vec3::new(ox, oy, oz), direction.normalize());
                    // Multiple return values: `(entity, distance, x, y, z)` or nil.
                    let results: mlua::Variadic<mlua::Value> = scene
                        .raycast_physics(ray, max_distance.max(0.0))
                        .map(|(id, distance, point)| {
                            [
                                mlua::Value::Integer(id.0 as i64),
                                mlua::Value::Number(distance as f64),
                                mlua::Value::Number(point.x as f64),
                                mlua::Value::Number(point.y as f64),
                                mlua::Value::Number(point.z as f64),
                            ]
                        })
                        .unwrap_or_default()
                        .into_iter()
                        .collect();
                    Ok(results)
                })
            },
        )?,
    )?;

    nuts.set(
        "play_particles",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                let mut emitter = get_particle_emitter(scene, entity).ok_or_else(|| {
                    mlua::Error::runtime(format!("entity #{id} has no ParticleEmitter"))
                })?;
                emitter.playing = true;
                scene.insert_component(entity, emitter);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "stop_particles",
        lua.create_function(|lua, (id, clear): (u64, Option<bool>)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                let mut emitter = get_particle_emitter(scene, entity).ok_or_else(|| {
                    mlua::Error::runtime(format!("entity #{id} has no ParticleEmitter"))
                })?;
                emitter.playing = false;
                scene.insert_component(entity, emitter);
                if clear.unwrap_or(false) {
                    scene.clear_particles(entity);
                }
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "restart_particles",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                if get_particle_emitter(scene, entity).is_none() {
                    return Err(mlua::Error::runtime(format!(
                        "entity #{id} has no ParticleEmitter"
                    )));
                }
                scene.restart_particles(entity);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "emit_particles",
        lua.create_function(|lua, (id, count): (u64, u32)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                if get_particle_emitter(scene, entity).is_none() {
                    return Err(mlua::Error::runtime(format!(
                        "entity #{id} has no ParticleEmitter"
                    )));
                }
                scene.emit_particles(entity, count);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "set_particle_rate",
        lua.create_function(|lua, (id, rate): (u64, f32)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                let mut emitter = get_particle_emitter(scene, entity).ok_or_else(|| {
                    mlua::Error::runtime(format!("entity #{id} has no ParticleEmitter"))
                })?;
                emitter.config.emission.rate_over_time = rate.max(0.0);
                scene.insert_component(entity, emitter);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "set_particle_preset",
        lua.create_function(|lua, (id, path): (u64, String)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                let config = ParticleConfig::load_from_file(&path).map_err(|error| {
                    mlua::Error::runtime(format!("failed to load {path}: {error}"))
                })?;
                scene.insert_component(
                    entity,
                    ParticleEmitter {
                        asset_path: Some(path),
                        config,
                        playing: true,
                    },
                );
                scene.restart_particles(entity);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "spawn_particle_effect",
        lua.create_function(
            |lua, (name, path, x, y, z): (String, String, f32, f32, f32)| {
                with_data(lua, |data| {
                    let scene = data.scene_mut()?;
                    let config = ParticleConfig::load_from_file(&path).map_err(|error| {
                        mlua::Error::runtime(format!("failed to load {path}: {error}"))
                    })?;
                    let entity = scene.create_entity(
                        &name,
                        Transform::from_translation(glam::Vec3::new(x, y, z)),
                    );
                    scene.insert_component(
                        entity,
                        ParticleEmitter {
                            asset_path: Some(path),
                            config,
                            playing: true,
                        },
                    );
                    scene.restart_particles(entity);
                    scene.update_world_transforms();
                    Ok(entity.0)
                })
            },
        )?,
    )?;
    nuts.set(
        "active_particle_count",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                let entity = checked_entity(scene, id)?;
                Ok(scene.active_particle_count(entity))
            })
        })?,
    )?;

    nuts.set(
        "spawn_directional_light",
        lua.create_function(|lua, (name, rx, ry, rz): (String, f32, f32, f32)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = scene.create_entity(
                    &name,
                    Transform {
                        position: glam::Vec3::new(2.0, 6.0, 4.0),
                        rotation_euler_deg: glam::Vec3::new(rx, ry, rz),
                        scale: glam::Vec3::ONE,
                    },
                );
                scene.insert_component(entity, LightComponent::directional());
                scene.update_world_transforms();
                Ok(entity.0)
            })
        })?,
    )?;
    nuts.set(
        "spawn_point_light",
        lua.create_function(
            |lua, (name, x, y, z, range, intensity): (String, f32, f32, f32, f32, Option<f32>)| {
                with_data(lua, |data| {
                    let scene = data.scene_mut()?;
                    let entity = scene.create_entity(
                        &name,
                        Transform::from_translation(glam::Vec3::new(x, y, z)),
                    );
                    let mut light = LightComponent::point(range);
                    light.intensity = intensity.unwrap_or(2.5).max(0.0);
                    scene.insert_component(entity, light);
                    scene.update_world_transforms();
                    Ok(entity.0)
                })
            },
        )?,
    )?;
    nuts.set(
        "spawn_spot_light",
        lua.create_function(
            |lua,
             (name, x, y, z, range, outer_angle_deg, intensity): (
                String,
                f32,
                f32,
                f32,
                f32,
                f32,
                Option<f32>,
            )| {
                with_data(lua, |data| {
                    let scene = data.scene_mut()?;
                    let entity = scene.create_entity(
                        &name,
                        Transform {
                            position: glam::Vec3::new(x, y, z),
                            rotation_euler_deg: glam::Vec3::new(-60.0, 0.0, 0.0),
                            scale: glam::Vec3::ONE,
                        },
                    );
                    let outer = outer_angle_deg.clamp(1.0, 90.0);
                    let inner = (outer * 0.6).clamp(1.0, outer);
                    let mut light = LightComponent::spot(range, inner, outer);
                    light.intensity = intensity.unwrap_or(3.0).max(0.0);
                    scene.insert_component(entity, light);
                    scene.update_world_transforms();
                    Ok(entity.0)
                })
            },
        )?,
    )?;
    nuts.set(
        "set_light_color",
        lua.create_function(|lua, (id, r, g, b): (u64, f32, f32, f32)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                update_light(scene, entity, id, |light| {
                    light.color = [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)];
                })
            })
        })?,
    )?;
    nuts.set(
        "get_light_color",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                let entity = checked_entity(scene, id)?;
                let mut values = mlua::MultiValue::new();
                if let Some(light) = get_light(scene, entity) {
                    values.push_back(mlua::Value::Number(f64::from(light.color[0])));
                    values.push_back(mlua::Value::Number(f64::from(light.color[1])));
                    values.push_back(mlua::Value::Number(f64::from(light.color[2])));
                } else {
                    values.push_back(mlua::Value::Nil);
                }
                Ok(values)
            })
        })?,
    )?;
    nuts.set(
        "set_light_intensity",
        lua.create_function(|lua, (id, intensity): (u64, f32)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                update_light(scene, entity, id, |light| {
                    light.intensity = intensity.max(0.0);
                })
            })
        })?,
    )?;
    nuts.set(
        "get_light_intensity",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                let entity = checked_entity(scene, id)?;
                Ok(get_light(scene, entity).map(|light| light.intensity))
            })
        })?,
    )?;
    nuts.set(
        "set_light_range",
        lua.create_function(|lua, (id, range): (u64, f32)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                update_light(scene, entity, id, |light| match &mut light.kind {
                    LightKind::Directional => {}
                    LightKind::Point { range: current } => *current = range.max(0.05),
                    LightKind::Spot { range: current, .. } => *current = range.max(0.05),
                })
            })
        })?,
    )?;
    nuts.set(
        "set_light_spot_angles",
        lua.create_function(|lua, (id, inner_deg, outer_deg): (u64, f32, f32)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                update_light(scene, entity, id, |light| {
                    if let LightKind::Spot {
                        inner_angle_deg,
                        outer_angle_deg,
                        ..
                    } = &mut light.kind
                    {
                        let outer = outer_deg.clamp(2.0, 90.0);
                        *outer_angle_deg = outer;
                        *inner_angle_deg = inner_deg.clamp(1.0, outer);
                    }
                })
            })
        })?,
    )?;
    nuts.set(
        "set_light_enabled",
        lua.create_function(|lua, (id, enabled): (u64, bool)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                update_light(scene, entity, id, |light| {
                    light.enabled = enabled;
                })
            })
        })?,
    )?;

    nuts.set(
        "get_texture",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                let entity = checked_entity(scene, id)?;
                let mesh = get_mesh(scene, entity).ok_or_else(|| {
                    mlua::Error::runtime(format!("entity #{id} has no MeshRenderer"))
                })?;
                Ok(mesh.texture_path)
            })
        })?,
    )?;
    nuts.set(
        "set_texture",
        lua.create_function(|lua, (id, path): (u64, Option<String>)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                let mut mesh = get_mesh(scene, entity).ok_or_else(|| {
                    mlua::Error::runtime(format!("entity #{id} has no MeshRenderer"))
                })?;
                mesh.texture_path = path.filter(|value| !value.trim().is_empty());
                scene.insert_component(entity, mesh);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "set_uv_rect",
        lua.create_function(|lua, (id, u0, v0, u1, v1): (u64, f32, f32, f32, f32)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                let mut mesh = get_mesh(scene, entity).ok_or_else(|| {
                    mlua::Error::runtime(format!("entity #{id} has no MeshRenderer"))
                })?;
                mesh.uv_rect = [u0, v0, u1, v1];
                scene.insert_component(entity, mesh);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "set_unlit",
        lua.create_function(|lua, (id, unlit): (u64, bool)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                let mut mesh = get_mesh(scene, entity).ok_or_else(|| {
                    mlua::Error::runtime(format!("entity #{id} has no MeshRenderer"))
                })?;
                mesh.unlit = unlit;
                scene.insert_component(entity, mesh);
                Ok(())
            })
        })?,
    )?;

    nuts.set(
        "get_mesh",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                let entity = checked_entity(scene, id)?;
                let mesh = get_mesh(scene, entity).ok_or_else(|| {
                    mlua::Error::runtime(format!("entity #{id} has no MeshRenderer"))
                })?;
                Ok(mesh.mesh_path)
            })
        })?,
    )?;
    nuts.set(
        "set_mesh",
        lua.create_function(|lua, (id, path): (u64, Option<String>)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                let mut mesh = get_mesh(scene, entity).ok_or_else(|| {
                    mlua::Error::runtime(format!("entity #{id} has no MeshRenderer"))
                })?;
                mesh.mesh_path = path.filter(|value| !value.trim().is_empty());
                scene.insert_component(entity, mesh);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "get_normal_map",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                let entity = checked_entity(scene, id)?;
                Ok(get_mesh(scene, entity).and_then(|mesh| mesh.normal_map_path))
            })
        })?,
    )?;
    nuts.set(
        "set_normal_map",
        lua.create_function(|lua, (id, path): (u64, Option<String>)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                let mut mesh = get_mesh(scene, entity).ok_or_else(|| {
                    mlua::Error::runtime(format!("entity #{id} has no MeshRenderer"))
                })?;
                mesh.normal_map_path = path.filter(|value| !value.trim().is_empty());
                scene.insert_component(entity, mesh);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "get_normal_strength",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                let entity = checked_entity(scene, id)?;
                Ok(get_mesh(scene, entity).map(|mesh| mesh.normal_strength))
            })
        })?,
    )?;
    nuts.set(
        "set_normal_strength",
        lua.create_function(|lua, (id, strength): (u64, f32)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                let mut mesh = get_mesh(scene, entity).ok_or_else(|| {
                    mlua::Error::runtime(format!("entity #{id} has no MeshRenderer"))
                })?;
                mesh.normal_strength = strength.clamp(0.0, 3.0);
                scene.insert_component(entity, mesh);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "generate_normal_map",
        lua.create_function(|_, (path, strength): (String, Option<f32>)| {
            let project_root = std::env::current_dir().map_err(|error| {
                mlua::Error::runtime(format!("cannot resolve project root: {error}"))
            })?;
            let mut params = NormalGenParams::default();
            if let Some(strength) = strength {
                params.strength = strength;
            }
            Ok(generate_normal_map_for_asset(&project_root, &path, &params)
                .ok()
                .map(|entry| entry.relative_path))
        })?,
    )?;
    nuts.set(
        "get_material",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                let entity = checked_entity(scene, id)?;
                Ok(get_mesh(scene, entity).and_then(|mesh| mesh.material_path))
            })
        })?,
    )?;
    nuts.set(
        "set_material",
        lua.create_function(|lua, (id, path): (u64, Option<String>)| {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let entity = checked_entity(scene, id)?;
                let mut mesh = get_mesh(scene, entity).ok_or_else(|| {
                    mlua::Error::runtime(format!("entity #{id} has no MeshRenderer"))
                })?;
                mesh.material_path = path.filter(|value| !value.trim().is_empty());
                scene.insert_component(entity, mesh);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "create_material",
        lua.create_function(
            |_, (path, r, g, b, metallic, smoothness): (String, f32, f32, f32, f32, f32)| {
                let project_root = std::env::current_dir().map_err(|error| {
                    mlua::Error::runtime(format!("cannot resolve project root: {error}"))
                })?;
                let mut relative = path.replace('\\', "/");
                if !relative.to_ascii_lowercase().ends_with(".nutmat") {
                    relative.push_str(".nutmat");
                }
                let material_path = std::path::Path::new(&relative);
                let name = material_path
                    .file_stem()
                    .and_then(|stem| stem.to_str())
                    .unwrap_or("Material")
                    .to_owned();
                let material = MaterialAsset {
                    name,
                    base_color: [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0), 1.0],
                    metallic: metallic.clamp(0.0, 1.0),
                    smoothness: smoothness.clamp(0.0, 1.0),
                    ..MaterialAsset::default()
                };
                Ok::<bool, mlua::Error>(
                    material
                        .save_to_file(&project_root.join(material_path))
                        .is_ok(),
                )
            },
        )?,
    )?;
    nuts.set(
        "spawn_model",
        lua.create_function(
            |lua, (name, mesh_path, x, y, z): (String, String, f32, f32, f32)| {
                with_data(lua, |data| {
                    let scene = data.scene_mut()?;
                    let transform = Transform::from_translation(glam::Vec3::new(x, y, z));
                    let entity = scene.create_entity(name, transform);
                    scene.insert_component(
                        entity,
                        MeshRenderer::new(PrimitiveKind::Cube, [0.86, 0.88, 0.94, 1.0])
                            .with_mesh(mesh_path),
                    );
                    Ok(entity.0)
                })
            },
        )?,
    )?;

    nuts.set(
        "is_key_down",
        lua.create_function(|lua, key: String| {
            with_data(lua, |data| Ok(data.input.is_key_down(&key)))
        })?,
    )?;
    nuts.set(
        "was_key_pressed",
        lua.create_function(|lua, key: String| {
            with_data(lua, |data| Ok(data.input.was_key_pressed(&key)))
        })?,
    )?;
    nuts.set(
        "was_key_released",
        lua.create_function(|lua, key: String| {
            with_data(lua, |data| Ok(data.input.was_key_released(&key)))
        })?,
    )?;
    nuts.set(
        "axis",
        lua.create_function(|lua, (negative, positive): (String, String)| {
            with_data(lua, |data| Ok(data.input.axis(&negative, &positive)))
        })?,
    )?;
    nuts.set(
        "is_mouse_button_down",
        lua.create_function(|lua, value: mlua::Value| {
            let Some(button) = mouse_button_from_value(&value) else {
                return Ok(false);
            };
            with_data(lua, |data| Ok(data.input.is_mouse_button_down(button)))
        })?,
    )?;
    nuts.set(
        "was_mouse_button_pressed",
        lua.create_function(|lua, value: mlua::Value| {
            let Some(button) = mouse_button_from_value(&value) else {
                return Ok(false);
            };
            with_data(lua, |data| Ok(data.input.was_mouse_button_pressed(button)))
        })?,
    )?;
    nuts.set(
        "was_mouse_button_released",
        lua.create_function(|lua, value: mlua::Value| {
            let Some(button) = mouse_button_from_value(&value) else {
                return Ok(false);
            };
            with_data(lua, |data| Ok(data.input.was_mouse_button_released(button)))
        })?,
    )?;
    let mouse_delta = lua.create_function(|lua, ()| {
        with_data(lua, |data| {
            let delta = data.input.mouse_delta();
            Ok((delta.x, delta.y))
        })
    })?;
    nuts.set("mouse_delta", mouse_delta.clone())?;
    nuts.set("get_mouse_delta", mouse_delta)?;
    let mouse_wheel = lua.create_function(|lua, ()| {
        with_data(lua, |data| {
            let wheel = data.input.mouse_wheel();
            Ok((wheel.x, wheel.y))
        })
    })?;
    nuts.set("mouse_wheel", mouse_wheel.clone())?;
    nuts.set("get_mouse_wheel", mouse_wheel)?;

    nuts.set(
        "get_ui_text",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                Ok(ui_text_of(data.scene()?, EntityId(id)).map(|text| text.text))
            })
        })?,
    )?;
    nuts.set(
        "set_ui_text",
        lua.create_function(|lua, (id, value): (u64, String)| {
            with_data(lua, |data| {
                set_ui_text_of(data.scene_mut()?, EntityId(id), value);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "set_ui_text_color",
        lua.create_function(|lua, (id, r, g, b, a): (u64, f32, f32, f32, f32)| {
            with_data(lua, |data| {
                set_ui_text_color_of(data.scene_mut()?, EntityId(id), [r, g, b, a]);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "set_ui_image_color",
        lua.create_function(|lua, (id, r, g, b, a): (u64, f32, f32, f32, f32)| {
            with_data(lua, |data| {
                set_ui_image_color_of(data.scene_mut()?, EntityId(id), [r, g, b, a]);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "set_ui_image_texture",
        lua.create_function(|lua, (id, path): (u64, Option<String>)| {
            with_data(lua, |data| {
                set_ui_image_texture_of(data.scene_mut()?, EntityId(id), path);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "get_ui_fill_amount",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                Ok(ui_fill_amount_of(data.scene()?, EntityId(id)))
            })
        })?,
    )?;
    nuts.set(
        "set_ui_fill_amount",
        lua.create_function(|lua, (id, amount): (u64, f32)| {
            with_data(lua, |data| {
                set_ui_fill_amount_of(data.scene_mut()?, EntityId(id), amount);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "get_slider_value",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                Ok(ui_slider_of(data.scene()?, EntityId(id)).map(|s| s.value))
            })
        })?,
    )?;
    nuts.set(
        "set_slider_value",
        lua.create_function(|lua, (id, value): (u64, f32)| {
            with_data(lua, |data| {
                set_ui_slider_value_of(data.scene_mut()?, EntityId(id), value);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "get_toggle_state",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                Ok(ui_toggle_of(data.scene()?, EntityId(id)).map(|t| t.is_on))
            })
        })?,
    )?;
    nuts.set(
        "set_toggle_state",
        lua.create_function(|lua, (id, is_on): (u64, bool)| {
            with_data(lua, |data| {
                set_ui_toggle_state_of(data.scene_mut()?, EntityId(id), is_on);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "get_anchored_position",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                Ok(lua_option_pair(
                    ui_rect_of(data.scene()?, EntityId(id))
                        .map(|rect| (rect.anchored_position.x, rect.anchored_position.y)),
                ))
            })
        })?,
    )?;
    nuts.set(
        "set_anchored_position",
        lua.create_function(|lua, (id, x, y): (u64, f32, f32)| {
            with_data(lua, |data| {
                set_ui_anchored_position_of(data.scene_mut()?, EntityId(id), glam::Vec2::new(x, y));
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "get_size_delta",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                Ok(lua_option_pair(
                    ui_rect_of(data.scene()?, EntityId(id))
                        .map(|rect| (rect.size_delta.x, rect.size_delta.y)),
                ))
            })
        })?,
    )?;
    nuts.set(
        "set_size_delta",
        lua.create_function(|lua, (id, width, height): (u64, f32, f32)| {
            with_data(lua, |data| {
                set_ui_size_delta_of(
                    data.scene_mut()?,
                    EntityId(id),
                    glam::Vec2::new(width, height),
                );
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "set_ui_visible",
        lua.create_function(|lua, (id, visible): (u64, bool)| {
            with_data(lua, |data| {
                set_ui_visible_of(data.scene_mut()?, EntityId(id), visible);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "get_ui_visible",
        lua.create_function(|lua, id: u64| {
            with_data(lua, |data| {
                Ok(ui_rect_of(data.scene()?, EntityId(id)).map(|r| r.visible))
            })
        })?,
    )?;
    nuts.set(
        "elapsed_time",
        lua.create_function(|lua, ()| with_data(lua, |data| Ok(data.elapsed_time)))?,
    )?;

    nuts.set(
        "get_rigidbody",
        lua.create_function(|lua, id: u64| create_rigidbody_proxy(lua, EntityId(id)))?,
    )?;
    nuts.set(
        "add_force",
        lua.create_function(
            |lua, (id, x, y, z, mode): (u64, f32, f32, f32, Option<mlua::Value>)| {
                with_data(lua, |data| {
                    data.scene_mut()?.add_force(
                        EntityId(id),
                        glam::Vec3::new(x, y, z),
                        mode_from_value(mode.as_ref()),
                    );
                    Ok(())
                })
            },
        )?,
    )?;
    nuts.set(
        "add_relative_force",
        lua.create_function(
            |lua, (id, x, y, z, mode): (u64, f32, f32, f32, Option<mlua::Value>)| {
                with_data(lua, |data| {
                    data.scene_mut()?.add_relative_force(
                        EntityId(id),
                        glam::Vec3::new(x, y, z),
                        mode_from_value(mode.as_ref()),
                    );
                    Ok(())
                })
            },
        )?,
    )?;
    nuts.set(
        "add_torque",
        lua.create_function(
            |lua, (id, x, y, z, mode): (u64, f32, f32, f32, Option<mlua::Value>)| {
                with_data(lua, |data| {
                    data.scene_mut()?.add_torque(
                        EntityId(id),
                        glam::Vec3::new(x, y, z),
                        mode_from_value(mode.as_ref()),
                    );
                    Ok(())
                })
            },
        )?,
    )?;
    nuts.set(
        "add_force_at_position",
        lua.create_function(
            |lua,
             (id, fx, fy, fz, px, py, pz, mode): (
                u64,
                f32,
                f32,
                f32,
                f32,
                f32,
                f32,
                Option<mlua::Value>,
            )| {
                with_data(lua, |data| {
                    data.scene_mut()?.add_force_at_position(
                        EntityId(id),
                        glam::Vec3::new(fx, fy, fz),
                        glam::Vec3::new(px, py, pz),
                        mode_from_value(mode.as_ref()),
                    );
                    Ok(())
                })
            },
        )?,
    )?;
    nuts.set(
        "add_explosion_force",
        lua.create_function(
            |lua,
             (id, force, ex, ey, ez, radius, extra, mode): (
                u64,
                f32,
                f32,
                f32,
                f32,
                f32,
                Option<mlua::Value>,
                Option<mlua::Value>,
            )| {
                let (upwards, mode) = match extra {
                    Some(mlua::Value::Number(value)) => (value as f32, mode),
                    Some(value) => (0.0, Some(value)),
                    None => (0.0, mode),
                };
                with_data(lua, |data| {
                    data.scene_mut()?.add_explosion_force(
                        EntityId(id),
                        force,
                        glam::Vec3::new(ex, ey, ez),
                        radius,
                        upwards,
                        mode_from_value(mode.as_ref()),
                    );
                    Ok(())
                })
            },
        )?,
    )?;
    nuts.set(
        "move_position",
        lua.create_function(|lua, (id, x, y, z): (u64, f32, f32, f32)| {
            with_data(lua, |data| {
                data.scene_mut()?
                    .move_position(EntityId(id), glam::Vec3::new(x, y, z));
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "move_rotation",
        lua.create_function(|lua, (id, x, y, z): (u64, f32, f32, f32)| {
            with_data(lua, |data| {
                data.scene_mut()?
                    .move_rotation(EntityId(id), glam::Vec3::new(x, y, z));
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "set_damping",
        lua.create_function(|lua, (id, linear, angular): (u64, f32, f32)| {
            with_data(lua, |data| {
                data.scene_mut()?.set_damping(EntityId(id), linear, angular);
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "set_constraints",
        lua.create_function(|lua, (id, bits): (u64, u32)| {
            with_data(lua, |data| {
                data.scene_mut()?
                    .set_constraints(EntityId(id), RigidbodyConstraints::from_bits(bits));
                Ok(())
            })
        })?,
    )?;
    nuts.set(
        "set_collision_detection_mode",
        lua.create_function(|lua, (id, value): (u64, mlua::Value)| {
            if let Some(mode) = collision_detection_from_value(&value) {
                with_data(lua, |data| {
                    data.scene_mut()?
                        .set_collision_detection_mode(EntityId(id), mode);
                    Ok(())
                })?;
            }
            Ok(())
        })?,
    )?;

    let gameobject_api = lua.create_table()?;
    let find = lua.create_function(|lua, name: String| {
        let id = with_data(lua, |data| Ok(data.scene()?.find_by_name(&name)))?;
        match id {
            Some(id) => Ok(mlua::Value::Table(create_gameobject_proxy(lua, id)?)),
            None => Ok(mlua::Value::Nil),
        }
    })?;
    gameobject_api.set("Find", find.clone())?;
    gameobject_api.set("find", find)?;
    gameobject_api.set(
        "FindWithTag",
        lua.create_function(|lua, tag: String| {
            let id = with_data(lua, |data| {
                let scene = data.scene()?;
                Ok(scene
                    .entity_ids()
                    .into_iter()
                    .find(|id| scene.compare_tag(*id, &tag)))
            })?;
            match id {
                Some(id) => Ok(mlua::Value::Table(create_gameobject_proxy(lua, id)?)),
                None => Ok(mlua::Value::Nil),
            }
        })?,
    )?;
    lua.globals().set("GameObject", gameobject_api)?;

    install_quality_api(lua, &nuts)?;
    install_character_animation_api(lua, &nuts)?;
    install_animator_api(lua, &nuts)?;
    lua.globals().set("nuts", nuts.clone())?;
    install_phase27_api(lua, &nuts)?;
    Ok(())
}

fn value_number(value: &mlua::Value) -> Option<f32> {
    match value {
        mlua::Value::Number(value) => Some(*value as f32),
        mlua::Value::Integer(value) => Some(*value as f32),
        _ => None,
    }
}

fn value_bool(value: &mlua::Value) -> Option<bool> {
    match value {
        mlua::Value::Boolean(value) => Some(*value),
        _ => None,
    }
}

fn lua_value_entity_id(value: &mlua::Value) -> Option<EntityId> {
    match value {
        mlua::Value::Integer(id) if *id >= 0 => Some(EntityId(*id as u64)),
        mlua::Value::Number(id) if *id >= 0.0 => Some(EntityId(*id as u64)),
        mlua::Value::Table(table) => {
            if let Ok(Some(id)) = table.get::<Option<u64>>("entity_id") {
                return Some(EntityId(id));
            }
            if let Ok(Some(id)) = table.get::<Option<u64>>("id") {
                return Some(EntityId(id));
            }
            if let Ok(Some(transform)) = table.get::<Option<mlua::Table>>("transform") {
                return lua_value_entity_id(&mlua::Value::Table(transform));
            }
            None
        }
        _ => None,
    }
}

fn lua_target_position(lua: &Lua, value: &mlua::Value) -> mlua::Result<Option<Vec3>> {
    if let Some(entity) = lua_value_entity_id(value) {
        return with_data(lua, |data| Ok(data.scene()?.world_position(entity)));
    }
    Ok(value_vec3(value))
}

fn value_vec3(value: &mlua::Value) -> Option<Vec3> {
    let mlua::Value::Table(table) = value else {
        return None;
    };
    let x = table
        .get::<Option<f32>>("x")
        .ok()
        .flatten()
        .or_else(|| table.get::<Option<f32>>(1).ok().flatten())?;
    let y = table
        .get::<Option<f32>>("y")
        .ok()
        .flatten()
        .or_else(|| table.get::<Option<f32>>(2).ok().flatten())?;
    let z = table
        .get::<Option<f32>>("z")
        .ok()
        .flatten()
        .or_else(|| table.get::<Option<f32>>(3).ok().flatten())?;
    Some(Vec3::new(x, y, z))
}

fn lua_option_pair(value: Option<(f32, f32)>) -> mlua::Variadic<mlua::Value> {
    match value {
        Some((x, y)) => vec![mlua::Value::Number(x as f64), mlua::Value::Number(y as f64)]
            .into_iter()
            .collect(),
        None => Vec::new().into_iter().collect(),
    }
}

fn lua_vec3(lua: &Lua, value: Vec3) -> mlua::Result<mlua::Value> {
    let table = lua.create_table()?;
    table.set("x", value.x)?;
    table.set("y", value.y)?;
    table.set("z", value.z)?;
    Ok(mlua::Value::Table(table))
}

fn mode_from_value(value: Option<&mlua::Value>) -> ForceMode {
    let Some(value) = value else {
        return ForceMode::Force;
    };
    match value {
        mlua::Value::Integer(value) => match *value {
            1 => ForceMode::Acceleration,
            2 => ForceMode::Impulse,
            3 => ForceMode::VelocityChange,
            _ => ForceMode::Force,
        },
        mlua::Value::Number(value) => match *value as i64 {
            1 => ForceMode::Acceleration,
            2 => ForceMode::Impulse,
            3 => ForceMode::VelocityChange,
            _ => ForceMode::Force,
        },
        mlua::Value::String(value) => {
            let value = value
                .to_str()
                .map(|value| value.to_string())
                .unwrap_or_default()
                .to_ascii_lowercase();
            match value.as_str() {
                "acceleration" => ForceMode::Acceleration,
                "impulse" => ForceMode::Impulse,
                "velocitychange" | "velocity_change" => ForceMode::VelocityChange,
                _ => ForceMode::Force,
            }
        }
        _ => ForceMode::Force,
    }
}

fn collision_detection_from_value(value: &mlua::Value) -> Option<CollisionDetectionMode> {
    if let Some(name) = value.as_string().and_then(|name| name.to_str().ok()) {
        return match name.to_ascii_lowercase().as_str() {
            "continuous" => Some(CollisionDetectionMode::Continuous),
            "continuousdynamic" | "continuous_dynamic" => {
                Some(CollisionDetectionMode::ContinuousDynamic)
            }
            "continuousspeculative" | "continuous_speculative" => {
                Some(CollisionDetectionMode::ContinuousSpeculative)
            }
            "discrete" => Some(CollisionDetectionMode::Discrete),
            _ => None,
        };
    }
    let index = match value {
        mlua::Value::Integer(value) => *value,
        mlua::Value::Number(value) => *value as i64,
        _ => return None,
    };
    CollisionDetectionMode::ALL
        .get(index.max(0) as usize)
        .copied()
}

fn interpolation_from_value(value: &mlua::Value) -> Option<RigidbodyInterpolation> {
    if let Some(name) = value.as_string().and_then(|name| name.to_str().ok()) {
        return match name.to_ascii_lowercase().as_str() {
            "interpolate" => Some(RigidbodyInterpolation::Interpolate),
            "extrapolate" => Some(RigidbodyInterpolation::Extrapolate),
            "none" => Some(RigidbodyInterpolation::None),
            _ => None,
        };
    }
    let index = match value {
        mlua::Value::Integer(value) => *value,
        mlua::Value::Number(value) => *value as i64,
        _ => return None,
    };
    RigidbodyInterpolation::ALL
        .get(index.max(0) as usize)
        .copied()
}

fn parse_vec3_prefix(values: &[mlua::Value]) -> Option<(Vec3, usize)> {
    if let Some(value) = values.first() {
        if let Some(vector) = value_vec3(value) {
            return Some((vector, 1));
        }
    }
    if values.len() >= 3 {
        return Some((
            Vec3::new(
                value_number(&values[0])?,
                value_number(&values[1])?,
                value_number(&values[2])?,
            ),
            3,
        ));
    }
    None
}

fn register_lua_method(
    methods: &mlua::Table,
    names: &[&str],
    function: Function,
) -> mlua::Result<()> {
    for name in names {
        methods.set(*name, function.clone())?;
    }
    Ok(())
}

fn get_rigidbody_property(lua: &Lua, entity: EntityId, key: &str) -> mlua::Result<mlua::Value> {
    with_data(lua, |data| {
        let scene = data.scene()?;
        let Some(hecs_entity) = scene.find_by_id(entity) else {
            return Ok(mlua::Value::Nil);
        };
        let Ok(body) = scene.world().get::<&RigidBody>(hecs_entity) else {
            return Ok(mlua::Value::Nil);
        };
        let transform = scene
            .world()
            .get::<&Transform>(hecs_entity)
            .map(|transform| *transform)
            .unwrap_or_default();
        let constraints = body.effective_constraints();
        match key {
            "velocity" | "linearVelocity" | "linear_velocity" => {
                lua_vec3(lua, body.linear_velocity)
            }
            "angularVelocity" | "angular_velocity" => lua_vec3(lua, body.angular_velocity),
            "position" => lua_vec3(lua, transform.position),
            "rotation" => lua_vec3(lua, transform.rotation_euler_deg),
            "mass" => Ok(mlua::Value::Number(body.mass as f64)),
            "drag" | "linearDamping" | "linear_damping" => {
                Ok(mlua::Value::Number(body.linear_damping as f64))
            }
            "angularDrag" | "angularDamping" | "angular_damping" => {
                Ok(mlua::Value::Number(body.angular_damping as f64))
            }
            "useGravity" | "use_gravity" => Ok(mlua::Value::Boolean(body.use_gravity)),
            "gravityScale" | "gravity_scale" => Ok(mlua::Value::Number(body.gravity_scale as f64)),
            "isKinematic" | "is_kinematic" => Ok(mlua::Value::Boolean(
                body.is_kinematic || body.body_type == BodyType::Kinematic,
            )),
            "freezeRotation" | "freeze_rotation" => Ok(mlua::Value::Boolean(
                constraints.freeze_rotation_x
                    && constraints.freeze_rotation_y
                    && constraints.freeze_rotation_z,
            )),
            "constraints" => Ok(mlua::Value::Integer(body.constraints.to_bits() as i64)),
            "collisionDetectionMode" | "collision_detection_mode" => Ok(mlua::Value::String(
                lua.create_string(body.collision_detection_mode.label())?,
            )),
            "interpolation" => Ok(mlua::Value::String(
                lua.create_string(body.interpolation.label())?,
            )),
            "centerOfMass" | "center_of_mass" => lua_vec3(lua, body.center_of_mass),
            "worldCenterOfMass" | "world_center_of_mass" => {
                lua_vec3(lua, body.world_center_of_mass(&transform))
            }
            "inertiaTensor" | "inertia_tensor" => lua_vec3(lua, body.inertia_tensor),
            "maxLinearVelocity" | "max_linear_velocity" => {
                Ok(mlua::Value::Number(body.max_linear_velocity as f64))
            }
            "maxAngularVelocity" | "max_angular_velocity" => {
                Ok(mlua::Value::Number(body.max_angular_velocity as f64))
            }
            "maxDepenetrationVelocity" | "max_depenetration_velocity" => {
                Ok(mlua::Value::Number(body.max_depenetration_velocity as f64))
            }
            "sleepThreshold" | "sleep_threshold" => {
                Ok(mlua::Value::Number(body.sleep_threshold as f64))
            }
            "detectCollisions" | "detect_collisions" => {
                Ok(mlua::Value::Boolean(body.detect_collisions))
            }
            "isSleeping" | "is_sleeping" => Ok(mlua::Value::Boolean(body.is_sleeping)),
            _ => Ok(mlua::Value::Nil),
        }
    })
}

fn set_rigidbody_property(
    lua: &Lua,
    entity: EntityId,
    key: &str,
    value: mlua::Value,
) -> mlua::Result<()> {
    with_data(lua, |data| {
        let scene = data.scene_mut()?;
        let Some(hecs_entity) = scene.find_by_id(entity) else {
            return Err(mlua::Error::runtime("entity does not exist"));
        };
        let Ok(mut body) = scene
            .world()
            .get::<&RigidBody>(hecs_entity)
            .map(|body| *body)
        else {
            return Err(mlua::Error::runtime(format!(
                "entity #{} has no RigidBody",
                entity
            )));
        };
        let mut transform = scene
            .world()
            .get::<&Transform>(hecs_entity)
            .map(|transform| *transform)
            .unwrap_or_default();
        let mut transform_changed = false;

        match key {
            "velocity" | "linearVelocity" | "linear_velocity" => {
                if let Some(vector) = value_vec3(&value) {
                    body.linear_velocity = vector;
                    body.wake_up();
                }
            }
            "angularVelocity" | "angular_velocity" => {
                if let Some(vector) = value_vec3(&value) {
                    body.angular_velocity = vector;
                    body.wake_up();
                }
            }
            "position" => {
                if let Some(vector) = value_vec3(&value) {
                    transform.position = vector;
                    transform_changed = true;
                    body.wake_up();
                }
            }
            "rotation" => {
                if let Some(vector) = value_vec3(&value) {
                    transform.rotation_euler_deg = vector;
                    transform_changed = true;
                    body.wake_up();
                }
            }
            "mass" => {
                if let Some(value) = value_number(&value) {
                    body.mass = value.max(0.0001);
                }
            }
            "drag" | "linearDamping" | "linear_damping" => {
                if let Some(value) = value_number(&value) {
                    body.linear_damping = value.max(0.0);
                }
            }
            "angularDrag" | "angularDamping" | "angular_damping" => {
                if let Some(value) = value_number(&value) {
                    body.angular_damping = value.max(0.0);
                }
            }
            "useGravity" | "use_gravity" => {
                if let Some(value) = value_bool(&value) {
                    body.use_gravity = value;
                }
            }
            "gravityScale" | "gravity_scale" => {
                if let Some(value) = value_number(&value) {
                    body.gravity_scale = value;
                }
            }
            "isKinematic" | "is_kinematic" => {
                if let Some(value) = value_bool(&value) {
                    body.is_kinematic = value;
                    if value {
                        body.body_type = BodyType::Kinematic;
                    } else if body.body_type == BodyType::Kinematic {
                        body.body_type = BodyType::Dynamic;
                    }
                }
            }
            "freezeRotation" | "freeze_rotation" => {
                if let Some(value) = value_bool(&value) {
                    body.constraints.freeze_rotation_x = value;
                    body.constraints.freeze_rotation_y = value;
                    body.constraints.freeze_rotation_z = value;
                    body.freeze_rotation = FreezeRotation {
                        x: value,
                        y: value,
                        z: value,
                    };
                }
            }
            "constraints" => {
                let bits = value_number(&value).map(|value| value as u32);
                if let Some(bits) = bits {
                    body.constraints = RigidbodyConstraints::from_bits(bits);
                    body.lock_z = body.constraints.freeze_position_z;
                    body.freeze_rotation = FreezeRotation {
                        x: body.constraints.freeze_rotation_x,
                        y: body.constraints.freeze_rotation_y,
                        z: body.constraints.freeze_rotation_z,
                    };
                }
            }
            "collisionDetectionMode" | "collision_detection_mode" => {
                if let Some(mode) = collision_detection_from_value(&value) {
                    body.collision_detection_mode = mode;
                }
            }
            "interpolation" => {
                if let Some(mode) = interpolation_from_value(&value) {
                    body.interpolation = mode;
                }
            }
            "centerOfMass" | "center_of_mass" => {
                if let Some(vector) = value_vec3(&value) {
                    body.center_of_mass = vector;
                    body.automatic_center_of_mass = false;
                }
            }
            "inertiaTensor" | "inertia_tensor" => {
                if let Some(vector) = value_vec3(&value) {
                    body.inertia_tensor = vector;
                    body.automatic_tensor = false;
                }
            }
            "maxLinearVelocity" | "max_linear_velocity" => {
                if let Some(value) = value_number(&value) {
                    body.max_linear_velocity = value.max(0.0);
                }
            }
            "maxAngularVelocity" | "max_angular_velocity" => {
                if let Some(value) = value_number(&value) {
                    body.max_angular_velocity = value.max(0.0);
                }
            }
            "maxDepenetrationVelocity" | "max_depenetration_velocity" => {
                if let Some(value) = value_number(&value) {
                    body.max_depenetration_velocity = value.max(0.0);
                }
            }
            "sleepThreshold" | "sleep_threshold" => {
                if let Some(value) = value_number(&value) {
                    body.sleep_threshold = value.max(0.0);
                }
            }
            "detectCollisions" | "detect_collisions" => {
                if let Some(value) = value_bool(&value) {
                    body.detect_collisions = value;
                }
            }
            _ => {}
        }

        body.sync_body_type();
        body.sync_constraints();
        let _ = scene.world_mut().insert_one(hecs_entity, body);
        if transform_changed {
            let _ = scene.world_mut().insert_one(hecs_entity, transform);
            scene.update_world_transforms();
        }
        Ok(())
    })
}

fn set_proxy_method(table: &mlua::Table, names: &[&str], function: &Function) -> mlua::Result<()> {
    for name in names {
        table.set(*name, function.clone())?;
    }
    Ok(())
}

fn create_ui_proxy(
    lua: &Lua,
    entity: EntityId,
    component: &'static str,
) -> mlua::Result<mlua::Table> {
    let table = lua.create_table()?;
    match component {
        "text" => {
            let get_text = lua.create_function(move |lua, _: mlua::Value| {
                with_data(lua, |data| {
                    Ok(ui_text_of(data.scene()?, entity).map(|text| text.text))
                })
            })?;
            set_proxy_method(&table, &["get_text", "GetText"], &get_text)?;
            let set_text =
                lua.create_function(move |lua, (_this, value): (mlua::Value, String)| {
                    with_data(lua, |data| {
                        set_ui_text_of(data.scene_mut()?, entity, value);
                        Ok(())
                    })
                })?;
            set_proxy_method(&table, &["set_text", "SetText"], &set_text)?;
            let set_color = lua.create_function(
                move |lua, (_this, r, g, b, a): (mlua::Value, f32, f32, f32, f32)| {
                    with_data(lua, |data| {
                        set_ui_text_color_of(data.scene_mut()?, entity, [r, g, b, a]);
                        Ok(())
                    })
                },
            )?;
            set_proxy_method(&table, &["set_color", "SetColor"], &set_color)?;
        }
        "image" => {
            let set_color = lua.create_function(
                move |lua, (_this, r, g, b, a): (mlua::Value, f32, f32, f32, f32)| {
                    with_data(lua, |data| {
                        set_ui_image_color_of(data.scene_mut()?, entity, [r, g, b, a]);
                        Ok(())
                    })
                },
            )?;
            set_proxy_method(&table, &["set_color", "SetColor"], &set_color)?;
            let set_texture =
                lua.create_function(move |lua, (_this, path): (mlua::Value, Option<String>)| {
                    with_data(lua, |data| {
                        set_ui_image_texture_of(data.scene_mut()?, entity, path);
                        Ok(())
                    })
                })?;
            set_proxy_method(&table, &["set_texture", "SetTexture"], &set_texture)?;
            let get_fill = lua.create_function(move |lua, _: mlua::Value| {
                with_data(lua, |data| Ok(ui_fill_amount_of(data.scene()?, entity)))
            })?;
            set_proxy_method(&table, &["get_fill_amount", "GetFillAmount"], &get_fill)?;
            let set_fill =
                lua.create_function(move |lua, (_this, amount): (mlua::Value, f32)| {
                    with_data(lua, |data| {
                        set_ui_fill_amount_of(data.scene_mut()?, entity, amount);
                        Ok(())
                    })
                })?;
            set_proxy_method(&table, &["set_fill_amount", "SetFillAmount"], &set_fill)?;
        }
        "button" => {
            let get_interactable = lua.create_function(move |lua, _: mlua::Value| {
                with_data(lua, |data| {
                    Ok(ui_button_of(data.scene()?, entity).map(|button| button.interactable))
                })
            })?;
            set_proxy_method(
                &table,
                &["get_interactable", "GetInteractable"],
                &get_interactable,
            )?;
            let set_interactable =
                lua.create_function(move |lua, (_this, value): (mlua::Value, bool)| {
                    with_data(lua, |data| {
                        set_ui_button_interactable_of(data.scene_mut()?, entity, value);
                        Ok(())
                    })
                })?;
            set_proxy_method(
                &table,
                &["set_interactable", "SetInteractable"],
                &set_interactable,
            )?;
        }
        "slider" => {
            let get_value = lua.create_function(move |lua, _: mlua::Value| {
                with_data(lua, |data| {
                    Ok(ui_slider_of(data.scene()?, entity).map(|slider| slider.value))
                })
            })?;
            set_proxy_method(&table, &["get_value", "GetValue"], &get_value)?;
            let set_value =
                lua.create_function(move |lua, (_this, value): (mlua::Value, f32)| {
                    with_data(lua, |data| {
                        set_ui_slider_value_of(data.scene_mut()?, entity, value);
                        Ok(())
                    })
                })?;
            set_proxy_method(&table, &["set_value", "SetValue"], &set_value)?;
        }
        "toggle" => {
            let get_state = lua.create_function(move |lua, _: mlua::Value| {
                with_data(lua, |data| {
                    Ok(ui_toggle_of(data.scene()?, entity).map(|toggle| toggle.is_on))
                })
            })?;
            set_proxy_method(&table, &["get_state", "GetState"], &get_state)?;
            let set_state =
                lua.create_function(move |lua, (_this, is_on): (mlua::Value, bool)| {
                    with_data(lua, |data| {
                        set_ui_toggle_state_of(data.scene_mut()?, entity, is_on);
                        Ok(())
                    })
                })?;
            set_proxy_method(&table, &["set_state", "SetState"], &set_state)?;
        }
        "rect_transform" => {
            let get_position = lua.create_function(move |lua, _: mlua::Value| {
                with_data(lua, |data| {
                    Ok(lua_option_pair(ui_rect_of(data.scene()?, entity).map(
                        |rect| (rect.anchored_position.x, rect.anchored_position.y),
                    )))
                })
            })?;
            set_proxy_method(
                &table,
                &["get_anchored_position", "GetAnchoredPosition"],
                &get_position,
            )?;
            let set_position =
                lua.create_function(move |lua, (_this, x, y): (mlua::Value, f32, f32)| {
                    with_data(lua, |data| {
                        set_ui_anchored_position_of(
                            data.scene_mut()?,
                            entity,
                            glam::Vec2::new(x, y),
                        );
                        Ok(())
                    })
                })?;
            set_proxy_method(
                &table,
                &["set_anchored_position", "SetAnchoredPosition"],
                &set_position,
            )?;
            let get_size = lua.create_function(move |lua, _: mlua::Value| {
                with_data(lua, |data| {
                    Ok(lua_option_pair(
                        ui_rect_of(data.scene()?, entity)
                            .map(|rect| (rect.size_delta.x, rect.size_delta.y)),
                    ))
                })
            })?;
            set_proxy_method(&table, &["get_size_delta", "GetSizeDelta"], &get_size)?;
            let set_size = lua.create_function(
                move |lua, (_this, width, height): (mlua::Value, f32, f32)| {
                    with_data(lua, |data| {
                        set_ui_size_delta_of(
                            data.scene_mut()?,
                            entity,
                            glam::Vec2::new(width, height),
                        );
                        Ok(())
                    })
                },
            )?;
            set_proxy_method(&table, &["set_size_delta", "SetSizeDelta"], &set_size)?;
            let set_visible =
                lua.create_function(move |lua, (_this, visible): (mlua::Value, bool)| {
                    with_data(lua, |data| {
                        set_ui_visible_of(data.scene_mut()?, entity, visible);
                        Ok(())
                    })
                })?;
            set_proxy_method(&table, &["set_visible", "SetVisible"], &set_visible)?;
        }
        _ => {}
    }
    Ok(table)
}

fn has_component(scene: &Scene, entity: EntityId, name: &str) -> bool {
    let Some(hecs_entity) = scene.find_by_id(entity) else {
        return false;
    };
    match name {
        "transform" => true,
        "rigidbody" | "rigid body" => scene.world().get::<&RigidBody>(hecs_entity).is_ok(),
        "collider" => scene.world().get::<&Collider>(hecs_entity).is_ok(),
        "meshrenderer" | "mesh renderer" | "mesh" => {
            scene.world().get::<&MeshRenderer>(hecs_entity).is_ok()
        }
        "light" => scene.world().get::<&LightComponent>(hecs_entity).is_ok(),
        "camera" => scene.world().get::<&CameraComponent>(hecs_entity).is_ok(),
        "animator" => scene.world().get::<&AnimatorComponent>(hecs_entity).is_ok(),
        "luascript" | "lua script" => scene.world().get::<&LuaScript>(hecs_entity).is_ok(),
        "particleemitter" | "particle emitter" => {
            scene.world().get::<&ParticleEmitter>(hecs_entity).is_ok()
        }
        "canvas" | "uicanvas" | "ui canvas" => scene.world().get::<&UiCanvas>(hecs_entity).is_ok(),
        "postprocessvolume" | "post process volume" => {
            scene.world().get::<&PostProcessVolume>(hecs_entity).is_ok()
        }
        "water" => scene
            .world()
            .get::<&nuts_core::WaterComponent>(hecs_entity)
            .is_ok(),
        "text" | "ui text" | "uitext" => scene.world().get::<&UiText>(hecs_entity).is_ok(),
        "image" | "ui image" | "uiimage" => scene.world().get::<&UiImage>(hecs_entity).is_ok(),
        "button" | "ui button" | "uibutton" => scene.world().get::<&UiButton>(hecs_entity).is_ok(),
        "slider" | "ui slider" | "uislider" => scene.world().get::<&UiSlider>(hecs_entity).is_ok(),
        "toggle" | "checkbox" | "ui toggle" | "uitoggle" => {
            scene.world().get::<&UiToggle>(hecs_entity).is_ok()
        }
        "recttransform" | "rect transform" => {
            scene.world().get::<&RectTransform>(hecs_entity).is_ok()
        }
        "gameobject" | "game object" => true,
        _ => false,
    }
}

fn create_transform_proxy(lua: &Lua, entity: EntityId) -> mlua::Result<mlua::Table> {
    let methods = lua.create_table()?;
    for (names, property) in [
        (
            [
                "GetPosition",
                "get_position",
                "GetLocalPosition",
                "get_local_position",
            ]
            .as_slice(),
            "position",
        ),
        (
            [
                "GetRotation",
                "get_rotation",
                "GetLocalRotation",
                "get_local_rotation",
            ]
            .as_slice(),
            "rotation",
        ),
        (
            ["GetScale", "get_scale", "GetLocalScale", "get_local_scale"].as_slice(),
            "scale",
        ),
    ] {
        let property = property.to_owned();
        let getter = lua.create_function(move |lua, _: mlua::Value| {
            with_data(lua, |data| {
                let transform = get_transform(data.scene()?, entity);
                match property.as_str() {
                    "rotation" => lua_vec3(lua, transform.rotation_euler_deg),
                    "scale" => lua_vec3(lua, transform.scale),
                    _ => lua_vec3(lua, transform.position),
                }
            })
        })?;
        register_lua_method(&methods, names, getter)?;
    }
    for (names, axis) in [
        (["GetForward", "get_forward"].as_slice(), Vec3::NEG_Z),
        (["GetRight", "get_right"].as_slice(), Vec3::X),
        (["GetUp", "get_up"].as_slice(), Vec3::Y),
    ] {
        let getter = lua.create_function(move |lua, _: mlua::Value| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                lua_vec3(lua, scene_world_rotation(scene, entity) * axis)
            })
        })?;
        register_lua_method(&methods, names, getter)?;
    }
    let set_position = lua.create_function(move |lua, args: mlua::Variadic<mlua::Value>| {
        let values: Vec<mlua::Value> = args.into_iter().skip(1).collect();
        if let Some((position, _)) = parse_vec3_prefix(&values) {
            with_data(lua, |data| {
                let mut transform = get_transform(data.scene()?, entity);
                transform.position = position;
                set_transform(data.scene_mut()?, entity, transform);
                Ok(())
            })?;
        }
        Ok(())
    })?;
    register_lua_method(
        &methods,
        &[
            "SetPosition",
            "set_position",
            "SetLocalPosition",
            "set_local_position",
        ],
        set_position,
    )?;
    let set_rotation = lua.create_function(move |lua, args: mlua::Variadic<mlua::Value>| {
        let values: Vec<mlua::Value> = args.into_iter().skip(1).collect();
        if let Some((rotation, _)) = parse_vec3_prefix(&values) {
            with_data(lua, |data| {
                let mut transform = get_transform(data.scene()?, entity);
                transform.rotation_euler_deg = rotation;
                set_transform(data.scene_mut()?, entity, transform);
                Ok(())
            })?;
        }
        Ok(())
    })?;
    register_lua_method(
        &methods,
        &[
            "SetRotation",
            "set_rotation",
            "SetLocalRotation",
            "set_local_rotation",
        ],
        set_rotation,
    )?;
    let set_scale = lua.create_function(move |lua, args: mlua::Variadic<mlua::Value>| {
        let values: Vec<mlua::Value> = args.into_iter().skip(1).collect();
        if let Some((scale, _)) = parse_vec3_prefix(&values) {
            with_data(lua, |data| {
                let mut transform = get_transform(data.scene()?, entity);
                transform.scale = scale;
                set_transform(data.scene_mut()?, entity, transform);
                Ok(())
            })?;
        }
        Ok(())
    })?;
    register_lua_method(
        &methods,
        &["SetScale", "set_scale", "SetLocalScale", "set_local_scale"],
        set_scale,
    )?;
    let look_at = lua.create_function(
        move |lua, (_this, target): (mlua::Value, mlua::Value)| -> mlua::Result<bool> {
            let Some(target) = lua_target_position(lua, &target)? else {
                return Ok(false);
            };
            with_data(lua, |data| Ok(data.scene_mut()?.look_at(entity, target)))
        },
    )?;
    register_lua_method(&methods, &["LookAt", "look_at"], look_at)?;

    let set_yaw_pitch = lua.create_function(
        move |lua, (_this, yaw_deg, pitch_deg): (mlua::Value, f32, f32)| {
            with_data(lua, |data| {
                let mut transform = get_transform(data.scene()?, entity);
                transform.set_yaw_pitch_deg(yaw_deg, pitch_deg);
                set_transform(data.scene_mut()?, entity, transform);
                Ok(())
            })
        },
    )?;
    register_lua_method(
        &methods,
        &["SetYawPitch", "set_yaw_pitch", "setyawpitch"],
        set_yaw_pitch,
    )?;
    let get_yaw_pitch = lua.create_function(move |lua, _: mlua::Value| {
        with_data(lua, |data| {
            Ok(get_transform(data.scene()?, entity).yaw_pitch_deg())
        })
    })?;
    register_lua_method(
        &methods,
        &["GetYawPitch", "get_yaw_pitch", "getyawpitch"],
        get_yaw_pitch,
    )?;

    let proxy = lua.create_table()?;
    proxy.set("entity_id", entity.0)?;
    proxy.set("type", "Transform")?;
    let meta = lua.create_table()?;
    let methods_for_index = methods.clone();
    meta.set(
        "__index",
        lua.create_function(move |lua, (_this, key): (mlua::Table, String)| {
            if let Ok(Some(function)) = methods_for_index.get::<Option<Function>>(key.as_str()) {
                return Ok(mlua::Value::Function(function));
            }
            with_data(lua, |data| {
                let transform = get_transform(data.scene()?, entity);
                match key.as_str() {
                    "position" | "localPosition" => lua_vec3(lua, transform.position),
                    "rotation" | "eulerAngles" | "localRotation" => {
                        lua_vec3(lua, transform.rotation_euler_deg)
                    }
                    "scale" | "localScale" => lua_vec3(lua, transform.scale),
                    "forward" => lua_vec3(
                        lua,
                        scene_world_rotation(data.scene()?, entity) * Vec3::NEG_Z,
                    ),
                    "right" => lua_vec3(lua, scene_world_rotation(data.scene()?, entity) * Vec3::X),
                    "up" => lua_vec3(lua, scene_world_rotation(data.scene()?, entity) * Vec3::Y),
                    _ => Ok(mlua::Value::Nil),
                }
            })
        })?,
    )?;
    meta.set(
        "__newindex",
        lua.create_function(
            move |lua, (_this, key, value): (mlua::Table, String, mlua::Value)| {
                let Some(vector) = value_vec3(&value) else {
                    return Ok(());
                };
                with_data(lua, |data| {
                    let mut transform = get_transform(data.scene()?, entity);
                    match key.as_str() {
                        "position" | "localPosition" => transform.position = vector,
                        "rotation" | "eulerAngles" => transform.rotation_euler_deg = vector,
                        "scale" | "localScale" => transform.scale = vector,
                        _ => return Ok(()),
                    }
                    set_transform(data.scene_mut()?, entity, transform);
                    Ok(())
                })
            },
        )?,
    )?;
    proxy.set_metatable(Some(meta));
    Ok(proxy)
}

fn create_camera_proxy(lua: &Lua, entity: EntityId) -> mlua::Result<mlua::Table> {
    let proxy = lua.create_table()?;
    proxy.set("entity_id", entity.0)?;
    proxy.set("type", "Camera")?;
    proxy.set(
        "GetGameObject",
        lua.create_function(move |lua, _: mlua::Value| {
            Ok(mlua::Value::Table(create_gameobject_proxy(lua, entity)?))
        })?,
    )?;
    let get_is_main = lua.create_function(move |lua, _: mlua::Value| {
        with_data(lua, |data| Ok(data.scene()?.camera_is_main(entity)))
    })?;
    set_proxy_method(&proxy, &["get_is_main", "GetIsMain"], &get_is_main)?;
    let set_is_main = lua.create_function(move |lua, (_this, is_main): (mlua::Value, bool)| {
        with_data(lua, |data| {
            Ok(data.scene_mut()?.set_camera_main(entity, is_main))
        })
    })?;
    set_proxy_method(&proxy, &["set_is_main", "SetIsMain"], &set_is_main)?;
    let set_main = lua.create_function(move |lua, _: mlua::Value| {
        with_data(lua, |data| Ok(data.scene_mut()?.set_main_camera(entity)))
    })?;
    set_proxy_method(&proxy, &["set_main_camera", "SetMainCamera"], &set_main)?;
    let look_at = lua.create_function(
        move |lua, args: mlua::Variadic<mlua::Value>| -> mlua::Result<bool> {
            // Accept both `camera:lookat(target)` and `camera.lookat(target)`.
            let target = match args.len() {
                0 => return Ok(false),
                1 => args[0].clone(),
                _ => args[1].clone(),
            };
            let Some(target) = lua_target_position(lua, &target)? else {
                return Ok(false);
            };
            with_data(lua, |data| Ok(data.scene_mut()?.look_at(entity, target)))
        },
    )?;
    set_proxy_method(&proxy, &["LookAt", "look_at", "lookat"], &look_at)?;

    let set_yaw_pitch = lua.create_function(
        move |lua, (_this, yaw_deg, pitch_deg): (mlua::Value, f32, f32)| {
            with_data(lua, |data| {
                let mut transform = get_transform(data.scene()?, entity);
                transform.set_yaw_pitch_deg(yaw_deg, pitch_deg);
                set_transform(data.scene_mut()?, entity, transform);
                Ok(())
            })
        },
    )?;
    set_proxy_method(
        &proxy,
        &["SetYawPitch", "set_yaw_pitch", "setyawpitch"],
        &set_yaw_pitch,
    )?;

    let get_yaw_pitch = lua.create_function(move |lua, _: mlua::Value| {
        with_data(lua, |data| {
            Ok(get_transform(data.scene()?, entity).yaw_pitch_deg())
        })
    })?;
    set_proxy_method(
        &proxy,
        &["GetYawPitch", "get_yaw_pitch", "getyawpitch"],
        &get_yaw_pitch,
    )?;

    let get_fov = lua.create_function(move |lua, _: mlua::Value| {
        with_data(lua, |data| {
            let scene = data.scene()?;
            let hecs = scene
                .find_by_id(entity)
                .ok_or_else(|| mlua::Error::runtime("camera entity does not exist"))?;
            let camera = scene
                .world()
                .get::<&CameraComponent>(hecs)
                .map(|camera| *camera)
                .map_err(|_| mlua::Error::runtime("entity has no Camera"))?;
            Ok(match camera.projection {
                ProjectionMode::Perspective { fov_y, .. } => fov_y.to_degrees(),
                ProjectionMode::Orthographic { .. } => 0.0,
            })
        })
    })?;
    set_proxy_method(&proxy, &["get_fov", "GetFov"], &get_fov)?;
    let set_fov = lua.create_function(move |lua, (_this, fov): (mlua::Value, f32)| {
        with_data(lua, |data| {
            let scene = data.scene_mut()?;
            let hecs = scene
                .find_by_id(entity)
                .ok_or_else(|| mlua::Error::runtime("camera entity does not exist"))?;
            let mut camera = scene
                .world()
                .get::<&CameraComponent>(hecs)
                .map(|camera| *camera)
                .map_err(|_| mlua::Error::runtime("entity has no Camera"))?;
            let (near, far) = match camera.projection {
                ProjectionMode::Perspective { near, far, .. }
                | ProjectionMode::Orthographic { near, far, .. } => (near, far),
            };
            camera.projection = ProjectionMode::Perspective {
                fov_y: fov.clamp(1.0, 179.0).to_radians(),
                near,
                far,
            };
            scene.insert_component(entity, camera);
            Ok(())
        })
    })?;
    set_proxy_method(&proxy, &["set_fov", "SetFov"], &set_fov)?;
    Ok(proxy)
}

fn water_of(scene: &Scene, entity: EntityId) -> Option<nuts_core::WaterComponent> {
    let hecs_entity = scene.find_by_id(entity)?;
    scene
        .world()
        .get::<&nuts_core::WaterComponent>(hecs_entity)
        .ok()
        .map(|water| *water)
}

fn update_water(
    lua: &Lua,
    entity: EntityId,
    update: impl FnOnce(&mut nuts_core::WaterComponent),
) -> mlua::Result<()> {
    with_data(lua, |data| {
        let scene = data.scene_mut()?;
        let hecs_entity = scene
            .find_by_id(entity)
            .ok_or_else(|| mlua::Error::runtime("entity does not exist"))?;
        let mut water = scene
            .world()
            .get::<&nuts_core::WaterComponent>(hecs_entity)
            .map(|water| *water)
            .map_err(|_| mlua::Error::runtime("entity has no Water component"))?;
        update(&mut water);
        water.ensure_valid();
        scene.insert_component(entity, water);
        Ok(())
    })
}

fn water_number_getter(
    lua: &Lua,
    entity: EntityId,
    getter: fn(&nuts_core::WaterComponent) -> f32,
) -> mlua::Result<Function> {
    lua.create_function(move |lua, _: mlua::Value| {
        with_data(lua, |data| {
            Ok(water_of(data.scene()?, entity)
                .map(|water| getter(&water))
                .unwrap_or(0.0))
        })
    })
}

fn water_bool_getter(
    lua: &Lua,
    entity: EntityId,
    getter: fn(&nuts_core::WaterComponent) -> bool,
) -> mlua::Result<Function> {
    lua.create_function(move |lua, _: mlua::Value| {
        with_data(lua, |data| {
            Ok(water_of(data.scene()?, entity)
                .map(|water| getter(&water))
                .unwrap_or(false))
        })
    })
}

fn water_number_setter(
    lua: &Lua,
    entity: EntityId,
    setter: fn(&mut nuts_core::WaterComponent, f32),
) -> mlua::Result<Function> {
    lua.create_function(move |lua, (_this, value): (mlua::Value, f32)| {
        update_water(lua, entity, |water| setter(water, value))
    })
}

fn water_color_getter(
    lua: &Lua,
    entity: EntityId,
    getter: fn(&nuts_core::WaterComponent) -> [f32; 3],
) -> mlua::Result<Function> {
    lua.create_function(move |lua, _: mlua::Value| {
        with_data(lua, |data| {
            let color = water_of(data.scene()?, entity)
                .map(|water| getter(&water))
                .unwrap_or([0.0; 3]);
            Ok((color[0], color[1], color[2]))
        })
    })
}

fn create_water_proxy(lua: &Lua, entity: EntityId) -> mlua::Result<mlua::Table> {
    let proxy = lua.create_table()?;
    proxy.set("entity_id", entity.0)?;
    proxy.set("type", "Water")?;
    proxy.set(
        "GetGameObject",
        lua.create_function(move |lua, _: mlua::Value| {
            Ok(mlua::Value::Table(create_gameobject_proxy(lua, entity)?))
        })?,
    )?;

    let get_enabled = water_bool_getter(lua, entity, |water| water.enabled)?;
    set_proxy_method(&proxy, &["get_enabled", "GetEnabled"], &get_enabled)?;
    let set_enabled = lua.create_function(move |lua, (_this, enabled): (mlua::Value, bool)| {
        update_water(lua, entity, |water| water.enabled = enabled)
    })?;
    set_proxy_method(&proxy, &["set_enabled", "SetEnabled"], &set_enabled)?;

    let get_size = lua.create_function(move |lua, _: mlua::Value| {
        with_data(lua, |data| {
            let size = water_of(data.scene()?, entity)
                .map(|water| water.size)
                .unwrap_or([0.0, 0.0]);
            Ok(lua_option_pair(Some((size[0], size[1]))))
        })
    })?;
    set_proxy_method(&proxy, &["get_size", "GetSize"], &get_size)?;
    let set_size = lua.create_function(move |lua, (_this, x, z): (mlua::Value, f32, f32)| {
        update_water(lua, entity, |water| water.size = [x, z])
    })?;
    set_proxy_method(&proxy, &["set_size", "SetSize"], &set_size)?;

    let get_subdivisions = lua.create_function(move |lua, _: mlua::Value| {
        with_data(lua, |data| {
            Ok(water_of(data.scene()?, entity)
                .map(|water| water.subdivisions)
                .unwrap_or(0))
        })
    })?;
    set_proxy_method(
        &proxy,
        &["get_subdivisions", "GetSubdivisions"],
        &get_subdivisions,
    )?;
    let set_subdivisions =
        lua.create_function(move |lua, (_this, subdivisions): (mlua::Value, f32)| {
            update_water(lua, entity, |water| {
                water.subdivisions = subdivisions.max(0.0) as u32;
            })
        })?;
    set_proxy_method(
        &proxy,
        &["set_subdivisions", "SetSubdivisions"],
        &set_subdivisions,
    )?;

    macro_rules! number_property {
        ($get:literal, $get_alias:literal, $set:literal, $set_alias:literal, $field:ident) => {{
            let getter = water_number_getter(lua, entity, |water| water.$field)?;
            set_proxy_method(&proxy, &[$get, $get_alias], &getter)?;
            let setter = water_number_setter(lua, entity, |water, value| water.$field = value)?;
            set_proxy_method(&proxy, &[$set, $set_alias], &setter)?;
        }};
    }

    number_property!(
        "get_wave_amplitude",
        "GetWaveAmplitude",
        "set_wave_amplitude",
        "SetWaveAmplitude",
        wave_amplitude
    );
    number_property!(
        "get_wave_frequency",
        "GetWaveFrequency",
        "set_wave_frequency",
        "SetWaveFrequency",
        wave_frequency
    );
    number_property!(
        "get_wave_speed",
        "GetWaveSpeed",
        "set_wave_speed",
        "SetWaveSpeed",
        wave_speed
    );
    number_property!(
        "get_ripple_strength",
        "GetRippleStrength",
        "set_ripple_strength",
        "SetRippleStrength",
        ripple_strength
    );
    number_property!(
        "get_depth_absorption",
        "GetDepthAbsorption",
        "set_depth_absorption",
        "SetDepthAbsorption",
        depth_absorption
    );
    number_property!(
        "get_foam_depth",
        "GetFoamDepth",
        "set_foam_depth",
        "SetFoamDepth",
        foam_depth
    );
    number_property!(
        "get_refraction_strength",
        "GetRefractionStrength",
        "set_refraction_strength",
        "SetRefractionStrength",
        refraction_strength
    );
    number_property!(
        "get_reflection_strength",
        "GetReflectionStrength",
        "set_reflection_strength",
        "SetReflectionStrength",
        reflection_strength
    );
    number_property!(
        "get_smoothness",
        "GetSmoothness",
        "set_smoothness",
        "SetSmoothness",
        smoothness
    );

    macro_rules! color_property {
        ($get:literal, $get_alias:literal, $set:literal, $set_alias:literal, $field:ident) => {{
            let getter = water_color_getter(lua, entity, |water| water.$field)?;
            set_proxy_method(&proxy, &[$get, $get_alias], &getter)?;
            let setter =
                lua.create_function(move |lua, (_this, r, g, b): (mlua::Value, f32, f32, f32)| {
                    update_water(lua, entity, |water| water.$field = [r, g, b])
                })?;
            set_proxy_method(&proxy, &[$set, $set_alias], &setter)?;
        }};
    }

    color_property!(
        "get_shallow_color",
        "GetShallowColor",
        "set_shallow_color",
        "SetShallowColor",
        shallow_color
    );
    color_property!(
        "get_deep_color",
        "GetDeepColor",
        "set_deep_color",
        "SetDeepColor",
        deep_color
    );
    color_property!(
        "get_foam_color",
        "GetFoamColor",
        "set_foam_color",
        "SetFoamColor",
        foam_color
    );

    let get_height_at =
        lua.create_function(move |lua, (_this, x, z): (mlua::Value, f32, f32)| {
            with_data(lua, |data| {
                let scene = data.scene()?;
                let hecs_entity = scene
                    .find_by_id(entity)
                    .ok_or_else(|| mlua::Error::runtime("entity does not exist"))?;
                let water = scene
                    .world()
                    .get::<&nuts_core::WaterComponent>(hecs_entity)
                    .map(|water| *water)
                    .map_err(|_| mlua::Error::runtime("entity has no Water component"))?;
                let world = scene
                    .world()
                    .get::<&WorldTransform>(hecs_entity)
                    .map(|transform| transform.0)
                    .unwrap_or(Mat4::IDENTITY);
                Ok(water.sample_world_height(world, x, z, data.elapsed_time))
            })
        })?;
    set_proxy_method(
        &proxy,
        &["GetHeightAt", "get_height_at", "getheightat"],
        &get_height_at,
    )?;

    Ok(proxy)
}

fn animator_of(scene: &Scene, entity: EntityId) -> Option<AnimatorComponent> {
    let hecs_entity = scene.find_by_id(entity)?;
    scene
        .world()
        .get::<&AnimatorComponent>(hecs_entity)
        .ok()
        .map(|animator| (*animator).clone())
}

fn save_animator(scene: &mut Scene, entity: EntityId, animator: AnimatorComponent) {
    scene.insert_component(entity, animator);
}

fn load_animator_for_component(
    lua: &Lua,
    entity: EntityId,
) -> mlua::Result<Option<(AnimatorComponent, AnimatorControllerAsset, u64)>> {
    let Some(animator) = with_data(lua, |data| Ok(animator_of(data.scene()?, entity)))? else {
        return Ok(None);
    };
    if animator.controller_path.trim().is_empty() {
        return Ok(None);
    }
    let (controller, revision) = load_animator_cached(Path::new("."), &animator.controller_path)
        .map_err(|error| mlua::Error::runtime(error.to_string()))?;
    let mut animator = animator;
    animator.sync_runtime(&controller, revision, false);
    Ok(Some((animator, (*controller).clone(), revision)))
}

fn animator_param_to_lua(value: AnimatorParamValue) -> mlua::Value {
    match value {
        AnimatorParamValue::Float(value) => mlua::Value::Number(value as f64),
        AnimatorParamValue::Int(value) => mlua::Value::Integer(value as i64),
        AnimatorParamValue::Bool(value) | AnimatorParamValue::Trigger(value) => {
            mlua::Value::Boolean(value)
        }
    }
}

fn set_animator_param(
    lua: &Lua,
    entity: EntityId,
    name: String,
    value: AnimatorParamValue,
) -> mlua::Result<()> {
    with_data(lua, |data| {
        let scene = data.scene_mut()?;
        let hecs_entity = scene
            .find_by_id(entity)
            .ok_or_else(|| mlua::Error::runtime("entity does not exist"))?;
        let Ok(mut animator) = scene.world_mut().get::<&mut AnimatorComponent>(hecs_entity) else {
            return Err(mlua::Error::runtime("entity has no Animator component"));
        };
        animator.set_param(&name, value);
        Ok(())
    })
}

fn get_animator_param(lua: &Lua, entity: EntityId, name: String) -> mlua::Result<mlua::Value> {
    let value = with_data(lua, |data| {
        Ok(animator_of(data.scene()?, entity).and_then(|animator| animator.param(&name)))
    })?;
    match value {
        Some(value) => Ok(animator_param_to_lua(value)),
        None => Ok(mlua::Value::Nil),
    }
}

fn animator_param_number(lua: &Lua, entity: EntityId, name: String) -> mlua::Result<f32> {
    with_data(lua, |data| {
        Ok(animator_of(data.scene()?, entity)
            .and_then(|animator| animator.param(&name))
            .map(|value| value.as_f32())
            .unwrap_or(0.0))
    })
}

fn animator_param_integer(lua: &Lua, entity: EntityId, name: String) -> mlua::Result<i32> {
    with_data(lua, |data| {
        Ok(animator_of(data.scene()?, entity)
            .and_then(|animator| animator.param(&name))
            .map(|value| value.as_i32())
            .unwrap_or(0))
    })
}

fn animator_param_boolean(lua: &Lua, entity: EntityId, name: String) -> mlua::Result<bool> {
    with_data(lua, |data| {
        Ok(animator_of(data.scene()?, entity)
            .and_then(|animator| animator.param(&name))
            .map(|value| value.as_bool())
            .unwrap_or(false))
    })
}

fn animator_play_action(
    lua: &Lua,
    entity: EntityId,
    state: String,
    layer: Option<i64>,
    duration: Option<f32>,
    cross_fade: bool,
) -> mlua::Result<bool> {
    let Some((mut animator, controller, revision)) = load_animator_for_component(lua, entity)?
    else {
        return Ok(false);
    };
    let layer = layer.unwrap_or(0).max(0) as usize;
    if cross_fade {
        animator.cross_fade(
            &controller,
            &state,
            duration.unwrap_or(DEFAULT_ANIMATION_TRANSITION),
            layer,
        );
    } else {
        animator.play(&controller, &state, layer);
    }
    animator.loaded_controller_revision = revision;
    with_data(lua, |data| {
        save_animator(data.scene_mut()?, entity, animator);
        Ok(true)
    })
}

fn animator_current_state(
    lua: &Lua,
    entity: EntityId,
    layer: Option<i64>,
) -> mlua::Result<mlua::Value> {
    let state = with_data(lua, |data| {
        Ok(animator_of(data.scene()?, entity).and_then(|animator| {
            animator
                .layer_state(layer.unwrap_or(0).max(0) as usize)
                .map(|runtime| runtime.current_state.clone())
        }))
    })?;
    match state {
        Some(state) => Ok(mlua::Value::String(lua.create_string(state)?)),
        None => Ok(mlua::Value::Nil),
    }
}

fn animator_current_state_time(
    lua: &Lua,
    entity: EntityId,
    layer: Option<i64>,
) -> mlua::Result<f32> {
    with_data(lua, |data| {
        Ok(animator_of(data.scene()?, entity)
            .and_then(|animator| {
                animator
                    .layer_state(layer.unwrap_or(0).max(0) as usize)
                    .map(|runtime| runtime.state_time)
            })
            .unwrap_or(0.0))
    })
}

fn create_animator_proxy(lua: &Lua, entity: EntityId) -> mlua::Result<mlua::Table> {
    let methods = lua.create_table()?;

    let set_float = lua.create_function(
        move |lua, (_this, name, value): (mlua::Value, String, f32)| {
            set_animator_param(lua, entity, name, AnimatorParamValue::Float(value))
        },
    )?;
    register_lua_method(&methods, &["SetFloat", "set_float"], set_float)?;

    let get_float = lua.create_function(move |lua, (_this, name): (mlua::Value, String)| {
        animator_param_number(lua, entity, name)
    })?;
    register_lua_method(&methods, &["GetFloat", "get_float"], get_float)?;

    let set_int = lua.create_function(
        move |lua, (_this, name, value): (mlua::Value, String, i64)| {
            set_animator_param(lua, entity, name, AnimatorParamValue::Int(value as i32))
        },
    )?;
    register_lua_method(&methods, &["SetInt", "set_int"], set_int)?;

    let get_int = lua.create_function(move |lua, (_this, name): (mlua::Value, String)| {
        animator_param_integer(lua, entity, name)
    })?;
    register_lua_method(&methods, &["GetInt", "get_int"], get_int)?;

    let set_bool = lua.create_function(
        move |lua, (_this, name, value): (mlua::Value, String, bool)| {
            set_animator_param(lua, entity, name, AnimatorParamValue::Bool(value))
        },
    )?;
    register_lua_method(&methods, &["SetBool", "set_bool"], set_bool)?;

    let get_bool = lua.create_function(move |lua, (_this, name): (mlua::Value, String)| {
        animator_param_boolean(lua, entity, name)
    })?;
    register_lua_method(&methods, &["GetBool", "get_bool"], get_bool)?;

    let set_trigger = lua.create_function(move |lua, (_this, name): (mlua::Value, String)| {
        set_animator_param(lua, entity, name, AnimatorParamValue::Trigger(true))
    })?;
    register_lua_method(&methods, &["SetTrigger", "set_trigger"], set_trigger)?;

    let reset_trigger = lua.create_function(move |lua, (_this, name): (mlua::Value, String)| {
        set_animator_param(lua, entity, name, AnimatorParamValue::Trigger(false))
    })?;
    register_lua_method(&methods, &["ResetTrigger", "reset_trigger"], reset_trigger)?;

    let get_parameter = lua.create_function(move |lua, (_this, name): (mlua::Value, String)| {
        get_animator_param(lua, entity, name)
    })?;
    register_lua_method(&methods, &["GetParameter", "get_parameter"], get_parameter)?;

    let play_state = lua.create_function(
        move |lua, (_this, state, layer): (mlua::Value, String, Option<i64>)| {
            animator_play_action(lua, entity, state, layer, None, false)
        },
    )?;
    register_lua_method(&methods, &["Play", "play"], play_state)?;

    let cross_fade =
        lua.create_function(
            move |lua,
                  (_this, state, duration, layer): (
                mlua::Value,
                String,
                Option<f32>,
                Option<i64>,
            )| { animator_play_action(lua, entity, state, layer, duration, true) },
        )?;
    register_lua_method(&methods, &["CrossFade", "cross_fade"], cross_fade)?;

    let get_state =
        lua.create_function(move |lua, (_this, layer): (mlua::Value, Option<i64>)| {
            animator_current_state(lua, entity, layer)
        })?;
    register_lua_method(
        &methods,
        &[
            "GetCurrentState",
            "get_current_state",
            "GetCurrentStateName",
        ],
        get_state,
    )?;

    let get_state_time =
        lua.create_function(move |lua, (_this, layer): (mlua::Value, Option<i64>)| {
            animator_current_state_time(lua, entity, layer)
        })?;
    register_lua_method(
        &methods,
        &[
            "GetCurrentStateTime",
            "get_current_state_time",
            "GetCurrentStateNormalizedTime",
        ],
        get_state_time,
    )?;

    let set_speed = lua.create_function(move |lua, (_this, speed): (mlua::Value, f32)| {
        with_data(lua, |data| {
            let scene = data.scene_mut()?;
            let hecs_entity = scene
                .find_by_id(entity)
                .ok_or_else(|| mlua::Error::runtime("entity does not exist"))?;
            let Ok(mut animator) = scene.world_mut().get::<&mut AnimatorComponent>(hecs_entity)
            else {
                return Err(mlua::Error::runtime("entity has no Animator component"));
            };
            animator.speed = speed.max(0.0);
            Ok(())
        })
    })?;
    register_lua_method(&methods, &["SetSpeed", "set_speed"], set_speed)?;

    let get_speed = lua.create_function(move |lua, _this: mlua::Value| {
        with_data(lua, |data| {
            Ok(animator_of(data.scene()?, entity)
                .map(|animator| animator.speed)
                .unwrap_or(0.0))
        })
    })?;
    register_lua_method(&methods, &["GetSpeed", "get_speed"], get_speed)?;

    let play_animation = lua.create_function(
        move |lua, (_this, state, duration): (mlua::Value, String, Option<f32>)| {
            animator_play_action(lua, entity, state, None, duration, duration.is_some())
        },
    )?;
    register_lua_method(
        &methods,
        &["PlayAnimation", "play_animation"],
        play_animation,
    )?;

    let proxy = lua.create_table()?;
    proxy.set("entity_id", entity.0)?;
    proxy.set("type", "Animator")?;
    proxy.set(
        "GetGameObject",
        lua.create_function(move |lua, _: mlua::Value| {
            Ok(mlua::Value::Table(create_gameobject_proxy(lua, entity)?))
        })?,
    )?;
    let meta = lua.create_table()?;
    let methods_for_index = methods.clone();
    meta.set(
        "__index",
        lua.create_function(move |lua, (_this, key): (mlua::Table, String)| {
            if let Ok(Some(function)) = methods_for_index.get::<Option<Function>>(key.as_str()) {
                return Ok(mlua::Value::Function(function));
            }
            with_data(lua, |data| {
                let animator = animator_of(data.scene()?, entity);
                match key.as_str() {
                    "enabled" => Ok(mlua::Value::Boolean(
                        animator
                            .as_ref()
                            .map(|value| value.enabled)
                            .unwrap_or(false),
                    )),
                    "speed" => Ok(mlua::Value::Number(
                        animator
                            .as_ref()
                            .map(|value| value.speed as f64)
                            .unwrap_or(0.0),
                    )),
                    "controller" | "controller_path" => match animator.as_ref() {
                        Some(value) => Ok(mlua::Value::String(
                            lua.create_string(&value.controller_path)?,
                        )),
                        None => Ok(mlua::Value::Nil),
                    },
                    _ => Ok(mlua::Value::Nil),
                }
            })
        })?,
    )?;
    proxy.set_metatable(Some(meta));
    Ok(proxy)
}

fn install_animator_api(lua: &Lua, nuts: &mlua::Table) -> mlua::Result<()> {
    let get_animator = lua.create_function(move |lua, id: u64| {
        let exists = with_data(lua, |data| {
            Ok(has_component(data.scene()?, EntityId(id), "animator"))
        })?;
        if !exists {
            return Ok(mlua::Value::Nil);
        }
        Ok(mlua::Value::Table(create_animator_proxy(
            lua,
            EntityId(id),
        )?))
    })?;
    nuts.set("get_animator", get_animator.clone())?;
    nuts.set("GetAnimator", get_animator)?;

    let set_float = lua.create_function(|lua, (id, name, value): (u64, String, f32)| {
        set_animator_param(lua, EntityId(id), name, AnimatorParamValue::Float(value))
    })?;
    nuts.set("animator_set_float", set_float.clone())?;
    nuts.set("set_animator_float", set_float)?;

    let set_int = lua.create_function(|lua, (id, name, value): (u64, String, i64)| {
        set_animator_param(
            lua,
            EntityId(id),
            name,
            AnimatorParamValue::Int(value as i32),
        )
    })?;
    nuts.set("animator_set_int", set_int.clone())?;
    nuts.set("set_animator_int", set_int)?;

    let set_bool = lua.create_function(|lua, (id, name, value): (u64, String, bool)| {
        set_animator_param(lua, EntityId(id), name, AnimatorParamValue::Bool(value))
    })?;
    nuts.set("animator_set_bool", set_bool.clone())?;
    nuts.set("set_animator_bool", set_bool)?;

    let set_trigger = lua.create_function(|lua, (id, name): (u64, String)| {
        set_animator_param(lua, EntityId(id), name, AnimatorParamValue::Trigger(true))
    })?;
    nuts.set("animator_set_trigger", set_trigger.clone())?;
    nuts.set("set_animator_trigger", set_trigger)?;

    let reset_trigger = lua.create_function(|lua, (id, name): (u64, String)| {
        set_animator_param(lua, EntityId(id), name, AnimatorParamValue::Trigger(false))
    })?;
    nuts.set("animator_reset_trigger", reset_trigger.clone())?;
    nuts.set("reset_animator_trigger", reset_trigger)?;

    let get_float = lua.create_function(|lua, (id, name): (u64, String)| {
        animator_param_number(lua, EntityId(id), name)
    })?;
    nuts.set("animator_get_float", get_float.clone())?;
    nuts.set("get_animator_float", get_float)?;

    let get_int = lua.create_function(|lua, (id, name): (u64, String)| {
        animator_param_integer(lua, EntityId(id), name)
    })?;
    nuts.set("animator_get_int", get_int.clone())?;
    nuts.set("get_animator_int", get_int)?;

    let get_bool = lua.create_function(|lua, (id, name): (u64, String)| {
        animator_param_boolean(lua, EntityId(id), name)
    })?;
    nuts.set("animator_get_bool", get_bool.clone())?;
    nuts.set("get_animator_bool", get_bool)?;

    let play = lua.create_function(|lua, (id, state, layer): (u64, String, Option<i64>)| {
        animator_play_action(lua, EntityId(id), state, layer, None, false)
    })?;
    nuts.set("animator_play", play.clone())?;
    nuts.set("play_animator_state", play)?;

    let cross_fade = lua.create_function(
        |lua, (id, state, duration, layer): (u64, String, Option<f32>, Option<i64>)| {
            animator_play_action(lua, EntityId(id), state, layer, duration, true)
        },
    )?;
    nuts.set("animator_cross_fade", cross_fade.clone())?;
    nuts.set("cross_fade_animator", cross_fade)?;

    let current_state = lua.create_function(|lua, (id, layer): (u64, Option<i64>)| {
        animator_current_state(lua, EntityId(id), layer)
    })?;
    nuts.set("animator_get_current_state", current_state.clone())?;
    nuts.set("get_animator_state", current_state)?;

    let current_time = lua.create_function(|lua, (id, layer): (u64, Option<i64>)| {
        animator_current_state_time(lua, EntityId(id), layer)
    })?;
    nuts.set("animator_get_current_state_time", current_time.clone())?;
    nuts.set("get_animator_state_time", current_time)?;

    let set_speed = lua.create_function(|lua, (id, speed): (u64, f32)| {
        with_data(lua, |data| {
            let scene = data.scene_mut()?;
            let hecs_entity = scene
                .find_by_id(EntityId(id))
                .ok_or_else(|| mlua::Error::runtime("entity does not exist"))?;
            let Ok(mut animator) = scene.world_mut().get::<&mut AnimatorComponent>(hecs_entity)
            else {
                return Err(mlua::Error::runtime("entity has no Animator component"));
            };
            animator.speed = speed.max(0.0);
            Ok(())
        })
    })?;
    nuts.set("animator_set_speed", set_speed.clone())?;
    nuts.set("set_animator_speed", set_speed)?;

    Ok(())
}

fn create_generic_component_proxy(
    lua: &Lua,
    entity: EntityId,
    type_name: &str,
) -> mlua::Result<mlua::Table> {
    let proxy = lua.create_table()?;
    proxy.set("entity_id", entity.0)?;
    proxy.set("type", type_name)?;
    proxy.set(
        "GetGameObject",
        lua.create_function(move |lua, _: mlua::Value| {
            Ok(mlua::Value::Table(create_gameobject_proxy(lua, entity)?))
        })?,
    )?;
    Ok(proxy)
}

fn component_proxy(lua: &Lua, entity: EntityId, name: &str) -> mlua::Result<Option<mlua::Value>> {
    let normalized = name.trim().to_ascii_lowercase();
    let exists = with_data(lua, |data| {
        Ok(has_component(data.scene()?, entity, &normalized))
    })?;
    if !exists {
        return Ok(None);
    }
    let proxy = match normalized.as_str() {
        "rigidbody" | "rigid body" => mlua::Value::Table(create_rigidbody_proxy(lua, entity)?),
        "transform" => mlua::Value::Table(create_transform_proxy(lua, entity)?),
        "text" | "ui text" | "uitext" => mlua::Value::Table(create_ui_proxy(lua, entity, "text")?),
        "image" | "ui image" | "uiimage" => {
            mlua::Value::Table(create_ui_proxy(lua, entity, "image")?)
        }
        "button" | "ui button" | "uibutton" => {
            mlua::Value::Table(create_ui_proxy(lua, entity, "button")?)
        }
        "slider" | "ui slider" | "uislider" => {
            mlua::Value::Table(create_ui_proxy(lua, entity, "slider")?)
        }
        "toggle" | "checkbox" | "ui toggle" | "uitoggle" => {
            mlua::Value::Table(create_ui_proxy(lua, entity, "toggle")?)
        }
        "recttransform" | "rect transform" => {
            mlua::Value::Table(create_ui_proxy(lua, entity, "rect_transform")?)
        }
        "collider" => mlua::Value::Table(create_generic_component_proxy(lua, entity, "Collider")?),
        "meshrenderer" | "mesh renderer" | "mesh" => {
            mlua::Value::Table(create_generic_component_proxy(lua, entity, "MeshRenderer")?)
        }
        "light" => mlua::Value::Table(create_generic_component_proxy(lua, entity, "Light")?),
        "camera" => mlua::Value::Table(create_camera_proxy(lua, entity)?),
        "animator" => mlua::Value::Table(create_animator_proxy(lua, entity)?),
        "luascript" | "lua script" => {
            mlua::Value::Table(create_generic_component_proxy(lua, entity, "LuaScript")?)
        }
        "particleemitter" | "particle emitter" => mlua::Value::Table(
            create_generic_component_proxy(lua, entity, "ParticleEmitter")?,
        ),
        "canvas" | "uicanvas" | "ui canvas" => {
            mlua::Value::Table(create_generic_component_proxy(lua, entity, "Canvas")?)
        }
        "postprocessvolume" | "post process volume" => mlua::Value::Table(
            create_generic_component_proxy(lua, entity, "PostProcessVolume")?,
        ),
        "water" => mlua::Value::Table(create_water_proxy(lua, entity)?),
        "gameobject" | "game object" => mlua::Value::Table(create_gameobject_proxy(lua, entity)?),
        _ => return Ok(None),
    };
    Ok(Some(proxy))
}

fn create_gameobject_proxy(lua: &Lua, entity: EntityId) -> mlua::Result<mlua::Table> {
    let methods = lua.create_table()?;
    let get_component = lua.create_function(
        move |lua, (_this, name): (mlua::Value, String)| -> mlua::Result<mlua::Value> {
            Ok(component_proxy(lua, entity, &name)?.unwrap_or(mlua::Value::Nil))
        },
    )?;
    register_lua_method(&methods, &["GetComponent", "get_component"], get_component)?;
    let compare_tag = lua.create_function(move |lua, (_this, tag): (mlua::Value, String)| {
        with_data(lua, |data| Ok(data.scene()?.compare_tag(entity, &tag)))
    })?;
    register_lua_method(
        &methods,
        &["CompareTag", "compare_tag", "HasTag", "has_tag"],
        compare_tag,
    )?;
    let compare_layer =
        lua.create_function(move |lua, (_this, layer): (mlua::Value, String)| {
            with_data(lua, |data| Ok(data.scene()?.compare_layer(entity, &layer)))
        })?;
    register_lua_method(&methods, &["IsLayer", "is_layer"], compare_layer)?;
    let set_tag = lua.create_function(move |lua, (_this, tag): (mlua::Value, String)| {
        with_data(lua, |data| {
            if !data.scene_mut()?.set_tag(entity, tag) {
                return Err(mlua::Error::runtime("invalid tag"));
            }
            Ok(())
        })
    })?;
    register_lua_method(&methods, &["SetTag", "set_tag"], set_tag)?;
    let set_layer = lua.create_function(move |lua, (_this, layer): (mlua::Value, String)| {
        with_data(lua, |data| {
            if !data.scene_mut()?.set_layer(entity, layer) {
                return Err(mlua::Error::runtime("invalid layer"));
            }
            Ok(())
        })
    })?;
    register_lua_method(&methods, &["SetLayer", "set_layer"], set_layer)?;
    let set_enabled = lua.create_function(
        move |lua, (_this, enabled, recursive): (mlua::Value, bool, Option<bool>)| {
            let nuts = lua.globals().get::<Table>("nuts")?;
            let function = nuts.get::<Function>("set_enabled")?;
            function.call::<()>((entity.0, enabled, recursive))?;
            Ok(enabled)
        },
    )?;
    register_lua_method(
        &methods,
        &["SetEnabled", "set_enabled", "SetActive", "set_active"],
        set_enabled,
    )?;
    let play_animation = lua.create_function(
        move |lua,
              (_this, animation, transition, looping): (
            mlua::Value,
            mlua::Value,
            Option<f32>,
            Option<mlua::Value>,
        )| { play_character_animation(lua, entity.0, animation, transition, looping) },
    )?;
    register_lua_method(
        &methods,
        &[
            "PlayAnimation",
            "play_animation",
            "Playanimation",
            "playanimation",
        ],
        play_animation,
    )?;
    let stop_animation = lua
        .create_function(move |lua, _this: mlua::Value| stop_character_animation(lua, entity.0))?;
    register_lua_method(
        &methods,
        &["StopAnimation", "stop_animation"],
        stop_animation,
    )?;
    let look_at = lua.create_function(
        move |lua, (_this, target): (mlua::Value, mlua::Value)| -> mlua::Result<bool> {
            let Some(target) = lua_target_position(lua, &target)? else {
                return Ok(false);
            };
            with_data(lua, |data| Ok(data.scene_mut()?.look_at(entity, target)))
        },
    )?;
    register_lua_method(&methods, &["LookAt", "look_at"], look_at)?;

    let proxy = lua.create_table()?;
    proxy.set("id", entity.0)?;
    proxy.set("entity_id", entity.0)?;
    let meta = lua.create_table()?;
    let methods_for_index = methods.clone();
    meta.set(
        "__index",
        lua.create_function(move |lua, (_this, key): (mlua::Table, String)| {
            if let Ok(Some(function)) = methods_for_index.get::<Option<Function>>(key.as_str()) {
                return Ok(mlua::Value::Function(function));
            }
            with_data(lua, |data| {
                let scene = data.scene()?;
                let info = scene.game_object_info(entity).unwrap_or_default();
                match key.as_str() {
                    "name" => Ok(match scene.name_of(entity) {
                        Some(name) => mlua::Value::String(lua.create_string(name)?),
                        None => mlua::Value::Nil,
                    }),
                    "tag" => Ok(mlua::Value::String(lua.create_string(info.tag)?)),
                    "layer" => Ok(mlua::Value::String(lua.create_string(info.layer)?)),
                    "enabled" | "activeSelf" | "active" => Ok(mlua::Value::Boolean(info.enabled)),
                    "activeInHierarchy" => Ok(mlua::Value::Boolean(scene.is_entity_active(entity))),
                    "transform" => Ok(mlua::Value::Table(create_transform_proxy(lua, entity)?)),
                    _ => Ok(mlua::Value::Nil),
                }
            })
        })?,
    )?;
    meta.set(
        "__newindex",
        lua.create_function(
            move |lua, (_this, key, value): (mlua::Table, String, mlua::Value)| {
                with_data(lua, |data| {
                    match key.as_str() {
                        "tag" => {
                            if let mlua::Value::String(value) = value {
                                data.scene_mut()?.set_tag(entity, value.to_string_lossy());
                            }
                        }
                        "layer" => {
                            if let mlua::Value::String(value) = value {
                                data.scene_mut()?.set_layer(entity, value.to_string_lossy());
                            }
                        }
                        "enabled" | "active" | "activeSelf" => {
                            if let mlua::Value::Boolean(enabled) = value {
                                data.scene_mut()?.set_entity_enabled(entity, enabled);
                            }
                        }
                        _ => {}
                    }
                    Ok(())
                })
            },
        )?,
    )?;
    proxy.set_metatable(Some(meta));
    Ok(proxy)
}

fn public_value_matches(value: &LuaScriptValue, current: Option<&mlua::Value>) -> bool {
    match (value, current) {
        (LuaScriptValue::Bool(_), Some(mlua::Value::Boolean(_))) => true,
        (LuaScriptValue::Integer(_), Some(mlua::Value::Integer(_))) => true,
        (LuaScriptValue::Number(_), Some(mlua::Value::Number(_) | mlua::Value::Integer(_))) => true,
        (LuaScriptValue::String(_), Some(mlua::Value::String(_))) => true,
        (
            LuaScriptValue::GameObject(_) | LuaScriptValue::Component { .. },
            Some(mlua::Value::Table(_)),
        ) => true,
        _ => false,
    }
}

fn script_value_to_lua(
    lua: &Lua,
    _entity: EntityId,
    value: &LuaScriptValue,
) -> mlua::Result<mlua::Value> {
    match value {
        LuaScriptValue::Bool(value) => Ok(mlua::Value::Boolean(*value)),
        LuaScriptValue::Integer(value) => Ok(mlua::Value::Integer(*value)),
        LuaScriptValue::Number(value) => Ok(mlua::Value::Number(*value)),
        LuaScriptValue::String(value) => Ok(mlua::Value::String(lua.create_string(value)?)),
        LuaScriptValue::GameObject(Some(target)) => {
            Ok(mlua::Value::Table(create_gameobject_proxy(lua, *target)?))
        }
        LuaScriptValue::GameObject(None) => Ok(mlua::Value::Nil),
        LuaScriptValue::Component {
            entity: Some(target),
            component,
        } => stored_component_value(lua, *target, component),
        LuaScriptValue::Component { entity: None, .. } => Ok(mlua::Value::Nil),
    }
}

fn stored_component_value(
    lua: &Lua,
    entity: EntityId,
    component: &str,
) -> mlua::Result<mlua::Value> {
    let normalized = component.trim().to_ascii_lowercase();
    let value = match normalized.as_str() {
        "rigidbody" | "rigid body" => mlua::Value::Table(create_rigidbody_proxy(lua, entity)?),
        "transform" => mlua::Value::Table(create_transform_proxy(lua, entity)?),
        "text" | "ui text" | "uitext" => mlua::Value::Table(create_ui_proxy(lua, entity, "text")?),
        "image" | "ui image" | "uiimage" => {
            mlua::Value::Table(create_ui_proxy(lua, entity, "image")?)
        }
        "button" | "ui button" | "uibutton" => {
            mlua::Value::Table(create_ui_proxy(lua, entity, "button")?)
        }
        "slider" | "ui slider" | "uislider" => {
            mlua::Value::Table(create_ui_proxy(lua, entity, "slider")?)
        }
        "toggle" | "checkbox" | "ui toggle" | "uitoggle" => {
            mlua::Value::Table(create_ui_proxy(lua, entity, "toggle")?)
        }
        "recttransform" | "rect transform" => {
            mlua::Value::Table(create_ui_proxy(lua, entity, "rect_transform")?)
        }
        "animator" => mlua::Value::Table(create_animator_proxy(lua, entity)?),
        "water" => mlua::Value::Table(create_water_proxy(lua, entity)?),
        _ => mlua::Value::Table(create_generic_component_proxy(lua, entity, component)?),
    };
    Ok(value)
}

fn create_rigidbody_proxy(lua: &Lua, entity: EntityId) -> mlua::Result<mlua::Table> {
    let methods = lua.create_table()?;

    let add_force = lua.create_function(move |lua, args: mlua::Variadic<mlua::Value>| {
        let values: Vec<mlua::Value> = args.into_iter().skip(1).collect();
        if let Some((force, used)) = parse_vec3_prefix(&values) {
            with_data(lua, |data| {
                data.scene_mut()?
                    .add_force(entity, force, mode_from_value(values.get(used)));
                Ok(())
            })?;
        }
        Ok(())
    })?;
    register_lua_method(&methods, &["AddForce", "add_force"], add_force)?;

    let set_velocity = lua.create_function(move |lua, args: mlua::Variadic<mlua::Value>| {
        let values: Vec<mlua::Value> = args.into_iter().skip(1).collect();
        if let Some((velocity, _)) = parse_vec3_prefix(&values) {
            with_data(lua, |data| {
                let scene = data.scene_mut()?;
                let hecs_entity = scene
                    .find_by_id(entity)
                    .ok_or_else(|| mlua::Error::runtime("entity does not exist"))?;
                let Ok(mut body) = scene
                    .world()
                    .get::<&RigidBody>(hecs_entity)
                    .map(|body| *body)
                else {
                    return Err(mlua::Error::runtime(format!(
                        "entity #{} has no RigidBody",
                        entity
                    )));
                };
                body.linear_velocity = velocity;
                body.wake_up();
                let _ = scene.world_mut().insert_one(hecs_entity, body);
                Ok(())
            })?;
        }
        Ok(())
    })?;
    register_lua_method(&methods, &["SetVelocity", "set_velocity"], set_velocity)?;

    let set_angular_velocity =
        lua.create_function(move |lua, args: mlua::Variadic<mlua::Value>| {
            let values: Vec<mlua::Value> = args.into_iter().skip(1).collect();
            if let Some((velocity, _)) = parse_vec3_prefix(&values) {
                with_data(lua, |data| {
                    let scene = data.scene_mut()?;
                    let hecs_entity = scene
                        .find_by_id(entity)
                        .ok_or_else(|| mlua::Error::runtime("entity does not exist"))?;
                    let Ok(mut body) = scene
                        .world()
                        .get::<&RigidBody>(hecs_entity)
                        .map(|body| *body)
                    else {
                        return Err(mlua::Error::runtime(format!(
                            "entity #{} has no RigidBody",
                            entity
                        )));
                    };
                    body.angular_velocity = velocity;
                    body.wake_up();
                    let _ = scene.world_mut().insert_one(hecs_entity, body);
                    Ok(())
                })?;
            }
            Ok(())
        })?;
    register_lua_method(
        &methods,
        &["SetAngularVelocity", "set_angular_velocity"],
        set_angular_velocity,
    )?;

    let add_relative_force =
        lua.create_function(move |lua, args: mlua::Variadic<mlua::Value>| {
            let values: Vec<mlua::Value> = args.into_iter().skip(1).collect();
            if let Some((force, used)) = parse_vec3_prefix(&values) {
                with_data(lua, |data| {
                    data.scene_mut()?.add_relative_force(
                        entity,
                        force,
                        mode_from_value(values.get(used)),
                    );
                    Ok(())
                })?;
            }
            Ok(())
        })?;
    register_lua_method(
        &methods,
        &["AddRelativeForce", "add_relative_force"],
        add_relative_force,
    )?;

    let add_torque = lua.create_function(move |lua, args: mlua::Variadic<mlua::Value>| {
        let values: Vec<mlua::Value> = args.into_iter().skip(1).collect();
        if let Some((torque, used)) = parse_vec3_prefix(&values) {
            with_data(lua, |data| {
                data.scene_mut()?
                    .add_torque(entity, torque, mode_from_value(values.get(used)));
                Ok(())
            })?;
        }
        Ok(())
    })?;
    register_lua_method(&methods, &["AddTorque", "add_torque"], add_torque)?;

    let add_relative_torque =
        lua.create_function(move |lua, args: mlua::Variadic<mlua::Value>| {
            let values: Vec<mlua::Value> = args.into_iter().skip(1).collect();
            if let Some((torque, used)) = parse_vec3_prefix(&values) {
                with_data(lua, |data| {
                    data.scene_mut()?.add_relative_torque(
                        entity,
                        torque,
                        mode_from_value(values.get(used)),
                    );
                    Ok(())
                })?;
            }
            Ok(())
        })?;
    register_lua_method(
        &methods,
        &["AddRelativeTorque", "add_relative_torque"],
        add_relative_torque,
    )?;

    let add_force_at_position =
        lua.create_function(move |lua, args: mlua::Variadic<mlua::Value>| {
            let values: Vec<mlua::Value> = args.into_iter().skip(1).collect();
            if let Some((force, used)) = parse_vec3_prefix(&values) {
                if let Some((position, used_position)) = parse_vec3_prefix(&values[used..]) {
                    with_data(lua, |data| {
                        data.scene_mut()?.add_force_at_position(
                            entity,
                            force,
                            position,
                            mode_from_value(values.get(used + used_position)),
                        );
                        Ok(())
                    })?;
                }
            }
            Ok(())
        })?;
    register_lua_method(
        &methods,
        &["AddForceAtPosition", "add_force_at_position"],
        add_force_at_position,
    )?;

    let add_explosion_force =
        lua.create_function(move |lua, args: mlua::Variadic<mlua::Value>| {
            let values: Vec<mlua::Value> = args.into_iter().skip(1).collect();
            if values.len() < 5 {
                return Ok(());
            }
            let Some(explosion_force) = value_number(&values[0]) else {
                return Ok(());
            };
            let (Some(ex), Some(ey), Some(ez), Some(radius)) = (
                value_number(&values[1]),
                value_number(&values[2]),
                value_number(&values[3]),
                value_number(&values[4]),
            ) else {
                return Ok(());
            };
            let (upwards, mode_index) = match values.get(5) {
                Some(mlua::Value::Number(value)) => (*value as f32, 6),
                Some(mlua::Value::Integer(value)) => (*value as f32, 6),
                Some(_) => (0.0, 5),
                None => (0.0, 5),
            };
            with_data(lua, |data| {
                data.scene_mut()?.add_explosion_force(
                    entity,
                    explosion_force,
                    Vec3::new(ex, ey, ez),
                    radius,
                    upwards,
                    mode_from_value(values.get(mode_index)),
                );
                Ok(())
            })?;
            Ok(())
        })?;
    register_lua_method(
        &methods,
        &["AddExplosionForce", "add_explosion_force"],
        add_explosion_force,
    )?;

    let move_position = lua.create_function(move |lua, args: mlua::Variadic<mlua::Value>| {
        let values: Vec<mlua::Value> = args.into_iter().skip(1).collect();
        if let Some((target, _)) = parse_vec3_prefix(&values) {
            with_data(lua, |data| {
                data.scene_mut()?.move_position(entity, target);
                Ok(())
            })?;
        }
        Ok(())
    })?;
    register_lua_method(&methods, &["MovePosition", "move_position"], move_position)?;

    let move_rotation = lua.create_function(move |lua, args: mlua::Variadic<mlua::Value>| {
        let values: Vec<mlua::Value> = args.into_iter().skip(1).collect();
        if let Some((target, _)) = parse_vec3_prefix(&values) {
            with_data(lua, |data| {
                data.scene_mut()?.move_rotation(entity, target);
                Ok(())
            })?;
        }
        Ok(())
    })?;
    register_lua_method(&methods, &["MoveRotation", "move_rotation"], move_rotation)?;

    let get_point_velocity =
        lua.create_function(move |lua, args: mlua::Variadic<mlua::Value>| {
            let values: Vec<mlua::Value> = args.into_iter().skip(1).collect();
            let Some((point, _)) = parse_vec3_prefix(&values) else {
                return Ok((0.0, 0.0, 0.0));
            };
            with_data(lua, |data| {
                let scene = data.scene()?;
                let Some(hecs_entity) = scene.find_by_id(entity) else {
                    return Ok((0.0, 0.0, 0.0));
                };
                let body = scene
                    .world()
                    .get::<&RigidBody>(hecs_entity)
                    .map(|body| *body);
                let transform = scene
                    .world()
                    .get::<&Transform>(hecs_entity)
                    .map(|transform| *transform)
                    .unwrap_or_default();
                let velocity = body
                    .map(|body| body.get_point_velocity(&transform, point))
                    .unwrap_or(Vec3::ZERO);
                Ok((velocity.x, velocity.y, velocity.z))
            })
        })?;
    register_lua_method(
        &methods,
        &["GetPointVelocity", "get_point_velocity"],
        get_point_velocity,
    )?;

    let get_relative_velocity =
        lua.create_function(move |lua, args: mlua::Variadic<mlua::Value>| {
            let values: Vec<mlua::Value> = args.into_iter().skip(1).collect();
            let Some((point, _)) = parse_vec3_prefix(&values) else {
                return Ok((0.0, 0.0, 0.0));
            };
            with_data(lua, |data| {
                let scene = data.scene()?;
                let Some(hecs_entity) = scene.find_by_id(entity) else {
                    return Ok((0.0, 0.0, 0.0));
                };
                let body = scene
                    .world()
                    .get::<&RigidBody>(hecs_entity)
                    .map(|body| *body);
                let transform = scene
                    .world()
                    .get::<&Transform>(hecs_entity)
                    .map(|transform| *transform)
                    .unwrap_or_default();
                let velocity = body
                    .map(|body| body.get_relative_point_velocity(&transform, point))
                    .unwrap_or(Vec3::ZERO);
                Ok((velocity.x, velocity.y, velocity.z))
            })
        })?;
    register_lua_method(
        &methods,
        &["GetRelativePointVelocity", "get_relative_point_velocity"],
        get_relative_velocity,
    )?;

    let sleep = lua.create_function(move |lua, _args: mlua::Variadic<mlua::Value>| {
        with_data(lua, |data| {
            data.scene_mut()?.sleep_body(entity);
            Ok(())
        })
    })?;
    register_lua_method(&methods, &["Sleep", "sleep"], sleep)?;

    let wake = lua.create_function(move |lua, _args: mlua::Variadic<mlua::Value>| {
        with_data(lua, |data| {
            data.scene_mut()?.wake_up(entity);
            Ok(())
        })
    })?;
    register_lua_method(&methods, &["WakeUp", "wake_up"], wake)?;

    let is_sleeping = lua.create_function(move |lua, _args: mlua::Variadic<mlua::Value>| {
        with_data(lua, |data| {
            let scene = data.scene()?;
            let sleeping = scene
                .find_by_id(entity)
                .and_then(|hecs_entity| {
                    scene
                        .world()
                        .get::<&RigidBody>(hecs_entity)
                        .ok()
                        .map(|body| body.is_sleeping)
                })
                .unwrap_or(false);
            Ok(sleeping)
        })
    })?;
    register_lua_method(&methods, &["IsSleeping", "is_sleeping"], is_sleeping)?;

    let reset_com = lua.create_function(move |lua, _args: mlua::Variadic<mlua::Value>| {
        with_data(lua, |data| {
            data.scene_mut()?.reset_center_of_mass(entity);
            Ok(())
        })
    })?;
    register_lua_method(
        &methods,
        &["ResetCenterOfMass", "reset_center_of_mass"],
        reset_com,
    )?;

    let reset_inertia = lua.create_function(move |lua, _args: mlua::Variadic<mlua::Value>| {
        with_data(lua, |data| {
            data.scene_mut()?.reset_inertia_tensor(entity);
            Ok(())
        })
    })?;
    register_lua_method(
        &methods,
        &["ResetInertiaTensor", "reset_inertia_tensor"],
        reset_inertia,
    )?;

    let sweep_test = lua.create_function(move |lua, args: mlua::Variadic<mlua::Value>| {
        let values: Vec<mlua::Value> = args.into_iter().skip(1).collect();
        let Some((direction, used)) = parse_vec3_prefix(&values) else {
            return Ok(mlua::Value::Nil);
        };
        let Some(max_distance) = values.get(used).and_then(value_number) else {
            return Ok(mlua::Value::Nil);
        };
        with_data(lua, |data| {
            let scene = data.scene()?;
            let Some((hit, distance, point, normal)) =
                scene.sweep_test(entity, direction, max_distance)
            else {
                return Ok(mlua::Value::Nil);
            };
            let table = lua.create_table()?;
            table.set("entity_id", hit.0)?;
            table.set("distance", distance)?;
            table.set("point", lua_vec3(lua, point)?)?;
            table.set("normal", lua_vec3(lua, normal)?)?;
            Ok(mlua::Value::Table(table))
        })
    })?;
    register_lua_method(&methods, &["SweepTest", "sweep_test"], sweep_test)?;

    let meta = lua.create_table()?;
    let methods_for_index = methods.clone();
    meta.set(
        "__index",
        lua.create_function(move |lua, (_this, key): (mlua::Table, String)| {
            if let Ok(Some(function)) = methods_for_index.get::<Option<Function>>(key.as_str()) {
                return Ok(mlua::Value::Function(function));
            }
            get_rigidbody_property(lua, entity, &key)
        })?,
    )?;
    meta.set(
        "__newindex",
        lua.create_function(
            move |lua, (_this, key, value): (mlua::Table, String, mlua::Value)| {
                set_rigidbody_property(lua, entity, &key, value)
            },
        )?,
    )?;

    let proxy = lua.create_table()?;
    proxy.set_metatable(Some(meta));
    Ok(proxy)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    use super::*;

    fn temp_script(name: &str, source: &str) -> PathBuf {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        let directory = std::env::temp_dir().join(format!(
            "nuts_scripting_test_{}_{}_{}",
            std::process::id(),
            unique,
            name
        ));
        fs::create_dir_all(&directory).expect("create temp script directory");
        let path = directory.join(format!("{name}.lua"));
        fs::write(&path, source).expect("write temp script");
        path
    }

    fn scene_with_script(path: &Path) -> (Scene, EntityId) {
        let mut scene = Scene::minimal_scene();
        let hero = scene.find_by_name("Hero Cube").expect("hero entity");
        scene.insert_component(
            hero,
            LuaScript {
                script_path: path.to_string_lossy().into_owned(),
                enabled: true,
                ..Default::default()
            },
        );
        (scene, hero)
    }

    fn position(scene: &Scene, id: EntityId) -> (f32, f32, f32) {
        let entity = scene.find_by_id(id).expect("entity exists");
        let transform = scene
            .world()
            .get::<&Transform>(entity)
            .map(|value| *value)
            .expect("transform exists");
        (
            transform.position.x,
            transform.position.y,
            transform.position.z,
        )
    }

    #[test]
    fn lua_quality_settings_drive_csm_and_bloom() {
        let path = temp_script(
            "quality_csm_bloom",
            r#"
            function on_start(id)
                QualitySettings.shadowCascadeCount = 2
                QualitySettings.shadowCascadeSplitLambda = 0.7
                QualitySettings.shadowCascadeBlend = 0.12
                QualitySettings.debugVisualizeCascades = true
                QualitySettings.bloomEnabled = false
                QualitySettings.bloomThreshold = 1.5
                QualitySettings.bloomSoftKnee = 0.4
                QualitySettings.bloomIntensity = 0.8
                QualitySettings.bloomRadius = 1.3
                QualitySettings.bloomMipCount = 4
                nuts.log(string.format(
                    "csm %d %.2f %.2f %s bloom %s %.2f %.2f %.2f %.2f %d",
                    QualitySettings.shadowCascadeCount,
                    QualitySettings.shadowCascadeSplitLambda,
                    QualitySettings.shadowCascadeBlend,
                    tostring(QualitySettings.debugVisualizeCascades),
                    tostring(QualitySettings.bloomEnabled),
                    QualitySettings.bloomThreshold,
                    QualitySettings.bloomSoftKnee,
                    QualitySettings.bloomIntensity,
                    QualitySettings.bloomRadius,
                    QualitySettings.bloomMipCount
                ))
            end
            "#,
        );
        let (mut scene, _hero) = scene_with_script(&path);
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();
        let logs = runtime.start(&mut scene, &input);
        assert!(
            logs.iter().any(|log| log
                .message
                .contains("csm 2 0.70 0.12 true bloom false 1.50 0.40 0.80 1.30 4")),
            "logs were {logs:?}"
        );
        let environment = scene.environment;
        assert_eq!(environment.shadow_cascade_count, 2);
        assert_eq!(environment.shadow_cascade_split_lambda, 0.7);
        assert_eq!(environment.shadow_cascade_blend, 0.12);
        assert!(environment.debug_visualize_cascades);
        assert!(!environment.bloom_enabled);
        assert_eq!(environment.bloom_threshold, 1.5);
        assert_eq!(environment.bloom_soft_knee, 0.4);
        assert_eq!(environment.bloom_intensity, 0.8);
        assert_eq!(environment.bloom_radius, 1.3);
        assert_eq!(environment.bloom_mip_count, 4);

        fs::remove_file(path).ok();
    }

    #[test]
    fn lua_water_proxy_updates_properties_and_samples_world_height() {
        let path = temp_script(
            "water_proxy",
            r#"
            function on_start(id)
                local go = nuts.get_gameobject(nuts.find_entity("Water Plane"))
                local water = go:GetComponent("Water")
                water:SetWaveAmplitude(1.25)
                water:SetWaveFrequency(0.5)
                water:SetWaveSpeed(2.0)
                water:SetSize(12.0, 8.0)
                water:SetSubdivisions(24)
                water:SetShallowColor(0.1, 0.4, 0.6)
                local h = water:GetHeightAt(3.0, -2.0)
                nuts.log(string.format("water_h=%.5f", h))
            end
            "#,
        );
        let (mut scene, hero) = scene_with_script(&path);
        let water_id = scene.create_entity(
            "Water Plane",
            Transform::from_translation(Vec3::new(5.0, 2.0, -3.0)),
        );
        scene.insert_component(water_id, nuts_core::WaterComponent::default());
        scene.update_world_transforms();
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();
        let logs = runtime.start(&mut scene, &input);
        assert_eq!(runtime.status(hero), ScriptStatus::Running);
        let line = logs
            .iter()
            .find(|log| log.message.contains("water_h="))
            .unwrap_or_else(|| panic!("logs were {logs:?}"))
            .message
            .clone();
        let actual: f32 = line
            .split("water_h=")
            .nth(1)
            .expect("height value")
            .trim()
            .parse()
            .expect("numeric height");
        let water = scene
            .world()
            .get::<&nuts_core::WaterComponent>(scene.find_by_id(water_id).expect("water entity"))
            .map(|water| *water)
            .expect("water component");
        assert_eq!(water.wave_amplitude, 1.25);
        assert_eq!(water.wave_frequency, 0.5);
        assert_eq!(water.wave_speed, 2.0);
        assert_eq!(water.size, [12.0, 8.0]);
        assert_eq!(water.subdivisions, 24);
        assert_eq!(water.shallow_color, [0.1, 0.4, 0.6]);
        let world = scene
            .world()
            .get::<&WorldTransform>(scene.find_by_id(water_id).expect("water entity"))
            .map(|transform| transform.0)
            .expect("world transform");
        let expected = water.sample_world_height(world, 3.0, -2.0, runtime.elapsed_time());
        assert!(
            (actual - expected).abs() < 1.0e-3,
            "actual {actual}, expected {expected}"
        );

        fs::remove_file(path).ok();
    }

    #[test]
    fn lua_mutates_transform_and_reads_input() {
        let path = temp_script(
            "transform_input",
            r#"
            function on_start(id)
                nuts.log("started #" .. id)
            end

            function on_update(id, dt)
                local x, y, z = nuts.get_position(id)
                local move = nuts.axis("A", "D")
                nuts.set_position(id, x + move * 2.0, y + 1.0, z + 3.0)
                nuts.set_rotation(id, 0.0, 45.0, 0.0)
                if nuts.is_key_down("W") and nuts.was_key_pressed("W") then
                    nuts.log("W pressed")
                end
            end
            "#,
        );
        let (mut scene, hero) = scene_with_script(&path);
        let mut input = InputState::new();
        input.press_key("D");
        input.press_key("W");

        let mut runtime = ScriptRuntime::new();
        let start_logs = runtime.start(&mut scene, &input);
        assert!(start_logs
            .iter()
            .any(|log| log.message == format!("[Lua] started #{}", hero.0)));

        let logs = runtime.update(&mut scene, &input, 1.0 / 60.0);
        assert_eq!(position(&scene, hero), (2.0, 1.5, 3.0));
        assert!(logs.iter().any(|log| log.message == "[Lua] W pressed"));
        assert_eq!(runtime.status(hero), ScriptStatus::Running);

        let entity = scene.find_by_id(hero).expect("hero exists");
        let rotation = scene
            .world()
            .get::<&Transform>(entity)
            .map(|value| value.rotation_euler_deg)
            .expect("rotation");
        assert!((rotation.y - 45.0).abs() < f32::EPSILON);

        fs::remove_file(path).ok();
    }

    #[test]
    fn lua_reads_mouse_buttons_delta_wheel_and_key_release() {
        let path = temp_script(
            "mouse_input",
            r#"
            function on_update(id, dt)
                local dx, dy = nuts.get_mouse_delta()
                local wx, wy = nuts.mouse_wheel()
                nuts.log(string.format(
                    "mv=%.2f,%.2f wheel=%.2f left=%s right=%s released=%s keyup=%s",
                    dx, dy, wy,
                    tostring(nuts.is_mouse_button_down("left")),
                    tostring(nuts.was_mouse_button_pressed(MouseButton.Right)),
                    tostring(nuts.was_mouse_button_released(MouseButton.Left)),
                    tostring(nuts.was_key_released("W"))
                ))
            end
            "#,
        );
        let (mut scene, _hero) = scene_with_script(&path);
        let mut input = InputState::new();
        input.press_key("W");
        input.release_key("W");
        input.press_mouse_button(MouseButton::Left);
        input.release_mouse_button(MouseButton::Left);
        input.press_mouse_button(MouseButton::Right);
        input.add_mouse_delta(glam::Vec2::new(3.0, -4.0));
        input.add_mouse_wheel(glam::Vec2::new(0.0, 2.0));

        let mut runtime = ScriptRuntime::new();
        let _ = runtime.start(&mut scene, &input);
        let logs = runtime.update(&mut scene, &input, 1.0 / 60.0);
        assert!(
            logs.iter().any(|log| log.message.contains(
                "mv=3.00,-4.00 wheel=2.00 left=false right=true released=true keyup=true"
            )),
            "logs were {logs:?}"
        );

        fs::remove_file(path).ok();
    }

    #[test]
    fn ui_events_dispatch_to_lua_callbacks_and_direct_button_click() {
        let path = temp_script(
            "ui_events",
            r#"
            function on_ui_click(self_id, clicked_id, name, action)
                nuts.log("ui_click " .. clicked_id .. " " .. name .. " " .. action)
            end
            function on_ui_value_changed(self_id, entity_id, value, name)
                nuts.log("value " .. entity_id .. " " .. tostring(value) .. " " .. name)
            end
            function on_ui_toggle_changed(self_id, entity_id, is_on, name)
                nuts.log("toggle " .. entity_id .. " " .. tostring(is_on) .. " " .. name)
            end
            function on_click(self_id)
                nuts.log("direct " .. self_id)
            end
            "#,
        );
        let mut scene = Scene::minimal_scene();
        let listener = scene.create_entity("Listener", Transform::default());
        scene.insert_component(
            listener,
            LuaScript {
                script_path: path.to_string_lossy().into_owned(),
                enabled: true,
                ..Default::default()
            },
        );
        let button = scene.create_entity("Play Button", Transform::default());
        scene.insert_component(button, UiButton::default());
        scene.insert_component(
            button,
            LuaScript {
                script_path: path.to_string_lossy().into_owned(),
                enabled: true,
                ..Default::default()
            },
        );
        let toggle = scene.create_entity("Sound Toggle", Transform::default());
        scene.insert_component(toggle, UiToggle::default());
        let slider = scene.create_entity("Volume Slider", Transform::default());
        scene.insert_component(slider, UiSlider::default());

        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();
        let _ = runtime.start(&mut scene, &input);
        let events = [
            UiEvent::ButtonClicked {
                entity_id: button,
                name: "Play Button".to_owned(),
                action: "start_game".to_owned(),
            },
            UiEvent::ToggleChanged {
                entity_id: toggle,
                name: "Sound Toggle".to_owned(),
                is_on: false,
            },
            UiEvent::SliderChanged {
                entity_id: slider,
                name: "Volume Slider".to_owned(),
                value: 7.5,
            },
        ];
        let logs = runtime.dispatch_ui_events(&mut scene, &input, &events);
        assert!(logs.iter().any(|log| log
            .message
            .contains(&format!("ui_click {} Play Button start_game", button.0))));
        assert!(logs
            .iter()
            .any(|log| log.message.contains(&format!("direct {}", button.0))));
        assert!(logs.iter().any(|log| log
            .message
            .contains(&format!("value {} false Sound Toggle", toggle.0))));
        assert!(logs.iter().any(|log| log
            .message
            .contains(&format!("value {} 7.5 Volume Slider", slider.0))));
        assert!(logs.iter().any(|log| log
            .message
            .contains(&format!("toggle {} false Sound Toggle", toggle.0))));

        fs::remove_file(path).ok();
    }

    #[test]
    fn lua_manipulates_ui_components() {
        let mut scene = Scene::minimal_scene();
        let text = scene.create_entity("Text", Transform::default());
        scene.insert_component(
            text,
            UiText {
                text: "Old".to_owned(),
                ..UiText::default()
            },
        );
        scene.insert_component(text, RectTransform::default());
        let slider = scene.create_entity("Slider", Transform::default());
        scene.insert_component(
            slider,
            UiSlider {
                min_value: 0.0,
                max_value: 10.0,
                ..UiSlider::default()
            },
        );
        let toggle = scene.create_entity("Toggle", Transform::default());
        scene.insert_component(toggle, UiToggle::default());
        let image = scene.create_entity("Image", Transform::default());
        scene.insert_component(image, UiImage::default());
        let listener = scene.create_entity("Listener", Transform::default());

        let path = temp_script(
            "ui_api",
            &format!(
                r#"
                function on_update(id, dt)
                    nuts.set_ui_text({text}, "Hello UI")
                    nuts.set_ui_text_color({text}, 1.0, 0.0, 0.0, 1.0)
                    nuts.set_slider_value({slider}, 8.0)
                    nuts.set_toggle_state({toggle}, false)
                    nuts.set_ui_image_color({image}, 0.2, 0.4, 0.6, 1.0)
                    nuts.set_ui_fill_amount({image}, 0.25)
                    nuts.set_anchored_position({text}, 12.0, 34.0)
                    nuts.set_size_delta({text}, 200.0, 50.0)
                    local t = nuts.get_ui_text({text})
                    local v = nuts.get_slider_value({slider})
                    local s = nuts.get_toggle_state({toggle})
                    local x, y = nuts.get_anchored_position({text})
                    local w, h = nuts.get_size_delta({text})
                    local f = nuts.get_ui_fill_amount({image})
                    nuts.log(string.format(
                        "ui %s %.1f %s %.1f %.1f %.1f %.1f %.2f",
                        t, v, tostring(s), x, y, w, h, f
                    ))
                end
                "#,
                text = text.0,
                slider = slider.0,
                toggle = toggle.0,
                image = image.0,
            ),
        );
        scene.insert_component(
            listener,
            LuaScript {
                script_path: path.to_string_lossy().into_owned(),
                enabled: true,
                ..Default::default()
            },
        );
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();
        let _ = runtime.start(&mut scene, &input);
        let logs = runtime.update(&mut scene, &input, 1.0 / 60.0);
        assert!(
            logs.iter().any(|log| log
                .message
                .contains("ui Hello UI 8.0 false 12.0 34.0 200.0 50.0 0.25")),
            "logs were {logs:?}"
        );
        let text_entity = scene.find_by_id(text).expect("text entity");
        let text_component = scene
            .world()
            .get::<&UiText>(text_entity)
            .expect("text component");
        assert_eq!(text_component.text, "Hello UI");
        assert_eq!(text_component.color, [1.0, 0.0, 0.0, 1.0]);
        let rect = scene
            .world()
            .get::<&RectTransform>(text_entity)
            .expect("rect");
        assert_eq!(rect.anchored_position, glam::Vec2::new(12.0, 34.0));
        assert_eq!(rect.size_delta, glam::Vec2::new(200.0, 50.0));
        let slider_entity = scene.find_by_id(slider).expect("slider entity");
        assert!(
            (scene
                .world()
                .get::<&UiSlider>(slider_entity)
                .expect("slider")
                .value
                - 8.0)
                .abs()
                < 1.0e-5
        );
        let toggle_entity = scene.find_by_id(toggle).expect("toggle entity");
        assert!(
            !scene
                .world()
                .get::<&UiToggle>(toggle_entity)
                .expect("toggle")
                .is_on
        );
        let image_entity = scene.find_by_id(image).expect("image entity");
        let image_component = scene.world().get::<&UiImage>(image_entity).expect("image");
        assert_eq!(image_component.color, [0.2, 0.4, 0.6, 1.0]);
        assert!(matches!(
            image_component.image_type,
            UiImageType::Filled { fill_amount, .. } if (fill_amount - 0.25).abs() < 1.0e-6
        ));

        fs::remove_file(path).ok();
    }

    #[test]
    fn play_snapshot_restores_exact_initial_state() {
        let path = temp_script(
            "snapshot_restore",
            r#"
            function on_update(id, dt)
                local x, y, z = nuts.get_position(id)
                nuts.set_position(id, x + 5.0, y + 5.0, z + 5.0)
                nuts.set_color(id, 1.0, 0.0, 0.0, 1.0)
                nuts.set_rotation(id, 10.0, 20.0, 30.0)
            end
            "#,
        );
        let (mut scene, hero) = scene_with_script(&path);
        let snapshot = scene.snapshot();
        let before = position(&scene, hero);
        let input = InputState::new();

        let mut runtime = ScriptRuntime::new();
        let _ = runtime.start(&mut scene, &input);
        let _ = runtime.update(&mut scene, &input, 1.0 / 60.0);
        assert_ne!(position(&scene, hero), before);

        let restored = Scene::from_snapshot(snapshot);
        assert_eq!(position(&restored, hero), before);
        let entity = restored.find_by_id(hero).expect("hero exists");
        let transform = restored
            .world()
            .get::<&Transform>(entity)
            .map(|value| *value)
            .expect("transform");
        assert_eq!(transform.rotation_euler_deg, glam::Vec3::ZERO);
        let mesh = restored
            .world()
            .get::<&MeshRenderer>(entity)
            .map(|value| (*value).clone())
            .expect("mesh");
        assert_eq!(mesh.color, [0.32, 0.58, 1.0, 1.0]);

        fs::remove_file(path).ok();
    }

    #[test]
    fn broken_syntax_is_reported_without_panicking() {
        let path = temp_script(
            "broken_syntax",
            "function on_update(id, dt)\n  this is not lua\n",
        );
        let (mut scene, hero) = scene_with_script(&path);
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();

        let start_logs = runtime.start(&mut scene, &input);
        assert!(start_logs
            .iter()
            .any(|log| log.level == ScriptLogLevel::Error));
        assert!(matches!(runtime.status(hero), ScriptStatus::Error(_)));

        let update_logs = runtime.update(&mut scene, &input, 1.0 / 60.0);
        assert!(update_logs.is_empty(), "faulted scripts must not spam logs");

        fs::remove_file(path).ok();
    }

    #[test]
    fn changed_script_file_is_hot_reloaded() {
        let path = temp_script(
            "hot_reload",
            "function on_update(id, dt)\n  nuts.set_position(id, 1.0, 2.0, 3.0)\nend\n",
        );
        let (mut scene, hero) = scene_with_script(&path);
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();

        let _ = runtime.start(&mut scene, &input);
        let _ = runtime.update(&mut scene, &input, 1.0 / 60.0);
        assert_eq!(position(&scene, hero), (1.0, 2.0, 3.0));

        // Filesystem timestamps need a visible tick, especially on platforms
        // with coarse modification-time resolution.
        std::thread::sleep(Duration::from_millis(1100));
        fs::write(
            &path,
            "function on_update(id, dt)\n  nuts.set_position(id, 9.0, 8.0, 7.0)\nend\n",
        )
        .expect("rewrite script");

        let logs = runtime.update(&mut scene, &input, 1.0 / 60.0);
        assert!(logs
            .iter()
            .any(|log| log.message == format!("Hot-reloaded script: {}", path.display())));
        assert_eq!(position(&scene, hero), (9.0, 8.0, 7.0));

        fs::remove_file(path).ok();
    }

    #[test]
    fn lua_physics_and_texture_api_round_trips() {
        let path = temp_script(
            "physics_api",
            r#"
            function on_update(id, dt)
                nuts.add_rigidbody(id, "dynamic", 0.9)
                nuts.add_box_collider(id, 1.0, 2.0, 3.0)
                nuts.add_sphere_collider(id, 0.75, true)
                nuts.set_velocity(id, 1.0, 2.0, 3.0)

                local vx, vy, vz = nuts.get_velocity(id)
                nuts.log(string.format("velocity=%.1f,%.1f,%.1f", vx, vy, vz))
                nuts.apply_impulse(id, 1.0, 1.0, 1.0)

                nuts.set_texture(id, "assets/textures/checker.png")
                nuts.set_uv_rect(id, 0.0, 0.0, 4.0, 2.0)
                nuts.set_unlit(id, true)
                nuts.log("texture=" .. tostring(nuts.get_texture(id)))

                local hit, distance, px, py, pz = nuts.raycast(0.0, 10.0, 0.0, 0.0, -1.0, 0.0, 100.0)
                if hit then
                    nuts.log(string.format("raycast=%d distance=%.2f point=%.2f", hit, distance, py))
                else
                    nuts.log("raycast=none")
                end
            end
            "#,
        );
        let (mut scene, hero) = scene_with_script(&path);
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();

        let mut logs = runtime.start(&mut scene, &input);
        logs.extend(runtime.update(&mut scene, &input, 1.0 / 60.0));

        assert!(
            logs.iter()
                .any(|log| log.message == "[Lua] velocity=1.0,2.0,3.0"),
            "logs were {logs:?}"
        );

        let entity = scene.find_by_id(hero).expect("hero exists");
        let body = scene
            .world()
            .get::<&RigidBody>(entity)
            .map(|value| *value)
            .expect("rigid body was attached by the script");
        assert_eq!(body.body_type, BodyType::Dynamic);
        assert!((body.restitution - 0.9).abs() < f32::EPSILON);
        assert!(
            (body.linear_velocity - glam::Vec3::new(2.0, 3.0, 4.0)).length() < 1.0e-5,
            "apply_impulse must add 1.0 m/s per axis, velocity was {:?}",
            body.linear_velocity
        );

        let collider = scene
            .world()
            .get::<&Collider>(entity)
            .map(|value| *value)
            .expect("collider was attached by the script");
        assert_eq!(collider.shape, ColliderShape::sphere_with(0.75));
        assert!(collider.is_trigger);

        let mesh = scene
            .world()
            .get::<&MeshRenderer>(entity)
            .map(|value| (*value).clone())
            .expect("mesh");
        assert_eq!(
            mesh.texture_path.as_deref(),
            Some("assets/textures/checker.png")
        );
        assert_eq!(mesh.uv_rect, [0.0, 0.0, 4.0, 2.0]);
        assert!(mesh.unlit);

        assert!(
            logs.iter().any(|log| log
                .message
                .starts_with(&format!("[Lua] raycast={} distance=8.75", hero.0))),
            "the raycast must hit the hero sphere exactly, logs were {logs:?}"
        );

        fs::remove_file(path).ok();
    }

    #[test]
    fn lua_particle_api_spawns_emits_and_counts() {
        let preset = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("assets/particles/explosion_burst.nutfx")
            .to_string_lossy()
            .replace('\\', "/");
        let path = temp_script(
            "particles",
            &format!(
                r#"
                function on_start(id)
                    local fx = nuts.spawn_particle_effect("Fx", "{preset}", 1.0, 2.0, 3.0)
                    nuts.emit_particles(fx, 9)
                    nuts.log("count=" .. nuts.active_particle_count(fx))
                    nuts.set_particle_rate(fx, 12.5)
                    nuts.restart_particles(fx)
                    nuts.play_particles(fx)
                    nuts.stop_particles(fx, true)
                    nuts.log("cleared=" .. nuts.active_particle_count(fx))
                end
                "#
            ),
        );
        let (mut scene, hero) = scene_with_script(&path);
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();

        let logs = runtime.start(&mut scene, &input);
        assert!(
            logs.iter().any(|log| log.message == "[Lua] count=9"),
            "logs were {logs:?}"
        );
        assert!(
            logs.iter().any(|log| log.message == "[Lua] cleared=0"),
            "logs were {logs:?}"
        );

        let spawned = scene
            .entity_ids()
            .into_iter()
            .find(|id| {
                *id != hero
                    && scene
                        .find_by_id(*id)
                        .map(|entity| scene.world().get::<&ParticleEmitter>(entity).is_ok())
                        .unwrap_or(false)
            })
            .expect("spawn_particle_effect must add an emitter entity");
        assert_eq!(position(&scene, spawned), (1.0, 2.0, 3.0));
        assert_eq!(scene.active_particle_count(spawned), 0);
        let entity = scene.find_by_id(spawned).expect("spawned exists");
        let emitter = scene
            .world()
            .get::<&ParticleEmitter>(entity)
            .map(|value| (*value).clone())
            .expect("emitter");
        assert_eq!(
            emitter.asset_path.as_deref(),
            Some(preset.as_str()),
            "the preset path must be recorded"
        );
        assert!(
            (emitter.config.emission.rate_over_time - 12.5).abs() < 1.0e-5,
            "set_particle_rate must update the rate, got {}",
            emitter.config.emission.rate_over_time
        );
        assert!(!emitter.playing, "stop_particles must pause emission");

        fs::remove_file(path).ok();
    }

    #[test]
    fn lua_light_api_spawns_and_configures_lights() {
        let path = temp_script(
            "lights",
            r#"
            function on_start(id)
                local sun = nuts.spawn_directional_light("Sun", -45.0, -35.0, 0.0)
                local bulb = nuts.spawn_point_light("Bulb", 1.0, 2.0, 3.0, 7.5, 4.0)
                local spot = nuts.spawn_spot_light("Spot", 0.0, 4.0, 2.0, 12.0, 35.0, 3.5)
                local dim = nuts.spawn_point_light("Dim", -1.0, 1.0, 0.0, 3.0)
                nuts.set_light_color(bulb, 0.2, 0.4, 0.9)
                nuts.set_light_intensity(bulb, 5.5)
                nuts.set_light_range(bulb, 9.0)
                nuts.set_light_spot_angles(spot, 15.0, 40.0)
                nuts.set_light_enabled(spot, false)
                local r, g, b = nuts.get_light_color(bulb)
                nuts.log(string.format("color=%.2f,%.2f,%.2f", r, g, b))
                nuts.log("intensity=" .. nuts.get_light_intensity(bulb))
            end
            "#,
        );
        let (mut scene, _) = scene_with_script(&path);
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();

        let logs = runtime.start(&mut scene, &input);
        assert!(
            logs.iter()
                .any(|log| log.message == "[Lua] color=0.20,0.40,0.90"),
            "logs were {logs:?}"
        );
        assert!(
            logs.iter().any(|log| log.message == "[Lua] intensity=5.5"),
            "logs were {logs:?}"
        );

        let sun = scene
            .find_by_name("Sun")
            .expect("directional light spawned");
        let sun_entity = scene.find_by_id(sun).expect("sun exists");
        let sun_light = scene
            .world()
            .get::<&LightComponent>(sun_entity)
            .map(|light| *light)
            .expect("sun light component");
        assert_eq!(sun_light.kind, LightKind::Directional);
        assert_eq!(position(&scene, sun), (2.0, 6.0, 4.0));

        let bulb = scene.find_by_name("Bulb").expect("point light spawned");
        let bulb_entity = scene.find_by_id(bulb).expect("bulb exists");
        let bulb_light = scene
            .world()
            .get::<&LightComponent>(bulb_entity)
            .map(|light| *light)
            .expect("bulb light component");
        assert_eq!(bulb_light.kind, LightKind::Point { range: 9.0 });
        assert!((bulb_light.intensity - 5.5).abs() < 1.0e-5);
        assert!((bulb_light.color[0] - 0.2).abs() < 1.0e-5);
        assert!((bulb_light.color[1] - 0.4).abs() < 1.0e-5);
        assert!((bulb_light.color[2] - 0.9).abs() < 1.0e-5);
        assert_eq!(position(&scene, bulb), (1.0, 2.0, 3.0));

        let spot = scene.find_by_name("Spot").expect("spot light spawned");
        let spot_entity = scene.find_by_id(spot).expect("spot exists");
        let spot_light = scene
            .world()
            .get::<&LightComponent>(spot_entity)
            .map(|light| *light)
            .expect("spot light component");
        assert_eq!(
            spot_light.kind,
            LightKind::Spot {
                range: 12.0,
                inner_angle_deg: 15.0,
                outer_angle_deg: 40.0,
            }
        );
        assert!((spot_light.intensity - 3.5).abs() < 1.0e-5);
        assert!(!spot_light.enabled);

        let dim = scene.find_by_name("Dim").expect("default-intensity light");
        let dim_entity = scene.find_by_id(dim).expect("dim exists");
        let dim_light = scene
            .world()
            .get::<&LightComponent>(dim_entity)
            .map(|light| *light)
            .expect("dim light component");
        assert!((dim_light.intensity - 2.5).abs() < 1.0e-5);

        fs::remove_file(path).ok();
    }

    #[test]
    fn lua_normal_map_api_round_trips_and_generates_assets() {
        let root = std::env::current_dir().expect("cwd");
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        let relative_source = format!(
            "assets/textures/lua_normal_{}_{}.png",
            std::process::id(),
            unique
        );
        let source_path = root.join(&relative_source);
        fs::create_dir_all(source_path.parent().expect("parent")).expect("create assets folder");
        let checker =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/textures/checker.png");
        fs::copy(&checker, &source_path).expect("copy source texture");
        let expected_output = relative_source.replace(".png", "_normal.png");
        let source_lua = relative_source.replace('\\', "/");

        let path = temp_script(
            "normal_map",
            &format!(
                r#"
                function on_start(id)
                    nuts.set_normal_map(id, "assets/textures/crate_box_normal.png")
                    nuts.log("normal=" .. tostring(nuts.get_normal_map(id)))
                    nuts.set_normal_strength(id, 2.25)
                    nuts.log(string.format("strength=%.2f", nuts.get_normal_strength(id)))
                    local generated = nuts.generate_normal_map("{source_lua}", 4.0)
                    nuts.log("generated=" .. tostring(generated))
                    nuts.set_normal_map(id, nil)
                    nuts.log("cleared=" .. tostring(nuts.get_normal_map(id)))
                end
                "#
            ),
        );
        let (mut scene, hero) = scene_with_script(&path);
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();

        let logs = runtime.start(&mut scene, &input);
        assert!(
            logs.iter()
                .any(|log| log.message == "[Lua] normal=assets/textures/crate_box_normal.png"),
            "logs were {logs:?}"
        );
        assert!(
            logs.iter().any(|log| log.message == "[Lua] strength=2.25"),
            "logs were {logs:?}"
        );
        assert!(
            logs.iter()
                .any(|log| log.message == format!("[Lua] generated={expected_output}")),
            "logs were {logs:?}"
        );
        assert!(
            logs.iter().any(|log| log.message == "[Lua] cleared=nil"),
            "logs were {logs:?}"
        );

        let entity = scene.find_by_id(hero).expect("hero exists");
        let mesh = scene
            .world()
            .get::<&MeshRenderer>(entity)
            .map(|mesh| (*mesh).clone())
            .expect("hero mesh");
        assert!(mesh.normal_map_path.is_none());
        assert!((mesh.normal_strength - 2.25).abs() < 1.0e-5);
        assert!(root.join(&expected_output).is_file());

        fs::remove_file(&source_path).ok();
        fs::remove_file(root.join(&expected_output)).ok();
        if let Some(parent) = source_path.parent() {
            fs::remove_dir(parent).ok();
            if let Some(assets) = parent.parent() {
                fs::remove_dir(assets).ok();
            }
        }
        fs::remove_file(path).ok();
    }

    #[test]
    fn lua_material_api_swaps_and_creates_materials() {
        let root = std::env::current_dir().expect("cwd");
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        let material_rel = format!(
            "assets/materials/lua_material_{}_{}.nutmat",
            std::process::id(),
            unique
        );
        let path = temp_script(
            "materials",
            &format!(
                r#"
                function on_start(id)
                    nuts.set_material(id, "assets/materials/brushed_gold.nutmat")
                    nuts.log("material=" .. tostring(nuts.get_material(id)))
                    local created = nuts.create_material("{material_rel}", 0.2, 0.4, 0.6, 0.75, 0.25)
                    nuts.log("created=" .. tostring(created))
                    nuts.set_material(id, "{material_rel}")
                    nuts.log("swapped=" .. tostring(nuts.get_material(id)))
                    nuts.set_material(id, nil)
                    nuts.log("cleared=" .. tostring(nuts.get_material(id)))
                end
                "#
            ),
        );
        let (mut scene, hero) = scene_with_script(&path);
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();

        let logs = runtime.start(&mut scene, &input);
        assert!(
            logs.iter().any(|log| {
                log.message == "[Lua] material=assets/materials/brushed_gold.nutmat"
            }),
            "logs were {logs:?}"
        );
        assert!(
            logs.iter().any(|log| log.message == "[Lua] created=true"),
            "logs were {logs:?}"
        );
        assert!(
            logs.iter()
                .any(|log| log.message == format!("[Lua] swapped={material_rel}")),
            "logs were {logs:?}"
        );
        assert!(
            logs.iter().any(|log| log.message == "[Lua] cleared=nil"),
            "logs were {logs:?}"
        );

        let created = MaterialAsset::load_from_file(&root.join(&material_rel))
            .expect("created material file");
        assert!((created.metallic - 0.75).abs() < 1.0e-5);
        assert!((created.smoothness - 0.25).abs() < 1.0e-5);
        assert!((created.base_color[0] - 0.2).abs() < 1.0e-5);
        assert!((created.base_color[1] - 0.4).abs() < 1.0e-5);
        assert!((created.base_color[2] - 0.6).abs() < 1.0e-5);

        let entity = scene.find_by_id(hero).expect("hero exists");
        let mesh = scene
            .world()
            .get::<&MeshRenderer>(entity)
            .map(|mesh| (*mesh).clone())
            .expect("hero mesh");
        assert!(mesh.material_path.is_none());

        fs::remove_file(root.join(&material_rel)).ok();
        if let Some(parent) = root.join(&material_rel).parent() {
            fs::remove_dir(parent).ok();
            if let Some(assets) = parent.parent() {
                fs::remove_dir(assets).ok();
            }
        }
        fs::remove_file(path).ok();
    }

    #[test]
    fn multiple_scripts_run_on_one_entity() {
        let first = temp_script(
            "multi_first",
            r#"
            function on_start(id)
                nuts.log("first started")
            end
            function on_update(id, dt)
                nuts.translate(id, dt, 0.0, 0.0)
            end
            "#,
        );
        let second = temp_script(
            "multi_second",
            r#"
            function on_start(id)
                nuts.log("second started")
            end
            "#,
        );
        let (mut scene, hero) = scene_with_script(&first);
        let scripts = vec![
            LuaScript {
                script_path: first.to_string_lossy().into_owned(),
                enabled: true,
                ..Default::default()
            },
            LuaScript {
                script_path: second.to_string_lossy().into_owned(),
                enabled: true,
                ..Default::default()
            },
        ];
        assert!(scene.set_entity_scripts(hero, scripts));
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();

        let logs = runtime.start(&mut scene, &input);
        assert!(
            logs.iter().any(|log| log.message == "[Lua] first started"),
            "logs were {logs:?}"
        );
        assert!(
            logs.iter().any(|log| log.message == "[Lua] second started"),
            "logs were {logs:?}"
        );
        assert_eq!(runtime.active_script_count(), 2);
        assert_eq!(runtime.status(hero), ScriptStatus::Running);

        let before = position(&scene, hero);
        let _ = runtime.update(&mut scene, &input, 0.25);
        let after = position(&scene, hero);
        assert!(
            (after.0 - before.0 - 0.25).abs() < 1.0e-4,
            "both scripts must remain active, position moved from {before:?} to {after:?}"
        );

        fs::remove_file(first).ok();
        fs::remove_file(second).ok();
    }

    #[test]
    fn granular_collision_callbacks_report_enter_and_exit() {
        let path = temp_script(
            "collision_lifecycle",
            r#"
            function on_collision_enter(self_id, other_id, nx, ny, nz, impulse)
                nuts.log("collision-enter " .. tostring(other_id))
            end
            function on_collision_stay(self_id, other_id, nx, ny, nz, impulse)
                nuts.log("collision-stay " .. tostring(other_id))
            end
            function on_collision_exit(self_id, other_id)
                nuts.log("collision-exit " .. tostring(other_id))
            end
            "#,
        );
        let mut scene = Scene::empty();
        let wall = scene.create_entity(
            "Wall",
            Transform::from_translation(glam::Vec3::new(0.7, 0.0, 0.0)),
        );
        scene.insert_component(wall, RigidBody::fixed());
        scene.insert_component(wall, Collider::box_collider(glam::Vec3::splat(0.5)));

        let body = scene.create_entity("Body", Transform::default());
        let mut rigid = RigidBody::dynamic();
        rigid.use_gravity = false;
        scene.insert_component(body, rigid);
        scene.insert_component(body, Collider::box_collider(glam::Vec3::splat(0.5)));
        scene.insert_component(
            body,
            LuaScript {
                script_path: path.to_string_lossy().into_owned(),
                enabled: true,
                ..Default::default()
            },
        );
        scene.update_world_transforms();

        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();
        let _ = runtime.start(&mut scene, &input);

        let mut logs = Vec::new();
        for _ in 0..4 {
            let events = scene.step_physics(1.0 / 60.0, glam::Vec3::ZERO);
            logs.extend(runtime.dispatch_collisions(&mut scene, &input, &events));
        }

        assert!(
            logs.iter().any(|log| log
                .message
                .starts_with(&format!("[Lua] collision-enter {}", wall.0))),
            "logs were {logs:?}"
        );
        assert!(
            logs.iter().any(|log| log
                .message
                .starts_with(&format!("[Lua] collision-exit {}", wall.0))),
            "logs were {logs:?}"
        );

        fs::remove_file(path).ok();
    }

    #[test]
    fn granular_trigger_callbacks_report_enter_stay_exit() {
        let path = temp_script(
            "trigger_lifecycle",
            r#"
            function on_trigger_enter(self_id, other_id)
                nuts.log("trigger-enter " .. tostring(other_id))
            end
            function on_trigger_stay(self_id, other_id)
                nuts.log("trigger-stay " .. tostring(other_id))
            end
            function on_trigger_exit(self_id, other_id)
                nuts.log("trigger-exit " .. tostring(other_id))
            end
            "#,
        );
        let mut scene = Scene::empty();
        let first = scene.create_entity("A", Transform::default());
        let second = scene.create_entity(
            "B",
            Transform::from_translation(glam::Vec3::new(0.4, 0.0, 0.0)),
        );
        let mut first_body = RigidBody::dynamic();
        first_body.use_gravity = false;
        scene.insert_component(first, first_body);
        scene.insert_component(
            first,
            Collider::box_collider(glam::Vec3::splat(0.6)).as_trigger(),
        );
        scene.insert_component(
            first,
            LuaScript {
                script_path: path.to_string_lossy().into_owned(),
                enabled: true,
                ..Default::default()
            },
        );
        let mut second_body = RigidBody::dynamic();
        second_body.use_gravity = false;
        scene.insert_component(second, second_body);
        scene.insert_component(
            second,
            Collider::box_collider(glam::Vec3::splat(0.6)).as_trigger(),
        );
        scene.update_world_transforms();

        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();
        let _ = runtime.start(&mut scene, &input);

        let mut logs = Vec::new();
        for _ in 0..2 {
            let events = scene.step_physics(1.0 / 60.0, glam::Vec3::ZERO);
            logs.extend(runtime.dispatch_collisions(&mut scene, &input, &events));
        }
        if let Some(entity) = scene.find_by_id(second) {
            if let Ok(mut transform) = scene.world_mut().get::<&mut Transform>(entity) {
                transform.position = glam::Vec3::new(8.0, 0.0, 0.0);
            }
        }
        scene.update_world_transforms();
        let events = scene.step_physics(1.0 / 60.0, glam::Vec3::ZERO);
        logs.extend(runtime.dispatch_collisions(&mut scene, &input, &events));

        assert!(
            logs.iter().any(|log| log
                .message
                .starts_with(&format!("[Lua] trigger-enter {}", second.0))),
            "logs were {logs:?}"
        );
        assert!(
            logs.iter().any(|log| log
                .message
                .starts_with(&format!("[Lua] trigger-stay {}", second.0))),
            "logs were {logs:?}"
        );
        assert!(
            logs.iter().any(|log| log
                .message
                .starts_with(&format!("[Lua] trigger-exit {}", second.0))),
            "logs were {logs:?}"
        );

        fs::remove_file(path).ok();
    }

    #[test]
    fn lua_object_oriented_rigidbody_proxy_and_fixed_update() {
        let path = temp_script(
            "rigidbody_proxy",
            r#"
            function on_start(id)
                local rb = nuts.get_rigidbody(id)
                rb.mass = 3.0
                rb.linearDamping = 0.25
                rb.useGravity = false
                rb.constraints = RigidbodyConstraints.FreezePositionZ
                rb:AddForce({ x = 0.0, y = 10.0, z = 0.0 }, ForceMode.Impulse)
                nuts.log(string.format(
                    "mass=%.1f damping=%.2f gravity=%s",
                    rb.mass,
                    rb.linearDamping,
                    tostring(rb.useGravity)
                ))
                nuts.log(string.format(
                    "velocity=%.2f,%.2f,%.2f",
                    rb.linearVelocity.x,
                    rb.linearVelocity.y,
                    rb.linearVelocity.z
                ))
                rb:AddExplosionForce(5.0, 0.0, 0.0, 0.0, 10.0, 1.0, ForceMode.Impulse)
                local copy = self:GetRigidbody()
                copy.mass = 4.0
                local component = self:GetComponent("Rigidbody")
                nuts.log("selfmass=" .. tostring(component.mass))
                local hit = rb:SweepTest(1.0, 0.0, 0.0, 20.0)
                if hit then
                    nuts.log(string.format("sweep=%d,%.2f", hit.entity_id, hit.distance))
                else
                    nuts.log("sweep=nil")
                end
                rb:MovePosition(2.0, 3.0, 4.0)
                rb:MoveRotation(0.0, 90.0, 0.0)
            end

            function on_fixed_update(id, dt)
                nuts.log(string.format("fixed=%.3f", dt))
            end
            "#,
        );
        let (mut scene, hero) = scene_with_script(&path);
        scene.insert_component(hero, RigidBody::dynamic());
        scene.insert_component(hero, Collider::box_collider(Vec3::splat(0.5)));
        let wall = scene.create_entity(
            "Wall",
            Transform::from_translation(glam::Vec3::new(5.0, 0.5, 0.0)),
        );
        scene.insert_component(wall, RigidBody::fixed());
        scene.insert_component(wall, Collider::box_collider(glam::Vec3::splat(0.5)));
        scene.update_world_transforms();
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();

        let logs = runtime.start(&mut scene, &input);
        assert!(
            logs.iter()
                .any(|log| log.message == "[Lua] mass=3.0 damping=0.25 gravity=false"),
            "logs were {logs:?}"
        );
        assert!(
            logs.iter()
                .any(|log| log.message.starts_with("[Lua] velocity=0.00,3.33")),
            "logs were {logs:?}"
        );
        assert!(
            logs.iter().any(|log| log.message == "[Lua] selfmass=4.0"),
            "self:GetComponent must return the same proxy, logs were {logs:?}"
        );
        assert!(
            logs.iter()
                .any(|log| log.message.starts_with(&format!("[Lua] sweep={},", wall.0))),
            "SweepTest must return the wall, logs were {logs:?}"
        );

        let fixed = runtime.fixed_update(&mut scene, &input, 1.0 / 60.0);
        assert!(
            fixed.iter().any(|log| log.message == "[Lua] fixed=0.017"),
            "logs were {fixed:?}"
        );

        scene.step_physics(1.0 / 60.0, Vec3::ZERO);
        let entity = scene.find_by_id(hero).expect("hero entity");
        let body = scene
            .world()
            .get::<&RigidBody>(entity)
            .map(|body| *body)
            .expect("rigid body");
        assert!((body.mass - 4.0).abs() < 1.0e-5);
        assert!((body.linear_damping - 0.25).abs() < 1.0e-5);
        assert!(!body.use_gravity);
        assert!(body.linear_velocity.y > 3.0);
        let position = position(&scene, hero);
        assert!((position.0 - 2.0).abs() < 1.0e-4);
        assert!((position.1 - 3.0).abs() < 1.0e-4);
        assert!(
            (position.2 - 0.0).abs() < 1.0e-4,
            "position was {position:?}"
        );

        fs::remove_file(path).ok();
    }

    #[test]
    fn collision_callbacks_and_impulses_reach_lua() {
        let path = temp_script(
            "collision_callback",
            r#"
            function on_collision(self_id, other_id, nx, ny, nz, is_trigger)
                nuts.log(string.format(
                    "hit %d n=(%.1f,%.1f,%.1f) trigger=%s",
                    other_id, nx + 0.0, ny + 0.0, nz + 0.0, tostring(is_trigger)
                ))
                nuts.apply_impulse(self_id, 0.0, 2.0, 0.0)
            end
            "#,
        );
        let floor_path = temp_script(
            "collision_floor",
            r#"
            function on_collision(self_id, other_id, nx, ny, nz, is_trigger)
                nuts.log(string.format(
                    "floor hit %d n=(%.1f,%.1f,%.1f) trigger=%s",
                    other_id, nx + 0.0, ny + 0.0, nz + 0.0, tostring(is_trigger)
                ))
                nuts.apply_impulse(self_id, 0.0, 9.0, 0.0)
            end
            "#,
        );

        let mut scene = Scene::empty();
        let floor = scene.create_entity(
            "Floor",
            Transform {
                position: glam::Vec3::new(0.0, -0.05, 0.0),
                rotation_euler_deg: glam::Vec3::ZERO,
                scale: glam::Vec3::new(20.0, 1.0, 20.0),
            },
        );
        scene.insert_component(
            floor,
            MeshRenderer::new(PrimitiveKind::Plane, [0.3, 0.3, 0.3, 1.0]),
        );
        scene.insert_component(floor, RigidBody::fixed());
        scene.insert_component(floor, Collider::plane_surface(0.05));
        scene.insert_component(
            floor,
            LuaScript {
                script_path: floor_path.to_string_lossy().into_owned(),
                enabled: true,
                ..Default::default()
            },
        );

        let cube = scene.create_entity(
            "Falling Cube",
            Transform::from_translation(glam::Vec3::new(0.0, 1.2, 0.0)),
        );
        scene.insert_component(cube, MeshRenderer::new(PrimitiveKind::Cube, [1.0; 4]));
        scene.insert_component(cube, RigidBody::dynamic());
        scene.insert_component(cube, Collider::box_collider(glam::Vec3::splat(0.5)));
        scene.insert_component(
            cube,
            LuaScript {
                script_path: path.to_string_lossy().into_owned(),
                enabled: true,
                ..Default::default()
            },
        );
        scene.update_world_transforms();

        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();
        let _ = runtime.start(&mut scene, &input);

        let gravity = glam::Vec3::new(0.0, -9.81, 0.0);
        let mut collision_logs = Vec::new();
        let mut highest_velocity = f32::MIN;
        let mut lowest_y = f32::MAX;

        for _ in 0..180 {
            let events = scene.step_physics(1.0 / 60.0, gravity);
            let logs = runtime.dispatch_collisions(&mut scene, &input, &events);
            collision_logs.extend(logs);

            let entity = scene.find_by_id(cube).expect("cube exists");
            if let Ok(body) = scene.world().get::<&RigidBody>(entity) {
                highest_velocity = highest_velocity.max(body.linear_velocity.y);
            }
            lowest_y = lowest_y.min(position(&scene, cube).1);
        }

        let hits: Vec<&ScriptLog> = collision_logs
            .iter()
            .filter(|log| log.message.starts_with("[Lua] hit "))
            .collect();
        assert!(!hits.is_empty(), "on_collision must fire at least once");
        assert!(
            hits.iter().any(|log| log
                .message
                .contains(&format!("hit {} n=(0.0,-1.0,0.0) trigger=false", floor.0))),
            "the cube's normal must point from the cube towards the floor, logs were {hits:?}"
        );
        assert!(
            collision_logs
                .iter()
                .any(|log| log.message.contains(&format!(
                    "floor hit {} n=(0.0,1.0,0.0) trigger=false",
                    cube.0
                ))),
            "the floor must receive the inverted (outward) normal, logs were {collision_logs:?}"
        );
        assert!(
            highest_velocity > 0.5,
            "nuts.apply_impulse must change the velocity, highest was {highest_velocity}"
        );
        assert!(
            lowest_y > 0.45,
            "the cube must never sink through the floor, lowest y was {lowest_y}"
        );
        assert!(
            (position(&scene, floor).1 + 0.05).abs() < 1.0e-6,
            "a static floor must ignore impulses, y was {}",
            position(&scene, floor).1
        );

        fs::remove_file(path).ok();
        fs::remove_file(floor_path).ok();
    }

    #[test]
    fn lua_mesh_api_round_trips() {
        let path = temp_script(
            "mesh_api",
            r#"
            function on_update(id, dt)
                local model = nuts.spawn_model(
                    "Lua Model", "assets/models/spaceship.obj", 0.0, 1.0, 0.0
                )
                nuts.log("spawned=" .. tostring(model) .. " mesh=" .. tostring(nuts.get_mesh(model)))
                nuts.set_mesh(model, "assets/models/crystal_gem.obj")
                nuts.log("changed=" .. tostring(nuts.get_mesh(model)))
                nuts.set_mesh(model, "")
                nuts.log("cleared=" .. tostring(nuts.get_mesh(model)))
            end
            "#,
        );
        let (mut scene, _hero) = scene_with_script(&path);
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();
        let mut logs = runtime.start(&mut scene, &input);
        logs.extend(runtime.update(&mut scene, &input, 1.0 / 60.0));

        assert!(
            logs.iter()
                .any(|log| log.message.starts_with("[Lua] spawned=")
                    && log.message.ends_with(" mesh=assets/models/spaceship.obj")),
            "logs were {logs:?}"
        );
        assert!(logs
            .iter()
            .any(|log| log.message == "[Lua] changed=assets/models/crystal_gem.obj"));
        assert!(logs.iter().any(|log| log.message == "[Lua] cleared=nil"));

        let model = scene.find_by_name("Lua Model").expect("spawned model");
        let entity = scene.find_by_id(model).expect("model entity");
        let mesh = scene
            .world()
            .get::<&MeshRenderer>(entity)
            .expect("model mesh");
        assert_eq!(mesh.mesh_path, None, "set_mesh(id, '') clears the path");
        let transform = scene
            .world()
            .get::<&Transform>(entity)
            .expect("model transform");
        assert_eq!(transform.position, glam::Vec3::new(0.0, 1.0, 0.0));

        fs::remove_file(path).ok();
    }

    #[test]
    fn lua_gameobject_find_tags_layers_and_collision_other_work() {
        let path = temp_script(
            "gameobject_find",
            r#"
            function on_start(id)
                local target = GameObject.Find("Target")
                local body = target:GetComponent("Rigidbody")
                nuts.log("target=" .. target.name .. ":" .. target.tag .. ":" .. target.layer)
                nuts.log("mass=" .. tostring(body.mass))
                nuts.log("compare=" .. tostring(target:CompareTag("Player")))
                nuts.log("layer=" .. tostring(target:IsLayer("Enemy")))
                local found = GameObject.FindWithTag("Player")
                nuts.log("found=" .. found.name)
                nuts.log("flat=" .. tostring(nuts.compare_tag(found.id, "Player")))
                nuts.log("missing=" .. tostring(GameObject.Find("Missing")))
            end

            function on_collision_enter(self_id, other_id, nx, ny, nz, impulse, other)
                nuts.log("collided=" .. other.name .. ":" .. other.tag .. ":" .. other.layer)
            end
            "#,
        );
        let (mut scene, hero) = scene_with_script(&path);
        let target = scene.create_entity(
            "Target",
            Transform::from_translation(glam::Vec3::new(2.0, 0.0, 0.0)),
        );
        let mut body = RigidBody::dynamic();
        body.mass = 3.0;
        scene.insert_component(target, body);
        scene.set_tag(target, "Player");
        scene.set_layer(target, "Enemy");

        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();
        let mut logs = runtime.start(&mut scene, &input);
        let event = CollisionEvent {
            entity_a: hero,
            entity_b: target,
            normal: glam::Vec3::Y,
            penetration: 0.1,
            is_trigger: false,
            state: CollisionState::Enter,
            relative_velocity: glam::Vec3::ZERO,
            impulse: 0.0,
        };
        logs.extend(runtime.dispatch_collisions(&mut scene, &input, &[event]));

        assert!(
            logs.iter()
                .any(|log| log.message == "[Lua] target=Target:Player:Enemy"),
            "logs were {logs:?}"
        );
        assert!(
            logs.iter().any(|log| log.message == "[Lua] mass=3.0"),
            "logs were {logs:?}"
        );
        assert!(logs.iter().any(|log| log.message == "[Lua] compare=true"));
        assert!(logs.iter().any(|log| log.message == "[Lua] layer=true"));
        assert!(logs.iter().any(|log| log.message == "[Lua] found=Target"));
        assert!(logs.iter().any(|log| log.message == "[Lua] flat=true"));
        assert!(logs.iter().any(|log| log.message == "[Lua] missing=nil"));
        assert!(
            logs.iter()
                .any(|log| log.message == "[Lua] collided=Target:Player:Enemy"),
            "logs were {logs:?}"
        );

        fs::remove_file(path).ok();
    }

    #[test]
    fn public_variable_overrides_are_applied_before_callbacks() {
        let path = temp_script(
            "public_variables",
            r#"
            public = {
                speed = 1.0,
                count = 2,
                label = "default",
                enabled = false,
                target = { type = "GameObject" },
                body = { type = "Rigidbody" },
            }

            function on_start(id)
                nuts.log("public=" .. public.speed .. "|" .. public.count .. "|" .. public.label .. "|" .. tostring(public.enabled))
                nuts.log("target=" .. public.target.name .. ":" .. public.target.tag)
                nuts.log("mass=" .. tostring(public.body.mass))
            end
            "#,
        );
        let (mut scene, hero) = scene_with_script(&path);
        let target = scene.create_entity(
            "Target",
            Transform::from_translation(glam::Vec3::new(2.0, 0.0, 0.0)),
        );
        let mut body = RigidBody::dynamic();
        body.mass = 3.0;
        scene.insert_component(target, body);
        scene.set_tag(target, "Player");
        let mut scripts = scene.scripts_of(hero);
        scripts[0]
            .variables
            .insert("speed".to_owned(), LuaScriptValue::Number(4.5));
        scripts[0]
            .variables
            .insert("count".to_owned(), LuaScriptValue::Integer(7));
        scripts[0].variables.insert(
            "label".to_owned(),
            LuaScriptValue::String("override".to_owned()),
        );
        scripts[0]
            .variables
            .insert("enabled".to_owned(), LuaScriptValue::Bool(true));
        scripts[0].variables.insert(
            "target".to_owned(),
            LuaScriptValue::GameObject(Some(target)),
        );
        scripts[0].variables.insert(
            "body".to_owned(),
            LuaScriptValue::Component {
                entity: Some(target),
                component: "Rigidbody".to_owned(),
            },
        );
        scene.set_entity_scripts(hero, scripts);

        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();
        let logs = runtime.start(&mut scene, &input);
        assert!(
            logs.iter()
                .any(|log| log.message == "[Lua] public=4.5|7|override|true"),
            "logs were {logs:?}"
        );
        assert!(logs
            .iter()
            .any(|log| log.message == "[Lua] target=Target:Player"));
        assert!(logs.iter().any(|log| log.message == "[Lua] mass=3.0"));

        fs::remove_file(path).ok();
    }

    #[test]
    fn lua_look_at_faces_a_transform_variable() {
        let path = temp_script(
            "look_at",
            r#"
            function on_start(id)
                local target = GameObject.Find("Target")
                self.gameobject.transform:LookAt(target.transform)
                local _, ry, _ = nuts.get_rotation(id)
                nuts.log("look_y=" .. string.format("%.1f", ry))

                nuts.set_rotation(id, 0, 0, 0)
                self:LookAt(target)
                _, ry, _ = nuts.get_rotation(id)
                nuts.log("self_look_y=" .. string.format("%.1f", ry))

                nuts.set_rotation(id, 0, 0, 0)
                nuts.look_at(id, target)
                _, ry, _ = nuts.get_rotation(id)
                nuts.log("flat_look_y=" .. string.format("%.1f", ry))
            end
            "#,
        );
        let (mut scene, _hero) = scene_with_script(&path);
        scene.create_entity(
            "Target",
            Transform::from_translation(glam::Vec3::new(10.0, 0.5, 0.0)),
        );
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();
        let logs = runtime.start(&mut scene, &input);
        for expected in ["look_y=-90.0", "self_look_y=-90.0", "flat_look_y=-90.0"] {
            assert!(
                logs.iter()
                    .any(|log| log.message == format!("[Lua] {expected}")),
                "logs were {logs:?}"
            );
        }

        fs::remove_file(path).ok();
    }

    #[test]
    fn lua_switches_main_camera_by_id_name_and_component_proxy() {
        let path = temp_script(
            "main_camera",
            r#"
            function on_start(id)
                local alt = nuts.find_entity("Alt Camera")
                local main = nuts.find_entity("Main Camera")
                local first = nuts.get_main_camera_name()
                local switched = nuts.set_main_camera("Alt Camera")
                local current = nuts.get_main_camera()
                local camera = nuts.get_gameobject(alt):GetComponent("Camera")
                nuts.log("camera " .. tostring(first) .. " " .. tostring(switched) .. " " ..
                    tostring(current == alt) .. " " .. tostring(nuts.get_main_camera_name()) ..
                    " " .. tostring(camera:GetIsMain()))
                camera:SetIsMain(false)
                nuts.log("cleared=" .. tostring(camera:GetIsMain()))
                camera:SetMainCamera()
                nuts.log("restored=" .. tostring(camera:GetIsMain()))
                nuts.log("back=" .. tostring(nuts.set_main_camera(main)) .. " " ..
                    tostring(nuts.get_main_camera_name()))
            end
            "#,
        );
        let (mut scene, _hero) = scene_with_script(&path);
        let alternative = scene.create_entity(
            "Alt Camera",
            Transform::looking_at(Vec3::new(8.0, 3.0, 8.0), Vec3::ZERO),
        );
        scene.insert_component(alternative, CameraComponent::default());
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();
        let logs = runtime.start(&mut scene, &input);
        for expected in [
            "camera Main Camera true true Alt Camera true",
            "cleared=false",
            "restored=true",
            "back=true Main Camera",
        ] {
            assert!(
                logs.iter()
                    .any(|log| log.message == format!("[Lua] {expected}")),
                "logs were {logs:?}"
            );
        }
        let main = scene.find_by_name("Main Camera").expect("main camera");
        assert_eq!(scene.main_camera_id(), Some(main));
        assert!(scene.camera_is_main(main));
        assert!(!scene.camera_is_main(alternative));

        fs::remove_file(path).ok();
    }

    #[test]
    fn lua_can_enable_and_disable_gameobjects() {
        let path = temp_script(
            "set_enabled",
            r#"
            function on_start(id)
                local target = GameObject.Find("Target")
                target:SetEnabled(false, false)
                nuts.log("off=" .. tostring(target.activeSelf) .. "," .. tostring(target.activeInHierarchy) .. "," .. tostring(nuts.is_enabled(target.id)) .. "," .. tostring(nuts.is_active(target.id)))
                target:SetActive(true, true)
                nuts.log("on=" .. tostring(target.activeInHierarchy))
            end
            "#,
        );
        let (mut scene, _hero) = scene_with_script(&path);
        let target = scene.create_entity("Target", Transform::default());
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();
        let logs = runtime.start(&mut scene, &input);
        assert!(
            logs.iter()
                .any(|log| log.message == "[Lua] off=false,false,false,false"),
            "logs were {logs:?}"
        );
        assert!(logs.iter().any(|log| log.message == "[Lua] on=true"));
        assert!(scene.is_entity_active(target));

        fs::remove_file(path).ok();
    }

    #[test]
    fn lua_quality_settings_mutate_individual_environment_fields() {
        let path = temp_script(
            "quality_settings",
            r#"
            function on_start(id)
                QualitySettings.shadowDistance = 32.5
                QualitySettings.shadowResolution = 1024
                QualitySettings.maxActiveLights = 5
                QualitySettings.renderScale = 0.75
                QualitySettings.shadowFilter = "SoftPcf"
                QualitySettings.tonemapping = "Reinhard"
                QualitySettings.exposure = 1.4
                QualitySettings.fogEnabled = true
                QualitySettings.iblReflections = false
                nuts.set_detail_distance_multiplier(1.3)
                QualitySettings:ApplyPreset("Low")
                QualitySettings.shadowDistance = 42.0
            end
            "#,
        );
        let (mut scene, _hero) = scene_with_script(&path);
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();
        let _ = runtime.start(&mut scene, &input);
        let environment = scene.environment;
        assert_eq!(environment.shadow_distance, 42.0);
        assert_eq!(environment.shadow_resolution, 512);
        assert_eq!(environment.shadow_filter, ShadowFilterMode::Hard);
        assert_eq!(environment.max_active_lights, 2);
        assert_eq!(environment.render_scale, 0.75);
        assert_eq!(environment.tonemapping, TonemappingMode::AcesFilmic);
        assert!(environment.fog_enabled);
        assert!(!environment.ibl_reflections_enabled);

        fs::remove_file(path).ok();
    }

    #[test]
    fn lua_quality_settings_reads_and_flat_functions_work() {
        let path = temp_script(
            "quality_read",
            r#"
            function on_start(id)
                nuts.set_shadow_distance(31.0)
                nuts.set_shadow_resolution(2048)
                nuts.set_shadow_filter("MediumPoisson")
                nuts.set_max_active_lights(7)
                nuts.set_max_light_distance(88.0)
                nuts.set_render_scale(0.8)
                nuts.set_ibl_reflections(true, 1.25)
                nuts.set_tonemapping("None")
                nuts.set_color_grading(1.2, 1.1, 0.9)
                nuts.log(string.format(
                    "q %.1f %d %s %d %.1f %.2f %.2f %s",
                    nuts.get_shadow_distance(),
                    QualitySettings.shadowResolution,
                    QualitySettings.shadowFilter,
                    nuts.get_max_active_lights(),
                    nuts.get_max_light_distance(),
                    nuts.get_render_scale(),
                    QualitySettings.reflectionIntensity,
                    QualitySettings.tonemapping
                ))
            end
            "#,
        );
        let (mut scene, _hero) = scene_with_script(&path);
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();
        let logs = runtime.start(&mut scene, &input);
        assert!(logs.iter().any(|log| log
            .message
            .contains("q 31.0 2048 MediumPoisson 7 88.0 0.80 1.25 None")));
        assert_eq!(scene.environment.tonemapping, TonemappingMode::None);
        assert_eq!(scene.environment.saturation, 0.9);

        fs::remove_file(path).ok();
    }

    #[test]
    fn lua_play_animation_controls_character_takes_and_resumes_walk() {
        let skeleton = {
            let mut skeleton = nuts_core::Skeleton {
                bones: vec![
                    nuts_core::Bone {
                        name: "Root".to_owned(),
                        parent_index: None,
                        local_bind_transform: Transform::default(),
                        inverse_bind_matrix: glam::Mat4::IDENTITY,
                    },
                    nuts_core::Bone {
                        name: "Child".to_owned(),
                        parent_index: Some(0),
                        local_bind_transform: Transform::from_translation(Vec3::X),
                        inverse_bind_matrix: glam::Mat4::IDENTITY,
                    },
                ],
            };
            skeleton.recompute_inverse_bind_matrices();
            skeleton
        };
        let mut walk = nuts_core::AnimationClip {
            name: "Walk".to_owned(),
            duration: 1.0,
            looping: true,
            ..nuts_core::AnimationClip::default()
        };
        walk.insert_or_update_key(1, "Child", 0.0, Transform::from_translation(Vec3::X));
        walk.insert_or_update_key(
            1,
            "Child",
            1.0,
            Transform::from_translation(Vec3::new(3.0, 0.0, 0.0)),
        );
        let mut attack = nuts_core::AnimationClip {
            name: "Attack".to_owned(),
            duration: 0.5,
            looping: false,
            ..nuts_core::AnimationClip::default()
        };
        attack.insert_or_update_key(1, "Child", 0.0, Transform::from_translation(Vec3::ZERO));
        attack.insert_or_update_key(
            1,
            "Child",
            0.5,
            Transform::from_translation(Vec3::new(5.0, 0.0, 0.0)),
        );
        let asset = CharacterAsset {
            name: "Lua Animation Test".to_owned(),
            source_fbx_path: None,
            material_path: None,
            skeleton,
            mesh: nuts_core::SkinnedMeshData::default(),
            animations: vec![walk, attack],
        };
        let character_path = std::env::temp_dir().join(format!(
            "nuts_lua_character_{}_{}.nutchar",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock after epoch")
                .as_nanos()
        ));
        asset
            .save_to_file(&character_path)
            .expect("save character asset");

        let script = temp_script(
            "character_animation",
            r#"
            function on_start(id)
                nuts.log("start=" .. tostring(nuts.get_current_animation(id)))
                local names = nuts.get_animation_names(id)
                nuts.log("names=" .. #names .. ":" .. names[1] .. "," .. names[2])
                nuts.play_animation(id, "Walk", 0.2, true)
                local index = nuts.playanimation(id, "Attack", 0.15)
                nuts.log("index=" .. tostring(index) .. ",current=" .. tostring(nuts.get_current_animation(id)))
            end
            "#,
        );
        let (mut scene, hero) = scene_with_script(&script);
        scene.insert_component(
            hero,
            CharacterComponent {
                character_path: character_path.to_string_lossy().into_owned(),
                ..CharacterComponent::default()
            },
        );
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();
        let logs = runtime.start(&mut scene, &input);
        assert!(
            logs.iter().any(|log| log.message == "[Lua] start=Walk"),
            "logs were {logs:?}"
        );
        assert!(logs
            .iter()
            .any(|log| log.message == "[Lua] names=2:Walk,Attack"));
        assert!(
            logs.iter()
                .any(|log| log.message == "[Lua] index=1,current=Attack"),
            "logs were {logs:?}"
        );

        let component = {
            let entity = scene.find_by_id(hero).expect("hero exists");
            scene
                .world()
                .get::<&CharacterComponent>(entity)
                .map(|component| (*component).clone())
                .expect("character component")
        };
        assert_eq!(component.active_animation_index, 1);
        assert!((component.fade_duration - 0.15).abs() < 1.0e-5);
        assert_eq!(component.resume_animation_index, Some(0));

        scene.step_characters(0.6);
        let component = {
            let entity = scene.find_by_id(hero).expect("hero exists");
            scene
                .world()
                .get::<&CharacterComponent>(entity)
                .map(|component| (*component).clone())
                .expect("character component")
        };
        assert_eq!(component.active_animation_index, 0);
        assert!(component.animation_finished);

        fs::remove_file(script).ok();
        fs::remove_file(character_path).ok();
        nuts_core::clear_character_cache();
    }

    #[test]
    fn lua_quality_settings_persist_and_reload_user_settings() {
        let settings_path = std::env::temp_dir().join(format!(
            "nuts_lua_graphics_{}_{}.ron",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock after epoch")
                .as_nanos()
        ));
        let settings_path = settings_path.to_string_lossy().replace('\\', "/");
        let path = temp_script(
            "quality_persist",
            &format!(
                r#"
                function on_start(id)
                    QualitySettings.shadowDistance = 61.0
                    QualitySettings.shadowResolution = 1024
                    QualitySettings.contrast = 1.4
                    QualitySettings:SaveUserSettings("{settings_path}")

                    QualitySettings.shadowDistance = 14.0
                    QualitySettings.shadowResolution = 512
                    QualitySettings.contrast = 0.7
                    QualitySettings:LoadUserSettings("{settings_path}")

                    nuts.log(string.format(
                        "persist %.1f %d %.2f",
                        QualitySettings.shadowDistance,
                        QualitySettings.shadowResolution,
                        QualitySettings.contrast
                    ))
                end
                "#
            ),
        );
        let (mut scene, _hero) = scene_with_script(&path);
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();
        let logs = runtime.start(&mut scene, &input);
        assert!(logs
            .iter()
            .any(|log| log.message == "[Lua] persist 61.0 1024 1.40"));
        assert_eq!(scene.environment.shadow_distance, 61.0);
        assert_eq!(scene.environment.shadow_resolution, 1024);
        assert_eq!(scene.environment.contrast, 1.4);

        fs::remove_file(path).ok();
        fs::remove_file(settings_path).ok();
    }

    #[test]
    fn lua_physics_queries_hit_colliders_and_terrain() {
        let path = temp_script(
            "physics_queries",
            r#"
            function on_start(id)
                local hit = Physics.Raycast(0, 5, 0, 0, -1, 0, 20, id)
                if hit then
                    nuts.log(string.format("hit=%s,%s,%.2f,%.2f", tostring(hit.hit), hit.name, hit.distance, hit.normal.y))
                else
                    nuts.log("hit=nil")
                end
                local hits = Physics.RaycastAll(0, 5, 0, 0, -1, 0, 20, id)
                nuts.log("all=" .. tostring(#hits))
                local table_hit = Physics.Raycast({x = 0, y = 5, z = 0}, {x = 0, y = -1, z = 0}, 20, id)
                nuts.log("table=" .. tostring(table_hit and table_hit.name))
                local overlap = Physics.OverlapSphere(0, 1, 0, 1.5)
                nuts.log("overlap=" .. tostring(#overlap))
                nuts.log("check=" .. tostring(Physics.CheckSphere(0, 1, 0, 0.6)))
                local terrain_hit = Physics.Raycast(10, 5, 0, 0, -1, 0, 20, id)
                nuts.log("terrain=" .. tostring(terrain_hit and terrain_hit.is_terrain))
                local terrain_table = Terrain.raycast({x = 10, y = 5, z = 0}, {x = 0, y = -1, z = 0}, 20)
                nuts.log("terrain2=" .. tostring(terrain_table and terrain_table.is_terrain))
                local gx, gy, gz = Physics.GetGravity()
                nuts.log(string.format("gravity=%.2f,%.2f,%.2f", gx, gy, gz))
                Physics.SetGravity(0, -4.5, 0)
            end
            "#,
        );
        let (mut scene, _hero) = scene_with_script(&path);
        let target = scene.create_entity(
            "Target",
            Transform::from_translation(Vec3::new(0.0, 1.0, 0.0)),
        );
        scene.insert_component(target, Collider::box_collider(Vec3::splat(0.5)));
        scene.create_terrain(
            "Runtime Terrain",
            Transform::from_translation(Vec3::new(10.0, 0.0, 0.0)),
        );
        scene.update_world_transforms();
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();
        let logs = runtime.start(&mut scene, &input);
        let messages: Vec<&str> = logs.iter().map(|log| log.message.as_str()).collect();
        assert!(
            messages
                .iter()
                .any(|message| message.starts_with("[Lua] hit=true,Target,3.50,1.00")),
            "logs were {messages:?}"
        );
        assert!(messages.contains(&"[Lua] all=2"));
        assert!(messages.contains(&"[Lua] table=Target"));
        assert!(messages.contains(&"[Lua] overlap=3"));
        assert!(messages.contains(&"[Lua] check=true"));
        assert!(messages.contains(&"[Lua] terrain=true"));
        assert!(messages.contains(&"[Lua] terrain2=true"));
        assert!(messages.contains(&"[Lua] gravity=0.00,-9.81,0.00"));
        assert_eq!(scene.environment.gravity, [0.0, -4.5, 0.0]);
        fs::remove_file(path).ok();
    }

    #[test]
    fn lua_transform_basis_parenting_vector_and_mathf_work() {
        let path = temp_script(
            "transform_basis",
            r#"
            function on_start(id)
                nuts.set_rotation(id, 0, 90, 0)
                local fx, fy, fz = nuts.get_forward(id)
                local rx, ry, rz = nuts.get_right(id)
                local ux, uy, uz = nuts.get_up(id)
                nuts.log(string.format("forward=%.2f,%.2f,%.2f", fx, fy, fz))
                nuts.log(string.format("right=%.2f,%.2f,%.2f", rx, ry, rz))
                nuts.log(string.format("up=%.2f,%.2f,%.2f", ux, uy, uz))
                local child = nuts.spawn_empty("Child")
                nuts.set_local_position(child, 0, 1, 0)
                nuts.set_parent(child, id, true)
                nuts.set_position(id, 10, 0, 0)
                local cx, cy, cz = nuts.transform_point(child, 0, 0, 0)
                local parent = nuts.get_parent(child)
                local children = nuts.get_children(id)
                nuts.log(string.format("child=%.1f,%.1f,%.1f parent=%s count=%d", cx, cy, cz, tostring(parent == id), #children))
                local lerp = Vector3.Lerp(Vector3.new(0, 0, 0), Vector3.new(10, 0, 0), 0.25)
                local moved = Mathf.MoveTowards(0, 10, 3)
                local distance = Vector3.Distance(Vector3.zero, Vector3.forward)
                nuts.log(string.format("math=%.1f,%.1f,%.1f", lerp.x, moved, distance))
                local lx, ly, lz = nuts.get_local_position(child)
                nuts.log(string.format("local=%.1f,%.1f,%.1f", lx, ly, lz))
            end
            "#,
        );
        let (mut scene, _hero) = scene_with_script(&path);
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();
        let logs = runtime.start(&mut scene, &input);
        let messages: Vec<&str> = logs.iter().map(|log| log.message.as_str()).collect();
        assert!(messages
            .iter()
            .any(|message| message.starts_with("[Lua] forward=-1.00,0.00")));
        assert!(messages
            .iter()
            .any(|message| message.starts_with("[Lua] right=0.00,0.00,-1.00")));
        assert!(messages.contains(&"[Lua] up=0.00,1.00,0.00"));
        assert!(messages.contains(&"[Lua] child=10.0,0.5,0.0 parent=true count=1"));
        assert!(messages.contains(&"[Lua] math=2.5,3.0,1.0"));
        assert!(messages.contains(&"[Lua] local=0.0,0.5,0.0"));
        fs::remove_file(path).ok();
    }

    #[test]
    fn lua_cross_script_access_and_events_bus_work() {
        let path_a = temp_script(
            "cross_script_a",
            r#"
            function on_start(id)
                local target = nuts.find_entity("Target")
                local env = nuts.get_script(target)
                nuts.log("env=" .. tostring(env ~= nil))
                if env then env.set_score(42) end
                local result = nuts.call_script(target, "take_damage", 25)
                nuts.log("call=" .. tostring(result))
                local listener = Events.on("score_added", function(value)
                    nuts.log("event=" .. tostring(value))
                end)
                Events.emit("score_added", 50)
                Events.off("score_added", listener)
                Events.emit("score_added", 99)
            end
            "#,
        );
        let path_b = temp_script(
            "cross_script_b",
            r#"
            function set_score(value)
                nuts.log("score=" .. tostring(value))
            end
            function take_damage(target_id, amount)
                nuts.log("damage=" .. tostring(target_id) .. "," .. tostring(amount))
                return "ok"
            end
            "#,
        );
        let (mut scene, _hero) = scene_with_script(&path_a);
        let target = scene.create_entity("Target", Transform::default());
        scene.insert_component(
            target,
            LuaScript {
                script_path: path_b.to_string_lossy().into_owned(),
                enabled: true,
                ..Default::default()
            },
        );
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();
        let logs = runtime.start(&mut scene, &input);
        let messages: Vec<&str> = logs.iter().map(|log| log.message.as_str()).collect();
        assert!(messages.contains(&"[Lua] env=true"));
        assert!(messages.contains(&"[Lua] score=42"));
        assert!(messages
            .iter()
            .any(|message| message.starts_with("[Lua] damage=") && message.ends_with(",25")));
        assert!(messages.contains(&"[Lua] call=ok"));
        assert!(messages.contains(&"[Lua] event=50"));
        assert!(!messages.contains(&"[Lua] event=99"));
        fs::remove_file(path_a).ok();
        fs::remove_file(path_b).ok();
    }

    #[test]
    fn lua_time_scale_timer_and_tween_work() {
        let path = temp_script(
            "time_tween",
            r#"
            function on_start(id)
                Time.timeScale = 0.5
                nuts.after(0.1, function() nuts.log("timer") end)
                Tween.position(id, 10, 0, 0, 1.0, "Linear", function() nuts.log("tween_done") end)
            end
            function on_update(id, dt)
                nuts.log(string.format("dt=%.2f,time=%.2f", Time.deltaTime, Time.time))
            end
            "#,
        );
        let (mut scene, hero) = scene_with_script(&path);
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();
        let _ = runtime.start(&mut scene, &input);
        let logs = runtime.update(&mut scene, &input, 2.0);
        let messages: Vec<&str> = logs.iter().map(|log| log.message.as_str()).collect();
        assert!(messages.contains(&"[Lua] dt=1.00,time=1.00"));
        assert!(messages.contains(&"[Lua] timer"));
        assert!(messages.contains(&"[Lua] tween_done"));
        assert_eq!(runtime.time_scale(), 0.5);
        assert!((runtime.time() - 1.0).abs() < 1.0e-5);
        assert!((runtime.unscaled_time() - 2.0).abs() < 1.0e-5);
        let (x, y, z) = position(&scene, hero);
        assert!((x - 10.0).abs() < 1.0e-5, "x was {x}");
        assert!(y.abs() < 1.0e-5 && z.abs() < 1.0e-5);
        fs::remove_file(path).ok();
    }

    #[test]
    fn lua_storage_persists_and_runtime_terrain_carves() {
        let path = temp_script(
            "storage_terrain",
            r#"
            function on_start(id)
                Storage.set("high_score", 9000)
                Storage.save()
                Storage.delete("high_score")
                local loaded = Storage.load()
                local score = Storage.get("high_score", 0)
                nuts.log("storage=" .. tostring(loaded) .. "," .. tostring(score))
                Terrain.carve_sphere(0, 0, 0, 3.0)
            end
            "#,
        );
        let storage_path = path
            .parent()
            .expect("temp script directory")
            .join("user_save_data.ron");
        let (mut scene, _hero) = scene_with_script(&path);
        let terrain = scene.create_terrain("Runtime Terrain", Transform::default());
        scene.update_world_transforms();
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();
        runtime.set_storage_path(&storage_path);
        let logs = runtime.start(&mut scene, &input);
        assert!(logs
            .iter()
            .any(|log| log.message.starts_with("[Lua] storage=true,9000")));
        let entity = scene.find_by_id(terrain).expect("terrain entity");
        let terrain = scene
            .world()
            .get::<&nuts_core::TerrainComponent>(entity)
            .expect("terrain component");
        assert!(
            terrain.signed_distance(Vec3::ZERO) > 0.0,
            "carve must turn the center to air"
        );
        assert!(storage_path.is_file());
        fs::remove_file(path).ok();
        fs::remove_file(storage_path).ok();
    }

    #[test]
    fn lua_lifecycle_enable_destroy_and_late_update_work() {
        let path_a = temp_script(
            "lifecycle_a",
            r#"
            function on_start(id)
                local target = nuts.find_entity("Target")
                nuts.set_enabled(target, false)
                nuts.set_enabled(target, true)
                nuts.destroy(target)
            end
            function on_late_update(id, dt)
                nuts.log(string.format("late=%.1f", dt))
            end
            "#,
        );
        let path_b = temp_script(
            "lifecycle_b",
            r#"
            function on_disable(id) nuts.log("disable") end
            function on_enable(id) nuts.log("enable") end
            function on_destroy(id) nuts.log("destroy") end
            "#,
        );
        let (mut scene, _hero) = scene_with_script(&path_a);
        let target = scene.create_entity("Target", Transform::default());
        scene.insert_component(
            target,
            LuaScript {
                script_path: path_b.to_string_lossy().into_owned(),
                enabled: true,
                ..Default::default()
            },
        );
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();
        let mut logs = runtime.start(&mut scene, &input);
        logs.extend(runtime.late_update(&mut scene, &input, 0.5));
        let messages: Vec<&str> = logs.iter().map(|log| log.message.as_str()).collect();
        assert!(messages.contains(&"[Lua] disable"));
        assert!(messages.contains(&"[Lua] enable"));
        assert!(messages.contains(&"[Lua] destroy"));
        assert!(messages.contains(&"[Lua] late=0.5"));
        assert!(scene.find_by_name("Target").is_none());
        fs::remove_file(path_a).ok();
        fs::remove_file(path_b).ok();
    }

    #[test]
    fn lua_camera_cursor_and_debug_apis_work() {
        let path = temp_script(
            "camera_cursor_debug",
            r#"
            function on_start(id)
                local camera = nuts.get_main_camera_id()
                Camera.set_fov(camera, 45)
                local camera_component = nuts.get_gameobject(camera):GetComponent("Camera")
                local global_component = nuts.GetComponent(camera, "Camera")
                nuts.log("global_component=" .. tostring(global_component ~= nil))
                local target = nuts.get_gameobject(id)
                nuts.log("lookat=" .. tostring(camera_component.lookat(target.transform)))
                local px, py, pz = nuts.get_position(id)
                nuts.log("nuts_lookat=" .. tostring(nuts.look_at(camera, { x = px, y = py, z = pz })))
                local fov = Camera.get_fov(camera)
                local ray = Camera.screen_to_ray(640, 360)
                local sx, sy, front = Camera.world_to_screen(0, 0, 0)
                Cursor.set_locked(true)
                Cursor.set_visible(false)
                Debug.draw_line(0, 0, 0, 1, 1, 1, 1, 0, 0, 2.0)
                nuts.log(string.format("camera=%.1f,%s,%s,%.1f,%.1f", fov, tostring(ray.origin ~= nil), tostring(front), sx, sy))
                nuts.log("scene=" .. Scene.get_name())
                Scene.load("assets/scenes/next.nutscene")
            end
            "#,
        );
        let (mut scene, hero) = scene_with_script(&path);
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();
        let logs = runtime.start(&mut scene, &input);
        assert!(logs.iter().any(|log| log.message == "[Lua] lookat=true"));
        assert!(logs
            .iter()
            .any(|log| log.message == "[Lua] global_component=true"));
        assert!(logs
            .iter()
            .any(|log| log.message == "[Lua] nuts_lookat=true"));
        let camera = scene.resolve_main_camera();
        let target_position = scene.world_position(hero).expect("hero position");
        let to_target = (target_position - camera.position).normalize();
        assert!(
            camera.forward().dot(to_target) > 0.999,
            "camera.lookat pointed away from its target: forward={:?} expected={:?}",
            camera.forward(),
            to_target
        );
        assert!(logs
            .iter()
            .any(|log| log.message.starts_with("[Lua] camera=45.0,true,true")));
        assert!(runtime.cursor_locked());
        assert!(!runtime.cursor_visible());
        assert_eq!(runtime.debug_lines().len(), 1);
        assert!(logs
            .iter()
            .any(|log| log.message == "[Lua] scene=Untitled Scene"));
        assert_eq!(
            runtime.take_scene_request(),
            Some(SceneRequest::Load("assets/scenes/next.nutscene".to_owned()))
        );
        let camera_id = scene.main_camera_id().expect("main camera");
        let entity = scene.find_by_id(camera_id).expect("camera entity");
        let camera = scene
            .world()
            .get::<&CameraComponent>(entity)
            .expect("camera component");
        match camera.projection {
            ProjectionMode::Perspective { fov_y, .. } => {
                assert!((fov_y.to_degrees() - 45.0).abs() < 1.0e-4);
            }
            ProjectionMode::Orthographic { .. } => panic!("camera should be perspective"),
        }
        let camera_transform = scene
            .world()
            .get::<&Transform>(entity)
            .map(|transform| *transform)
            .expect("camera transform");
        let target = scene.world_position(hero).expect("hero position");
        let expected = (target - camera_transform.position).normalize_or_zero();
        assert!(
            camera_transform.forward().dot(expected) > 0.99,
            "camera did not look at the target transform"
        );
        fs::remove_file(path).ok();
    }

    #[test]
    fn lua_camera_yaw_pitch_uses_independent_yxz_composition() {
        let path = temp_script(
            "camera_yaw_pitch",
            r#"
            function on_start(_id)
                local camera = nuts.get_main_camera_id()
                Camera.set_yaw_pitch(camera, 37, 20)
                local yaw, pitch = Camera.get_yaw_pitch(camera)
                local fx, fy, fz = nuts.get_forward(camera)
                local yr = math.rad(37)
                local pr = math.rad(20)
                local ex = -math.sin(yr) * math.cos(pr)
                local ey = math.sin(pr)
                local ez = -math.cos(yr) * math.cos(pr)
                local dot = fx * ex + fy * ey + fz * ez
                nuts.log(string.format("yawpitch=%.3f,%.3f,dot=%.4f", yaw, pitch, dot))

                local transform = nuts.get_gameobject(camera).transform
                transform:SetYawPitch(10, 5)
                local proxy_yaw, proxy_pitch = transform:GetYawPitch()
                nuts.log(string.format("proxy_yawpitch=%.3f,%.3f", proxy_yaw, proxy_pitch))
            end
            "#,
        );
        let (mut scene, _hero) = scene_with_script(&path);
        let input = InputState::new();
        let mut runtime = ScriptRuntime::new();
        let logs = runtime.start(&mut scene, &input);
        assert!(logs
            .iter()
            .any(|log| log.message == "[Lua] yawpitch=37.000,20.000,dot=1.0000"));
        assert!(logs
            .iter()
            .any(|log| log.message == "[Lua] proxy_yawpitch=10.000,5.000"));
        fs::remove_file(path).ok();
    }
    #[test]
    fn sandbox_runs_valid_script_for_five_frames() {
        let path = temp_script(
            "sandbox_valid",
            r#"
            function on_start(id)
                local x, y, z = nuts.get_position(id)
                local v = Vector3.new(1, 2, 3)
                nuts.log("start " .. tostring(x + y + z) .. " " .. tostring(v.x))
            end
            function on_update(id, dt)
                local x, y, z = nuts.get_position(id)
                local v = Vector3.new(1, 2, 3)
                nuts.set_position(id, x + 0.0, y + 0.0, z + 0.0)
            end
            "#,
        );
        let scene = Scene::minimal_scene();
        let report = run_script_sandbox(&scene, &path.to_string_lossy(), None, 5)
            .expect("valid sandbox script");
        assert!(report.contains("Sandbox simulation passed"));
        assert!(report.contains("5 frames"));
        fs::remove_file(path).ok();
    }

    #[test]
    fn agent_write_file_auto_sandbox_uses_real_runtime() {
        let root = std::env::temp_dir().join(format!(
            "nuts-agent-auto-sandbox-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(root.join("assets/scripts")).unwrap();
        let mut session = nuts_core::AgentToolSession::new(
            root.clone(),
            Some(Scene::minimal_scene()),
            None,
            Vec::new(),
            Some(agent_sandbox_runner()),
        );
        let error = session
            .execute(
                "write_file",
                &serde_json::json!({
                    "path": "assets/scripts/buggy.lua",
                    "content": "function on_start(id) end\nfunction on_update(id, dt)\n    nuts.non_existent_api()\nend\n"
                }),
            )
            .expect_err("automatic sandbox must reject the script");
        assert!(
            error.contains("SANDBOX RUNTIME ERROR on frame 1"),
            "{error}"
        );
        assert!(error.contains(":3:"), "{error}");
        assert!(root.join("assets/scripts/buggy.lua").is_file());
        fs::remove_dir_all(root).ok();
    }

    #[test]
    fn agent_sandbox_tool_returns_errors_from_actual_runtime() {
        let valid = temp_script(
            "agent_sandbox_valid",
            r#"
            function on_start(id)
                local x, y, z = nuts.get_position(id)
                local v = Vector3.new(1, 2, 3)
            end
            function on_update(id, dt)
                local x, y, z = nuts.get_position(id)
            end
            "#,
        );
        let buggy = temp_script(
            "agent_sandbox_buggy",
            r#"
            function on_start(id) end
            function on_update(id, dt)
                nuts.non_existent_api()
            end
            "#,
        );
        let runner = agent_sandbox_runner();
        let mut session = nuts_core::AgentToolSession::new(
            PathBuf::from("."),
            Some(Scene::minimal_scene()),
            None,
            Vec::new(),
            Some(runner),
        );
        let report = session
            .execute(
                "test_script_in_sandbox",
                &serde_json::json!({
                    "script_path": valid.to_string_lossy().to_string(),
                    "frames": 5
                }),
            )
            .unwrap();
        assert!(report.contains("Sandbox simulation passed"), "{report}");
        let error = session
            .execute(
                "test_script_in_sandbox",
                &serde_json::json!({
                    "script_path": buggy.to_string_lossy().to_string(),
                    "frames": 5
                }),
            )
            .expect_err("buggy tool sandbox must fail");
        assert!(
            error.contains("SANDBOX RUNTIME ERROR on frame 1"),
            "{error}"
        );
        assert!(error.contains(":4:"), "{error}");
        fs::remove_file(valid).ok();
        fs::remove_file(buggy).ok();
    }

    #[test]
    fn sandbox_reports_runtime_error_with_frame_and_line() {
        let path = temp_script(
            "sandbox_buggy",
            r#"
            function on_start(id) end
            function on_update(id, dt)
                nuts.non_existent_api()
            end
            "#,
        );
        let scene = Scene::minimal_scene();
        let error = run_script_sandbox(&scene, &path.to_string_lossy(), None, 5)
            .expect_err("buggy sandbox script must fail");
        assert!(
            error.contains("SANDBOX RUNTIME ERROR on frame 1"),
            "{error}"
        );
        assert!(error.contains(":4:"), "missing source line in {error}");
        assert!(error.contains("non_existent_api"), "{error}");
        fs::remove_file(path).ok();
    }

    #[test]
    fn lua_animator_api_and_animation_event_callback() {
        let path = temp_script(
            "animator_api",
            r#"
            function on_start(id)
                local anim = nuts.get_animator(id)
                nuts.log("animator=" .. tostring(anim ~= nil))
                anim:SetFloat("speed", 0.75)
                anim:SetBool("grounded", false)
                anim:SetTrigger("jump")
                nuts.animator_set_int(id, "combo", 3)
                nuts.log(string.format(
                    "speed=%.2f grounded=%s trigger=%s combo=%d",
                    nuts.animator_get_float(id, "speed"),
                    tostring(nuts.animator_get_bool(id, "grounded")),
                    tostring(anim:GetParameter("jump")),
                    nuts.animator_get_int(id, "combo")
                ))
            end

            function on_animation_event(id, event_name)
                nuts.log("event:" .. event_name)
            end
            "#,
        );
        let (mut scene, hero) = scene_with_script(&path);
        scene.insert_component(hero, AnimatorComponent::default());

        let mut runtime = ScriptRuntime::new();
        let logs = runtime.start(&mut scene, &InputState::new());
        assert!(logs.iter().any(|log| log.message == "[Lua] animator=true"));
        assert!(logs
            .iter()
            .any(|log| log.message == "[Lua] speed=0.75 grounded=false trigger=true combo=3"));

        let entity = scene.find_by_id(hero).expect("hero exists");
        let animator = scene
            .world()
            .get::<&AnimatorComponent>(entity)
            .map(|value| (*value).clone())
            .expect("animator component");
        assert!((animator.param("speed").unwrap().as_f32() - 0.75).abs() < f32::EPSILON);
        assert!(!animator.param("grounded").unwrap().as_bool());
        assert!(animator.param("jump").unwrap().as_bool());
        assert_eq!(animator.param("combo").unwrap().as_i32(), 3);

        let event_logs =
            runtime.dispatch_animation_events(&mut scene, &[(hero, "footstep".to_owned())]);
        assert!(event_logs
            .iter()
            .any(|log| log.message == "[Lua] event:footstep"));

        fs::remove_file(path).ok();
    }
}
