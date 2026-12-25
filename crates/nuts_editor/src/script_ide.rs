//! Lua Script IDE state, syntax highlighting and AI Agent UI support.

use std::{
    collections::HashMap,
    fs,
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::Receiver,
        Arc,
    },
    time::{Duration, Instant, SystemTime},
};

use egui::{
    text::{LayoutJob, TextFormat, TextWrapping},
    Color32, FontId,
};
use nuts_core::{
    lookup_model_pricing_by_id, AgentEvent, AiModelInfo, AiProvider, AiSettings, ChatCostTracker,
    SceneData,
};

/// One IntelliSense completion entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompletionItem {
    pub label: String,
    pub detail: String,
    pub kind: &'static str,
}

/// Static engine completion catalog. Prefix matching is intentionally simple
/// and deterministic; the editor reuses it for both popup filtering and tests.
pub const LUA_COMPLETIONS: &[(&str, &str)] = &[
    ("nuts.log", "nuts.log(message) -> nil"),
    ("nuts.warn", "nuts.warn(message) -> nil"),
    ("nuts.find_entity", "nuts.find_entity(name) -> id | nil"),
    ("nuts.find_all", "nuts.find_all(tag?) -> { entity_id }"),
    ("nuts.get_name", "nuts.get_name(id) -> string"),
    ("nuts.set_name", "nuts.set_name(id, name)"),
    ("nuts.get_tag", "nuts.get_tag(id) -> string"),
    ("nuts.set_tag", "nuts.set_tag(id, tag)"),
    ("nuts.get_layer", "nuts.get_layer(id) -> string"),
    ("nuts.set_layer", "nuts.set_layer(id, layer)"),
    ("nuts.get_transform", "nuts.get_transform(id) -> Transform"),
    ("nuts.get_position", "nuts.get_position(id) -> x, y, z"),
    ("nuts.set_position", "nuts.set_position(id, x, y, z)"),
    ("nuts.translate", "nuts.translate(id, dx, dy, dz)"),
    ("nuts.get_rotation", "nuts.get_rotation(id) -> x, y, z"),
    ("nuts.set_rotation", "nuts.set_rotation(id, x, y, z)"),
    ("nuts.set_yaw_pitch", "nuts.set_yaw_pitch(id, yaw, pitch)"),
    ("nuts.get_yaw_pitch", "nuts.get_yaw_pitch(id) -> yaw, pitch"),
    ("nuts.look_at", "nuts.look_at(id, target) -> bool"),
    ("nuts.get_forward", "nuts.get_forward(id) -> x, y, z"),
    ("nuts.get_right", "nuts.get_right(id) -> x, y, z"),
    ("nuts.get_up", "nuts.get_up(id) -> x, y, z"),
    (
        "nuts.get_local_position",
        "nuts.get_local_position(id) -> x, y, z",
    ),
    (
        "nuts.set_local_position",
        "nuts.set_local_position(id, x, y, z)",
    ),
    (
        "nuts.get_local_rotation",
        "nuts.get_local_rotation(id) -> x, y, z",
    ),
    (
        "nuts.set_local_rotation",
        "nuts.set_local_rotation(id, x, y, z)",
    ),
    ("nuts.get_scale", "nuts.get_scale(id) -> x, y, z"),
    ("nuts.set_scale", "nuts.set_scale(id, x, y, z)"),
    ("nuts.get_parent", "nuts.get_parent(id) -> id | nil"),
    (
        "nuts.set_parent",
        "nuts.set_parent(id, parent_or_nil, keep_world?)",
    ),
    (
        "nuts.get_children",
        "nuts.get_children(id) -> { entity_id }",
    ),
    ("nuts.find_child", "nuts.find_child(id, name) -> id | nil"),
    (
        "nuts.clone_entity",
        "nuts.clone_entity(id, x?, y?, z?) -> id",
    ),
    ("nuts.destroy", "nuts.destroy(id)"),
    (
        "nuts.set_enabled",
        "nuts.set_enabled(id, enabled, recursive?)",
    ),
    ("nuts.is_enabled", "nuts.is_enabled(id) -> bool"),
    ("nuts.GetComponent", "nuts.GetComponent(id, component_name)"),
    (
        "nuts.get_gameobject",
        "nuts.get_gameobject(id) -> GameObject",
    ),
    ("nuts.get_material", "nuts.get_material(id) -> path | nil"),
    ("nuts.set_material", "nuts.set_material(id, path)"),
    ("nuts.get_mesh", "nuts.get_mesh(id) -> path | nil"),
    ("nuts.set_mesh", "nuts.set_mesh(id, path)"),
    (
        "nuts.play_animation",
        "nuts.play_animation(id, clip, transition?)",
    ),
    ("nuts.stop_animation", "nuts.stop_animation(id)"),
    (
        "nuts.get_animator",
        "nuts.get_animator(id) -> Animator | nil",
    ),
    (
        "nuts.animator_set_float",
        "nuts.animator_set_float(id, name, value)",
    ),
    (
        "nuts.animator_set_int",
        "nuts.animator_set_int(id, name, value)",
    ),
    (
        "nuts.animator_set_bool",
        "nuts.animator_set_bool(id, name, value)",
    ),
    (
        "nuts.animator_set_trigger",
        "nuts.animator_set_trigger(id, name)",
    ),
    (
        "nuts.animator_reset_trigger",
        "nuts.animator_reset_trigger(id, name)",
    ),
    (
        "nuts.animator_get_float",
        "nuts.animator_get_float(id, name) -> number",
    ),
    (
        "nuts.animator_get_bool",
        "nuts.animator_get_bool(id, name) -> bool",
    ),
    (
        "nuts.animator_play",
        "nuts.animator_play(id, state, layer?)",
    ),
    (
        "nuts.animator_cross_fade",
        "nuts.animator_cross_fade(id, state, duration?, layer?)",
    ),
    (
        "nuts.animator_get_current_state",
        "nuts.animator_get_current_state(id, layer?) -> name | nil",
    ),
    (
        "nuts.animator_get_current_state_time",
        "nuts.animator_get_current_state_time(id, layer?) -> seconds",
    ),
    ("Animator.SetFloat", "Animator:SetFloat(name, value)"),
    ("Animator.SetInt", "Animator:SetInt(name, value)"),
    ("Animator.SetBool", "Animator:SetBool(name, value)"),
    ("Animator.SetTrigger", "Animator:SetTrigger(name)"),
    ("Animator.ResetTrigger", "Animator:ResetTrigger(name)"),
    ("Animator.GetFloat", "Animator:GetFloat(name) -> number"),
    ("Animator.GetBool", "Animator:GetBool(name) -> bool"),
    ("Animator.Play", "Animator:Play(state, layer?)"),
    (
        "Animator.CrossFade",
        "Animator:CrossFade(state, duration?, layer?)",
    ),
    (
        "Animator.GetCurrentState",
        "Animator:GetCurrentState(layer?) -> name | nil",
    ),
    ("nuts.is_key_down", "nuts.is_key_down(key) -> bool"),
    ("nuts.is_key_pressed", "nuts.is_key_pressed(key) -> bool"),
    ("nuts.is_key_released", "nuts.is_key_released(key) -> bool"),
    ("nuts.is_mouse_down", "nuts.is_mouse_down(button) -> bool"),
    (
        "nuts.is_mouse_pressed",
        "nuts.is_mouse_pressed(button) -> bool",
    ),
    ("nuts.mouse_delta", "nuts.mouse_delta() -> dx, dy"),
    ("nuts.mouse_wheel", "nuts.mouse_wheel() -> delta"),
    ("nuts.after", "nuts.after(seconds, callback) -> timer_id"),
    ("nuts.every", "nuts.every(seconds, callback) -> timer_id"),
    ("nuts.cancel_timer", "nuts.cancel_timer(timer_id)"),
    (
        "nuts.get_script",
        "nuts.get_script(entity_or_name) -> table | nil",
    ),
    (
        "nuts.call_script",
        "nuts.call_script(entity_or_name, function_name, ...)",
    ),
    (
        "Physics.Raycast",
        "Physics.Raycast(origin, direction, max?, ignore_id?) -> hit | nil",
    ),
    (
        "Physics.RaycastAll",
        "Physics.RaycastAll(origin, direction, max?, ignore_id?) -> { hit }",
    ),
    (
        "Physics.SphereCast",
        "Physics.SphereCast(origin, radius, direction, max?, ignore_id?) -> hit | nil",
    ),
    (
        "Physics.OverlapSphere",
        "Physics.OverlapSphere(x, y, z, radius, tag?) -> { id }",
    ),
    (
        "Physics.CheckSphere",
        "Physics.CheckSphere(x, y, z, radius, ignore_id?) -> bool",
    ),
    ("Physics.SetGravity", "Physics.SetGravity(x, y, z)"),
    ("Physics.GetGravity", "Physics.GetGravity() -> x, y, z"),
    ("Vector3.new", "Vector3.new(x?, y?, z?) -> Vector3"),
    ("Vector3.zero", "Vector3.zero -> Vector3"),
    ("Vector3.one", "Vector3.one -> Vector3"),
    ("Vector3.up", "Vector3.up -> Vector3"),
    ("Vector3.forward", "Vector3.forward -> Vector3"),
    ("Vector3.right", "Vector3.right -> Vector3"),
    ("Vector3.Length", "Vector3:Length() -> number"),
    ("Vector3.Normalized", "Vector3:Normalized() -> Vector3"),
    ("Vector3.Dot", "Vector3.Dot(a, b) -> number"),
    ("Vector3.Cross", "Vector3.Cross(a, b) -> Vector3"),
    ("Vector3.Distance", "Vector3.Distance(a, b) -> number"),
    ("Vector3.Lerp", "Vector3.Lerp(a, b, t) -> Vector3"),
    ("Mathf.Clamp", "Mathf.Clamp(value, min, max) -> number"),
    ("Mathf.Clamp01", "Mathf.Clamp01(value) -> number"),
    ("Mathf.Lerp", "Mathf.Lerp(a, b, t) -> number"),
    (
        "Mathf.InverseLerp",
        "Mathf.InverseLerp(a, b, value) -> number",
    ),
    (
        "Mathf.MoveTowards",
        "Mathf.MoveTowards(current, target, max_delta) -> number",
    ),
    (
        "Mathf.SmoothStep",
        "Mathf.SmoothStep(from, to, t) -> number",
    ),
    ("Mathf.LerpAngle", "Mathf.LerpAngle(a, b, t) -> number"),
    ("Mathf.DeltaAngle", "Mathf.DeltaAngle(a, b) -> number"),
    ("Mathf.Sign", "Mathf.Sign(value) -> number"),
    ("Mathf.RandomRange", "Mathf.RandomRange(min, max) -> number"),
    ("Time.time", "Time.time -> number"),
    ("Time.unscaledTime", "Time.unscaledTime -> number"),
    ("Time.deltaTime", "Time.deltaTime -> number"),
    ("Time.unscaledDeltaTime", "Time.unscaledDeltaTime -> number"),
    ("Time.fixedDeltaTime", "Time.fixedDeltaTime -> number"),
    ("Time.timeScale", "Time.timeScale -> number"),
    ("Time.frameCount", "Time.frameCount -> number"),
    ("Input.GetAxis", "Input.GetAxis(name) -> number"),
    (
        "Input.get_axis",
        "Input.get_axis(negative, positive) -> number",
    ),
    (
        "Input.get_vector",
        "Input.get_vector(neg_x, pos_x, neg_y, pos_y) -> x, y",
    ),
    ("Cursor.set_locked", "Cursor.set_locked(locked)"),
    ("Cursor.set_visible", "Cursor.set_visible(visible)"),
    ("Camera.look_at", "Camera.look_at(id, target) -> bool"),
    (
        "Camera.set_yaw_pitch",
        "Camera.set_yaw_pitch(id, yaw, pitch)",
    ),
    (
        "Camera.get_yaw_pitch",
        "Camera.get_yaw_pitch(id) -> yaw, pitch",
    ),
    (
        "Camera.screen_to_ray",
        "Camera.screen_to_ray(x, y) -> { origin, direction }",
    ),
    (
        "Camera.world_to_screen",
        "Camera.world_to_screen(x, y, z) -> sx, sy, in_front",
    ),
    ("Camera.set_fov", "Camera.set_fov(id, degrees)"),
    ("Camera.get_fov", "Camera.get_fov(id) -> degrees"),
    ("Events.on", "Events.on(name, callback) -> listener_id"),
    ("Events.emit", "Events.emit(name, ...)"),
    ("Events.off", "Events.off(name, listener_id?)"),
    ("Events.clear", "Events.clear()"),
    (
        "Tween.position",
        "Tween.position(id, x, y, z, duration, easing?, done?)",
    ),
    (
        "Tween.local_position",
        "Tween.local_position(id, x, y, z, duration, easing?, done?)",
    ),
    (
        "Tween.rotation",
        "Tween.rotation(id, x, y, z, duration, easing?, done?)",
    ),
    (
        "Tween.scale",
        "Tween.scale(id, x, y, z, duration, easing?, done?)",
    ),
    ("Tween.cancel", "Tween.cancel(entity_or_tween_id)"),
    (
        "QualitySettings.shadowCascadeCount",
        "QualitySettings.shadowCascadeCount = count",
    ),
    (
        "QualitySettings.shadowCascadeSplitLambda",
        "QualitySettings.shadowCascadeSplitLambda",
    ),
    (
        "QualitySettings.shadowCascadeBlend",
        "QualitySettings.shadowCascadeBlend",
    ),
    (
        "QualitySettings.debugVisualizeCascades",
        "QualitySettings.debugVisualizeCascades",
    ),
    (
        "QualitySettings.bloomEnabled",
        "QualitySettings.bloomEnabled",
    ),
    (
        "QualitySettings.bloomThreshold",
        "QualitySettings.bloomThreshold",
    ),
    (
        "QualitySettings.bloomSoftKnee",
        "QualitySettings.bloomSoftKnee",
    ),
    (
        "QualitySettings.bloomIntensity",
        "QualitySettings.bloomIntensity",
    ),
    ("QualitySettings.bloomRadius", "QualitySettings.bloomRadius"),
    (
        "QualitySettings.bloomMipCount",
        "QualitySettings.bloomMipCount",
    ),
    (
        "Water.GetHeightAt",
        "Water:GetHeightAt(world_x, world_z) -> y",
    ),
    ("Water.SetSize", "Water:SetSize(size_x, size_z)"),
    (
        "Water.SetWaveAmplitude",
        "Water:SetWaveAmplitude(amplitude)",
    ),
    (
        "Water.SetWaveFrequency",
        "Water:SetWaveFrequency(frequency)",
    ),
    ("Water.SetWaveSpeed", "Water:SetWaveSpeed(speed)"),
    (
        "Water.SetRippleStrength",
        "Water:SetRippleStrength(strength)",
    ),
    ("Water.SetShallowColor", "Water:SetShallowColor(r, g, b)"),
    ("Water.SetDeepColor", "Water:SetDeepColor(r, g, b)"),
    ("Water.SetFoamColor", "Water:SetFoamColor(r, g, b)"),
    (
        "Water.SetDepthAbsorption",
        "Water:SetDepthAbsorption(value)",
    ),
    ("Water.SetFoamDepth", "Water:SetFoamDepth(value)"),
    (
        "Water.SetRefractionStrength",
        "Water:SetRefractionStrength(value)",
    ),
    (
        "Water.SetReflectionStrength",
        "Water:SetReflectionStrength(value)",
    ),
    ("Water.SetSmoothness", "Water:SetSmoothness(value)"),
    (
        "QualitySettings.ApplyPreset",
        "QualitySettings:ApplyPreset(name)",
    ),
    (
        "QualitySettings.SaveUserSettings",
        "QualitySettings:SaveUserSettings(path?)",
    ),
    (
        "QualitySettings.LoadUserSettings",
        "QualitySettings:LoadUserSettings(path?)",
    ),
    ("Storage.set", "Storage.set(key, value)"),
    ("Storage.get", "Storage.get(key, default?) -> value"),
    ("Storage.has", "Storage.has(key) -> bool"),
    ("Storage.delete", "Storage.delete(key)"),
    ("Storage.save", "Storage.save()"),
    ("Storage.load", "Storage.load()"),
    ("Scene.load", "Scene.load(scene_path)"),
    ("Scene.reload", "Scene.reload()"),
    ("Scene.get_name", "Scene.get_name() -> string"),
    (
        "Terrain.carve_sphere",
        "Terrain.carve_sphere(x, y, z, radius, strength?)",
    ),
    (
        "Terrain.add_sphere",
        "Terrain.add_sphere(x, y, z, radius, strength?)",
    ),
    (
        "Terrain.raycast",
        "Terrain.raycast(origin, direction, max?) -> hit | nil",
    ),
    (
        "Debug.draw_line",
        "Debug.draw_line(x1, y1, z1, x2, y2, z2, r?, g?, b?, duration?)",
    ),
    (
        "Debug.draw_ray",
        "Debug.draw_ray(ox, oy, oz, dx, dy, dz, r?, g?, b?, duration?)",
    ),
    ("on_start", "on_start(id) lifecycle callback"),
    ("on_update", "on_update(id, dt) lifecycle callback"),
    (
        "on_fixed_update",
        "on_fixed_update(id, fixed_dt) lifecycle callback",
    ),
    (
        "on_late_update",
        "on_late_update(id, dt) lifecycle callback",
    ),
    (
        "on_collision_enter",
        "on_collision_enter(id, other_id, collision)",
    ),
    (
        "on_trigger_enter",
        "on_trigger_enter(id, other_id, trigger)",
    ),
    ("on_ui_click", "on_ui_click(id, event)"),
    (
        "on_animation_event",
        "on_animation_event(id, event_name) animation event callback",
    ),
];

/// Filter the static catalog plus identifiers from the current source.
pub fn lua_completions(prefix: &str, source: &str) -> Vec<CompletionItem> {
    let query = prefix.trim();
    let mut items = Vec::new();
    let matches = |label: &str| {
        query.is_empty()
            || label.starts_with(query)
            || label
                .rsplit(['.', ':'])
                .next()
                .is_some_and(|leaf| leaf.starts_with(query))
    };
    for (label, detail) in LUA_COMPLETIONS {
        if matches(label) {
            items.push(CompletionItem {
                label: (*label).to_owned(),
                detail: (*detail).to_owned(),
                kind: if label.starts_with("Physics.")
                    || label.starts_with("Vector3.")
                    || label.starts_with("Mathf.")
                {
                    "function"
                } else if label.starts_with("on_") {
                    "callback"
                } else {
                    "api"
                },
            });
        }
    }
    let mut identifiers = Vec::new();
    let mut word = String::new();
    for character in source.chars().chain(std::iter::once(' ')) {
        if character.is_alphanumeric() || character == '_' {
            word.push(character);
        } else {
            if word.len() >= 2
                && !LUA_KEYWORDS.contains(&word.as_str())
                && !identifiers.iter().any(|item: &String| item == &word)
            {
                identifiers.push(word.clone());
            }
            word.clear();
        }
    }
    for identifier in identifiers {
        if matches(&identifier) && !items.iter().any(|item| item.label == identifier) {
            items.push(CompletionItem {
                label: identifier.clone(),
                detail: "identifier in this file".to_owned(),
                kind: "identifier",
            });
        }
    }
    items.sort_by(|a, b| a.label.cmp(&b.label));
    items
}

#[allow(dead_code)]
pub fn completions_for_prefix(prefix: &str) -> Vec<CompletionItem> {
    lua_completions(prefix, "")
}

/// One editable file in the center editor.
#[derive(Clone, Debug)]
pub struct ScriptEditorTab {
    pub path: String,
    pub text: String,
    pub saved_text: String,
    pub syntax_error: Option<String>,
    pub error_line: Option<usize>,
    /// Debounce timer for live syntax diagnostics.
    pub diagnostics_at: Option<Instant>,
    /// Last known cursor position in characters, used by selection-to-AI.
    pub cursor_char: usize,
    /// Last known selection in character indices.
    pub selection: Option<(usize, usize)>,
    pub last_loaded: Option<SystemTime>,
}

impl ScriptEditorTab {
    pub fn is_dirty(&self) -> bool {
        self.text != self.saved_text
    }

    pub fn line_count(&self) -> usize {
        self.text.lines().count().max(1)
    }
}

/// Chat history entry rendered in the right column.
#[derive(Clone, Debug)]
pub enum AiChatEntry {
    User(String),
    Assistant(String),
    Tool {
        name: String,
        arguments: String,
        summary: String,
        success: bool,
    },
    System(String),
}

/// Effect returned when an agent event changes files or completes.
#[derive(Default, Debug)]
pub struct AgentUiEffect {
    pub changed_paths: Vec<String>,
    pub file_updates: Vec<(String, String)>,
    pub scene_snapshot: Option<SceneData>,
    pub finished: bool,
}

/// Whole Script IDE state. The app owns one instance.
pub struct ScriptIdeState {
    pub open_tabs: Vec<ScriptEditorTab>,
    pub active_tab: usize,
    pub explorer_selected: Option<String>,
    pub explorer_refresh: u64,
    pub explorer_tree: Vec<ProjectNode>,
    pub explorer_tree_version: u64,
    pub explorer_show_all: bool,
    pub explorer_filter: String,
    pub new_script_open: bool,
    pub new_script_name: String,
    pub status: Option<String>,
    pub show_api_reference: bool,
    pub show_api_key: bool,
    pub settings: AiSettings,
    pub models: Vec<AiModelInfo>,
    pub fetching_models: bool,
    pub fetch_receiver: Option<Receiver<(AiProvider, Result<Vec<AiModelInfo>, String>)>>,
    /// Last fetch outcome (model count or diagnostic) shown inside Config.
    pub model_fetch_status: Option<Result<usize, String>>,
    /// Model ID echoed by the provider on the latest chat response.
    pub last_verified_model: Option<String>,
    pub api_edit_at: Option<Instant>,
    pub last_auto_fetch_key: String,
    pub chat_entries: Vec<AiChatEntry>,
    pub prompt: String,
    pub include_context: bool,
    pub cost: ChatCostTracker,
    pub chat_receiver: Option<Receiver<AgentEvent>>,
    pub stop_flag: Option<Arc<AtomicBool>>,
    pub agent_running: bool,
    pub error: Option<String>,
    pub settings_dirty: bool,
    pub settings_save_at: Option<Instant>,
    /// Pre-AI file contents keyed by project-relative path.
    pub ai_pending_snapshots: HashMap<String, String>,
    pub show_ai_diff: bool,
    pub jump_line: Option<usize>,
    pub pending_scroll_line: Option<usize>,
    pub show_find_replace: bool,
    pub find_text: String,
    pub replace_text: String,
    pub goto_line: String,
    pub find_message: Option<String>,
    pub find_cursor: usize,
    pub completion_items: Vec<CompletionItem>,
    pub completion_selected: usize,
    pub completion_prefix_start: usize,
    pub completion_query: String,
    /// Whether the code editor held keyboard focus on the previous frame.
    pub editor_has_focus: bool,
    /// Searchable inline model drawer state.
    pub model_picker_open: bool,
    pub model_search_query: String,
}

impl ScriptIdeState {
    pub fn new(root: &Path) -> Self {
        let settings = AiSettings::load(root);
        let models = settings.models_for(settings.provider);
        let model_id = if !settings.model_id.trim().is_empty() {
            settings.model_id.clone()
        } else {
            models
                .first()
                .map(|model| model.id.clone())
                .unwrap_or_default()
        };
        let mut state = Self {
            open_tabs: Vec::new(),
            active_tab: 0,
            explorer_selected: None,
            explorer_refresh: 0,
            explorer_tree: collect_project_tree(root),
            explorer_tree_version: 0,
            explorer_show_all: false,
            explorer_filter: String::new(),
            new_script_open: false,
            new_script_name: String::new(),
            status: None,
            show_api_reference: false,
            show_api_key: false,
            settings,
            models,
            fetching_models: false,
            fetch_receiver: None,
            model_fetch_status: None,
            last_verified_model: None,
            api_edit_at: None,
            last_auto_fetch_key: String::new(),
            chat_entries: Vec::new(),
            prompt: String::new(),
            include_context: true,
            cost: ChatCostTracker::default(),
            chat_receiver: None,
            stop_flag: None,
            agent_running: false,
            error: None,
            settings_dirty: false,
            settings_save_at: None,
            ai_pending_snapshots: HashMap::new(),
            show_ai_diff: false,
            jump_line: None,
            pending_scroll_line: None,
            show_find_replace: false,
            find_text: String::new(),
            replace_text: String::new(),
            goto_line: String::new(),
            find_message: None,
            find_cursor: 0,
            completion_items: Vec::new(),
            completion_selected: 0,
            completion_prefix_start: 0,
            completion_query: String::new(),
            editor_has_focus: false,
            model_picker_open: false,
            model_search_query: String::new(),
        };
        state.settings.model_id = model_id;
        state
    }

    pub fn refresh_explorer(&mut self, root: &Path) {
        self.explorer_tree = collect_project_tree(root);
        self.explorer_tree_version = self.explorer_refresh;
    }

    pub fn ensure_explorer_fresh(&mut self, root: &Path) {
        if self.explorer_tree_version != self.explorer_refresh || self.explorer_tree.is_empty() {
            self.refresh_explorer(root);
        }
    }

    pub fn active_tab(&self) -> Option<&ScriptEditorTab> {
        self.open_tabs.get(self.active_tab)
    }

    pub fn active_tab_mut(&mut self) -> Option<&mut ScriptEditorTab> {
        self.open_tabs.get_mut(self.active_tab)
    }

    /// Open (or focus) a file relative to the project root.
    pub fn open_file(&mut self, root: &Path, relative: &str) -> Result<(), String> {
        let normalized = relative.replace('\\', "/");
        if let Some(index) = self.open_tabs.iter().position(|tab| tab.path == normalized) {
            self.active_tab = index;
            self.explorer_selected = Some(normalized);
            return Ok(());
        }
        let path = root.join(&normalized);
        let text = fs::read_to_string(&path)
            .map_err(|error| format!("Could not open '{}': {error}", path.display()))?;
        let syntax_error = verify_lua(&text).err();
        let error_line = syntax_error.as_deref().and_then(lua_error_line);
        self.open_tabs.push(ScriptEditorTab {
            path: normalized.clone(),
            saved_text: text.clone(),
            text,
            syntax_error,
            error_line,
            diagnostics_at: None,
            cursor_char: 0,
            selection: None,
            last_loaded: fs::metadata(&path).and_then(|meta| meta.modified()).ok(),
        });
        self.active_tab = self.open_tabs.len() - 1;
        self.explorer_selected = Some(normalized);
        Ok(())
    }

    pub fn close_tab(&mut self, index: usize) {
        if index >= self.open_tabs.len() {
            return;
        }
        self.open_tabs.remove(index);
        if self.open_tabs.is_empty() {
            self.active_tab = 0;
        } else if self.active_tab >= self.open_tabs.len() {
            self.active_tab = self.open_tabs.len() - 1;
        } else if index < self.active_tab {
            self.active_tab = self.active_tab.saturating_sub(1);
        }
    }

    /// Reload a file from disk if it is currently open. Used after agent writes.
    pub fn reload_open_path(&mut self, root: &Path, relative: &str) -> bool {
        let normalized = relative.replace('\\', "/");
        let Some(tab) = self.open_tabs.iter_mut().find(|tab| tab.path == normalized) else {
            return false;
        };
        let Ok(text) = fs::read_to_string(root.join(&normalized)) else {
            return false;
        };
        tab.syntax_error = verify_lua(&text).err();
        tab.error_line = tab.syntax_error.as_deref().and_then(lua_error_line);
        tab.text = text.clone();
        tab.saved_text = text;
        tab.last_loaded = fs::metadata(root.join(&normalized))
            .and_then(|meta| meta.modified())
            .ok();
        true
    }

    /// Save the active buffer, returning its relative path on success.
    pub fn save_active(&mut self, root: &Path) -> Result<Option<String>, String> {
        let Some(tab) = self.active_tab_mut() else {
            return Ok(None);
        };
        let path = root.join(&tab.path);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|error| format!("Could not create '{}': {error}", parent.display()))?;
        }
        fs::write(&path, &tab.text)
            .map_err(|error| format!("Could not save '{}': {error}", path.display()))?;
        tab.saved_text = tab.text.clone();
        tab.syntax_error = verify_lua(&tab.text).err();
        tab.error_line = tab.syntax_error.as_deref().and_then(lua_error_line);
        tab.last_loaded = fs::metadata(&path).and_then(|meta| meta.modified()).ok();
        Ok(Some(tab.path.clone()))
    }

    pub fn verify_active(&mut self) {
        let Some(tab) = self.active_tab_mut() else {
            return;
        };
        tab.syntax_error = verify_lua(&tab.text).err();
        self.status = Some(match &tab.syntax_error {
            Some(error) => format!("X {error}"),
            None => "Syntax OK".to_owned(),
        });
    }

    pub fn active_model(&self) -> AiModelInfo {
        let selected = self.settings.model_id.trim();
        let mut model = self
            .models
            .iter()
            .find(|model| model.id.as_str() == selected)
            .cloned()
            .or_else(|| {
                (!selected.is_empty()).then(|| {
                    let (input, output, cached) = lookup_model_pricing_by_id(selected);
                    AiModelInfo::new(selected, selected, input, output, cached)
                })
            })
            .or_else(|| self.models.first().cloned())
            .unwrap_or_else(|| AiModelInfo::new("unknown", "Unknown model", 0.0, 0.0, 0.0));
        if let Some(value) = self.settings.input_override {
            model.input_usd_per_1m = value;
        }
        if let Some(value) = self.settings.output_override {
            model.output_usd_per_1m = value;
        }
        if let Some(value) = self.settings.cached_override {
            model.cached_input_usd_per_1m = value;
        }
        model
    }

    /// Models currently bound to the inline model drawer. Fetch completion and
    /// provider switches update this exact list.
    pub fn picker_models(&self) -> &[AiModelInfo] {
        &self.models
    }

    pub fn touch_settings(&mut self) {
        self.settings_dirty = true;
        self.settings_save_at = Some(Instant::now());
    }

    pub fn switch_provider(&mut self, provider: AiProvider) {
        if self.settings.provider == provider {
            return;
        }
        let previous = self.settings.provider;
        let current_model = self.settings.model_id.clone();
        if !current_model.trim().is_empty() {
            self.settings.set_selected_model(previous, current_model);
        }
        self.settings.provider = provider;
        self.models = self.settings.models_for(provider);
        self.settings.model_id = self
            .settings
            .selected_model_id(provider)
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .map(str::to_owned)
            .or_else(|| self.models.first().map(|model| model.id.clone()))
            .unwrap_or_default();
        self.last_auto_fetch_key.clear();
        self.fetch_receiver = None;
        self.fetching_models = false;
        self.model_fetch_status = None;
        self.last_verified_model = None;
        self.model_picker_open = false;
        self.model_search_query.clear();
        self.error = None;
        self.touch_settings();
    }

    pub fn select_model(&mut self, model_id: impl Into<String>) {
        let model_id = model_id.into();
        self.settings
            .provider_selected_models
            .insert(self.settings.provider.id().to_owned(), model_id.clone());
        self.settings.model_id = model_id;
        self.last_verified_model = None;
        self.touch_settings();
    }

    pub fn apply_fetched_models(&mut self, models: Vec<AiModelInfo>) {
        if models.is_empty() {
            return;
        }
        let provider = self.settings.provider;
        self.settings
            .model_cache
            .insert(provider.id().to_owned(), models.clone());
        let keep = models
            .iter()
            .any(|model| model.id == self.settings.model_id);
        if !keep && self.settings.model_id.trim().is_empty() {
            self.settings.model_id = models[0].id.clone();
        }
        self.settings
            .set_selected_model(provider, self.settings.model_id.clone());
        self.models = models;
        self.fetching_models = false;
        self.touch_settings();
    }

    pub fn reset_chat(&mut self) {
        self.chat_entries.clear();
        self.cost.reset();
        self.last_verified_model = None;
        self.error = None;
    }

    /// Consume all currently available worker events without blocking.
    pub fn poll_agent(&mut self) -> AgentUiEffect {
        let mut effect = AgentUiEffect::default();
        let mut events = Vec::new();
        let mut disconnected = false;
        if let Some(receiver) = &self.chat_receiver {
            loop {
                match receiver.try_recv() {
                    Ok(event) => events.push(event),
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }
        let mut tool_arguments = String::new();
        for event in events {
            match event {
                AgentEvent::Assistant { content } => {
                    if !content.trim().is_empty() {
                        self.chat_entries.push(AiChatEntry::Assistant(content));
                    }
                }
                AgentEvent::ToolCall { name: _, arguments } => {
                    tool_arguments = arguments
                        .get("path")
                        .and_then(|path| path.as_str())
                        .map(str::to_owned)
                        .unwrap_or_else(|| {
                            let text = arguments.to_string();
                            if text.chars().count() > 160 {
                                format!("{}...", text.chars().take(160).collect::<String>())
                            } else {
                                text
                            }
                        });
                }
                AgentEvent::ToolResult {
                    name,
                    success,
                    summary,
                    path,
                } => {
                    if success && matches!(name.as_str(), "write_file" | "edit_file") {
                        if let Some(path) = path.clone() {
                            effect.changed_paths.push(path);
                        }
                    }
                    self.chat_entries.push(AiChatEntry::Tool {
                        name,
                        arguments: std::mem::take(&mut tool_arguments),
                        summary,
                        success,
                    });
                }
                AgentEvent::SceneSnapshot {
                    snapshot,
                    summary,
                    source,
                } => {
                    effect.scene_snapshot = Some(snapshot);
                    self.chat_entries
                        .push(AiChatEntry::System(format!("[Scene] {source}: {summary}")));
                }
                AgentEvent::FileChanged {
                    path,
                    previous_content,
                } => {
                    self.ai_pending_snapshots
                        .entry(path.clone())
                        .or_insert_with(|| previous_content.clone());
                    if !effect.changed_paths.contains(&path) {
                        effect.changed_paths.push(path.clone());
                    }
                    effect.file_updates.push((path, previous_content));
                }
                AgentEvent::Usage {
                    usage,
                    model,
                    verified_model,
                } => {
                    let mut pricing_model = verified_model
                        .as_deref()
                        .map(|id| {
                            let (input, output, cached) = lookup_model_pricing_by_id(id);
                            AiModelInfo::new(id, id, input, output, cached)
                        })
                        .unwrap_or(model);
                    if let Some(value) = self.settings.input_override {
                        pricing_model.input_usd_per_1m = value;
                    }
                    if let Some(value) = self.settings.output_override {
                        pricing_model.output_usd_per_1m = value;
                    }
                    if let Some(value) = self.settings.cached_override {
                        pricing_model.cached_input_usd_per_1m = value;
                    }
                    self.cost.record_usage(usage, &pricing_model);
                    if let Some(verified_model) = verified_model {
                        self.last_verified_model = Some(verified_model);
                    }
                }
                AgentEvent::Finished => {
                    self.agent_running = false;
                    self.chat_receiver = None;
                    self.stop_flag = None;
                    effect.finished = true;
                }
                AgentEvent::Error(error) => {
                    self.agent_running = false;
                    self.chat_receiver = None;
                    self.stop_flag = None;
                    self.error = Some(error.clone());
                    self.chat_entries.push(AiChatEntry::System(error));
                    effect.finished = true;
                }
            }
        }
        // A worker normally sends `Finished` and then exits. The channel can
        // report Disconnected in the same poll after that terminal event, so
        // only report an unexpected stop when no terminal event was received.
        if disconnected && self.agent_running {
            self.agent_running = false;
            self.chat_receiver = None;
            self.stop_flag = None;
            let message = "AI worker stopped unexpectedly.".to_owned();
            self.error = Some(message.clone());
            self.chat_entries.push(AiChatEntry::System(message));
            effect.finished = true;
        }
        effect
    }

    pub fn stop_agent(&mut self) {
        if let Some(flag) = &self.stop_flag {
            flag.store(true, Ordering::Relaxed);
        }
        self.agent_running = false;
        self.chat_receiver = None;
        self.stop_flag = None;
        self.chat_entries
            .push(AiChatEntry::System("Stopped.".to_owned()));
    }

    pub fn poll_model_fetch(&mut self) -> bool {
        let mut disconnected = false;
        let result = self
            .fetch_receiver
            .as_ref()
            .and_then(|receiver| match receiver.try_recv() {
                Ok(result) => Some(result),
                Err(std::sync::mpsc::TryRecvError::Empty) => None,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    disconnected = true;
                    None
                }
            });
        if result.is_none() && disconnected && self.fetching_models {
            self.fetching_models = false;
            self.fetch_receiver = None;
            self.model_fetch_status =
                Some(Err("Model fetch worker stopped unexpectedly.".to_owned()));
            return true;
        }
        if let Some((provider, result)) = result {
            self.fetching_models = false;
            self.fetch_receiver = None;
            if provider == self.settings.provider {
                match result {
                    Ok(models) => {
                        let count = models.len();
                        self.apply_fetched_models(models);
                        self.model_fetch_status = Some(Ok(count));
                    }
                    Err(error) => {
                        self.model_fetch_status = Some(Err(error));
                    }
                }
            } else if let Ok(models) = result {
                self.settings
                    .model_cache
                    .insert(provider.id().to_owned(), models);
                self.touch_settings();
            }
            true
        } else {
            false
        }
    }
}

/// Turn `mlua`'s chunk/line prefix into the IDE-friendly "Line N: ..." text.
pub fn format_lua_error(error: &str) -> String {
    if let Some((_, tail)) = error.rsplit_once("]:") {
        if let Some((line, message)) = tail.trim().split_once(':') {
            if line.trim().parse::<u32>().is_ok() {
                return format!("Line {}: {}", line.trim(), message.trim());
            }
        }
    }
    error.to_owned()
}

/// Verify Lua without executing it.
pub fn verify_lua(source: &str) -> Result<(), String> {
    let lua = mlua::Lua::new();
    lua.load(source)
        .into_function()
        .map(|_| ())
        .map_err(|error| format!("{error}"))
}

/// A file/folder node in the left project explorer.
#[derive(Clone, Debug)]
pub struct ProjectNode {
    pub name: String,
    pub relative_path: String,
    pub is_dir: bool,
    pub children: Vec<ProjectNode>,
}

pub fn collect_project_tree(root: &Path) -> Vec<ProjectNode> {
    fn walk(root: &Path, current: &Path, depth: usize) -> Vec<ProjectNode> {
        if depth > 10 {
            return Vec::new();
        }
        let Ok(read_dir) = fs::read_dir(current) else {
            return Vec::new();
        };
        let mut entries: Vec<_> = read_dir.flatten().collect();
        entries.sort_by(|a, b| {
            b.path()
                .is_dir()
                .cmp(&a.path().is_dir())
                .then_with(|| a.file_name().cmp(&b.file_name()))
        });
        let mut nodes = Vec::new();
        for entry in entries {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with(".nuts_ai") || matches!(name.as_str(), "target" | ".git" | "bin") {
                continue;
            }
            let relative_path = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            if path.is_dir() {
                nodes.push(ProjectNode {
                    name,
                    relative_path,
                    is_dir: true,
                    children: walk(root, &path, depth + 1),
                });
            } else if path.is_file() {
                nodes.push(ProjectNode {
                    name,
                    relative_path,
                    is_dir: false,
                    children: Vec::new(),
                });
            }
        }
        nodes
    }
    walk(root, root, 0)
}

/// Add line-number text matching the editor's monospace font.
#[allow(dead_code)]
pub fn line_number_text(text: &str) -> String {
    let count = text.lines().count().max(1);
    let width = count.to_string().len().max(1);
    (1..=count)
        .map(|line| format!("{line:>width$}"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Parse the 1-based source line from an `mlua` syntax/runtime error.
pub fn lua_error_line(error: &str) -> Option<usize> {
    if let Some((_, tail)) = error.rsplit_once("]:") {
        if let Some((line, _)) = tail.trim().split_once(':') {
            if let Ok(line) = line.trim().parse::<usize>() {
                return Some(line);
            }
        }
    }
    for marker in [".lua):", ".lua:"] {
        if let Some(start) = error.find(marker) {
            let rest = &error[start + marker.len()..];
            let digits: String = rest.chars().take_while(|ch| ch.is_ascii_digit()).collect();
            if let Ok(line) = digits.parse::<usize>() {
                return Some(line);
            }
        }
    }
    None
}

/// Colored gutter layout: green for lines changed by AI, red for the current
/// diagnostic, amber for a console jump target.
pub fn line_number_layout(
    text: &str,
    previous: Option<&str>,
    error_line: Option<usize>,
    jump_line: Option<usize>,
) -> LayoutJob {
    let previous_lines: Vec<&str> = previous
        .map(|value| value.lines().collect())
        .unwrap_or_default();
    let current_lines: Vec<&str> = if text.is_empty() {
        vec![""]
    } else {
        text.lines().collect()
    };
    let width = current_lines.len().max(1).to_string().len().max(1);
    let mut job = LayoutJob::default();
    for (index, _) in current_lines.iter().enumerate() {
        let line = index + 1;
        let format = if error_line == Some(line) {
            TextFormat::simple(FontId::monospace(14.0), Color32::from_rgb(255, 92, 92))
        } else if jump_line == Some(line) {
            TextFormat::simple(FontId::monospace(14.0), Color32::from_rgb(245, 190, 80))
        } else if previous.is_some()
            && previous_lines
                .get(index)
                .is_none_or(|previous| *previous != current_lines[index])
        {
            TextFormat::simple(FontId::monospace(14.0), Color32::from_rgb(120, 220, 145))
        } else {
            TextFormat::simple(FontId::monospace(14.0), Color32::from_gray(115))
        };
        let suffix = if index + 1 == current_lines.len() {
            ""
        } else {
            "\n"
        };
        job.append(&format!("{line:>width$}{suffix}"), 0.0, format);
    }
    job
}

impl ScriptIdeState {
    /// Record the pre-AI contents before an agent write. Repeated edits keep
    /// the oldest snapshot so Revert restores the original version.
    pub fn record_ai_snapshot(&mut self, path: &str, previous_content: String) {
        self.ai_pending_snapshots
            .entry(path.replace('\\', "/"))
            .or_insert(previous_content);
    }

    pub fn accept_ai_changes(&mut self, path: &str) {
        self.ai_pending_snapshots.remove(&path.replace('\\', "/"));
    }

    /// Restore a pending pre-AI version in both the editor buffer and on disk.
    pub fn revert_ai_changes(&mut self, root: &Path, path: &str) -> Result<String, String> {
        let normalized = path.replace('\\', "/");
        let Some(previous) = self.ai_pending_snapshots.get(&normalized).cloned() else {
            return Err(format!("No pending AI snapshot for {normalized}"));
        };
        let target = root.join(&normalized);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)
                .map_err(|error| format!("Could not create '{}': {error}", parent.display()))?;
        }
        fs::write(&target, &previous)
            .map_err(|error| format!("Could not revert '{normalized}': {error}"))?;
        self.ai_pending_snapshots.remove(&normalized);
        if let Some(tab) = self.open_tabs.iter_mut().find(|tab| tab.path == normalized) {
            tab.text = previous.clone();
            tab.saved_text = previous.clone();
            tab.syntax_error = verify_lua(&previous).err();
            tab.error_line = tab.syntax_error.as_deref().and_then(lua_error_line);
            tab.diagnostics_at = None;
        }
        Ok(normalized)
    }

    pub fn find_next(&mut self) {
        let find_text = self.find_text.clone();
        if find_text.is_empty() {
            self.find_message = Some("Enter text to find.".to_owned());
            return;
        }
        let cursor = self.find_cursor;
        let outcome = {
            let Some(tab) = self.active_tab_mut() else {
                return;
            };
            let total = tab.text.match_indices(&find_text).count();
            if total == 0 {
                None
            } else {
                let start = cursor.min(tab.text.len());
                let found = tab.text[start..]
                    .find(&find_text)
                    .map(|offset| start + offset)
                    .or_else(|| tab.text.find(&find_text));
                found.map(|index| {
                    let line = tab.text[..index].matches('\n').count() + 1;
                    (index + find_text.len(), line, total)
                })
            }
        };
        match outcome {
            Some((next_cursor, line, total)) => {
                self.find_cursor = next_cursor;
                self.jump_line = Some(line);
                self.pending_scroll_line = Some(line);
                self.find_message = Some(format!("Match at line {} / {total}", line));
            }
            None => self.find_message = Some("No matches.".to_owned()),
        }
    }

    pub fn replace_next(&mut self) {
        let find_text = self.find_text.clone();
        let replace_text = self.replace_text.clone();
        if find_text.is_empty() {
            self.find_message = Some("Enter text to find.".to_owned());
            return;
        }
        let cursor = self.find_cursor;
        let outcome = {
            let Some(tab) = self.active_tab_mut() else {
                return;
            };
            let start = cursor.min(tab.text.len());
            let found = tab.text[start..]
                .find(&find_text)
                .map(|offset| start + offset)
                .or_else(|| tab.text.find(&find_text));
            found.map(|index| {
                let end = index + find_text.len();
                tab.text.replace_range(index..end, &replace_text);
                tab.diagnostics_at = Some(Instant::now() + Duration::from_millis(250));
                index + replace_text.len()
            })
        };
        match outcome {
            Some(next_cursor) => {
                self.find_cursor = next_cursor;
                self.find_message = Some("Replaced 1 match.".to_owned());
            }
            None => self.find_message = Some("No matches.".to_owned()),
        }
    }

    pub fn replace_all(&mut self) {
        let find_text = self.find_text.clone();
        let replace_text = self.replace_text.clone();
        if find_text.is_empty() {
            self.find_message = Some("Enter text to find.".to_owned());
            return;
        }
        let count = {
            let Some(tab) = self.active_tab_mut() else {
                return;
            };
            let count = tab.text.matches(&find_text).count();
            tab.text = tab.text.replace(&find_text, &replace_text);
            tab.diagnostics_at = Some(Instant::now() + Duration::from_millis(250));
            count
        };
        self.find_cursor = 0;
        self.find_message = Some(format!("Replaced {count} match(es)."));
    }

    pub fn goto_line(&mut self) {
        if let Ok(line) = self.goto_line.trim().parse::<usize>() {
            self.jump_line = Some(line.max(1));
            self.pending_scroll_line = Some(line.max(1));
            self.find_message = Some(format!("Jumped to line {}", line.max(1)));
        }
    }
}

/// Current token around the cursor, including a namespace prefix.
pub fn completion_context(text: &str, cursor_char: usize) -> (usize, String) {
    let chars: Vec<char> = text.chars().collect();
    let cursor = cursor_char.min(chars.len());
    let allowed = |ch: char| ch.is_alphanumeric() || ch == '_' || ch == '.' || ch == ':';
    let mut start = cursor;
    while start > 0 && allowed(chars[start - 1]) {
        start -= 1;
    }
    let token: String = chars[start..cursor].iter().collect();
    (start, token)
}

/// Replace the active completion token with the selected suggestion.
pub fn apply_completion(
    text: &mut String,
    start_char: usize,
    cursor_char: usize,
    replacement: &str,
) -> usize {
    let start_byte = char_to_byte(text, start_char);
    let end_byte = char_to_byte(text, cursor_char);
    text.replace_range(start_byte..end_byte, replacement);
    start_char + replacement.chars().count()
}

pub fn indent_at_cursor(text: &mut String, cursor_char: usize, dedent: bool) -> usize {
    if !dedent {
        return apply_completion(text, cursor_char, cursor_char, "    ");
    }
    let chars: Vec<char> = text.chars().collect();
    let cursor = cursor_char.min(chars.len());
    let mut start = cursor;
    while start > 0 && cursor - start < 4 && chars[start - 1] == ' ' {
        start -= 1;
    }
    if start < cursor {
        let start_byte = char_to_byte(text, start);
        let end_byte = char_to_byte(text, cursor);
        text.replace_range(start_byte..end_byte, "");
    }
    start
}

fn char_to_byte(text: &str, char_index: usize) -> usize {
    text.char_indices()
        .nth(char_index)
        .map(|(byte, _)| byte)
        .unwrap_or(text.len())
}

/// Selected code, or the enclosing Lua function when there is no selection.
pub fn selection_or_function(
    text: &str,
    selection: Option<(usize, usize)>,
    cursor: usize,
) -> String {
    if let Some((start, end)) = selection {
        let start = start.min(end);
        let end = start.max(end);
        if end > start {
            return text
                .chars()
                .skip(start)
                .take(end - start)
                .collect::<String>();
        }
    }
    let lines: Vec<&str> = text.lines().collect();
    let cursor_line = text.chars().take(cursor).filter(|ch| *ch == '\n').count();
    let mut start = cursor_line.min(lines.len().saturating_sub(1));
    while start > 0 && !lines[start].trim_start().starts_with("function ") {
        start -= 1;
    }
    if !lines
        .get(start)
        .is_some_and(|line| line.trim_start().starts_with("function "))
    {
        return text.to_owned();
    }
    let mut end = start;
    while end + 1 < lines.len() {
        end += 1;
        if lines[end].trim() == "end" {
            break;
        }
    }
    lines[start..=end].join("\n")
}

pub fn diff_preview(previous: &str, current: &str) -> String {
    let previous_lines: Vec<&str> = previous.lines().collect();
    let current_lines: Vec<&str> = current.lines().collect();
    let mut out = String::new();
    for index in 0..previous_lines.len().max(current_lines.len()) {
        let old = previous_lines.get(index);
        let new = current_lines.get(index);
        if old != new {
            if let Some(old) = old {
                out.push_str(&format!("- {:>4}: {old}\n", index + 1));
            }
            if let Some(new) = new {
                out.push_str(&format!("+ {:>4}: {new}\n", index + 1));
            }
        }
    }
    if out.is_empty() {
        "No line differences.".to_owned()
    } else {
        out
    }
}

const LUA_KEYWORDS: &[&str] = &[
    "and", "break", "do", "else", "elseif", "end", "false", "for", "function", "goto", "if", "in",
    "local", "nil", "not", "or", "repeat", "return", "then", "true", "until", "while",
];
const LUA_ENGINE: &[&str] = &[
    "nuts",
    "self",
    "QualitySettings",
    "ForceMode",
    "RigidbodyConstraints",
    "RigidbodyInterpolation",
    "CollisionDetectionMode",
    "MouseButton",
    "Vector3",
    "GameObject",
    "Transform",
    "Rigidbody",
];

fn is_identifier_start(ch: char) -> bool {
    ch == '_' || ch.is_alphabetic()
}

fn is_identifier_continue(ch: char) -> bool {
    ch == '_' || ch.is_alphanumeric()
}

/// Build a syntax-highlighted layout for the Lua code editor.
pub fn highlight_lua(code: &str, font_size: f32) -> LayoutJob {
    let mut job = LayoutJob::default();
    job.wrap = TextWrapping {
        max_width: f32::INFINITY,
        ..Default::default()
    };
    let default_format = TextFormat {
        font_id: FontId::monospace(font_size),
        color: Color32::from_rgb(212, 218, 230),
        ..Default::default()
    };
    let keyword_format = TextFormat {
        font_id: FontId::monospace(font_size),
        color: Color32::from_rgb(255, 146, 196),
        ..Default::default()
    };
    let engine_format = TextFormat {
        font_id: FontId::monospace(font_size),
        color: Color32::from_rgb(112, 214, 255),
        ..Default::default()
    };
    let string_format = TextFormat {
        font_id: FontId::monospace(font_size),
        color: Color32::from_rgb(166, 226, 150),
        ..Default::default()
    };
    let number_format = TextFormat {
        font_id: FontId::monospace(font_size),
        color: Color32::from_rgb(255, 196, 112),
        ..Default::default()
    };
    let comment_format = TextFormat {
        font_id: FontId::monospace(font_size),
        color: Color32::from_rgb(116, 135, 155),
        italics: true,
        ..Default::default()
    };
    let chars: Vec<char> = code.chars().collect();
    let mut index = 0;
    while index < chars.len() {
        let start = index;
        let ch = chars[index];
        if ch == '-' && chars.get(index + 1) == Some(&'-') {
            while index < chars.len() && chars[index] != '\n' {
                index += 1;
            }
            let text: String = chars[start..index].iter().collect();
            job.append(&text, 0.0, comment_format.clone());
            continue;
        }
        if ch == '"' || ch == '\'' {
            let quote = ch;
            index += 1;
            while index < chars.len() {
                let current = chars[index];
                index += 1;
                if current == '\\' && index < chars.len() {
                    index += 1;
                } else if current == quote {
                    break;
                }
            }
            let text: String = chars[start..index].iter().collect();
            job.append(&text, 0.0, string_format.clone());
            continue;
        }
        if ch.is_ascii_digit() {
            index += 1;
            while index < chars.len()
                && (chars[index].is_ascii_alphanumeric() || chars[index] == '.')
            {
                index += 1;
            }
            let text: String = chars[start..index].iter().collect();
            job.append(&text, 0.0, number_format.clone());
            continue;
        }
        if is_identifier_start(ch) {
            index += 1;
            while index < chars.len() && is_identifier_continue(chars[index]) {
                index += 1;
            }
            let word: String = chars[start..index].iter().collect();
            let format = if LUA_KEYWORDS.contains(&word.as_str()) {
                keyword_format.clone()
            } else if LUA_ENGINE.contains(&word.as_str()) {
                engine_format.clone()
            } else {
                default_format.clone()
            };
            job.append(&word, 0.0, format);
            continue;
        }
        index += 1;
        job.append(&ch.to_string(), 0.0, default_format.clone());
    }
    job
}

/// Static API reference shown by the editor drawer.
pub const LUA_API_REFERENCE: &str = r#"NUTSSTUDIO LUA API REFERENCE

Callbacks
  on_start(id)
  on_update(id, dt)
  on_late_update(id, dt) after physics/characters/particles
  on_fixed_update(id, fixed_dt)
  on_reload(id)
  on_enable(id), on_disable(id), on_destroy(id)
  on_collision_enter(id, other_id, collision)
  on_collision_stay(id, other_id, collision)
  on_collision_exit(id, other_id, collision)
  on_trigger_enter(id, other_id, trigger)
  on_trigger_stay(id, other_id, trigger)
  on_trigger_exit(id, other_id, trigger)
  on_ui_click(id, event), on_click(id, event)
  on_ui_value_changed(id, value), on_ui_toggle_changed(id, enabled)
  on_animation_event(id, event_name)

Entity / GameObject
  nuts.log(message), nuts.warn(message), nuts.find_entity(name)
  nuts.get_name(id), nuts.set_name(id, name), nuts.get_tag(id), nuts.set_tag(id, tag)
  nuts.get_layer(id), nuts.set_layer(id, layer), nuts.get_transform(id)
  nuts.get_position(id), nuts.set_position(id, x, y, z), nuts.translate(id, x, y, z)
  nuts.get_rotation(id), nuts.set_rotation(id, x, y, z), nuts.look_at(id, target_id)
  nuts.get_forward/get_right/get_up(id), nuts.get_local_position/set_local_position
  nuts.get_local_rotation/set_local_rotation, nuts.get_scale/set_scale
  nuts.transform_point(id, lx,ly,lz), nuts.inverse_transform_point(id, wx,wy,wz)
  nuts.rotate_around(id, px,py,pz, ax,ay,az, angle_deg)
  nuts.get_parent(id), nuts.set_parent(id, parent_or_nil, keep_world?)
  nuts.get_children(id), nuts.find_child(id, name), nuts.clone_entity(id, x?,y?,z?)
  nuts.set_enabled(id, enabled, recursive?), nuts.is_enabled(id), nuts.destroy(id)
  nuts.find_all(tag?), nuts.distance(a, b)
  nuts.spawn_prefab(path, x?,y?,z?, rx?,ry?,rz?)
  nuts.get_main_camera(), nuts.get_main_camera_id(), nuts.get_main_camera_name()
  nuts.set_main_camera(id_or_name) switches the active main camera

Components
  self:GetComponent("Rigidbody")
  nuts.GetComponent(id, "Rigidbody") / GetComponent(id, "Rigidbody")
  Transform, MeshRenderer, Camera, Light, Rigidbody, Collider, Character,
  ParticleEmitter, Terrain, Water, LuaScript
  Camera proxy: camera:GetIsMain(), camera:SetIsMain(value), camera:SetMainCamera()
  Camera LookAt (dot or colon form):
    local camera = nuts.get_gameobject(nuts.get_main_camera_id()):GetComponent("Camera")
    camera.lookat(target.transform)      -- preferred short form
    camera:lookat(target_transform)      -- equivalent colon form
    camera:LookAt(target_entity)
    Camera.look_at(camera_id, target)    -- global helper
    -- Camera forward is local -Z. For arbitrary aim use lookat; do not
    -- compose camera yaw/pitch from Euler angles (XYZ order couples axes).
    -- nuts.look_at(camera_id, {x=px, y=py, z=pz}) also works.
  Camera Yaw/Pitch (independent YXZ composition):
    Camera.set_yaw_pitch(id, yaw_degrees, pitch_degrees)
    Camera.get_yaw_pitch(id) -> yaw, pitch
    camera:SetYawPitch(yaw, pitch), camera:GetYawPitch()
    nuts.set_yaw_pitch(id, yaw, pitch), nuts.get_yaw_pitch(id)
    -- yaw=0, pitch=0 looks along -Z; positive pitch looks up.
    -- Transform:SetYawPitch(yaw, pitch) is also available.
  Camera.set_fov(id, degrees), Camera.get_fov(id)

Water
  local water = entity:GetComponent("Water")
  water:GetHeightAt(world_x, world_z) -> world Y matching the rendered waves
  water:SetEnabled(bool), water:SetSize(x, z), water:SetSubdivisions(n)
  water:SetWaveAmplitude(a), SetWaveFrequency(f), SetWaveSpeed(s)
  water:SetRippleStrength(s), SetDepthAbsorption(v), SetFoamDepth(v)
  water:SetRefractionStrength(v), SetReflectionStrength(v), SetSmoothness(v)
  water:SetShallowColor(r,g,b), SetDeepColor(r,g,b), SetFoamColor(r,g,b)
  Matching getters: GetEnabled, GetSize, GetWaveAmplitude, GetShallowColor, ...

Rigidbody
  mass, velocity, angularVelocity, isKinematic, useGravity, constraints,
  interpolation, collisionDetectionMode
  ApplyForce(x,y,z,mode), AddForce(...), AddImpulse(...), AddExplosionForce(...)
  MovePosition(x,y,z), MoveRotation(x,y,z), SetVelocity(x,y,z), WakeUp(), Sleep()
  ForceMode.Force / Acceleration / Impulse / VelocityChange
  RigidbodyConstraints.FreezePositionX/Y/Z, FreezeRotationX/Y/Z, FreezeAll, None

UI
  nuts.ui_set_text(id, text), nuts.ui_set_color(id, r,g,b,a)
  nuts.ui_set_visible(id, visible), nuts.ui_get_value(id), nuts.ui_set_value(id, value)
  nuts.ui_set_enabled(id, enabled), nuts.ui_add_button(id, label), nuts.ui_add_text(id, text)
  Canvas, RectTransform, UiButton, UiText, UiImage, UiSlider, UiToggle, UiCanvas, LayoutGroup

Material / Mesh / Animation
  nuts.get_material(id), nuts.set_material(id, path), nuts.create_material(name)
  nuts.set_texture(id, path), nuts.generate_normal_map(...)
  nuts.get_mesh(id), nuts.set_mesh(id, path)
  nuts.play_animation(id, clip, transition?), nuts.playanimation(id, clip)
  nuts.stop_animation(id), nuts.get_animation_names(id), nuts.get_current_animation(id)
  nuts.animation_finished(id)

Animator (state machine)
  nuts.get_animator(id) -> Animator | nil
  Entity:GetComponent("Animator") -> Animator | nil
  Animator:SetFloat(name, value), SetInt, SetBool, SetTrigger, ResetTrigger
  Animator:GetFloat(name), GetInt(name), GetBool(name), GetParameter(name)
  Animator:Play(state, layer?), Animator:CrossFade(state, duration?, layer?)
  Animator:GetCurrentState(layer?), Animator:GetCurrentStateTime(layer?)
  Animator:SetSpeed(speed), Animator:GetSpeed()
  Flat aliases: nuts.animator_set_float(id, name, value), animator_set_int,
  animator_set_bool, animator_set_trigger, animator_reset_trigger,
  animator_get_float, animator_get_int, animator_get_bool,
  animator_play(id, state, layer?), animator_cross_fade(id, state, duration?, layer?),
  animator_get_current_state, animator_get_current_state_time, animator_set_speed

Physics Queries
  Physics.Raycast(ox,oy,oz, dx,dy,dz, max?, ignore_id?, layer_mask?) -> hit | nil
  Physics.Raycast(origin, direction, max?, ignore_id?, layer_mask?)
  Physics.RaycastAll(...), Physics.SphereCast(origin, radius, direction, max?, ignore?)
  Physics.OverlapSphere(px,py,pz, radius, tag?) -> { entity_ids }
  Physics.CheckSphere(px,py,pz, radius, ignore_id?) -> bool
  Physics.SetGravity(x,y,z), Physics.GetGravity() -> (gx,gy,gz)
  hit = { hit, entity_id, name, tag, distance, point, normal, is_terrain, is_trigger }

Vector3 / Mathf
  Vector3.new, zero, one, up, forward, right; operators + - * / -v tostring
  Length, Normalized, Dot, Cross, Distance, Angle, Lerp, MoveTowards, Reflect, ProjectOnPlane
  Mathf.Clamp, Clamp01, Lerp, InverseLerp, MoveTowards, SmoothStep, LerpAngle,
  DeltaAngle, Sign, PerlinNoise, RandomRange

Signals / Cross-Script
  nuts.get_script(entity_id_or_name) -> table | nil
  nuts.call_script(entity_id_or_name, func_name, ...) -> any
  Events.on(name, callback) -> listener_id; Events.emit(name, ...)
  Events.off(name, listener_id?), Events.clear()

Time / Timers / Tweens
  Time.time, unscaledTime, deltaTime, unscaledDeltaTime, fixedDeltaTime
  Time.timeScale (0..10), Time.frameCount
  nuts.after(seconds, callback), nuts.every(seconds, callback), nuts.cancel_timer(id)
  Tween.position/local_position/rotation/scale/ui_position(id, ..., duration, easing?, done?)
  Tween.cancel(entity_or_tween_id); easing Linear/EaseInQuad/EaseOutQuad/EaseInOutCubic/Bounce

Camera / Scene / Storage / Terrain / Debug
  Camera.screen_to_ray(sx, sy) -> { origin, direction }
  Camera.world_to_screen(wx, wy, wz) -> (sx, sy, in_front)
  Camera.set_fov(id, degrees), Camera.get_fov(id)
  Scene.load(scene_rel_path), Scene.reload(), Scene.get_name()
  Storage.set/get/has/delete(key, value?), Storage.save(), Storage.load()
  PlayerPrefs is an alias for Storage.
  Terrain.carve_sphere(wx,wy,wz,radius,strength?), Terrain.add_sphere(...)
  Terrain.raycast(ox,oy,oz, dx,dy,dz, max?) -> hit | nil
  Debug.draw_line(x1,y1,z1,x2,y2,z2,r?,g?,b?,duration?)
  Debug.draw_ray(ox,oy,oz,dx,dy,dz,r?,g?,b?,duration?)

QualitySettings
  shadowDistance, shadowResolution, shadowFilter, maxActiveLights, maxLightDistance,
  shadowCascadeCount (1..3), shadowCascadeSplitLambda (0..1), shadowCascadeBlend,
  debugVisualizeCascades, bloomEnabled, bloomThreshold, bloomSoftKnee,
  bloomIntensity, bloomRadius, bloomMipCount (2..5),
  renderScale, detailDistanceMultiplier, iblReflections, tonemapping, exposure,
  contrast, saturation
  QualitySettings:ApplyPreset("Low" / "Medium" / "High" / "Ultra")
  QualitySettings:SaveUserSettings(path?), QualitySettings:LoadUserSettings(path?)

Input / Cursor
  nuts.is_key_down(key), nuts.is_key_pressed(key), nuts.is_key_released(key)
  nuts.is_mouse_down(button), nuts.is_mouse_pressed(button), nuts.is_mouse_released(button)
  nuts.mouse_delta(), nuts.mouse_wheel()
  Input.get_axis(neg_key, pos_key), Input.GetAxis("Horizontal" / "Vertical")
  Input.get_vector(neg_x, pos_x, neg_y, pos_y) normalized diagonal movement
  Cursor.set_locked(bool), Cursor.set_visible(bool)
  nuts.set_cursor_locked(bool), nuts.set_cursor_visible(bool)
  MouseButton.Left / Right / Middle / Back / Forward"#;

/// Extract fenced ```lua blocks for the chat Apply/Copy controls.
pub fn extract_lua_blocks(text: &str) -> Vec<String> {
    let mut blocks = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("```") {
        let after = &rest[start + 3..];
        let Some(language_end) = after.find('\n') else {
            break;
        };
        let language = after[..language_end].trim().to_ascii_lowercase();
        let body_start = start + 3 + language_end + 1;
        let Some(end_relative) = rest[body_start..].find("```") else {
            break;
        };
        let end = body_start + end_relative;
        if language.is_empty() || language.starts_with("lua") || language == "luau" {
            blocks.push(rest[body_start..end].trim_matches('\n').to_owned());
        }
        rest = &rest[end + 3..];
        if rest.is_empty() {
            break;
        }
    }
    blocks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn syntax_highlighter_preserves_source_text() {
        let source = "local speed = 5 -- hello\nif speed > 3 then\n  print(\"fast\")\nend\n";
        let job = highlight_lua(source, 14.0);
        let mut rendered = String::new();
        for section in &job.sections {
            rendered.push_str(&job.text[section.byte_range.start.0..section.byte_range.end.0]);
        }
        assert_eq!(rendered, source);
    }

    #[test]
    fn extracts_lua_code_blocks() {
        let text = "Here:\n```lua\nlocal x = 1\n```\nand\n```\nprint(x)\n```";
        assert_eq!(extract_lua_blocks(text).len(), 2);
    }

    #[test]
    fn line_numbers_follow_line_count() {
        assert_eq!(line_number_text("a\nb\nc"), "1\n2\n3");
    }

    #[test]
    fn completion_physics_prefix_returns_core_queries() {
        let labels: Vec<String> = lua_completions("Physics.", "")
            .into_iter()
            .map(|item| item.label)
            .collect();
        for expected in [
            "Physics.Raycast",
            "Physics.OverlapSphere",
            "Physics.SphereCast",
            "Physics.CheckSphere",
        ] {
            assert!(
                labels.iter().any(|label| label == expected),
                "missing {expected} in {labels:?}"
            );
        }
    }

    #[test]
    fn ai_snapshot_revert_restores_disk_and_buffer() {
        let unique = SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "nuts-script-ide-snapshot-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir_all(root.join("assets/scripts")).unwrap();
        let relative = "assets/scripts/player.lua";
        let original = "local speed = 5\nfunction on_start(id) end\n";
        let modified = "local speed = 900\nfunction on_update(id, dt) end\n";
        fs::write(root.join(relative), original).unwrap();
        let mut state = ScriptIdeState::new(&root);
        state.open_file(&root, relative).unwrap();
        state.record_ai_snapshot(relative, original.to_owned());
        fs::write(root.join(relative), modified).unwrap();
        assert!(state.reload_open_path(&root, relative));
        assert_eq!(state.active_tab().unwrap().text, modified);
        state.revert_ai_changes(&root, relative).unwrap();
        assert_eq!(fs::read_to_string(root.join(relative)).unwrap(), original);
        assert_eq!(state.active_tab().unwrap().text, original);
        fs::remove_dir_all(root).ok();
    }

    #[test]
    fn custom_model_id_survives_fetch_and_drives_active_model() {
        let root = std::env::temp_dir().join(format!(
            "nuts-script-ide-custom-model-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        let mut state = ScriptIdeState::new(&root);
        state.select_model("vendor/custom-route");
        assert_eq!(state.active_model().id, "vendor/custom-route");
        state.apply_fetched_models(vec![AiModelInfo::new(
            "other/model",
            "Other",
            1.0,
            2.0,
            0.5,
        )]);
        assert_eq!(state.settings.model_id, "vendor/custom-route");
        assert_eq!(state.active_model().id, "vendor/custom-route");
        fs::remove_dir_all(root).ok();
    }

    #[test]
    fn orcarouter_fetched_models_bind_to_picker_and_filter() {
        let root = std::env::temp_dir().join(format!(
            "nuts-script-ide-picker-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        let mut state = ScriptIdeState::new(&root);
        state.switch_provider(AiProvider::OrcaRouter);
        state.settings.model_id.clear();

        let mut entries = vec![
            serde_json::json!({
                "id": "deepseek/deepseek-chat",
                "name": "DeepSeek Chat",
                "pricing": { "prompt": "0.00000027", "completion": "0.0000011" }
            }),
            serde_json::json!({
                "id": "anthropic/claude-sonnet-4",
                "name": "Claude Sonnet 4",
                "pricing": { "prompt": "0.000003", "completion": "0.000015" }
            }),
            serde_json::json!({
                "id": "google/gemini-2.5-flash",
                "name": "Gemini 2.5 Flash",
                "pricing": { "prompt": "0.00000015", "completion": "0.0000006" }
            }),
        ];
        for index in 0..212 {
            entries.push(serde_json::json!({
                "id": format!("vendor/model-{index:03}"),
                "name": format!("Vendor Model {index:03}"),
            }));
        }
        let body = serde_json::json!({ "data": entries }).to_string();
        let parsed = nuts_core::parse_models_json_flexible(&body);
        assert_eq!(parsed.len(), 215);
        let expected_ids: Vec<String> = parsed.iter().map(|model| model.id.clone()).collect();

        let (sender, receiver) = std::sync::mpsc::channel();
        state.fetch_receiver = Some(receiver);
        state.fetching_models = true;
        sender.send((AiProvider::OrcaRouter, Ok(parsed))).unwrap();
        drop(sender);
        assert!(state.poll_model_fetch());

        assert_eq!(state.model_fetch_status, Some(Ok(215)));
        assert_eq!(state.picker_models().len(), 215);
        let picker_ids: Vec<String> = state
            .picker_models()
            .iter()
            .map(|model| model.id.clone())
            .collect();
        assert_eq!(picker_ids, expected_ids);
        for query in ["deepseek", "claude", "flash"] {
            let matches = nuts_core::filter_models(state.picker_models(), query);
            assert!(
                !matches.is_empty(),
                "picker query '{query}' returned no matches"
            );
        }
        let active_id = state.active_model().id;
        assert!(
            state
                .picker_models()
                .iter()
                .any(|model| model.id == active_id),
            "active model {active_id} is not bound to the picker list"
        );
        fs::remove_dir_all(root).ok();
    }

    #[test]
    fn finished_event_is_not_reported_as_worker_crash() {
        let root = std::env::temp_dir().join(format!(
            "nuts-script-ide-finished-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        let mut state = ScriptIdeState::new(&root);
        let (sender, receiver) = std::sync::mpsc::channel();
        state.chat_receiver = Some(receiver);
        state.agent_running = true;
        sender.send(AgentEvent::Finished).unwrap();
        drop(sender);
        let effect = state.poll_agent();
        assert!(!state.agent_running);
        assert!(state.error.is_none(), "unexpected error: {:?}", state.error);
        assert!(effect.finished);
        assert!(!state
            .chat_entries
            .iter()
            .any(|entry| matches!(entry, AiChatEntry::System(text) if text.contains("stopped unexpectedly"))));
        fs::remove_dir_all(root).ok();
    }

    #[test]
    fn lua_error_line_parses_runtime_and_syntax_errors() {
        assert_eq!(
            lua_error_line("runtime error: [string \"x\"]:12: bad argument"),
            Some(12)
        );
        assert_eq!(
            lua_error_line("[Lua Error] Entity #1 (assets/scripts/a.lua):7: boom"),
            Some(7)
        );
    }
}
