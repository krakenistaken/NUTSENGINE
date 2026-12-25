//! Editor Tool Host: custom Lua editor windows discovered from
//! `assets/editor_tools/*.lua`.
//!
//! Every tool file runs in its own Lua state exposing three APIs:
//!
//! * `nuts.*` - the shared scene API from `nuts_scripting`.
//! * `editor.*` - selection, play state and dirty markers for the editor.
//! * `ui.*` - immediate-mode `egui` widgets used inside `on_gui()`.
//!
//! `ui.*` calls are recorded during the Lua pass and replayed against the real
//! [`egui::Ui`] afterwards, which keeps the Rust/Lua boundary free of borrowed
//! widget state. Interactive widgets report their value to Lua on the next
//! frame, so clicks and drags are observed a single frame after they happen.
//!
//! Tool files are rescanned and mtime-watched so edits hot-reload live while
//! the editor keeps running.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

use mlua::{Function, Lua, Table, Value};
use nuts_core::{EntityId, InputState, Scene};
use nuts_scripting::{install_api, RuntimeData, ScriptLog};

/// Directory scanned for custom Lua editor tools.
pub const EDITOR_TOOLS_DIR: &str = "assets/editor_tools";

/// Delay between directory rescans that pick up new or deleted tool files.
const RESCAN_INTERVAL: Duration = Duration::from_millis(750);

/// Accent color used for tool errors inside tool tabs.
const ERROR_COLOR: egui::Color32 = egui::Color32::from_rgb(240, 110, 110);

/// Scene and editor state handed to one tool for a single `on_gui()` call.
pub struct ToolContext<'a> {
    /// Active scene: the edit-mode scene or the live Play Mode scene.
    pub scene: &'a mut Scene,
    /// Current input snapshot shared with the `nuts.*` input functions.
    pub input: &'a InputState,
    /// Editor selection, readable and writable through `editor.*`.
    pub selected_entity: &'a mut Option<EntityId>,
    /// True while Play Mode is running or paused.
    pub playing: bool,
    /// Set to `true` when the tool calls `editor.mark_dirty()`.
    pub dirty: &'a mut bool,
}

/// Data used by `editor.*` while a tool `on_gui()` call runs.
struct ToolHostData {
    selected: Option<EntityId>,
    playing: bool,
    dirty: bool,
}

/// A widget recorded by `ui.*` during the Lua pass.
enum UiCommand {
    Heading(String),
    Label(String),
    Separator,
    Button(String),
    Checkbox {
        label: String,
        value: bool,
    },
    Slider {
        label: String,
        value: f32,
        min: f32,
        max: f32,
    },
    DragVec3 {
        label: String,
        value: [f32; 3],
        speed: f32,
    },
    TextEdit {
        label: String,
        text: String,
    },
    ColorEdit {
        label: String,
        value: [f32; 4],
    },
    SameLine,
    BeginHorizontal,
    EndHorizontal,
}

/// Value reported back to Lua for one recorded widget.
#[derive(Clone)]
enum UiResult {
    Bool(bool),
    Number(f32),
    Vec3([f32; 3]),
    Text(String),
    Color([f32; 4]),
}

/// Command buffer shared with `ui.*` through Lua application data.
struct ToolUiData {
    commands: Vec<UiCommand>,
    /// `results[i]` is the value produced by replaying `commands[i]` last frame.
    previous: Vec<Option<UiResult>>,
    cursor: usize,
}

impl ToolUiData {
    fn new(previous: Vec<Option<UiResult>>) -> Self {
        Self {
            commands: Vec::new(),
            previous,
            cursor: 0,
        }
    }

    /// Record one command and consume the previous frame's value for that slot.
    fn record(&mut self, command: UiCommand) -> Option<UiResult> {
        let value = self.previous.get(self.cursor).cloned().flatten();
        self.cursor += 1;
        self.commands.push(command);
        value
    }
}

/// One discovered tool file plus its dedicated Lua state.
struct EditorTool {
    /// File stem, e.g. `grid_spawner`; stable identity used by dock tabs.
    id: String,
    /// Path shown in logs, using forward slashes.
    path: String,
    /// Display title from the script's `tool_name` global.
    title: String,
    modified: Option<SystemTime>,
    error: Option<String>,
    lua: Lua,
    env: Table,
    on_gui: Option<Function>,
    ui_results: Vec<Option<UiResult>>,
}

impl EditorTool {
    fn load(id: String, path: PathBuf) -> Self {
        let path = path.to_string_lossy().replace('\\', "/");
        let lua = Lua::new();
        let env = lua
            .create_table()
            .expect("a fresh Lua state can allocate a table");
        let mut tool = Self {
            title: prettify_tool_id(&id),
            id,
            path,
            modified: None,
            error: None,
            lua,
            env,
            on_gui: None,
            ui_results: Vec::new(),
        };
        tool.reload();
        tool
    }

    /// (Re)load the script from disk. Returns `true` when `on_gui()` is ready.
    fn reload(&mut self) -> bool {
        self.modified = file_mtime(Path::new(&self.path));
        self.error = None;
        self.on_gui = None;
        self.ui_results.clear();

        let lua = &self.lua;
        if let Err(error) = install_api(lua) {
            self.set_error(format!("failed to install the nuts API: {error}"));
            return false;
        }
        if let Err(error) = install_editor_api(lua) {
            self.set_error(format!("failed to install the editor API: {error}"));
            return false;
        }
        if let Err(error) = install_ui_api(lua) {
            self.set_error(format!("failed to install the ui API: {error}"));
            return false;
        }

        let source = match fs::read_to_string(&self.path) {
            Ok(source) => source,
            Err(error) => {
                self.set_error(format!("Failed to read {}: {error}", self.path));
                return false;
            }
        };

        let env = match prepare_env(lua) {
            Ok(env) => env,
            Err(error) => {
                self.set_error(error);
                return false;
            }
        };
        self.env = env.clone();

        if let Err(error) = lua
            .load(&source)
            .set_name(&self.path)
            .set_environment(env)
            .exec()
        {
            self.set_error(format!("Failed to load {}: {error}", self.path));
            return false;
        }

        self.title = read_tool_title(&self.env).unwrap_or_else(|| prettify_tool_id(&self.id));
        self.on_gui = read_on_gui(&self.env);
        if self.on_gui.is_none() {
            self.set_error(format!("{} does not define on_gui()", self.path));
            return false;
        }
        true
    }

    fn set_error(&mut self, message: impl std::fmt::Display) {
        self.error = Some(format!("[Tool Error] {}: {message}", self.path));
    }
}

/// Discovers, hosts and hot-reloads every custom Lua editor tool.
pub struct EditorToolHost {
    directory: PathBuf,
    tools: Vec<EditorTool>,
    last_scan: Option<Instant>,
    elapsed: f32,
}

impl EditorToolHost {
    /// Scan `directory` and load every `*.lua` tool found there.
    pub fn new(directory: impl Into<PathBuf>) -> Self {
        let mut host = Self {
            directory: directory.into(),
            tools: Vec::new(),
            last_scan: Some(Instant::now()),
            elapsed: 0.0,
        };
        host.scan();
        host
    }

    fn directory_label(&self) -> String {
        self.directory.display().to_string().replace('\\', "/")
    }

    /// Startup messages for the editor Console.
    pub fn startup_summary(&self) -> Vec<ScriptLog> {
        let mut logs = vec![ScriptLog::info(format!(
            "Editor tools: {} discovered in {}",
            self.tools.len(),
            self.directory_label()
        ))];
        for tool in &self.tools {
            match &tool.error {
                Some(error) => logs.push(ScriptLog::error(error.clone())),
                None => logs.push(ScriptLog::info(format!(
                    "Loaded editor tool: {} ({})",
                    tool.title, tool.path
                ))),
            }
        }
        logs
    }

    /// `(id, title)` pairs for menus, sorted by tool id.
    pub fn titles(&self) -> Vec<(String, String)> {
        self.tools
            .iter()
            .map(|tool| (tool.id.clone(), tool.title.clone()))
            .collect()
    }

    /// Ids of every discovered tool, sorted.
    pub fn ids(&self) -> Vec<String> {
        self.tools.iter().map(|tool| tool.id.clone()).collect()
    }

    /// Display title for a tool id, falling back to a prettified stem.
    pub fn title_for(&self, id: &str) -> String {
        self.tools
            .iter()
            .find(|tool| tool.id == id)
            .map(|tool| tool.title.clone())
            .unwrap_or_else(|| prettify_tool_id(id))
    }

    /// File path of a discovered tool, using forward slashes.
    pub fn path_for(&self, id: &str) -> Option<String> {
        self.tools
            .iter()
            .find(|tool| tool.id == id)
            .map(|tool| tool.path.clone())
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// Reload every tool from disk; returns log messages.
    pub fn reload_all(&mut self) -> Vec<ScriptLog> {
        self.tools.clear();
        let mut logs = self.scan();
        for tool in &self.tools {
            if let Some(error) = &tool.error {
                logs.push(ScriptLog::error(error.clone()));
            }
        }
        logs.push(ScriptLog::info(format!(
            "Reloaded {} editor tool(s) from {}",
            self.tools.len(),
            self.directory_label()
        )));
        logs
    }

    /// Advance the tool clock, rescan the directory periodically and reload
    /// tool files whose modification time changed. Call once per frame.
    pub fn poll(&mut self, dt: f32) -> Vec<ScriptLog> {
        self.elapsed += dt.max(0.0);
        let mut logs = Vec::new();

        let rescan_due = self
            .last_scan
            .map(|last| last.elapsed() >= RESCAN_INTERVAL)
            .unwrap_or(true);
        if rescan_due {
            self.last_scan = Some(Instant::now());
            logs.extend(self.scan());
        }

        for tool in &mut self.tools {
            let current = file_mtime(Path::new(&tool.path));
            if current == tool.modified {
                continue;
            }
            let path = tool.path.clone();
            if tool.reload() {
                logs.push(ScriptLog::info(format!("Hot-reloaded editor tool: {path}")));
            } else if let Some(error) = &tool.error {
                logs.push(ScriptLog::error(error.clone()));
            }
        }

        logs
    }

    /// Add tools for newly discovered files and drop tools that vanished.
    fn scan(&mut self) -> Vec<ScriptLog> {
        let mut logs = Vec::new();
        let found = scan_paths(&self.directory);

        let mut retained = Vec::new();
        for tool in self.tools.drain(..) {
            if found.iter().any(|(id, _)| *id == tool.id) {
                retained.push(tool);
            } else {
                logs.push(ScriptLog::info(format!(
                    "Editor tool removed: {}",
                    tool.path
                )));
            }
        }
        self.tools = retained;

        for (id, path) in found {
            if self.tools.iter().any(|tool| tool.id == id) {
                continue;
            }
            let tool = EditorTool::load(id, path);
            logs.push(ScriptLog::info(format!(
                "Discovered editor tool: {}",
                tool.path
            )));
            if let Some(error) = &tool.error {
                logs.push(ScriptLog::error(error.clone()));
            }
            self.tools.push(tool);
        }
        self.tools.sort_by(|left, right| left.id.cmp(&right.id));

        logs
    }

    /// Draw one tool tab. Scene, selection and dirty changes flow through
    /// `context`; the returned messages belong in the editor Console.
    pub fn tool_ui(
        &mut self,
        id: &str,
        ui: &mut egui::Ui,
        context: ToolContext<'_>,
    ) -> Vec<ScriptLog> {
        let Some(index) = self.tools.iter().position(|tool| tool.id == id) else {
            ui.weak(format!(
                "Editor tool '{id}' is not available. Use Tools > Reload Editor Tools."
            ));
            return Vec::new();
        };

        let elapsed = self.elapsed;
        let tool = &mut self.tools[index];

        ui.horizontal(|ui| {
            ui.strong(tool.title.clone());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(egui::RichText::new(tool.path.clone()).weak().small());
            });
        });
        ui.separator();

        if let Some(error) = tool.error.clone() {
            ui.colored_label(ERROR_COLOR, error);
        }

        let mut logs = Vec::new();
        let Some(on_gui) = tool.on_gui.clone() else {
            ui.weak("This tool has no on_gui() function.");
            return logs;
        };

        // Lua pass: run on_gui(), recording `ui.*` commands and applying
        // scene/selection changes through application data.
        let scene = std::mem::replace(context.scene, Scene::empty());
        let mut runtime_data = RuntimeData::new(scene, context.input.clone());
        runtime_data.set_elapsed_time(elapsed);

        let lua = &tool.lua;
        lua.set_app_data(runtime_data);
        lua.set_app_data(ToolHostData {
            selected: *context.selected_entity,
            playing: context.playing,
            dirty: false,
        });
        lua.set_app_data(ToolUiData::new(std::mem::take(&mut tool.ui_results)));

        let tool_error = match on_gui.call::<()>(()) {
            Ok(()) => None,
            Err(error) => {
                let message = format!("[Tool Error] {}: {error}", tool.path);
                logs.push(ScriptLog::error(message.clone()));
                Some(message)
            }
        };

        let mut commands = Vec::new();
        if let Some(mut data) = lua.app_data_mut::<ToolUiData>() {
            commands = std::mem::take(&mut data.commands);
        }
        let _ = lua.remove_app_data::<ToolUiData>();

        let mut scene_back = Scene::empty();
        if let Some(mut data) = lua.app_data_mut::<RuntimeData>() {
            if let Some(scene) = data.take_scene() {
                scene_back = scene;
            }
            logs.extend(data.take_logs());
        }
        let _ = lua.remove_app_data::<RuntimeData>();
        *context.scene = scene_back;

        if let Some(data) = lua.app_data_mut::<ToolHostData>() {
            *context.selected_entity = data.selected;
            *context.dirty |= data.dirty;
        }
        let _ = lua.remove_app_data::<ToolHostData>();

        // Replay pass: draw the recorded widgets into the real Ui and keep
        // their values for the next Lua pass. The tool body scrolls so long
        // panels stay usable inside short dock tabs.
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                tool.ui_results = replay_commands(ui, &commands);

                if let Some(error) = tool_error {
                    ui.colored_label(ERROR_COLOR, error);
                }
            });

        logs
    }
}

/// Human-readable title for a tool id (`grid_spawner` -> `Grid Spawner`).
pub fn prettify_tool_id(id: &str) -> String {
    let mut title = String::with_capacity(id.len());
    for word in id.split(['_', '-', ' ']).filter(|word| !word.is_empty()) {
        if !title.is_empty() {
            title.push(' ');
        }
        let mut characters = word.chars();
        if let Some(first) = characters.next() {
            title.extend(first.to_uppercase());
            title.extend(characters);
        }
    }
    if title.is_empty() {
        return id.to_owned();
    }
    title
}

/// Every `*.lua` file in `directory`, sorted by file stem.
fn scan_paths(directory: &Path) -> Vec<(String, PathBuf)> {
    let mut found = Vec::new();
    let Ok(entries) = fs::read_dir(directory) else {
        return found;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let is_lua = path
            .extension()
            .and_then(|extension| extension.to_str())
            .map(|extension| extension.eq_ignore_ascii_case("lua"))
            .unwrap_or(false);
        if !is_lua {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|stem| stem.to_str()) else {
            continue;
        };
        found.push((stem.to_owned(), path));
    }
    found.sort_by(|(left, _), (right, _)| left.cmp(right));
    found
}

fn file_mtime(path: &Path) -> Option<SystemTime> {
    fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
}

/// Create the tool environment whose `__index` falls back to the real globals.
fn prepare_env(lua: &Lua) -> Result<Table, String> {
    let env = lua
        .create_table()
        .map_err(|error| format!("failed to create the script environment: {error}"))?;
    let metatable = lua
        .create_table()
        .map_err(|error| format!("failed to create the environment metatable: {error}"))?;
    metatable
        .set("__index", lua.globals())
        .map_err(|error| format!("failed to link the script environment: {error}"))?;
    env.set_metatable(Some(metatable));
    Ok(env)
}

fn read_tool_title(env: &Table) -> Option<String> {
    match env.get::<Value>("tool_name") {
        Ok(Value::String(text)) => text.to_str().ok().map(|value| value.to_owned()),
        _ => None,
    }
}

fn read_on_gui(env: &Table) -> Option<Function> {
    env.get::<Option<Function>>("on_gui").ok().flatten()
}

fn with_runtime_data<R>(
    lua: &Lua,
    action: impl FnOnce(&mut RuntimeData) -> mlua::Result<R>,
) -> mlua::Result<R> {
    let mut data = lua.app_data_mut::<RuntimeData>().ok_or_else(|| {
        mlua::Error::runtime("nuts.* is only available while a tool callback is running")
    })?;
    action(&mut data)
}

fn with_tool_data<R>(lua: &Lua, action: impl FnOnce(&mut ToolHostData) -> R) -> mlua::Result<R> {
    let mut data = lua.app_data_mut::<ToolHostData>().ok_or_else(|| {
        mlua::Error::runtime("editor.* is only available while a tool callback is running")
    })?;
    Ok(action(&mut data))
}

fn with_ui_data<R>(lua: &Lua, action: impl FnOnce(&mut ToolUiData) -> R) -> mlua::Result<R> {
    let mut data = lua
        .app_data_mut::<ToolUiData>()
        .ok_or_else(|| mlua::Error::runtime("ui.* may only be called from on_gui()"))?;
    Ok(action(&mut data))
}

/// Install the `editor.*` table used to reach the editor from Lua.
fn install_editor_api(lua: &Lua) -> mlua::Result<()> {
    let editor = lua.create_table()?;

    editor.set(
        "selected_entity",
        lua.create_function(|lua, ()| with_tool_data(lua, |data| data.selected.map(|id| id.0)))?,
    )?;

    editor.set(
        "set_selected_entity",
        lua.create_function(|lua, id: Option<u64>| {
            if let Some(value) = id {
                let exists = with_runtime_data(lua, |data| {
                    Ok(data.scene()?.find_by_id(EntityId(value)).is_some())
                })?;
                if !exists {
                    return Err(mlua::Error::runtime(format!(
                        "entity #{value} does not exist"
                    )));
                }
            }
            with_tool_data(lua, |data| {
                data.selected = id.map(EntityId);
            })
        })?,
    )?;

    editor.set(
        "is_playing",
        lua.create_function(|lua, ()| with_tool_data(lua, |data| data.playing))?,
    )?;

    editor.set(
        "entity_count",
        lua.create_function(|lua, ()| {
            with_runtime_data(lua, |data| Ok(data.scene()?.entity_count()))
        })?,
    )?;

    editor.set(
        "all_entities",
        lua.create_function(|lua, ()| {
            let ids = with_runtime_data(lua, |data| Ok(data.scene()?.entity_ids()))?;
            let table = lua.create_table()?;
            for (index, id) in ids.iter().enumerate() {
                table.set(index + 1, id.0)?;
            }
            Ok(table)
        })?,
    )?;

    editor.set(
        "set_parent",
        lua.create_function(|lua, (child, parent): (u64, Option<u64>)| {
            with_runtime_data(lua, |data| {
                let scene = data.scene_mut()?;
                if scene.find_by_id(EntityId(child)).is_none() {
                    return Err(mlua::Error::runtime(format!(
                        "entity #{child} does not exist"
                    )));
                }
                if let Some(parent) = parent {
                    if scene.find_by_id(EntityId(parent)).is_none() {
                        return Err(mlua::Error::runtime(format!(
                            "parent entity #{parent} does not exist"
                        )));
                    }
                }
                if !scene.set_parent(EntityId(child), parent.map(EntityId)) {
                    return Err(mlua::Error::runtime(
                        "parent link rejected: self-parenting and cycles are not allowed",
                    ));
                }
                Ok(())
            })
        })?,
    )?;

    editor.set(
        "mark_dirty",
        lua.create_function(|lua, ()| with_tool_data(lua, |data| data.dirty = true))?,
    )?;

    lua.globals().set("editor", editor)?;
    Ok(())
}

/// Install the recording `ui.*` table used inside `on_gui()`.
fn install_ui_api(lua: &Lua) -> mlua::Result<()> {
    let ui = lua.create_table()?;

    ui.set(
        "heading",
        lua.create_function(|lua, text: String| {
            with_ui_data(lua, |data| {
                data.record(UiCommand::Heading(text));
            })
        })?,
    )?;

    ui.set(
        "label",
        lua.create_function(|lua, text: String| {
            with_ui_data(lua, |data| {
                data.record(UiCommand::Label(text));
            })
        })?,
    )?;

    ui.set(
        "separator",
        lua.create_function(|lua, ()| {
            with_ui_data(lua, |data| {
                data.record(UiCommand::Separator);
            })
        })?,
    )?;

    ui.set(
        "button",
        lua.create_function(|lua, text: String| {
            with_ui_data(lua, |data| {
                matches!(
                    data.record(UiCommand::Button(text)),
                    Some(UiResult::Bool(true))
                )
            })
        })?,
    )?;

    ui.set(
        "checkbox",
        lua.create_function(|lua, (label, value): (String, bool)| {
            let fallback = value;
            with_ui_data(lua, move |data| {
                match data.record(UiCommand::Checkbox { label, value }) {
                    Some(UiResult::Bool(checked)) => checked,
                    _ => fallback,
                }
            })
        })?,
    )?;

    ui.set(
        "slider",
        lua.create_function(|lua, (label, value, min, max): (String, f32, f32, f32)| {
            let fallback = value;
            with_ui_data(lua, move |data| {
                match data.record(UiCommand::Slider {
                    label,
                    value,
                    min,
                    max,
                }) {
                    Some(UiResult::Number(result)) if result.is_finite() => result,
                    _ => fallback,
                }
            })
        })?,
    )?;

    ui.set(
        "drag_vec3",
        lua.create_function(
            |lua, (label, x, y, z, speed): (String, f32, f32, f32, Option<f32>)| {
                let fallback = [x, y, z];
                let speed = speed.unwrap_or(0.05).max(0.0001);
                with_ui_data(lua, move |data| {
                    match data.record(UiCommand::DragVec3 {
                        label,
                        value: fallback,
                        speed,
                    }) {
                        Some(UiResult::Vec3(value)) => (value[0], value[1], value[2]),
                        _ => (fallback[0], fallback[1], fallback[2]),
                    }
                })
            },
        )?,
    )?;

    ui.set(
        "text_edit",
        lua.create_function(|lua, (label, text): (String, String)| {
            let fallback = text.clone();
            with_ui_data(lua, move |data| {
                match data.record(UiCommand::TextEdit { label, text }) {
                    Some(UiResult::Text(result)) => result,
                    _ => fallback,
                }
            })
        })?,
    )?;

    ui.set(
        "color_edit",
        lua.create_function(|lua, (label, r, g, b, a): (String, f32, f32, f32, f32)| {
            let fallback = [r, g, b, a];
            with_ui_data(lua, move |data| {
                match data.record(UiCommand::ColorEdit {
                    label,
                    value: fallback,
                }) {
                    Some(UiResult::Color(value)) => (value[0], value[1], value[2], value[3]),
                    _ => (fallback[0], fallback[1], fallback[2], fallback[3]),
                }
            })
        })?,
    )?;

    ui.set(
        "same_line",
        lua.create_function(|lua, ()| {
            with_ui_data(lua, |data| {
                data.record(UiCommand::SameLine);
            })
        })?,
    )?;

    ui.set(
        "horizontal",
        lua.create_function(|lua, callback: Function| {
            with_ui_data(lua, |data| {
                data.record(UiCommand::BeginHorizontal);
            })?;
            let outcome = callback.call::<()>(());
            with_ui_data(lua, |data| {
                data.record(UiCommand::EndHorizontal);
            })?;
            outcome
        })?,
    )?;

    lua.globals().set("ui", ui)?;
    Ok(())
}

/// Draw the recorded commands into the real Ui, returning one value per
/// command (aligned by index) for the next Lua pass.
fn replay_commands(ui: &mut egui::Ui, commands: &[UiCommand]) -> Vec<Option<UiResult>> {
    let mut results = Vec::with_capacity(commands.len());
    let mut index = 0;
    replay_until(ui, commands, &mut index, &mut results, false);
    results.resize(commands.len(), None);
    results
}

/// Should this command end a `ui.same_line()` run and start a new row?
fn breaks_same_line(command: &UiCommand) -> bool {
    matches!(
        command,
        UiCommand::Heading(_)
            | UiCommand::Separator
            | UiCommand::BeginHorizontal
            | UiCommand::EndHorizontal
    )
}

/// Draw commands until the end of the list or of the current group.
///
/// With `stop_on_break`, drawing also stops at the next section break, which
/// is how `ui.same_line()` keeps the widgets that follow on one row.
fn replay_until(
    ui: &mut egui::Ui,
    commands: &[UiCommand],
    index: &mut usize,
    results: &mut Vec<Option<UiResult>>,
    stop_on_break: bool,
) {
    while *index < commands.len() {
        let command = &commands[*index];
        if stop_on_break && breaks_same_line(command) {
            return;
        }
        *index += 1;

        match command {
            UiCommand::Heading(text) => {
                ui.heading(text);
                results.push(None);
            }
            UiCommand::Label(text) => {
                ui.label(text);
                results.push(None);
            }
            UiCommand::Separator => {
                ui.separator();
                results.push(None);
            }
            UiCommand::Button(text) => {
                let clicked = ui.button(text).clicked();
                results.push(Some(UiResult::Bool(clicked)));
            }
            UiCommand::Checkbox { label, value } => {
                let mut checked = *value;
                ui.checkbox(&mut checked, label);
                results.push(Some(UiResult::Bool(checked)));
            }
            UiCommand::Slider {
                label,
                value,
                min,
                max,
            } => {
                let mut current = *value;
                let (min, max) = if min <= max {
                    (*min, *max)
                } else {
                    (*max, *min)
                };
                ui.add(
                    egui::Slider::new(&mut current, min..=max)
                        .text(label)
                        .clamping(egui::SliderClamping::Always),
                );
                results.push(Some(UiResult::Number(current)));
            }
            UiCommand::DragVec3 {
                label,
                value,
                speed,
            } => {
                let mut current = glam::Vec3::from_array(*value);
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(label).weak());
                    ui.add(
                        egui::DragValue::new(&mut current.x)
                            .speed(*speed)
                            .prefix("X "),
                    );
                    ui.add(
                        egui::DragValue::new(&mut current.y)
                            .speed(*speed)
                            .prefix("Y "),
                    );
                    ui.add(
                        egui::DragValue::new(&mut current.z)
                            .speed(*speed)
                            .prefix("Z "),
                    );
                });
                results.push(Some(UiResult::Vec3(current.to_array())));
            }
            UiCommand::TextEdit { label, text } => {
                let mut current = text.clone();
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(label).weak());
                    ui.text_edit_singleline(&mut current);
                });
                results.push(Some(UiResult::Text(current)));
            }
            UiCommand::ColorEdit { label, value } => {
                let mut current = *value;
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(label).weak());
                    ui.color_edit_button_rgba_unmultiplied(&mut current);
                });
                results.push(Some(UiResult::Color(current)));
            }
            UiCommand::SameLine => {
                // egui 0.36 has no `Ui::same_line`, so the widgets that follow
                // are laid out together in one horizontal row.
                let start = results.len();
                *index += 1;
                ui.horizontal(|ui| replay_until(ui, commands, index, results, true));
                results.insert(start, None);
            }
            UiCommand::BeginHorizontal => {
                results.push(None);
                ui.horizontal(|ui| replay_until(ui, commands, index, results, false));
            }
            UiCommand::EndHorizontal => {
                results.push(None);
                return;
            }
        }
    }
}
