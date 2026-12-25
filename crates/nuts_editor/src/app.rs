use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use egui_dock::{DockArea, DockState, TabViewer};
use glam::{EulerRot, Mat4, Quat, Vec2, Vec3};
use nuts_core::{
    clear_character_cache, copy_asset_to_folder, create_animator_asset, create_folder,
    create_scene_asset, create_script_asset, delete_asset, duplicate_asset, export_game_bundle,
    generate_normal_map_for_asset, import_file_to_folder, invalidate_animator_cache,
    invalidate_character_cache, load_character_cached, move_asset_to_folder, rename_asset,
    AlphaMode, AnchorPreset, AnimationClip, AnimatorComponent, AnimatorCondition,
    AnimatorControllerAsset, AnimatorLayer, AnimatorMotion, AnimatorParamValue, AnimatorState,
    AnimatorTransition, AssetCatalog, AssetEntry, AssetKind, Blend1DEntry, BodyType, BuildReport,
    BuildTarget, Camera, CameraComponent, CanvasRenderMode, CanvasScaleMode, CharacterAsset,
    CharacterComponent, Collider, ColliderHandleId, ColliderShape, CollisionDetectionMode,
    ColorGradient, ConditionOp, EditHistory, EmitterShape, EntityId, FlyCameraController,
    GameManifest, GridAxis, GridConstraint, HistoryState, InputState, LayoutGroupKind,
    LightComponent, LightKind, LuaScript, LuaScriptValue, MaterialAsset, MeshRenderer,
    MouseButton as InputMouseButton, Name, NormalGenParams, NutHubProject, OrbitCameraController,
    ParticleBlendMode, ParticleBurst, ParticleConfig, ParticleEmitter, ParticleRenderMode,
    PostProcessVolume, Prefab, PrimitiveKind, ProjectionMode, Ray, RectTransform,
    ResolvedUiElement, RigidBody, RigidbodyInterpolation, Scene, SceneData, SculptTool,
    ShadingModel, ShadowFilterMode, SimulationSpace, SizeCurveMode, TerrainBrush, TerrainBrushAxis,
    TerrainComponent, TerrainLayer, TerrainToolCategory, TextAlignment, TonemappingMode, Transform,
    UiButton, UiCanvas, UiEvent, UiFillMethod, UiImage, UiImageType, UiLayoutElement,
    UiLayoutGroup, UiSlider, UiText, UiToggle, WaterComponent, WorldTransform, ASSETS_ROOT,
    DEFAULT_FOV_Y, DEFAULT_ORTHO_SIZE, DEFAULT_SCENE_PATH, ENGINE_NAME, GAME_MANIFEST_FILE,
    VERSION,
};
use nuts_renderer::{
    BoneGizmoLine, CameraBasis, ColliderWireframe, EmitterWireframe, FrameStatus, GpuContext,
    LightGizmoItem, OffscreenTarget, ParticleRenderBatch, RenderItem, RenderStats,
    RenderedParticle, SceneRenderer, TerrainDraw, WaterDraw, WorldUiCanvas,
};
use nuts_scripting::{
    discover_public_variables, PublicVariable, PublicVariableKind, ScriptLog, ScriptLogLevel,
    ScriptRuntime,
};
use winit::application::ApplicationHandler;
use winit::event::{
    DeviceEvent, ElementState, MouseButton as WinitMouseButton, MouseScrollDelta, WindowEvent,
};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::dock::{default_layout, Tab};
use crate::fps::FrameStats;
use crate::logs::{EditorLog, LogLevel};
use crate::thumbnails::ThumbnailCache;
use crate::tools::{EditorToolHost, ToolContext, EDITOR_TOOLS_DIR};

#[path = "anim_editor.rs"]
mod anim_editor;

#[path = "animator_editor.rs"]
mod animator_editor;

#[path = "script_ide.rs"]
mod script_ide;

#[derive(Default)]
struct ScriptIdeActions {
    open_path: Option<String>,
    create_script: Option<String>,
    save: bool,
    save_and_reload: bool,
    verify: bool,
    accept_ai: Option<String>,
    revert_ai: Option<String>,
    refresh_explorer: bool,
    fetch_models: bool,
    send_prompt: bool,
    stop_agent: bool,
    reset_chat: bool,
    apply_lua: Option<String>,
}

/// A standalone OS window hosting the Lua Script IDE.
///
/// It shares the editor's `wgpu::Instance`, `Device` and `Queue` so the IDE can
/// inspect the live scene and hot-reload scripts without cross-process state.
struct IdeWindowHost {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
}

fn script_ide_tree_ui(
    ui: &mut egui::Ui,
    nodes: &[script_ide::ProjectNode],
    selected: &mut Option<String>,
    open: &mut Option<String>,
) {
    for node in nodes {
        if node.is_dir {
            let default_open =
                node.relative_path == "assets" || node.relative_path == "assets/scripts";
            let header = egui::CollapsingHeader::new(node.name.clone())
                .id_salt(("script-ide-tree", node.relative_path.as_str()))
                .default_open(default_open);
            header.show(ui, |ui| {
                script_ide_tree_ui(ui, &node.children, selected, open);
            });
        } else {
            let icon = if node.name.ends_with(".lua") {
                "[LUA]"
            } else if node.name.ends_with(".nutscene") {
                "[SCN]"
            } else if node.name.ends_with(".rs") {
                "[RS]"
            } else if node.name.ends_with(".png")
                || node.name.ends_with(".jpg")
                || node.name.ends_with(".jpeg")
            {
                "[IMG]"
            } else {
                "[FILE]"
            };
            let is_selected = selected.as_deref() == Some(node.relative_path.as_str());
            if ui
                .selectable_label(is_selected, format!("{icon} {}", node.name))
                .clicked()
            {
                *selected = Some(node.relative_path.clone());
                *open = Some(node.relative_path.clone());
            }
        }
    }
}

/// Truncate text to a character budget, appending an ellipsis when shortened.
fn truncate_chars(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_owned();
    }
    let keep = max_chars.saturating_sub(3);
    let mut output: String = text.chars().take(keep).collect();
    output.push_str("...");
    output
}

/// Filter the project tree by a case-insensitive substring and optional
/// "scripts only" mode. Directories are kept when any child survives.
fn filter_script_ide_tree(
    nodes: &[script_ide::ProjectNode],
    query: &str,
    scripts_only: bool,
) -> Vec<script_ide::ProjectNode> {
    let needle = query.trim().to_lowercase();
    fn visit(
        node: &script_ide::ProjectNode,
        needle: &str,
        scripts_only: bool,
    ) -> Option<script_ide::ProjectNode> {
        if node.is_dir {
            let children: Vec<script_ide::ProjectNode> = node
                .children
                .iter()
                .filter_map(|child| visit(child, needle, scripts_only))
                .collect();
            if children.is_empty() && !node.name.to_lowercase().contains(needle) {
                return None;
            }
            return Some(script_ide::ProjectNode {
                name: node.name.clone(),
                relative_path: node.relative_path.clone(),
                is_dir: true,
                children,
            });
        }
        if scripts_only && !node.name.ends_with(".lua") {
            return None;
        }
        if !needle.is_empty() && !node.name.to_lowercase().contains(needle) {
            return None;
        }
        Some(node.clone())
    }
    nodes
        .iter()
        .filter_map(|node| visit(node, &needle, scripts_only))
        .collect()
}

/// Collect `.lua` file paths from a project tree for the editor quick-open list.
fn collect_lua_files(nodes: &[script_ide::ProjectNode], output: &mut Vec<String>) {
    for node in nodes {
        if node.is_dir {
            collect_lua_files(&node.children, output);
        } else if node.name.ends_with(".lua") {
            output.push(node.relative_path.clone());
        }
    }
}

/// Fixed world-space size of the camera gizmo. It intentionally does not scale
/// with distance; a distant camera becomes small or invisible instead of
/// inflating to remain screen-sized.
const CAMERA_GIZMO_WORLD_SCALE: f32 = 0.4;

/// Quiet time after the last scene change before it is pushed to undo history.
const HISTORY_COMMIT_DELAY: Duration = Duration::from_millis(350);

/// Aspect-ratio presets available in the dedicated Game view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GameAspectRatio {
    FreeAspect,
    Aspect16x9,
    Aspect16x10,
    FullHd16x9,
    MobilePortrait9x16,
    Classic4x3,
}

impl GameAspectRatio {
    const ALL: [Self; 6] = [
        Self::FreeAspect,
        Self::Aspect16x9,
        Self::Aspect16x10,
        Self::FullHd16x9,
        Self::MobilePortrait9x16,
        Self::Classic4x3,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::FreeAspect => "Free Aspect",
            Self::Aspect16x9 => "16:9 Landscape",
            Self::Aspect16x10 => "16:10 Landscape",
            Self::FullHd16x9 => "1920×1080 (Full HD 16:9)",
            Self::MobilePortrait9x16 => "9:16 Mobile Portrait",
            Self::Classic4x3 => "4:3 Classic",
        }
    }

    fn aspect(self) -> Option<f32> {
        match self {
            Self::FreeAspect => None,
            Self::Aspect16x9 | Self::FullHd16x9 => Some(16.0 / 9.0),
            Self::Aspect16x10 => Some(16.0 / 10.0),
            Self::MobilePortrait9x16 => Some(9.0 / 16.0),
            Self::Classic4x3 => Some(4.0 / 3.0),
        }
    }
}

/// Fit an aspect-ratio-constrained game rect inside a dock panel.
///
/// `FreeAspect` uses the entire available panel. Fixed aspect modes produce a
/// centered letterbox (landscape) or pillarbox (portrait) rectangle.
fn compute_aspect_fitted_rect(
    available_rect: egui::Rect,
    aspect_mode: GameAspectRatio,
) -> egui::Rect {
    let Some(target_aspect) = aspect_mode.aspect() else {
        return available_rect;
    };
    let available_aspect = available_rect.width().max(0.0) / available_rect.height().max(1.0e-4);
    let (width, height) = if available_aspect > target_aspect {
        (
            available_rect.height() * target_aspect,
            available_rect.height(),
        )
    } else {
        (
            available_rect.width(),
            available_rect.width() / target_aspect,
        )
    };
    egui::Rect::from_center_size(available_rect.center(), egui::vec2(width, height))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlayState {
    Stopped,
    Playing,
    Paused,
}

impl PlayState {
    fn label(self) -> &'static str {
        match self {
            Self::Stopped => "Stopped",
            Self::Playing => "Playing",
            Self::Paused => "Paused",
        }
    }

    fn color(self) -> egui::Color32 {
        match self {
            Self::Stopped => egui::Color32::from_rgb(155, 160, 170),
            Self::Playing => egui::Color32::from_rgb(100, 210, 130),
            Self::Paused => egui::Color32::from_rgb(235, 185, 90),
        }
    }

    fn accent(self) -> egui::Color32 {
        match self {
            Self::Stopped => egui::Color32::from_rgb(105, 55, 55),
            Self::Playing => egui::Color32::from_rgb(42, 112, 66),
            Self::Paused => egui::Color32::from_rgb(120, 88, 32),
        }
    }
}

/// Panel that currently owns selection and clipboard shortcuts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EditorPanel {
    Hierarchy,
    Assets,
    Viewport,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClipboardShortcut {
    Copy,
    Paste,
}

/// Active transform tool drawn in the Scene Viewport.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GizmoMode {
    Select,
    Move,
    Rotate,
    Scale,
    Rect,
}

impl GizmoMode {
    /// Every mode in toolbar order.
    const ALL: [Self; 5] = [
        Self::Select,
        Self::Move,
        Self::Rotate,
        Self::Scale,
        Self::Rect,
    ];

    /// Toolbar label including the keyboard shortcut.
    fn label(self) -> &'static str {
        match self {
            Self::Select => "Select (Q)",
            Self::Move => "Move (W)",
            Self::Rotate => "Rotate (E)",
            Self::Scale => "Scale (R)",
            Self::Rect => "Rect (T)",
        }
    }

    /// Plain name used in Console messages.
    fn name(self) -> &'static str {
        match self {
            Self::Select => "Select",
            Self::Move => "Move",
            Self::Rotate => "Rotate",
            Self::Scale => "Scale",
            Self::Rect => "Rect",
        }
    }

    /// Keyboard shortcut that activates this mode while the viewport is focused.
    fn shortcut(self) -> egui::Key {
        match self {
            Self::Select => egui::Key::Q,
            Self::Move => egui::Key::W,
            Self::Rotate => egui::Key::E,
            Self::Scale => egui::Key::R,
            Self::Rect => egui::Key::T,
        }
    }
}

/// Handle radius in points used when hit-testing gizmo axes.
const GIZMO_HANDLE_RADIUS: f32 = 7.0;
/// Grab radius in points around the arrow heads and box tips.
///
/// Tips are the primary grab target, so they are more forgiving than the thin
/// axis shafts.
const GIZMO_TIP_RADIUS: f32 = 12.0;
/// Radius of the centre handle in points (uniform scale, screen-space move).
const GIZMO_CENTER_RADIUS: f32 = 9.0;
/// Grab radius in points around the plane squares.
const GIZMO_PLANE_RADIUS: f32 = 10.0;
/// Distance of a plane square from the origin, as a fraction of the gizmo size.
const GIZMO_PLANE_OFFSET: f32 = 0.34;
/// Radius of the screen-space rotation ring relative to the axis rings.
const GIZMO_SCREEN_RING_SCALE: f32 = 1.2;
/// Number of samples used to draw and hit-test rotation rings.
const GIZMO_RING_SEGMENTS: usize = 48;

/// One interactive gizmo handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GizmoHandle {
    /// A world axis: `0` = X, `1` = Y, `2` = Z.
    Axis(usize),
    /// A world plane named by its normal axis: `0` = YZ, `1` = XZ, `2` = XY.
    Plane(usize),
    /// View-plane handle: screen-space move, screen-space rotate, uniform scale.
    Screen,
}

impl GizmoHandle {
    /// Axis index for [`GizmoHandle::Axis`], `None` for other handles.
    fn axis(self) -> Option<usize> {
        match self {
            Self::Axis(axis) => Some(axis),
            Self::Plane(_) | Self::Screen => None,
        }
    }
}

#[derive(Debug, Clone)]
struct GizmoSelection {
    entity: EntityId,
    local: Transform,
    world_position: Vec3,
    parent_inverse: Mat4,
}

/// In-progress gizmo drag.
///
/// The transform captured at drag start makes dragging absolute: the handle
/// follows the pointer instead of accumulating per-frame deltas.
#[derive(Debug, Clone)]
struct GizmoDrag {
    mode: GizmoMode,
    handle: GizmoHandle,
    /// Every selected root and its transform at drag start.
    selection: Vec<GizmoSelection>,
    /// World pivot for the whole selection (the active entity origin).
    pivot: Vec3,
    /// Screen position of the entity origin when the drag began.
    origin_screen: egui::Pos2,
    /// Screen-space direction of the dragged axis at drag start.
    axis_screen: egui::Vec2,
    /// World length represented by the drawn gizmo.
    gizmo_scale: f32,
    /// Projection parameter, radius or screen angle at drag start.
    start_value: f32,
    /// Sign mapping screen rotation to positive rotation around the axis.
    facing: f32,
    /// World-space rotation axis for rotate handles.
    world_axis: Vec3,
    /// Plane used by plane and screen-space move handles.
    plane_normal: Vec3,
    /// Point on the world plane used for plane and screen-space drags.
    plane_point: Vec3,
    /// Ray/plane hit at drag start; plane drags keep this fixed.
    start_world: Vec3,
    /// False when a plane was edge-on and could not be intersected.
    plane_valid: bool,
}

/// One collider resize handle in world space.
#[derive(Debug, Clone, Copy)]
struct ColliderHandleWorld {
    id: ColliderHandleId,
    position: Vec3,
    /// Unit world-space axis the handle is dragged along.
    axis: Vec3,
    /// World units represented by one local collider unit on this axis.
    axis_scale: f32,
}

/// In-progress Unity-style collider handle drag.
///
/// The collider captured at drag start is always used as the baseline, so
/// dragging back and forth cannot accumulate floating-point drift.
#[derive(Debug, Clone)]
struct ColliderHandleDragState {
    entity: EntityId,
    handle: ColliderHandleId,
    initial_collider: Collider,
    /// World position of the handle when the drag began.
    drag_origin_world: Vec3,
    /// Unit world-space axis the handle follows.
    drag_axis_world: Vec3,
    /// Closest ray parameter on the drag axis at drag start.
    start_axis_t: f32,
    /// World length of one local unit along the dragged axis.
    axis_scale: f32,
}

#[derive(Debug, Clone, Copy)]
enum LightPreset {
    Directional,
    Point,
    Spot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UiElementKind {
    Canvas,
    Panel,
    Text,
    Image,
    Button,
    Slider,
    Toggle,
    HorizontalPanel,
    VerticalPanel,
    GridPanel,
}

#[derive(Debug, Clone)]
enum HierarchyAction {
    CreateEmpty,
    CreateCamera,
    CreatePostProcessVolume { global: bool },
    CreatePrimitive(PrimitiveKind),
    CreateModel(String),
    CreateParticles,
    CreateTerrain,
    CreateWater,
    CreateLight(LightPreset),
    CreateUi(UiElementKind),
    Copy(EntityId),
    Paste(Option<EntityId>),
    Duplicate(EntityId),
    Focus(EntityId),
    BeginRename(EntityId),
    Rename(EntityId, String),
    Delete(EntityId),
}

fn hierarchy_ui_menu(ui: &mut egui::Ui, action: &mut Option<HierarchyAction>) {
    for (kind, label) in [
        (UiElementKind::Canvas, "+ UI Canvas"),
        (UiElementKind::Panel, "+ UI Panel"),
        (UiElementKind::Text, "+ UI Text"),
        (UiElementKind::Image, "+ UI Image"),
        (UiElementKind::Button, "+ UI Button"),
        (UiElementKind::Slider, "+ UI Slider"),
        (UiElementKind::Toggle, "+ UI Checkbox (Toggle)"),
        (
            UiElementKind::HorizontalPanel,
            "+ UI Horizontal Layout Panel",
        ),
        (UiElementKind::VerticalPanel, "+ UI Vertical Layout Panel"),
        (UiElementKind::GridPanel, "+ UI Grid Layout Panel"),
    ] {
        if ui.button(label).clicked() {
            *action = Some(HierarchyAction::CreateUi(kind));
            ui.close();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RectHandle {
    TopLeft,
    Top,
    TopRight,
    Right,
    BottomRight,
    Bottom,
    BottomLeft,
    Left,
    Move,
}

struct RectDragState {
    entity: EntityId,
    canvas: EntityId,
    handle: RectHandle,
    start_ui: Vec2,
    start_rect: RectTransform,
}

struct UiDragState {
    entity: EntityId,
    canvas: EntityId,
    start_ui: Vec2,
    start_position: Vec2,
}

#[derive(Debug, Clone, Copy)]
struct TerrainStroke {
    entity: EntityId,
    last_local: Vec3,
    /// Grab keeps this first surface point fixed for the whole stroke.
    grab_anchor: Vec3,
    /// Camera-facing plane normal in terrain-local space.
    plane_normal: Vec3,
    grab_last_plane: Vec3,
}

#[derive(Debug, Clone, Copy)]
struct TerrainHover {
    entity: EntityId,
    local_pos: Vec3,
    normal: Vec3,
}

/// Actions queued by the Assets browser context menus.
#[derive(Debug, Clone)]
enum AssetAction {
    Copy(String),
    Paste,
    Duplicate(String),
    BeginRename(String),
    Delete(String),
    NewFolder,
    NewScene,
    NewScript,
    NewMaterial,
    NewAnimator,
    Import,
    Refresh,
    GenerateNormalMap(String),
    GenerateAndAssignNormalMap(String),
    AssignNormalMap(String),
    OpenInScriptIde(String),
}

/// Actions queued by the folder-tree context menus.
#[derive(Debug, Clone)]
enum TreeAction {
    Asset(AssetAction),
    Rename(String),
    NewFolderIn(String),
    ImportInto(String),
}

/// Tree-row metrics and guide-line color.
const TREE_INDENT: f32 = 14.0;
const TREE_ROW_HEIGHT: f32 = 20.0;
const TREE_LINE_COLOR: egui::Color32 = egui::Color32::from_rgb(105, 105, 105);

/// Small colored marker used for file rows in the folder tree.
fn asset_kind_color(kind: AssetKind) -> egui::Color32 {
    match kind {
        AssetKind::Folder => egui::Color32::from_rgb(200, 200, 200),
        AssetKind::Model3D => egui::Color32::from_rgb(235, 168, 84),
        AssetKind::Character => egui::Color32::from_rgb(142, 194, 255),
        AssetKind::Texture2D => egui::Color32::from_rgb(112, 198, 138),
        AssetKind::Scene => egui::Color32::from_rgb(108, 162, 240),
        AssetKind::ParticleEffect => egui::Color32::from_rgb(255, 120, 200),
        AssetKind::Prefab => egui::Color32::from_rgb(120, 210, 235),
        AssetKind::Material => egui::Color32::from_rgb(255, 196, 92),
        AssetKind::Animator => egui::Color32::from_rgb(240, 160, 200),
        AssetKind::Script => egui::Color32::from_rgb(196, 148, 240),
        AssetKind::Other => egui::Color32::from_rgb(150, 150, 150),
    }
}

/// Label + drag value helper for particle modules.
fn labeled_drag(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut f32,
    speed: f32,
    min: f32,
    max: f32,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(label);
        changed |= ui
            .add(egui::DragValue::new(value).speed(speed).range(min..=max))
            .changed();
    });
    changed
}

/// Two drag values editing a min/max range.
fn range_value_editor(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut nuts_core::RangeValue,
    speed: f32,
    limits: std::ops::RangeInclusive<f32>,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(label);
        changed |= ui
            .add(
                egui::DragValue::new(&mut value.min)
                    .speed(speed)
                    .range(limits.clone()),
            )
            .changed();
        changed |= ui
            .add(
                egui::DragValue::new(&mut value.max)
                    .speed(speed)
                    .range(limits),
            )
            .changed();
        if value.min > value.max {
            std::mem::swap(&mut value.min, &mut value.max);
            changed = true;
        }
    });
    changed
}

fn emitter_shape_index(shape: EmitterShape) -> usize {
    match shape {
        EmitterShape::Cone { .. } => 0,
        EmitterShape::Sphere { .. } => 1,
        EmitterShape::Hemisphere { .. } => 2,
        EmitterShape::Box { .. } => 3,
        EmitterShape::Circle { .. } => 4,
        EmitterShape::Edge { .. } => 5,
    }
}

fn default_emitter_shape(index: usize) -> EmitterShape {
    match index {
        1 => EmitterShape::Sphere {
            radius: 0.5,
            shell_thickness: 0.0,
        },
        2 => EmitterShape::Hemisphere {
            radius: 0.5,
            shell_thickness: 0.0,
        },
        3 => EmitterShape::Box {
            half_extents: Vec3::splat(0.5),
        },
        4 => EmitterShape::Circle {
            radius: 0.5,
            arc_deg: 360.0,
        },
        5 => EmitterShape::Edge { half_length: 1.0 },
        _ => EmitterShape::default(),
    }
}

fn particle_render_mode_index(mode: &ParticleRenderMode) -> usize {
    match mode {
        ParticleRenderMode::Billboard => 0,
        ParticleRenderMode::StretchedBillboard { .. } => 1,
        ParticleRenderMode::HorizontalBillboard => 2,
        ParticleRenderMode::Mesh3D { .. } => 3,
    }
}

fn default_particle_render_mode(index: usize) -> ParticleRenderMode {
    match index {
        1 => ParticleRenderMode::StretchedBillboard {
            speed_scale: 0.15,
            length_scale: 1.8,
        },
        2 => ParticleRenderMode::HorizontalBillboard,
        3 => ParticleRenderMode::Mesh3D {
            primitive: PrimitiveKind::Cube,
            mesh_path: None,
        },
        _ => ParticleRenderMode::Billboard,
    }
}

/// Paint a color gradient preview bar (used by asset details and the Inspector).
fn draw_gradient_bar(ui: &mut egui::Ui, gradient: &ColorGradient, width: f32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(width, 16.0), egui::Sense::hover());
    let painter = ui.painter();
    let segments = 64;
    for index in 0..segments {
        let t0 = index as f32 / segments as f32;
        let t1 = (index + 1) as f32 / segments as f32;
        let color = gradient.evaluate((t0 + t1) * 0.5);
        let color = egui::Color32::from_rgba_unmultiplied(
            (color[0].clamp(0.0, 1.0) * 255.0).round() as u8,
            (color[1].clamp(0.0, 1.0) * 255.0).round() as u8,
            (color[2].clamp(0.0, 1.0) * 255.0).round() as u8,
            (color[3].clamp(0.0, 1.0) * 255.0).round() as u8,
        );
        let x0 = rect.left() + rect.width() * t0;
        let x1 = rect.left() + rect.width() * t1;
        painter.rect_filled(
            egui::Rect::from_min_max(egui::pos2(x0, rect.top()), egui::pos2(x1, rect.bottom())),
            0.0,
            color,
        );
    }
    painter.rect_stroke(
        rect,
        2.0,
        egui::Stroke::new(1.0, egui::Color32::from_gray(80)),
        egui::StrokeKind::Inside,
    );
}

/// Context menu shared by every blank area of the Assets grid.///
/// Right-clicking anywhere that is not a tile (including the free space to the
/// right of a tile row) creates assets in the folder currently shown.
fn assets_blank_context_menu(ui: &mut egui::Ui, can_paste: bool, action: &mut Option<AssetAction>) {
    if can_paste && ui.button("Paste").clicked() {
        *action = Some(AssetAction::Paste);
        ui.close();
    }
    if can_paste {
        ui.separator();
    }
    ui.menu_button("Create", |ui| {
        if ui.button("Folder").clicked() {
            *action = Some(AssetAction::NewFolder);
            ui.close();
        }
        if ui.button("Scene").clicked() {
            *action = Some(AssetAction::NewScene);
            ui.close();
        }
        if ui.button("Lua Script").clicked() {
            *action = Some(AssetAction::NewScript);
            ui.close();
        }
        if ui.button("Material").clicked() {
            *action = Some(AssetAction::NewMaterial);
            ui.close();
        }
        if ui.button("Animator Controller").clicked() {
            *action = Some(AssetAction::NewAnimator);
            ui.close();
        }
    });
    ui.separator();
    if ui.button("Import Asset...").clicked() {
        *action = Some(AssetAction::Import);
        ui.close();
    }
    if ui.button("Refresh").clicked() {
        *action = Some(AssetAction::Refresh);
        ui.close();
    }
}

#[derive(Debug, Clone)]
struct ScriptVariableDropTarget {
    rect: egui::Rect,
    owner: EntityId,
    script_index: usize,
    name: String,
    kind: PublicVariableKind,
}

pub struct EditorApp {
    window: Option<Arc<Window>>,
    gpu: Option<GpuContext>,
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,
    scene: Scene,
    orbit: OrbitCameraController,
    scene_renderer: Option<SceneRenderer>,
    offscreen: Option<OffscreenTarget>,
    /// Dedicated isolated render target for the Game tab.
    game_offscreen: Option<OffscreenTarget>,
    game_aspect: GameAspectRatio,
    game_mute_audio: bool,
    game_show_stats: bool,
    game_view_rect: Option<egui::Rect>,
    game_view_active: bool,
    game_tab_has_focus: bool,
    game_render_size: [u32; 2],
    game_pointer_inside: bool,
    game_render_stats: RenderStats,
    /// Dedicated isolated render target for the Animation Editor viewport.
    anim_offscreen: Option<OffscreenTarget>,
    /// Separate scene renderer so animation previews do not disturb the main viewport.
    anim_scene_renderer: Option<SceneRenderer>,
    /// Orbit camera used only by the Animation Editor viewport.
    anim_camera: OrbitCameraController,
    /// Animation Editor tab state.
    anim_editor: anim_editor::AnimEditorState,
    /// Animator state-machine graph editor state.
    animator_editor: animator_editor::AnimatorEditorState,
    dock_state: Option<DockState<Tab>>,
    /// A tab-focus request made while the dock owns its state during rendering.
    pending_focus_tab: Option<Tab>,
    play_state: PlayState,
    play_snapshot: Option<SceneData>,
    play_dirty: bool,
    script_runtime: Option<ScriptRuntime>,
    input: InputState,
    last_play_tick: Option<Instant>,
    play_scene_path: Option<PathBuf>,
    applied_cursor_locked: bool,
    applied_cursor_visible: bool,
    last_cursor_position: Option<winit::dpi::PhysicalPosition<f64>>,
    selected_entity: Option<EntityId>,
    /// Multi-selection shown in the Hierarchy and used by bulk copy/delete.
    selected_entities: Vec<EntityId>,
    /// Anchor for Shift-click range selection.
    selection_anchor: Option<EntityId>,
    /// Selected sub-tab in the unselected Inspector: World, Camera, Stats.
    inspector_no_selection_tab: usize,
    /// Panel that owns Ctrl+C / Ctrl+V / Delete.
    focused_panel: EditorPanel,
    winit_modifiers: ModifiersState,
    pending_clipboard_shortcut: Option<ClipboardShortcut>,
    creating_tag: bool,
    new_tag_name: String,
    creating_layer: bool,
    new_layer_name: String,
    expanded_entities: HashSet<EntityId>,
    scene_path: Option<PathBuf>,
    /// NutHub project name shown in the window title.
    project_name: Option<String>,
    dirty: bool,
    show_grid: bool,
    /// Draw editor helper gizmos (lights, emitters) in the viewport.
    show_gizmos: bool,
    /// Draw green collider wireframes in the viewport.
    show_colliders: bool,
    /// Draw character X-Ray bone overlays in the viewport.
    show_character_rig: bool,
    /// Show the compact viewport stats overlay.
    viewport_show_stats: bool,
    /// Standalone build settings, persisted as `game.nutproj`.
    manifest: GameManifest,
    /// Output folder used by `Build Game Bundle`.
    build_output_dir: String,
    /// Latest exported bundle, shown inside Build Settings.
    build_report: Option<BuildReport>,
    /// Discovered assets for the Assets tab and Inspector pickers.
    asset_catalog: AssetCatalog,
    /// Selected asset path in the Assets tab.
    assets_selected: Option<String>,
    /// Currently browsed folder (project-relative, e.g. `assets/models`).
    assets_folder: String,
    assets_search: String,
    assets_import_open: bool,
    assets_import_path: String,
    assets_new_folder_open: bool,
    assets_new_folder_name: String,
    /// Thumbnail edge length in points (48..120).
    asset_thumb_size: f32,
    /// Grid cards or compact list rows in the Assets browser.
    assets_list_view: bool,
    /// Generated thumbnails and parsed models shared by the browser.
    asset_thumbnails: ThumbnailCache,
    /// Expanded folders in the left sidebar.
    assets_expanded: HashSet<String>,
    /// Asset currently dragged out of the grid, if any.
    dragged_asset: Option<AssetEntry>,
    /// Hierarchy entity being dragged towards the Assets tab to save a prefab.
    dragged_hierarchy_entity: Option<EntityId>,
    /// Visible Assets grid rect (used by prefab drops).
    assets_grid_rect: Option<egui::Rect>,
    /// Folder-tree rows that accept asset drops, rebuilt every frame.
    folder_drop_targets: Vec<(egui::Rect, String)>,
    /// Lua Script component headers that accept a script asset drop.
    script_drop_targets: Vec<(egui::Rect, usize)>,
    /// Public component/GameObject fields that accept Hierarchy entity drops.
    script_variable_drop_targets: Vec<ScriptVariableDropTarget>,
    /// Parsed public-variable declarations cached by script path and mtime.
    script_public_cache: HashMap<String, (Option<SystemTime>, Vec<PublicVariable>)>,
    /// In-progress text for numeric public variables.
    script_variable_text: HashMap<String, String>,
    /// Selected row in the Character Animations list.
    character_animation_selected: usize,
    /// True when the Inspector is showing the selected asset instead of an entity.
    inspector_asset_focus: bool,
    /// Entity clipboard used by the Hierarchy Copy/Paste actions.
    entity_clipboard: Vec<SceneData>,
    /// Entity being renamed inline in the Hierarchy.
    renaming_entity: Option<EntityId>,
    rename_buffer: String,
    rename_focus: bool,
    /// Asset path being renamed inline in the Assets grid.
    assets_renaming: Option<String>,
    asset_rename_buffer: String,
    asset_rename_focus: bool,
    /// Asset path copied with the Assets context menu.
    asset_clipboard: Option<String>,
    /// Asset awaiting delete confirmation.
    pending_asset_delete: Option<AssetEntry>,
    /// Asset awaiting rename confirmation from the folder tree.
    pending_asset_rename: Option<AssetEntry>,
    asset_rename_popup_buffer: String,
    /// True when the Assets grid is filtered to `.nutfx` particle effects.
    assets_particles_only: bool,
    /// True when the Assets grid is filtered to `.nutchar` characters.
    assets_characters_only: bool,
    /// Settings shared by the Local AI normal-map generator UI.
    normal_gen_params: NormalGenParams,
    /// Material picker drop target in the Mesh Renderer Inspector.
    material_drop_rect: Option<egui::Rect>,
    /// Albedo texture drop target in the Material editor.
    material_albedo_drop_rect: Option<(egui::Rect, String)>,
    /// Normal-map texture drop target in the Material editor.
    material_normal_drop_rect: Option<(egui::Rect, String)>,
    /// True when the Assets grid is filtered to `.nutmat` materials.
    assets_materials_only: bool,
    /// Inline "Save as .nutfx" editor state for the selected particle emitter.
    particle_save_open: bool,
    particle_save_name: String,
    /// Viewport rect for asset drops (set while the viewport is visible).
    viewport_rect: Option<egui::Rect>,
    /// Inspector rect for asset drops (set while the Inspector is visible).
    inspector_rect: Option<egui::Rect>,
    /// Free-fly state used while RMB is held in the viewport.
    fly_camera: FlyCameraController,
    /// True while RMB viewport navigation owns the pointer and keyboard.
    camera_fly: bool,
    /// Snapshot-based undo/redo history for scene edits.
    edit_history: EditHistory,
    /// Last time `mark_dirty` saw a change, used to coalesce edit sessions.
    history_last_edit: Option<Instant>,
    /// Active transform tool.
    gizmo_mode: GizmoMode,
    /// Handle under the pointer: world axis, world plane or the screen handle.
    gizmo_hover: Option<GizmoHandle>,
    /// Drag that is currently in progress.
    gizmo_drag: Option<GizmoDrag>,
    /// True while the Collider Inspector's `Edit Collider` mode is active.
    collider_edit_mode: bool,
    /// Entity whose collider is being edited.
    collider_edit_entity: Option<EntityId>,
    /// Collider handle under the pointer in the Scene viewport.
    collider_handle_hover: Option<ColliderHandleId>,
    /// Active collider handle resize drag.
    active_collider_drag: Option<ColliderHandleDragState>,
    /// Host for the custom Lua editor tools in `assets/editor_tools`.
    tool_host: EditorToolHost,
    /// Id of the tool whose source is open in the Lua Tool Studio.
    tool_studio_path: Option<String>,
    tool_studio_text: String,
    tool_studio_error: Option<String>,
    /// Built-in Lua Script IDE and integrated AI coding agent.
    script_ide: script_ide::ScriptIdeState,
    /// Optional standalone OS window hosting the Lua Script IDE.
    ide_window: Option<IdeWindowHost>,
    /// Set when UI code asks for the IDE window but has no `ActiveEventLoop`.
    ide_open_requested: bool,
    logs: EditorLog,
    stats: FrameStats,
    viewport_pixels: [u32; 2],
    occluded: bool,
    minimized: bool,
    exit_requested: bool,
    /// True while the "unsaved changes" close confirmation is visible.
    confirm_close_open: bool,
    /// Active edit-mode drag of a RectTransform.
    ui_drag: Option<UiDragState>,
    /// Active Rect tool handle drag.
    rect_drag: Option<RectDragState>,
    /// When enabled, the primary mouse button sculpts the selected 3D terrain.
    terrain_sculpt_active: bool,
    /// Active terrain brush stroke.
    terrain_stroke: Option<TerrainStroke>,
    /// Last terrain surface point under the cursor.
    terrain_hover: Option<TerrainHover>,
    /// Sampled centers of the current terrain stroke, used for post-stroke
    /// relaxation along the whole path.
    terrain_stroke_path: Vec<Vec3>,
    /// Generated brush-gallery previews keyed by brush content hash.
    terrain_brush_previews: HashMap<u64, egui::TextureHandle>,
    /// Active terrain inspector tab.
    terrain_inspector_tab: TerrainToolCategory,
    /// Last selected tool for each inspector tab.
    terrain_category_tools: [SculptTool; 4],
}

impl EditorApp {
    pub fn new() -> Self {
        let mut logs = EditorLog::new();
        logs.info(format!("{ENGINE_NAME} v{VERSION} booting"));

        // Build settings come from `game.nutproj` when the project has one.
        let mut manifest = GameManifest::default();
        let manifest_path = PathBuf::from(GAME_MANIFEST_FILE);
        if manifest_path.is_file() {
            match GameManifest::load_from_file(&manifest_path) {
                Ok(loaded) => {
                    logs.info(format!(
                        "Loaded build settings: {}",
                        manifest_path.display()
                    ));
                    manifest = loaded;
                }
                Err(error) => logs.warn(format!(
                    "Could not read {}: {error}. Using the default build settings.",
                    manifest_path.display()
                )),
            }
        }

        // NutHub metadata supplies the window title and the preferred startup
        // scene; older projects are adopted through `game.nutproj`.
        let hub_project = NutHubProject::load_from_dir(Path::new(".")).ok();
        let project_name = hub_project
            .as_ref()
            .map(|project| project.name.clone())
            .filter(|name| !name.trim().is_empty());
        if let Some(name) = &project_name {
            logs.info(format!("NutHub project: {name}"));
        }
        let default_scene_path = PathBuf::from(DEFAULT_SCENE_PATH);
        let projected_scene = hub_project
            .as_ref()
            .map(|project| PathBuf::from(&project.startup_scene))
            .filter(|path| path.is_file())
            .or_else(|| {
                let manifest_scene = PathBuf::from(&manifest.startup_scene);
                manifest_scene.is_file().then_some(manifest_scene)
            })
            .unwrap_or(default_scene_path);
        let scene_path = projected_scene;

        let (mut scene, loaded) = match Scene::load_from_file(&scene_path) {
            Ok(scene) => {
                logs.info(format!("Loaded scene: {}", scene_path.display()));
                (scene, true)
            }
            Err(error) => {
                logs.warn(format!(
                    "Could not load {}: {error}. Using the built-in default scene.",
                    scene_path.display()
                ));
                (Scene::default_scene(), false)
            }
        };
        scene.update_world_transforms();

        let expanded_entities = expanded_for_scene(&scene);
        let selected_entity = scene
            .find_by_name("Hero Cube")
            .or_else(|| scene.entity_ids().first().copied());

        let mut orbit = OrbitCameraController::default();
        orbit.sync_from_camera(&scene.camera);

        let build_output_dir = manifest.default_export_dir().to_string_lossy().into_owned();

        // Undo history starts from the scene as loaded (or the fallback scene).
        let mut edit_history = EditHistory::new(&scene, selected_entity);
        if !loaded {
            edit_history.mark_unsaved();
        }

        let asset_catalog = AssetCatalog::scan(Path::new("."));
        logs.info(format!(
            "Asset catalog: {} asset(s) under assets/",
            asset_catalog.len()
        ));

        let egui_ctx = egui::Context::default();
        egui_ctx.set_visuals(egui::Visuals::dark());

        let mut anim_camera = OrbitCameraController::default();
        anim_camera.target = Vec3::new(0.0, 1.0, 0.0);
        anim_camera.distance = 4.5;
        anim_camera.yaw = 0.6;
        anim_camera.pitch = 0.22;

        // Editor tools are discovered before the layout so the first tool can
        // open as a docked tab by default.
        let project_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let tool_host = EditorToolHost::new(EDITOR_TOOLS_DIR);
        push_script_logs(&mut logs, tool_host.startup_summary());
        let initial_tool = tool_host.ids().into_iter().next();

        Self {
            window: None,
            gpu: None,
            egui_ctx,
            egui_state: None,
            scene,
            orbit,
            scene_renderer: None,
            offscreen: None,
            game_offscreen: None,
            game_aspect: GameAspectRatio::FreeAspect,
            game_mute_audio: false,
            game_show_stats: false,
            game_view_rect: None,
            game_view_active: false,
            game_tab_has_focus: false,
            game_render_size: [640, 360],
            game_pointer_inside: false,
            game_render_stats: RenderStats::default(),
            anim_offscreen: None,
            anim_scene_renderer: None,
            anim_camera,
            anim_editor: anim_editor::AnimEditorState::default(),
            animator_editor: animator_editor::AnimatorEditorState::default(),
            dock_state: Some(default_layout(initial_tool.as_deref())),
            pending_focus_tab: None,
            play_state: PlayState::Stopped,
            play_snapshot: None,
            play_dirty: false,
            script_runtime: None,
            input: InputState::new(),
            last_play_tick: None,
            play_scene_path: None,
            applied_cursor_locked: false,
            applied_cursor_visible: true,
            last_cursor_position: None,
            selected_entity,
            selected_entities: selected_entity.into_iter().collect(),
            selection_anchor: selected_entity,
            inspector_no_selection_tab: 0,
            focused_panel: EditorPanel::Viewport,
            winit_modifiers: ModifiersState::empty(),
            pending_clipboard_shortcut: None,
            creating_tag: false,
            new_tag_name: String::new(),
            creating_layer: false,
            new_layer_name: String::new(),
            expanded_entities,
            scene_path: Some(scene_path),
            project_name,
            dirty: !loaded,
            show_grid: true,
            show_gizmos: false,
            show_colliders: true,
            show_character_rig: true,
            viewport_show_stats: false,
            manifest,
            build_output_dir,
            build_report: None,
            asset_catalog,
            assets_selected: None,
            assets_folder: ASSETS_ROOT.to_owned(),
            assets_search: String::new(),
            assets_import_open: false,
            assets_import_path: String::new(),
            assets_new_folder_open: false,
            assets_new_folder_name: String::new(),
            asset_thumb_size: 84.0,
            assets_list_view: false,
            asset_thumbnails: ThumbnailCache::default(),
            assets_expanded: HashSet::from([ASSETS_ROOT.to_owned()]),
            dragged_asset: None,
            dragged_hierarchy_entity: None,
            assets_grid_rect: None,
            folder_drop_targets: Vec::new(),
            script_drop_targets: Vec::new(),
            script_variable_drop_targets: Vec::new(),
            script_public_cache: HashMap::new(),
            script_variable_text: HashMap::new(),
            character_animation_selected: 0,
            inspector_asset_focus: false,
            entity_clipboard: Vec::new(),
            renaming_entity: None,
            rename_buffer: String::new(),
            rename_focus: false,
            assets_renaming: None,
            asset_rename_buffer: String::new(),
            asset_rename_focus: false,
            asset_clipboard: None,
            pending_asset_delete: None,
            pending_asset_rename: None,
            asset_rename_popup_buffer: String::new(),
            assets_particles_only: false,
            normal_gen_params: NormalGenParams::default(),
            material_drop_rect: None,
            material_albedo_drop_rect: None,
            material_normal_drop_rect: None,
            assets_materials_only: false,
            assets_characters_only: false,
            particle_save_open: false,
            particle_save_name: String::new(),
            viewport_rect: None,
            inspector_rect: None,
            fly_camera: FlyCameraController::default(),
            camera_fly: false,
            edit_history,
            history_last_edit: None,
            gizmo_mode: GizmoMode::Move,
            gizmo_hover: None,
            gizmo_drag: None,
            collider_edit_mode: false,
            collider_edit_entity: None,
            collider_handle_hover: None,
            active_collider_drag: None,
            tool_host,
            tool_studio_path: None,
            tool_studio_text: String::new(),
            tool_studio_error: None,
            script_ide: script_ide::ScriptIdeState::new(&project_root),
            ide_window: None,
            ide_open_requested: false,
            logs,
            stats: FrameStats::new(),
            viewport_pixels: [0, 0],
            occluded: false,
            minimized: false,
            exit_requested: false,
            confirm_close_open: false,
            ui_drag: None,
            rect_drag: None,
            terrain_sculpt_active: true,
            terrain_stroke: None,
            terrain_hover: None,
            terrain_stroke_path: Vec::new(),
            terrain_brush_previews: HashMap::new(),
            terrain_inspector_tab: TerrainToolCategory::Sculpt3D,
            terrain_category_tools: [
                SculptTool::RaiseLower,
                SculptTool::SculptN,
                SculptTool::PaintLayer,
                SculptTool::PaintMesh,
            ],
        }
    }

    fn initialize(&mut self, event_loop: &ActiveEventLoop) -> bool {
        let title = match &self.project_name {
            Some(name) => format!("NUTSSTUDIO Editor - {name}"),
            None => "NUTSSTUDIO Editor".to_owned(),
        };
        let attributes = Window::default_attributes()
            .with_title(title)
            .with_inner_size(winit::dpi::LogicalSize::new(1600.0, 900.0))
            .with_resizable(true);

        let window = match event_loop.create_window(attributes) {
            Ok(window) => Arc::new(window),
            Err(error) => {
                let message = format!("Failed to create editor window: {error}");
                eprintln!("{message}");
                self.logs.error(message);
                return false;
            }
        };

        let mut gpu = match GpuContext::new(window.clone()) {
            Ok(gpu) => gpu,
            Err(error) => {
                let message = format!("Failed to initialize the GPU renderer: {error}");
                eprintln!("{message}");
                self.logs.error(message);
                return false;
            }
        };

        let size = window.inner_size();
        let offscreen =
            OffscreenTarget::new(&gpu.device, &mut gpu.egui_renderer, size.width, size.height);
        let scene_renderer = SceneRenderer::new(
            &gpu.device,
            &gpu.queue,
            OffscreenTarget::COLOR_FORMAT,
            OffscreenTarget::DEPTH_FORMAT,
        );
        let anim_offscreen = OffscreenTarget::new(&gpu.device, &mut gpu.egui_renderer, 640, 480);
        let game_offscreen = OffscreenTarget::new(&gpu.device, &mut gpu.egui_renderer, 640, 360);
        let anim_scene_renderer = SceneRenderer::new(
            &gpu.device,
            &gpu.queue,
            OffscreenTarget::COLOR_FORMAT,
            OffscreenTarget::DEPTH_FORMAT,
        );

        let egui_state = egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            window.as_ref(),
            Some(window.scale_factor() as f32),
            None,
            Some(gpu.device.limits().max_texture_dimension_2d as usize),
        );

        let adapter_info = gpu.adapter.get_info();
        self.logs.info(format!(
            "GPU: {} ({:?}, {:?})",
            adapter_info.name, adapter_info.backend, adapter_info.device_type
        ));
        self.logs.info(format!(
            "Offscreen viewport: {} x {} | surface {:?}",
            offscreen.width(),
            offscreen.height(),
            gpu.surface_format
        ));
        self.logs
            .info("Phase 6 controls: dedicated Game tab, File > Build Settings, Build & Run");
        self.logs
            .info("Phase 4 controls: Q/W/E/R gizmos, click-to-select, Tools menu");
        self.logs
            .info("Phase 3 controls: Play/Pause/Step/Stop, live Lua hot-reload, RMB orbit");

        self.viewport_pixels = [offscreen.width(), offscreen.height()];
        self.window = Some(window.clone());
        self.gpu = Some(gpu);
        self.offscreen = Some(offscreen);
        self.scene_renderer = Some(scene_renderer);
        self.anim_offscreen = Some(anim_offscreen);
        self.anim_scene_renderer = Some(anim_scene_renderer);
        self.game_offscreen = Some(game_offscreen);
        self.egui_state = Some(egui_state);
        self.stats.reset_clock();
        window.request_redraw();

        true
    }

    fn redraw(&mut self) {
        self.material_drop_rect = None;
        self.material_albedo_drop_rect = None;
        self.material_normal_drop_rect = None;
        if self.minimized || self.occluded || self.exit_requested {
            return;
        }

        let Some(window) = self.window.clone() else {
            return;
        };

        self.stats.begin_frame();

        // Watch `assets/editor_tools` for new or edited tool files.
        let dt = self.stats.frame_time_ms() / 1000.0;
        let tool_logs = self.tool_host.poll(dt);
        self.flush_script_logs(tool_logs);

        let Some(egui_state) = self.egui_state.as_mut() else {
            return;
        };
        let raw_input = egui_state.take_egui_input(&window);

        let context = self.egui_ctx.clone();
        let full_output = context.run_ui(raw_input, |ui| self.ui(ui));

        if let Some(egui_state) = self.egui_state.as_mut() {
            egui_state.handle_platform_output(&window, full_output.platform_output);
        }

        let paint_jobs = context.tessellate(full_output.shapes, full_output.pixels_per_point);
        let mut textures_delta = full_output.textures_delta;

        self.advance_play();
        if self.play_state == PlayState::Stopped {
            let dt = self.stats.frame_time_ms() / 1000.0;
            if let Some(selected) = self.selected_entity {
                self.scene.step_particles(dt, Some(selected));
            }
            self.scene.step_characters(dt);
        }
        self.scene.update_world_transforms();
        self.update_edit_history();
        self.render_animation_editor();
        let items = self.render_items();
        let terrains = Self::terrain_draws(&self.scene);
        let bones = if self.show_character_rig {
            self.bone_gizmo_lines()
        } else {
            Vec::new()
        };
        let particles = self.particle_render_batches();
        let emitters = if self.show_gizmos {
            self.emitter_wireframes()
        } else {
            Vec::new()
        };
        let light_gizmos = if self.show_gizmos {
            self.light_gizmos()
        } else {
            Vec::new()
        };
        let colliders = if self.show_colliders
            || (self.collider_edit_mode && self.collider_edit_entity.is_some())
        {
            self.collider_wireframes()
        } else {
            Vec::new()
        };
        let aspect = self
            .offscreen
            .as_ref()
            .map(|offscreen| offscreen.aspect())
            .unwrap_or(1.0);
        let camera = self.viewport_camera();
        let view_proj = camera.view_proj(aspect);
        let lights = self.scene.collect_active_lights_for_camera(
            camera.position,
            Some(&nuts_core::Frustum::from_view_proj(view_proj)),
        );
        let camera_basis = CameraBasis::from_camera(&camera);
        let show_grid = self.show_grid;
        let show_colliders = self.show_colliders || self.collider_edit_mode;
        let viewport_size = self
            .offscreen
            .as_ref()
            .map(|offscreen| Vec2::new(offscreen.width() as f32, offscreen.height() as f32))
            .unwrap_or(Vec2::new(1.0, 1.0));
        let ui_edit_mode = true;
        let waters = Self::water_draws(&self.scene);
        let ui_elements = Vec::new();
        let world_canvases = self.world_ui_canvases(true);
        let render_settings = self.scene.environment;
        let post_process = self.scene.active_post_process(camera.position);
        let debug_lines = self
            .script_runtime
            .as_ref()
            .map(ScriptRuntime::debug_lines)
            .unwrap_or_default();

        // The dedicated Game view uses its own framebuffer and a clean
        // runtime-only render pass. It never receives editor overlays.
        if self.game_view_active {
            let game_size = Vec2::new(
                self.game_render_size[0].max(1) as f32,
                self.game_render_size[1].max(1) as f32,
            );
            let active_camera = self.scene.active_camera_entity();
            if active_camera.is_some() {
                let game_camera = self.scene.resolve_main_camera();
                let game_aspect = game_size.x / game_size.y.max(1.0);
                let game_view_proj = game_camera.view_proj(game_aspect);
                let mut game_items = items.clone();
                for item in &mut game_items {
                    item.selected = false;
                }
                let mut game_terrains = Self::terrain_draws(&self.scene);
                for terrain in &mut game_terrains {
                    terrain.show_wireframe = false;
                }
                let game_particles = particles.clone();
                let game_lights = self.scene.collect_active_lights_for_camera(
                    game_camera.position,
                    Some(&nuts_core::Frustum::from_view_proj(game_view_proj)),
                );
                let game_ui_elements = self.screen_ui_elements(game_size);
                let game_world_canvases = self.world_ui_canvases(false);
                let game_post_process = self.scene.active_post_process(game_camera.position);
                if let (Some(gpu), Some(game_offscreen), Some(scene_renderer)) = (
                    self.gpu.as_mut(),
                    self.game_offscreen.as_ref(),
                    self.scene_renderer.as_mut(),
                ) {
                    scene_renderer.set_environment_settings(render_settings);
                    scene_renderer.set_post_process(game_post_process);
                    scene_renderer.set_debug_lines(Vec::new());
                    gpu.render_game_view(
                        scene_renderer,
                        game_offscreen,
                        game_view_proj,
                        CameraBasis::from_camera(&game_camera),
                        game_camera.position,
                        &game_items,
                        &game_terrains,
                        &waters,
                        &game_lights,
                        &game_particles,
                        game_size,
                        &game_ui_elements,
                        &game_world_canvases,
                    );
                    self.game_render_stats = scene_renderer.last_stats();
                }
            } else if let (Some(gpu), Some(game_offscreen)) =
                (self.gpu.as_mut(), self.game_offscreen.as_ref())
            {
                gpu.clear_offscreen(game_offscreen, [0.06, 0.06, 0.08, 1.0]);
                self.game_render_stats = RenderStats::default();
            }
        }

        if let Some(scene_renderer) = self.scene_renderer.as_mut() {
            scene_renderer.set_debug_lines(debug_lines);
        }

        let (Some(gpu), Some(offscreen), Some(scene_renderer)) = (
            self.gpu.as_mut(),
            self.offscreen.as_ref(),
            self.scene_renderer.as_mut(),
        ) else {
            textures_delta.clear();
            return;
        };
        scene_renderer.set_environment_settings(render_settings);
        scene_renderer.set_post_process(post_process);

        let status = gpu.render_frame(
            scene_renderer,
            offscreen,
            &view_proj,
            camera_basis,
            camera.position,
            show_grid,
            &items,
            &terrains,
            &waters,
            &lights,
            &light_gizmos,
            &particles,
            &emitters,
            &colliders,
            &bones,
            show_colliders,
            viewport_size,
            &ui_elements,
            &world_canvases,
            self.selected_entity,
            ui_edit_mode,
            &paint_jobs,
            &mut textures_delta,
            full_output.pixels_per_point,
        );
        self.viewport_pixels = [offscreen.width(), offscreen.height()];

        match status {
            FrameStatus::Reconfigured => {
                self.logs
                    .info("Swapchain reconfigured after a surface change");
            }
            FrameStatus::ValidationError => {
                self.logs
                    .warn("Frame skipped: surface texture validation failed");
            }
            FrameStatus::Presented | FrameStatus::Skipped => {}
        }

        window.request_redraw();
    }

    fn terrain_draws(scene: &Scene) -> Vec<TerrainDraw<'_>> {
        nuts_renderer::collect_terrain_draws(scene, true)
    }

    fn water_draws(scene: &Scene) -> Vec<WaterDraw> {
        let world = scene.world();
        let mut draws = Vec::new();
        for id in scene.entity_ids() {
            if !scene.is_entity_active(id) {
                continue;
            }
            let Some(entity) = scene.find_by_id(id) else {
                continue;
            };
            let Ok(water) = world.get::<&nuts_core::WaterComponent>(entity) else {
                continue;
            };
            if !water.enabled {
                continue;
            }
            let Ok(world_transform) = world.get::<&WorldTransform>(entity) else {
                continue;
            };
            draws.push(WaterDraw {
                entity_id: id,
                world_matrix: world_transform.0,
                water: *water,
            });
        }
        draws.sort_by_key(|draw| draw.entity_id);
        draws
    }

    fn render_items(&self) -> Vec<RenderItem> {
        let selected: HashSet<EntityId> = self.selected_entities.iter().copied().collect();
        let mut items: Vec<(EntityId, RenderItem)> = self
            .scene
            .world()
            .query::<(&EntityId, &MeshRenderer, &WorldTransform)>()
            .iter()
            .filter(|(id, mesh, _)| mesh.visible && self.scene.is_entity_active(**id))
            .map(|(id, mesh, world)| {
                let material = mesh.resolve_material(Path::new("."));
                let mut item = RenderItem::from_material(world.0, mesh.primitive, &material)
                    .with_mesh(mesh.mesh_path.clone());
                item.selected = selected.contains(id);
                (*id, item)
            })
            .collect();
        for (id, character, world) in self
            .scene
            .world()
            .query::<(&EntityId, &CharacterComponent, &WorldTransform)>()
            .iter()
        {
            if !self.scene.is_entity_active(*id) {
                continue;
            }
            let Ok(asset) = load_character_cached(Path::new("."), &character.character_path) else {
                continue;
            };
            let pose = if character.current_local_pose.len() == asset.skeleton.bones.len() {
                character.current_local_pose.clone()
            } else if character.playing {
                asset.pose_for_component(character, character.current_time)
            } else {
                asset.skeleton.bind_pose_local_transforms()
            };
            let material_path = character
                .material_override
                .as_deref()
                .or(asset.material_path.as_deref());
            let material = material_path
                .and_then(|path| MaterialAsset::load_from_file(Path::new(path)).ok())
                .unwrap_or_default();
            let skin_matrices = asset.skeleton.compute_skinning_matrices(&pose);
            let mut item = RenderItem::from_material(world.0, PrimitiveKind::Cube, &material);
            item.character_asset = Some(asset);
            item.skin_matrices = Some(Arc::new(skin_matrices));
            item.character_id = Some(id.0);
            item.character_path = Some(character.character_path.clone());
            item.selected = selected.contains(id);
            items.push((*id, item));
        }
        items.sort_by_key(|(id, _)| *id);
        items.into_iter().map(|(_, item)| item).collect()
    }

    fn bone_gizmo_lines(&self) -> Vec<BoneGizmoLine> {
        let Some(selected) = self.selected_entity else {
            return Vec::new();
        };
        let Some(entity) = self.scene.find_by_id(selected) else {
            return Vec::new();
        };
        let Ok(component) = self.scene.world().get::<&CharacterComponent>(entity) else {
            return Vec::new();
        };
        let Ok(asset) = load_character_cached(Path::new("."), &component.character_path) else {
            return Vec::new();
        };
        let pose = if component.current_local_pose.len() == asset.skeleton.bones.len() {
            component.current_local_pose.clone()
        } else if component.playing {
            asset.pose_for_component(&component, component.current_time)
        } else {
            asset.skeleton.bind_pose_local_transforms()
        };
        let global = asset.skeleton.compute_global_bone_matrices(&pose);
        let entity_world = self
            .scene
            .world()
            .get::<&WorldTransform>(entity)
            .map(|world| world.0)
            .unwrap_or(Mat4::IDENTITY);
        let mut lines = Vec::new();
        for (index, bone) in asset.skeleton.bones.iter().enumerate() {
            let Some(parent) = bone.parent_index else {
                continue;
            };
            if let (Some(parent_matrix), Some(matrix)) = (global.get(parent), global.get(index)) {
                lines.push(BoneGizmoLine {
                    start: entity_world.transform_point3(parent_matrix.w_axis.truncate()),
                    end: entity_world.transform_point3(matrix.w_axis.truncate()),
                    selected: true,
                });
            }
        }
        lines
    }

    fn screen_ui_elements(&self, viewport_size: Vec2) -> Vec<ResolvedUiElement> {
        let modes: Vec<(EntityId, CanvasRenderMode)> = self
            .scene
            .world()
            .query::<(&EntityId, &UiCanvas)>()
            .iter()
            .map(|(id, canvas)| (*id, canvas.render_mode))
            .collect();
        self.scene
            .resolve_ui_layout(viewport_size)
            .into_iter()
            .filter(|element| {
                self.scene.is_entity_active(element.entity_id)
                    && self.scene.is_entity_active(element.canvas_id)
                    && modes.iter().any(|(id, mode)| {
                        *id == element.canvas_id && *mode != CanvasRenderMode::WorldSpace
                    })
            })
            .collect()
    }

    fn world_ui_canvases(&self, edit_mode: bool) -> Vec<WorldUiCanvas> {
        let mut canvases: Vec<(EntityId, UiCanvas)> = self
            .scene
            .world()
            .query::<(&EntityId, &UiCanvas)>()
            .iter()
            .filter(|(id, canvas)| canvas.enabled && self.scene.is_entity_active(**id))
            .map(|(id, canvas)| (*id, (*canvas).clone()))
            .collect();
        canvases.sort_by_key(|(id, canvas)| (canvas.sorting_order, *id));
        canvases
            .into_iter()
            .filter(|(_, canvas)| edit_mode || canvas.render_mode == CanvasRenderMode::WorldSpace)
            .map(|(id, canvas)| {
                let layout = self.scene.resolve_ui_layout(canvas.reference_resolution);
                let elements = layout
                    .into_iter()
                    .filter(|element| element.canvas_id == id)
                    .collect();
                WorldUiCanvas {
                    canvas_id: id,
                    world_matrix: self.scene.canvas_world_matrix(id),
                    reference_size: canvas.reference_resolution,
                    elements,
                    show_frame: edit_mode,
                }
            })
            .collect()
    }

    /// Collider volumes of every entity, ready for the green viewport overlay.
    fn collider_wireframes(&self) -> Vec<ColliderWireframe> {
        let selected = self.selected_entity;
        let editing = self.collider_edit_mode;
        let mut entries: Vec<(EntityId, ColliderWireframe)> = self
            .scene
            .world()
            .query::<(&EntityId, &Collider, &WorldTransform)>()
            .iter()
            .filter(|(id, _, _)| self.scene.is_entity_active(**id))
            .filter_map(|(id, collider, world)| {
                let is_selected = selected == Some(*id);
                let is_editing = is_selected && editing;
                if !self.show_colliders && !is_editing {
                    return None;
                }
                let mesh_collider = if matches!(collider.shape, ColliderShape::Mesh) {
                    self.scene.resolve_mesh_collider_geometry(*id)
                } else {
                    None
                };
                Some((
                    *id,
                    ColliderWireframe {
                        world_matrix: world.0,
                        collider: *collider,
                        selected: is_selected,
                        editing: is_editing,
                        mesh_collider,
                    },
                ))
            })
            .collect();
        entries.sort_by_key(|(id, _)| *id);
        entries
            .into_iter()
            .map(|(_, wireframe)| wireframe)
            .collect()
    }

    /// Every live particle emitter, converted into renderer batches.
    fn particle_render_batches(&self) -> Vec<ParticleRenderBatch> {
        let mut emitters: Vec<(EntityId, ParticleEmitter)> = self
            .scene
            .world()
            .query::<(&EntityId, &ParticleEmitter)>()
            .iter()
            .filter(|(id, _)| self.scene.is_entity_active(**id))
            .map(|(id, emitter)| (*id, emitter.clone()))
            .collect();
        emitters.sort_by_key(|(id, _)| *id);

        emitters
            .into_iter()
            .filter_map(|(id, emitter)| {
                let pool = self.scene.particle_pool(id)?;
                if pool.is_empty() {
                    return None;
                }
                let particles = pool
                    .iter()
                    .map(|particle| {
                        let sample = emitter.config.render_particle(particle);
                        RenderedParticle {
                            world_pos: sample.world_pos,
                            velocity: sample.velocity,
                            size: sample.size,
                            rotation_deg: sample.rotation_deg,
                            color: sample.color,
                            uv_rect: sample.uv_rect,
                        }
                    })
                    .collect();
                Some(ParticleRenderBatch {
                    blend_mode: emitter.config.renderer.blend_mode,
                    render_mode: emitter.config.renderer.render_mode.clone(),
                    texture_path: emitter.config.renderer.texture_path.clone(),
                    particles,
                })
            })
            .collect()
    }

    /// Cyan spawn-volume wireframe for the selected emitter (if any).
    fn emitter_wireframes(&self) -> Vec<EmitterWireframe> {
        let Some(selected) = self.selected_entity else {
            return Vec::new();
        };
        let Some(entity) = self.scene.find_by_id(selected) else {
            return Vec::new();
        };
        let Ok(emitter) = self.scene.world().get::<&ParticleEmitter>(entity) else {
            return Vec::new();
        };
        let matrix = self
            .scene
            .world()
            .get::<&WorldTransform>(entity)
            .map(|value| value.0)
            .unwrap_or(Mat4::IDENTITY);
        vec![EmitterWireframe {
            world_matrix: matrix,
            shape: emitter.config.shape.shape,
        }]
    }

    /// Every light entity, ready for viewport icons and selected range gizmos.
    fn light_gizmos(&self) -> Vec<LightGizmoItem> {
        let selected = self.selected_entity;
        let mut items: Vec<(EntityId, LightGizmoItem)> = self
            .scene
            .world()
            .query::<(&EntityId, &LightComponent, &WorldTransform)>()
            .iter()
            .filter(|(id, _, _)| self.scene.is_entity_active(**id))
            .map(|(id, light, world)| {
                (
                    *id,
                    LightGizmoItem {
                        world_matrix: world.0,
                        kind: light.kind,
                        color: light.color,
                        enabled: light.enabled,
                        selected: selected == Some(*id),
                    },
                )
            })
            .collect();
        items.sort_by_key(|(id, _)| *id);
        items.into_iter().map(|(_, item)| item).collect()
    }

    /// Camera always used by the Scene Viewport, including during Play Mode.
    fn viewport_camera(&self) -> Camera {
        self.scene.camera.clone()
    }

    /// View-projection used by the viewport, gizmos and picking.
    fn viewport_view_proj(&self, aspect: f32) -> Mat4 {
        self.viewport_camera().view_proj(aspect)
    }

    fn ui(&mut self, ui: &mut egui::Ui) {
        // Rects are refreshed by the visible tabs each frame, so stale drops
        // are never accepted after switching tabs.
        self.viewport_rect = None;
        self.inspector_rect = None;
        self.assets_grid_rect = None;
        self.game_view_rect = None;
        self.game_view_active = false;
        self.game_pointer_inside = false;
        if self.play_state != PlayState::Stopped
            && !self.game_tab_focused()
            && !self.game_pointer_inside
        {
            self.input.clear();
            if let Some(runtime) = self.script_runtime.as_mut() {
                runtime.set_cursor_locked(false);
                runtime.set_cursor_visible(true);
            }
            self.apply_cursor_state();
        }
        self.anim_editor.begin_frame();
        self.poll_script_ide_workers();
        self.normalize_selection();
        self.history_hotkeys(ui);
        self.save_hotkey(ui);
        if self.script_ide.agent_running || self.script_ide.fetching_models {
            ui.ctx().request_repaint();
        }
        self.menu_bar(ui);
        self.toolbar(ui);
        self.status_bar(ui);

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ui, |ui| {
                self.dock_ui(ui);
            });

        let ctx = ui.ctx().clone();
        self.finish_asset_drag(&ctx);
        self.finish_hierarchy_drag(&ctx);
        self.asset_delete_confirm_ui(&ctx);
        self.asset_rename_popup_ui(&ctx);
        self.unsaved_changes_modal(&ctx);
    }

    fn menu_bar(&mut self, ui: &mut egui::Ui) {
        egui::Panel::top("nuts-menu-bar").show(ui, |ui| {
            egui::MenuBar::new().ui(ui, |ui| {
                ui.menu_button("File", |ui| {
                    if ui.button("New Scene").clicked() {
                        self.new_scene();
                        ui.close();
                    }
                    if ui.button("Load Default Scene").clicked() {
                        self.load_default_scene();
                        ui.close();
                    }
                    if ui
                        .add_enabled(
                            self.play_state == PlayState::Stopped,
                            egui::Button::new("Save Scene").shortcut_text("Ctrl+S"),
                        )
                        .clicked()
                    {
                        self.save_scene();
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Build Settings...").clicked() {
                        self.focus_tab(Tab::BuildSettings);
                        ui.close();
                    }
                    if ui
                        .add_enabled(
                            self.play_state == PlayState::Stopped,
                            egui::Button::new("Build & Run"),
                        )
                        .clicked()
                    {
                        self.build_game_bundle(true);
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Exit").clicked() {
                        if self.dirty {
                            self.confirm_close_open = true;
                        } else {
                            self.exit_requested = true;
                        }
                        ui.close();
                    }
                });

                ui.menu_button("Edit", |ui| {
                    let editing = self.play_state == PlayState::Stopped;
                    let animation_editor_focused = self.animation_editor_focused();
                    let can_undo = editing
                        && if animation_editor_focused {
                            self.anim_editor.can_undo()
                        } else {
                            self.edit_history.can_undo()
                        };
                    if ui
                        .add_enabled(can_undo, egui::Button::new("Undo").shortcut_text("Ctrl+Z"))
                        .clicked()
                    {
                        if animation_editor_focused {
                            self.anim_undo();
                        } else {
                            self.undo();
                        }
                        ui.close();
                    }
                    let can_redo = editing
                        && if animation_editor_focused {
                            self.anim_editor.can_redo()
                        } else {
                            self.edit_history.can_redo()
                        };
                    if ui
                        .add_enabled(
                            can_redo,
                            egui::Button::new("Redo").shortcut_text("Ctrl+Shift+Z"),
                        )
                        .clicked()
                    {
                        if animation_editor_focused {
                            self.anim_redo();
                        } else {
                            self.redo();
                        }
                        ui.close();
                    }
                    ui.separator();
                    let (undo_steps, redo_steps) = if animation_editor_focused {
                        (self.anim_editor.undo_steps(), self.anim_editor.redo_steps())
                    } else {
                        (
                            self.edit_history.undo_steps(),
                            self.edit_history.redo_steps(),
                        )
                    };
                    ui.label(
                        egui::RichText::new(format!(
                            "{undo_steps} undo / {redo_steps} redo step(s)"
                        ))
                        .weak()
                        .small(),
                    );
                    ui.separator();
                    if ui.button("Reset Camera").clicked() {
                        self.reset_camera();
                        ui.close();
                    }
                });

                ui.menu_button("View", |ui| {
                    if ui
                        .selectable_label(self.is_3d(), "Perspective (3D)")
                        .clicked()
                    {
                        self.set_projection_mode(true);
                        ui.close();
                    }
                    if ui
                        .selectable_label(!self.is_3d(), "Orthographic (2D)")
                        .clicked()
                    {
                        self.set_projection_mode(false);
                        ui.close();
                    }
                    ui.separator();
                    ui.checkbox(&mut self.show_grid, "Show Grid");
                    ui.separator();
                    if ui.button("Game View").clicked() {
                        self.focus_tab(Tab::Game);
                        ui.close();
                    }
                    if ui.button("Scene Viewport").clicked() {
                        self.focus_tab(Tab::SceneViewport);
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Animation Editor").clicked() {
                        self.focus_tab(Tab::AnimationEditor);
                        ui.close();
                    }
                    if ui.button("Animator").clicked() {
                        self.focus_tab(Tab::Animator);
                        ui.close();
                    }
                    if ui.button("Script IDE").clicked() {
                        self.request_script_ide_window();
                        ui.close();
                    }
                    if ui.button("Lighting & Graphics Settings").clicked() {
                        self.selected_entities.clear();
                        self.selected_entity = None;
                        self.inspector_asset_focus = false;
                        self.focus_tab(Tab::Inspector);
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Reset Dock Layout").clicked() {
                        self.reset_layout();
                        ui.close();
                    }
                });

                ui.menu_button("Mode", |ui| {
                    if ui
                        .add_enabled(
                            self.play_state != PlayState::Playing,
                            egui::Button::new(if self.play_state == PlayState::Paused {
                                "Resume"
                            } else {
                                "Play"
                            }),
                        )
                        .clicked()
                    {
                        self.set_play_state(PlayState::Playing);
                        ui.close();
                    }
                    if ui
                        .add_enabled(
                            self.play_state == PlayState::Playing,
                            egui::Button::new("Pause"),
                        )
                        .clicked()
                    {
                        self.set_play_state(PlayState::Paused);
                        ui.close();
                    }
                    if ui
                        .add_enabled(
                            self.play_state == PlayState::Paused,
                            egui::Button::new("Step"),
                        )
                        .clicked()
                    {
                        self.step_play();
                        ui.close();
                    }
                    if ui
                        .add_enabled(
                            self.play_state != PlayState::Stopped,
                            egui::Button::new("Stop"),
                        )
                        .clicked()
                    {
                        self.set_play_state(PlayState::Stopped);
                        ui.close();
                    }
                });

                ui.menu_button("Tools", |ui| {
                    if self.tool_host.is_empty() {
                        ui.weak("No tools found");
                        ui.weak(format!("Create a .lua file in {EDITOR_TOOLS_DIR}"));
                    } else {
                        for (id, title) in self.tool_host.titles() {
                            if ui.button(format!("Open {title}")).clicked() {
                                self.open_tool_tab(&id);
                                ui.close();
                            }
                        }
                    }
                    ui.separator();
                    if ui.button("Animation Editor").clicked() {
                        self.focus_tab(Tab::AnimationEditor);
                        ui.close();
                    }
                    if ui.button("Animator").clicked() {
                        self.focus_tab(Tab::Animator);
                        ui.close();
                    }
                    if ui.button("Lua Script IDE & AI Agent").clicked() {
                        self.request_script_ide_window();
                        ui.close();
                    }
                    if ui.button("Lua Tool Studio").clicked() {
                        self.open_tool_studio();
                        ui.close();
                    }
                    if ui.button("Reload Editor Tools").clicked() {
                        let logs = self.tool_host.reload_all();
                        self.flush_script_logs(logs);
                        ui.close();
                    }
                    ui.separator();
                    ui.weak(format!("Watching {EDITOR_TOOLS_DIR}"));
                });
            });
        });
    }

    fn toolbar(&mut self, ui: &mut egui::Ui) {
        let tint = match self.play_state {
            PlayState::Stopped => ui.visuals().panel_fill,
            PlayState::Playing => egui::Color32::from_rgb(23, 47, 31),
            PlayState::Paused => egui::Color32::from_rgb(52, 42, 21),
        };

        egui::Panel::top("nuts-toolbar")
            .frame(egui::Frame::NONE.fill(tint))
            .show(ui, |ui| {
                ui.add_space(2.0);
                ui.horizontal(|ui| {
                    let button_width = 92.0;
                    let spacing = ui.spacing().item_spacing.x;
                    let buttons_width = button_width * 4.0 + spacing * 3.0;
                    let left_pad = ((ui.available_width() - buttons_width) * 0.5).max(0.0);
                    ui.add_space(left_pad);

                    if toolbar_button(
                        ui,
                        if self.play_state == PlayState::Paused {
                            "Resume"
                        } else {
                            "Play"
                        },
                        self.play_state == PlayState::Playing,
                        PlayState::Playing.accent(),
                    )
                    .clicked()
                    {
                        self.set_play_state(PlayState::Playing);
                    }
                    if ui
                        .add_enabled(
                            self.play_state == PlayState::Playing,
                            egui::Button::new("Pause").min_size(egui::vec2(button_width, 28.0)),
                        )
                        .clicked()
                    {
                        self.set_play_state(PlayState::Paused);
                    }
                    if ui
                        .add_enabled(
                            self.play_state == PlayState::Paused,
                            egui::Button::new("Step").min_size(egui::vec2(button_width, 28.0)),
                        )
                        .clicked()
                    {
                        self.step_play();
                    }
                    if ui
                        .add_enabled(
                            self.play_state != PlayState::Stopped,
                            egui::Button::new("Stop").min_size(egui::vec2(button_width, 28.0)),
                        )
                        .clicked()
                    {
                        self.set_play_state(PlayState::Stopped);
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(format!("{:.0} FPS", self.stats.fps()));
                        ui.separator();
                        if let Some(runtime) = &self.script_runtime {
                            ui.monospace(format!("Lua {:.2}s", runtime.elapsed_time()));
                            ui.separator();
                        }
                        ui.label(
                            egui::RichText::new(self.play_state.label())
                                .strong()
                                .color(self.play_state.color()),
                        );
                        ui.separator();
                        if ui
                            .button(egui::RichText::new("[Script IDE]").small())
                            .on_hover_text("Open the standalone Lua Script IDE")
                            .clicked()
                        {
                            self.request_script_ide_window();
                        }
                        ui.separator();
                    });
                });
                ui.add_space(2.0);
            });
    }

    fn status_bar(&self, ui: &mut egui::Ui) {
        egui::Panel::bottom("nuts-status-bar").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Scene:").weak());
                let path = self
                    .scene_path
                    .as_ref()
                    .map(|path| path.display().to_string())
                    .unwrap_or_else(|| "untitled.nutscene".to_owned());
                ui.monospace(path);
                ui.separator();

                let (color, label) = if self.play_state != PlayState::Stopped {
                    (self.play_state.color(), "Play Mode - changes are temporary")
                } else if self.dirty {
                    (egui::Color32::from_rgb(235, 185, 90), "* Unsaved changes")
                } else {
                    (egui::Color32::from_rgb(100, 210, 130), "Saved")
                };
                ui.colored_label(color, label);

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if self.selected_entities.len() > 1 {
                        ui.label(format!("{} selected", self.selected_entities.len()));
                        ui.separator();
                    } else if let Some(id) = self.selected_entity {
                        if let Some(name) = self.scene.name_of(id) {
                            ui.label(format!("Selected: {name}"));
                            ui.separator();
                        }
                    }
                    ui.label(format!("{} entities", self.scene.entity_count()));
                });
            });
        });
    }

    fn dock_ui(&mut self, ui: &mut egui::Ui) {
        let mut dock_state = match self.dock_state.take() {
            Some(state) => state,
            None => {
                let initial_tool = self.tool_host.ids().into_iter().next();
                default_layout(initial_tool.as_deref())
            }
        };
        self.game_tab_has_focus = dock_state
            .find_active_focused()
            .is_some_and(|(_, tab)| matches!(*tab, Tab::Game));
        {
            let mut viewer = EditorTabViewer { app: self };
            DockArea::new(&mut dock_state).show_inside(ui, &mut viewer);
        }
        self.dock_state = Some(dock_state);
        if let Some(tab) = self.pending_focus_tab.take() {
            self.focus_tab(tab);
        }
    }

    fn hierarchy_ui(&mut self, ui: &mut egui::Ui) {
        if ui.rect_contains_pointer(ui.max_rect()) && ui.input(|input| input.pointer.any_pressed())
        {
            ui.ctx().memory_mut(|memory| memory.stop_text_input());
            self.focused_panel = EditorPanel::Hierarchy;
        }
        let scene_name = self
            .scene_path
            .as_ref()
            .and_then(|path| path.file_name())
            .and_then(|name| name.to_str())
            .unwrap_or("untitled.nutscene")
            .to_owned();
        let mut action: Option<HierarchyAction> = None;
        ui.horizontal(|ui| {
            ui.strong(scene_name);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new(format!("{} entities", self.scene.entity_count())).weak(),
                );
                ui.menu_button("+ Create", |ui| {
                    if ui.button("+ Post Processing Volume").clicked() {
                        action = Some(HierarchyAction::CreatePostProcessVolume { global: false });
                        ui.close();
                    }
                    if ui.button("+ Global Post Processing Volume").clicked() {
                        action = Some(HierarchyAction::CreatePostProcessVolume { global: true });
                        ui.close();
                    }
                    ui.menu_button("UI", |ui| hierarchy_ui_menu(ui, &mut action));
                    if ui.button("Empty").clicked() {
                        action = Some(HierarchyAction::CreateEmpty);
                        ui.close();
                    }
                    if ui.button("Camera").clicked() {
                        action = Some(HierarchyAction::CreateCamera);
                        ui.close();
                    }
                    if ui.button("3D Cube").clicked() {
                        action = Some(HierarchyAction::CreatePrimitive(PrimitiveKind::Cube));
                        ui.close();
                    }
                    if ui.button("3D Sculpt Terrain").clicked() {
                        action = Some(HierarchyAction::CreateTerrain);
                        ui.close();
                    }
                    if ui.button("Water Surface").clicked() {
                        action = Some(HierarchyAction::CreateWater);
                        ui.close();
                    }
                });
            });
        });
        ui.separator();

        let models: Vec<(String, String)> = self
            .asset_catalog
            .all_models_3d()
            .iter()
            .map(|entry| (entry.relative_path.clone(), entry.name.clone()))
            .collect();
        let can_paste = !self.entity_clipboard.is_empty();

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let roots = self.scene.root_entities();
                let mut visited = HashSet::new();
                for root in roots {
                    self.hierarchy_row(ui, root, &mut visited);
                }

                // Show any entities caught in a malformed cycle so nothing is
                // silently hidden from the editor.
                for id in self.scene.entity_ids() {
                    if !visited.contains(&id) {
                        self.hierarchy_row(ui, id, &mut visited);
                    }
                }

                if self.scene.entity_count() == 0 {
                    ui.weak("Scene is empty. Right-click here to create an entity.");
                }

                // Right-clicking the empty area below the rows offers Paste and Create.
                let blank = ui.available_rect_before_wrap();
                if blank.height() > 1.0 {
                    let response = ui.interact(
                        blank,
                        ui.id().with("hierarchy-context"),
                        egui::Sense::click(),
                    );
                    response.context_menu(|ui| {
                        if can_paste && ui.button("Paste").clicked() {
                            action = Some(HierarchyAction::Paste(None));
                            ui.close();
                        }
                        if can_paste {
                            ui.separator();
                        }
                        ui.menu_button("Create", |ui| {
                            if ui.button("Empty").clicked() {
                                action = Some(HierarchyAction::CreateEmpty);
                                ui.close();
                            }
                            if ui.button("Camera").clicked() {
                                action = Some(HierarchyAction::CreateCamera);
                                ui.close();
                            }
                            if ui.button("+ Post Processing Volume").clicked() {
                                action = Some(HierarchyAction::CreatePostProcessVolume {
                                    global: false,
                                });
                                ui.close();
                            }
                            if ui.button("+ Global Post Processing Volume").clicked() {
                                action =
                                    Some(HierarchyAction::CreatePostProcessVolume { global: true });
                                ui.close();
                            }
                            ui.menu_button("UI", |ui| hierarchy_ui_menu(ui, &mut action));
                            if ui.button("3D Cube").clicked() {
                                action =
                                    Some(HierarchyAction::CreatePrimitive(PrimitiveKind::Cube));
                                ui.close();
                            }
                            if ui.button("3D Sculpt Terrain").clicked() {
                                action = Some(HierarchyAction::CreateTerrain);
                                ui.close();
                            }
                            if ui.button("Water Surface").clicked() {
                                action = Some(HierarchyAction::CreateWater);
                                ui.close();
                            }
                            if ui.button("3D Plane").clicked() {
                                action =
                                    Some(HierarchyAction::CreatePrimitive(PrimitiveKind::Plane));
                                ui.close();
                            }
                            if ui.button("2D Sprite Quad").clicked() {
                                action = Some(HierarchyAction::CreatePrimitive(
                                    PrimitiveKind::SpriteQuad,
                                ));
                                ui.close();
                            }
                            ui.separator();
                            ui.menu_button("3D Model", |ui| {
                                if models.is_empty() {
                                    ui.weak("No .obj models under assets/");
                                }
                                for (path, name) in &models {
                                    if ui.button(name).clicked() {
                                        action = Some(HierarchyAction::CreateModel(path.clone()));
                                        ui.close();
                                    }
                                }
                            });
                            ui.separator();
                            if ui.button("Particle System").clicked() {
                                action = Some(HierarchyAction::CreateParticles);
                                ui.close();
                            }
                            ui.separator();
                            if ui.button("Directional Light").clicked() {
                                action =
                                    Some(HierarchyAction::CreateLight(LightPreset::Directional));
                                ui.close();
                            }
                            if ui.button("Point Light").clicked() {
                                action = Some(HierarchyAction::CreateLight(LightPreset::Point));
                                ui.close();
                            }
                            if ui.button("Spot Light").clicked() {
                                action = Some(HierarchyAction::CreateLight(LightPreset::Spot));
                                ui.close();
                            }
                        });
                    });
                }
            });

        if let Some(action) = action {
            self.apply_hierarchy_action(action);
        }
    }

    fn hierarchy_row(&mut self, ui: &mut egui::Ui, id: EntityId, visited: &mut HashSet<EntityId>) {
        if !visited.insert(id) {
            return;
        }
        let Some(name) = self.scene.name_of(id) else {
            return;
        };
        let children = self.scene.children_of(id);
        let selected = self.selected_entities.contains(&id);
        let mut expanded = self.expanded_entities.contains(&id);
        let renaming = self.renaming_entity == Some(id);
        let can_paste = !self.entity_clipboard.is_empty();
        let mut clicked = false;
        let mut shift_click = false;
        let mut command_click = false;
        let mut frame_on_double_click = false;
        let mut drag_started = false;
        let mut action: Option<HierarchyAction> = None;

        ui.horizontal(|ui| {
            if renaming {
                ui.add_space(18.0);
                let response = ui.add(
                    egui::TextEdit::singleline(&mut self.rename_buffer)
                        .desired_width(150.0)
                        .hint_text("Entity name"),
                );
                if self.rename_focus {
                    response.request_focus();
                    self.rename_focus = false;
                }
                let entered = ui.input(|input| input.key_pressed(egui::Key::Enter));
                let cancelled = ui.input(|input| input.key_pressed(egui::Key::Escape));
                if cancelled {
                    self.renaming_entity = None;
                } else if entered || response.lost_focus() {
                    let new_name = self.rename_buffer.trim().to_owned();
                    if !new_name.is_empty() {
                        action = Some(HierarchyAction::Rename(id, new_name));
                    }
                    self.renaming_entity = None;
                }
                return;
            }

            if children.is_empty() {
                ui.add_space(18.0);
            } else {
                let arrow = if expanded { "v" } else { ">" };
                if ui.small_button(arrow).clicked() {
                    expanded = !expanded;
                }
            }

            let response = ui.add(
                egui::Button::selectable(selected, name.as_str())
                    .sense(egui::Sense::click_and_drag()),
            );
            if response.clicked() {
                clicked = true;
                let modifiers = ui.input(|input| input.modifiers);
                shift_click = modifiers.shift;
                command_click = modifiers.command;
            }
            if response.double_clicked() {
                frame_on_double_click = true;
            }
            if response.drag_started() {
                drag_started = true;
            }
            if response.secondary_clicked() {
                if !self.selected_entities.contains(&id) {
                    self.select_single_entity(id);
                }
                self.focused_panel = EditorPanel::Hierarchy;
            }
            response.context_menu(|ui| {
                ui.menu_button("UI", |ui| hierarchy_ui_menu(ui, &mut action));
                if ui.button("Focus (F)").clicked() {
                    action = Some(HierarchyAction::Focus(id));
                    ui.close();
                }
                ui.separator();
                if ui.button("Copy").clicked() {
                    action = Some(HierarchyAction::Copy(id));
                    ui.close();
                }
                if can_paste && ui.button("Paste as Child").clicked() {
                    action = Some(HierarchyAction::Paste(Some(id)));
                    ui.close();
                }
                if ui.button("Duplicate").clicked() {
                    action = Some(HierarchyAction::Duplicate(id));
                    ui.close();
                }
                if ui.button("Rename").clicked() {
                    action = Some(HierarchyAction::BeginRename(id));
                    ui.close();
                }
                ui.separator();
                if ui.button("Delete").clicked() {
                    action = Some(HierarchyAction::Delete(id));
                    ui.close();
                }
            });
        });

        if clicked {
            self.focused_panel = EditorPanel::Hierarchy;
            if shift_click {
                self.select_entity_range(id);
            } else if command_click {
                self.toggle_entity_selection(id);
            } else {
                self.select_single_entity(id);
            }
        }
        if frame_on_double_click {
            self.select_single_entity(id);
            self.focused_panel = EditorPanel::Hierarchy;
            self.frame_selected();
        }
        if drag_started {
            self.focused_panel = EditorPanel::Hierarchy;
            self.dragged_hierarchy_entity = Some(id);
        }
        if let Some(action) = action {
            self.apply_hierarchy_action(action);
            return;
        }

        if expanded {
            self.expanded_entities.insert(id);
            ui.indent(("hierarchy", id.0), |ui| {
                for child in children {
                    self.hierarchy_row(ui, child, visited);
                }
            });
        } else {
            self.expanded_entities.remove(&id);
            // Mark hidden descendants as visited so the orphan/cycle fallback
            // does not draw them as top-level rows while this branch is closed.
            for child in children {
                self.mark_subtree_visited(child, visited);
            }
        }
    }

    /// Mark `id` and all of its descendants as handled without drawing them.
    fn mark_subtree_visited(&self, id: EntityId, visited: &mut HashSet<EntityId>) {
        if !visited.insert(id) {
            return;
        }
        for child in self.scene.children_of(id) {
            self.mark_subtree_visited(child, visited);
        }
    }

    fn viewport_ui(&mut self, ui: &mut egui::Ui) {
        self.gizmo_hotkeys(ui);

        ui.horizontal(|ui| {
            let mut mode = self.gizmo_mode;
            let previous_mode = mode;
            for candidate in GizmoMode::ALL {
                ui.selectable_value(&mut mode, candidate, candidate.label());
            }
            if mode != previous_mode {
                self.set_gizmo_mode(mode);
            }

            ui.separator();
            let mut perspective = self.is_3d();
            let previous = perspective;
            ui.selectable_value(&mut perspective, true, "3D");
            ui.selectable_value(&mut perspective, false, "2D");
            if perspective != previous {
                self.set_projection_mode(perspective);
            }

            ui.separator();
            ui.checkbox(&mut self.show_grid, "Grid");
            ui.checkbox(&mut self.show_gizmos, "Gizmos");
            ui.checkbox(&mut self.show_colliders, "Colliders");

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.toggle_value(&mut self.viewport_show_stats, "Stats");
                let mut preset = "Quality";
                egui::ComboBox::from_id_salt("viewport-quality")
                    .selected_text(preset)
                    .show_ui(ui, |ui| {
                        for option in ["Low", "Medium", "High", "Ultra"] {
                            if ui.selectable_label(false, option).clicked() {
                                self.scene.environment.apply_preset(option);
                                self.mark_dirty();
                                preset = option;
                            }
                        }
                    });
                let _ = preset;
            });
        });
        ui.separator();

        if self.gpu.is_none() || self.offscreen.is_none() {
            ui.centered_and_justified(|ui| {
                ui.label("GPU context unavailable - check the Console tab");
            });
            return;
        }

        let available = ui.available_size();
        if available.x < 8.0 || available.y < 8.0 {
            return;
        }

        let (rect, response) = ui.allocate_exact_size(available, egui::Sense::click_and_drag());
        self.viewport_rect = Some(rect);

        let pixels_per_point = ui.ctx().pixels_per_point();
        let desired_width = (rect.width() * pixels_per_point).round().max(1.0) as u32;
        let desired_height = (rect.height() * pixels_per_point).round().max(1.0) as u32;

        let (texture_id, actual_size) = {
            let (Some(gpu), Some(offscreen)) = (self.gpu.as_mut(), self.offscreen.as_mut()) else {
                return;
            };

            if desired_width != offscreen.width() || desired_height != offscreen.height() {
                offscreen.resize(
                    &gpu.device,
                    &mut gpu.egui_renderer,
                    desired_width,
                    desired_height,
                );
            }

            (
                offscreen.texture_id(),
                [offscreen.width(), offscreen.height()],
            )
        };
        self.viewport_pixels = actual_size;

        ui.painter().image(
            texture_id,
            rect,
            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            egui::Color32::WHITE,
        );
        if self.viewport_show_stats {
            let stats = self
                .scene_renderer
                .as_ref()
                .map(SceneRenderer::last_stats)
                .unwrap_or_default();
            let card = egui::Rect::from_min_size(
                egui::pos2(rect.right() - 220.0, rect.top() + 12.0),
                egui::vec2(208.0, 102.0),
            );
            let painter = ui.painter().with_clip_rect(rect);
            painter.rect_filled(card, 6.0, egui::Color32::from_black_alpha(170));
            painter.rect_stroke(
                card,
                6.0,
                egui::Stroke::new(1.0, egui::Color32::from_rgb(80, 88, 102)),
                egui::StrokeKind::Inside,
            );
            for (index, line) in [
                format!("FPS  {:.0}", self.stats.fps()),
                format!("Frame  {:.2} ms", self.stats.frame_time_ms()),
                format!("Draws  {}", stats.draw_calls),
                format!("Instances  {}", stats.total_instances),
                format!("Tris  {}", stats.triangles),
            ]
            .iter()
            .enumerate()
            {
                painter.text(
                    egui::pos2(card.left() + 10.0, card.top() + 8.0 + index as f32 * 17.0),
                    egui::Align2::LEFT_TOP,
                    line,
                    egui::FontId::monospace(11.0),
                    egui::Color32::from_rgb(225, 230, 238),
                );
            }
        }
        let (border_color, border_width) = match self.play_state {
            PlayState::Stopped => (egui::Color32::from_rgb(70, 75, 86), 1.0),
            PlayState::Playing => (egui::Color32::from_rgb(100, 210, 130), 2.0),
            PlayState::Paused => (egui::Color32::from_rgb(235, 185, 90), 2.0),
        };
        ui.painter().rect_stroke(
            rect,
            egui::CornerRadius::ZERO,
            egui::Stroke::new(border_width, border_color),
            egui::StrokeKind::Inside,
        );

        self.camera_navigation(ui, &response);

        let aspect = actual_size[0] as f32 / actual_size[1].max(1) as f32;
        let collider_edit_consumed = self.collider_edit_ui(ui, rect, &response, aspect);
        if self.collider_edit_mode {
            // Edit Collider owns the pointer: never draw or hit-test the W/E/R
            // transform gizmo while its six handles are visible.
            self.gizmo_drag = None;
            self.gizmo_hover = None;
        } else {
            self.gizmo_ui(ui, rect, &response, aspect);
        }

        let pointer = response
            .hover_pos()
            .or_else(|| ui.ctx().pointer_interact_pos())
            .filter(|pointer| rect.contains(*pointer));
        let primary_pressed =
            ui.input(|input| input.pointer.button_pressed(egui::PointerButton::Primary));
        let primary_down = ui.input(|input| input.pointer.primary_down());
        let primary_released =
            ui.input(|input| input.pointer.button_released(egui::PointerButton::Primary));
        if primary_pressed && response.contains_pointer() {
            ui.ctx().memory_mut(|memory| memory.stop_text_input());
            self.focused_panel = EditorPanel::Viewport;
        }
        let rect_tool_consumed = !self.collider_edit_mode
            && self.rect_tool_ui(
                ui,
                rect,
                aspect,
                pointer,
                primary_pressed,
                primary_down,
                primary_released,
            );
        let terrain_tool_consumed = !self.collider_edit_mode
            && !rect_tool_consumed
            && self.terrain_sculpt_ui(
                ui,
                rect,
                aspect,
                pointer,
                primary_pressed,
                primary_down,
                primary_released,
            );
        self.draw_post_volume_gizmo(ui, rect, aspect);
        self.draw_camera_gizmos(ui, rect, aspect);
        let mut ui_consumed = rect_tool_consumed || terrain_tool_consumed || collider_edit_consumed;
        let ray_hit = pointer
            .map(|point| self.pointer_ray(point, rect, aspect))
            .and_then(|ray| self.scene.raycast_canvas_ui(ray, true));
        if primary_pressed && !ui_consumed && self.gizmo_drag.is_none() {
            if let Some((entity, ui_point)) = ray_hit {
                self.edit_history
                    .checkpoint(&self.scene, self.selected_entity);
                self.select_single_entity(entity);
                let start_position = self.scene.find_by_id(entity).and_then(|rect_entity| {
                    self.scene
                        .world()
                        .get::<&RectTransform>(rect_entity)
                        .ok()
                        .map(|rect| rect.anchored_position)
                });
                if let (Some(start_position), Some(canvas)) =
                    (start_position, self.scene.ui_canvas_of(entity))
                {
                    self.ui_drag = Some(UiDragState {
                        entity,
                        canvas,
                        start_ui: ui_point,
                        start_position,
                    });
                }
                ui_consumed = true;
            }
        }
        if primary_down && !ui_consumed {
            if let (Some(drag), Some(pointer)) = (self.ui_drag.as_ref(), pointer) {
                let ray = self.pointer_ray(pointer, rect, aspect);
                if let Some(ui_point) = self.scene.canvas_ui_point(drag.canvas, ray) {
                    let mut current_rect = self.scene.find_by_id(drag.entity).and_then(|entity| {
                        self.scene
                            .world()
                            .get::<&RectTransform>(entity)
                            .ok()
                            .map(|rect| (*rect).clone())
                    });
                    if let Some(rect) = current_rect.as_mut() {
                        let delta = ui_point - drag.start_ui;
                        rect.anchored_position = drag.start_position + delta;
                        self.scene.insert_component(drag.entity, rect.clone());
                        self.mark_dirty();
                        ui_consumed = true;
                    }
                }
            }
        }
        if primary_released {
            if self.ui_drag.is_some() {
                ui_consumed = true;
            }
            self.ui_drag = None;
        }
        if ray_hit.is_some() {
            ui_consumed = true;
        }

        // A primary click that did not touch a gizmo handle picks the entity under the pointer.
        if response.clicked_by(egui::PointerButton::Primary)
            && self.gizmo_drag.is_none()
            && self.gizmo_hover.is_none()
            && !ui_consumed
        {
            if let Some(pointer) = response.interact_pointer_pos() {
                let modifiers = ui.input(|input| input.modifiers);
                self.pick_at(pointer, rect, aspect, modifiers);
            }
        }

        self.particle_overlay_ui(ui, rect);
    }

    /// Dedicated Unity-style Game view.
    ///
    /// This panel is deliberately read-only with respect to the editor: it
    /// never picks entities, draws gizmos, accepts asset drops, or changes the
    /// scene camera. It only presents the active runtime camera and routes
    /// gameplay input/UI into the Lua runtime.
    fn game_ui(&mut self, ui: &mut egui::Ui) {
        self.game_view_active = true;
        let active_camera = self.scene.active_camera_entity();
        let active_camera_name = active_camera.and_then(|id| self.scene.name_of(id));

        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Display 1:").strong());
            if let Some(name) = active_camera_name.as_deref() {
                ui.label(
                    egui::RichText::new(format!(" {name}"))
                        .color(egui::Color32::from_rgb(120, 205, 255)),
                );
            } else {
                ui.label(
                    egui::RichText::new("! No Active Camera")
                        .color(egui::Color32::from_rgb(245, 120, 105)),
                );
            }
            ui.separator();
            let previous = self.game_aspect;
            egui::ComboBox::from_id_salt("game-aspect-ratio")
                .selected_text(self.game_aspect.label())
                .width(190.0)
                .show_ui(ui, |ui| {
                    for aspect in GameAspectRatio::ALL {
                        ui.selectable_value(&mut self.game_aspect, aspect, aspect.label());
                    }
                });
            if previous != self.game_aspect {
                self.logs
                    .info(format!("Game View aspect: {}", self.game_aspect.label()));
            }
            ui.separator();
            ui.checkbox(&mut self.game_mute_audio, "Mute Audio");
            ui.toggle_value(&mut self.game_show_stats, "Stats");
            if self.play_state != PlayState::Stopped {
                ui.separator();
                ui.label(
                    egui::RichText::new(self.play_state.label())
                        .color(self.play_state.color())
                        .strong(),
                );
            }
        });
        ui.separator();

        if self.gpu.is_none() || self.game_offscreen.is_none() {
            ui.centered_and_justified(|ui| {
                ui.label("GPU context unavailable - check the Console tab");
            });
            return;
        }

        let available = ui.available_size();
        if available.x < 8.0 || available.y < 8.0 {
            return;
        }
        let (panel_rect, response) =
            ui.allocate_exact_size(available, egui::Sense::click_and_drag());
        let game_rect = compute_aspect_fitted_rect(panel_rect, self.game_aspect);
        self.game_view_rect = Some(game_rect);
        self.game_pointer_inside = response.hovered()
            && game_rect.contains(response.hover_pos().unwrap_or_else(|| panel_rect.center()));

        let ppp = ui.ctx().pixels_per_point();
        let render_scale = self.scene.environment.render_scale.clamp(0.1, 1.0);
        let desired_width = (game_rect.width() * ppp * render_scale).round().max(1.0) as u32;
        let desired_height = (game_rect.height() * ppp * render_scale).round().max(1.0) as u32;
        let (texture_id, actual_size) = {
            let (Some(gpu), Some(offscreen)) = (self.gpu.as_mut(), self.game_offscreen.as_mut())
            else {
                return;
            };
            if desired_width != offscreen.width() || desired_height != offscreen.height() {
                offscreen.resize(
                    &gpu.device,
                    &mut gpu.egui_renderer,
                    desired_width,
                    desired_height,
                );
            }
            (
                offscreen.texture_id(),
                [offscreen.width(), offscreen.height()],
            )
        };
        self.game_render_size = actual_size;
        if let Some(runtime) = self.script_runtime.as_mut() {
            runtime.set_viewport_size(actual_size[0] as f32, actual_size[1] as f32);
        }

        let painter = ui.painter().with_clip_rect(panel_rect);
        if game_rect != panel_rect {
            painter.rect_filled(
                panel_rect,
                egui::CornerRadius::ZERO,
                egui::Color32::from_rgb(12, 13, 16),
            );
        }
        painter.image(
            texture_id,
            game_rect,
            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            egui::Color32::WHITE,
        );
        painter.rect_stroke(
            game_rect,
            egui::CornerRadius::ZERO,
            egui::Stroke::new(
                if self.play_state == PlayState::Playing {
                    1.5
                } else {
                    1.0
                },
                if self.play_state == PlayState::Playing {
                    egui::Color32::from_rgb(100, 210, 130)
                } else {
                    egui::Color32::from_rgb(58, 62, 72)
                },
            ),
            egui::StrokeKind::Inside,
        );

        let pointer = response
            .hover_pos()
            .filter(|pointer| game_rect.contains(*pointer));
        let primary_pressed =
            ui.input(|input| input.pointer.button_pressed(egui::PointerButton::Primary));
        let primary_down = ui.input(|input| input.pointer.primary_down());
        let primary_released =
            ui.input(|input| input.pointer.button_released(egui::PointerButton::Primary));
        if self.play_state != PlayState::Stopped && active_camera.is_some() {
            let ui_viewport = Vec2::new(actual_size[0] as f32, actual_size[1] as f32);
            let ui_pointer = pointer.map(|pointer| {
                Vec2::new(
                    ((pointer.x - game_rect.min.x) / game_rect.width().max(1.0)) * ui_viewport.x,
                    ((pointer.y - game_rect.min.y) / game_rect.height().max(1.0)) * ui_viewport.y,
                )
            });
            let ui_events = self.scene.step_ui_interaction(
                ui_viewport,
                ui_pointer,
                primary_down,
                primary_pressed,
                primary_released,
            );
            if !ui_events.is_empty() {
                if let Some(runtime) = self.script_runtime.as_mut() {
                    let logs = runtime.dispatch_ui_events(&mut self.scene, &self.input, &ui_events);
                    self.flush_script_logs(logs);
                }
            }
        }

        if active_camera.is_none() {
            painter.text(
                game_rect.center(),
                egui::Align2::CENTER_CENTER,
                "Display 1 — No cameras rendering",
                egui::FontId::proportional(17.0),
                egui::Color32::from_rgb(185, 188, 195),
            );
        }

        if self.game_show_stats {
            self.game_stats_overlay(ui, game_rect, active_camera_name.as_deref(), actual_size);
        }
    }

    fn game_stats_overlay(
        &self,
        ui: &egui::Ui,
        game_rect: egui::Rect,
        camera_name: Option<&str>,
        resolution: [u32; 2],
    ) {
        let card = egui::Rect::from_min_size(
            egui::pos2(game_rect.right() - 242.0, game_rect.top() + 12.0),
            egui::vec2(230.0, 110.0),
        );
        let painter = ui.painter().with_clip_rect(game_rect);
        painter.rect_filled(card, 6.0, egui::Color32::from_black_alpha(170));
        painter.rect_stroke(
            card,
            6.0,
            egui::Stroke::new(1.0, egui::Color32::from_rgb(90, 100, 115)),
            egui::StrokeKind::Inside,
        );
        let stats = self.game_render_stats;
        let lines = [
            format!("FPS: {:.0}", self.stats.fps()),
            format!("Frame Time: {:.2} ms", self.stats.frame_time_ms()),
            format!("Draw Calls: {}", stats.draw_calls),
            format!("Visible Instances: {}", stats.total_instances),
            format!("Active Camera: {}", camera_name.unwrap_or("None")),
            format!("Resolution: {}×{}", resolution[0], resolution[1]),
        ];
        for (index, line) in lines.iter().enumerate() {
            painter.text(
                egui::pos2(card.left() + 10.0, card.top() + 8.0 + index as f32 * 15.0),
                egui::Align2::LEFT_TOP,
                line,
                egui::FontId::monospace(11.0),
                egui::Color32::from_rgb(225, 230, 238),
            );
        }
    }

    /// Floating Shuriken-style preview controls in the viewport's bottom-right.
    fn particle_overlay_ui(&mut self, ui: &mut egui::Ui, viewport: egui::Rect) {
        let Some(selected) = self.selected_entity else {
            return;
        };
        let Some(entity) = self.scene.find_by_id(selected) else {
            return;
        };
        let Some(mut emitter) = self
            .scene
            .world()
            .get::<&ParticleEmitter>(entity)
            .ok()
            .map(|value| (*value).clone())
        else {
            return;
        };
        if viewport.width() < 320.0 || viewport.height() < 220.0 {
            return;
        }

        let active = self.scene.active_particle_count(selected);
        let playback = self.scene.particle_playback_time(selected);
        let panel_width = 286.0;
        let panel_height = 166.0;
        let origin = egui::pos2(
            viewport.right() - panel_width - 14.0,
            viewport.bottom() - panel_height - 14.0,
        );

        let mut set_playing: Option<bool> = None;
        let mut restart = false;
        let mut stop_clear = false;
        let mut emit = false;
        let mut speed = emitter.config.main.simulation_speed;
        let mut speed_changed = false;

        egui::Area::new(egui::Id::new("particle-effect-overlay"))
            .order(egui::Order::Foreground)
            .fixed_pos(origin)
            .show(ui.ctx(), |ui| {
                ui.set_width(panel_width);
                egui::Frame::popup(ui.style())
                    .fill(egui::Color32::from_black_alpha(200))
                    .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(70, 80, 95)))
                    .corner_radius(6.0)
                    .show(ui, |ui| {
                        ui.set_width(panel_width - 24.0);
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Particle Effect").strong());
                            ui.label(
                                egui::RichText::new(if emitter.playing {
                                    "playing"
                                } else {
                                    "paused"
                                })
                                .weak()
                                .small(),
                            );
                        });
                        ui.horizontal(|ui| {
                            if ui
                                .button(if emitter.playing { "Pause" } else { "Play" })
                                .clicked()
                            {
                                set_playing = Some(!emitter.playing);
                            }
                            if ui.button("Restart").clicked() {
                                restart = true;
                            }
                            if ui.button("Stop (Clear)").clicked() {
                                stop_clear = true;
                            }
                            if ui.button("Emit +25").clicked() {
                                emit = true;
                            }
                        });
                        ui.label(format!(
                            "Active Particles: {active} / {}",
                            emitter.config.main.max_particles
                        ));
                        ui.label(format!("Playback Time: {playback:.2}s"));
                        ui.horizontal(|ui| {
                            ui.label("Simulation Speed");
                            if ui
                                .add(
                                    egui::DragValue::new(&mut speed)
                                        .speed(0.02)
                                        .range(0.0..=8.0),
                                )
                                .changed()
                            {
                                speed_changed = true;
                            }
                        });
                    });
            });

        if let Some(playing) = set_playing {
            emitter.playing = playing;
            self.scene.insert_component(selected, emitter.clone());
            self.mark_dirty();
        }
        if restart {
            self.scene.restart_particles(selected);
            self.mark_dirty();
        }
        if stop_clear {
            emitter.playing = false;
            self.scene.insert_component(selected, emitter.clone());
            self.scene.clear_particles(selected);
            self.mark_dirty();
        }
        if emit {
            self.scene.emit_particles(selected, 25);
        }
        if speed_changed {
            emitter.config.main.simulation_speed = speed;
            self.scene.insert_component(selected, emitter);
            self.mark_dirty();
        }
    }

    /// Unity-style viewport navigation.
    ///
    /// Holding the right mouse button looks around and enables WASD flying
    /// (Q/E move down/up, Shift is a 3x boost). Middle-drag keeps the classic
    /// orbit gesture and the scroll wheel dollies the camera along its view.
    fn camera_navigation(&mut self, ui: &mut egui::Ui, response: &egui::Response) {
        let (secondary_down, secondary_pressed, pointer_delta, shift_down) = ui.input(|input| {
            (
                input.pointer.button_down(egui::PointerButton::Secondary),
                input.pointer.button_pressed(egui::PointerButton::Secondary),
                input.pointer.delta(),
                input.modifiers.shift,
            )
        });
        // Use the real frame time: egui's `stable_dt` is clamped to a 60 Hz
        // minimum, which would make flight speed depend on the monitor rate.
        let dt = (self.stats.frame_time_ms() / 1000.0).clamp(1.0e-4, 0.1);

        if !secondary_down {
            self.camera_fly = false;
        } else if secondary_pressed && response.contains_pointer() {
            // Shift is a fly-speed boost, not a different navigation mode.
            self.camera_fly = true;
            self.fly_camera.sync_from_camera(&self.scene.camera);
        }

        if self.camera_fly {
            ui.ctx().set_cursor_icon(egui::CursorIcon::None);

            if pointer_delta.length_sq() > 0.0 {
                self.fly_camera.look(
                    &mut self.scene.camera,
                    glam::Vec2::new(pointer_delta.x, pointer_delta.y),
                );
            }

            let (forward_axis, right_axis, up_axis) = if ui.ctx().egui_wants_keyboard_input() {
                (0.0, 0.0, 0.0)
            } else {
                ui.input(|input| {
                    let axis = |negative: egui::Key, positive: egui::Key| {
                        f32::from(input.key_down(positive)) - f32::from(input.key_down(negative))
                    };
                    (
                        axis(egui::Key::S, egui::Key::W),
                        axis(egui::Key::A, egui::Key::D),
                        axis(egui::Key::Q, egui::Key::E),
                    )
                })
            };

            let (forward, right, up) = self.fly_camera.basis();
            let velocity = forward * forward_axis + right * right_axis + up * up_axis;
            if velocity.length_squared() > 1.0e-8 {
                let boost = if ui.input(|input| input.modifiers.shift) {
                    3.0
                } else {
                    1.0
                };
                let step = velocity.normalize() * self.fly_camera.speed * boost * dt;
                self.scene.camera.position += step;
                self.scene.camera.target += step;
            }
        }

        // 2D middle-drag pans the view. In 3D, plain middle-drag keeps the
        // familiar orbit gesture; holding Shift never changes or re-centres
        // the orbit pivot.
        let middle_pan = !self.is_3d() && response.dragged_by(egui::PointerButton::Middle);
        if middle_pan {
            let delta = response.drag_delta();
            let camera = &mut self.scene.camera;
            let world_per_point = match camera.projection {
                ProjectionMode::Orthographic { size, .. } => size / response.rect.height().max(1.0),
                ProjectionMode::Perspective { fov_y, .. } => {
                    let distance = (camera.target - camera.position).length();
                    2.0 * distance * (fov_y * 0.5).tan() / response.rect.height().max(1.0)
                }
            };
            let (_, right, up) = camera.basis();
            let pan = -right * delta.x * world_per_point + up * delta.y * world_per_point;
            camera.position += pan;
            camera.target += pan;
        } else if !shift_down && response.dragged_by(egui::PointerButton::Middle) {
            if response.drag_started_by(egui::PointerButton::Middle) {
                self.orbit.target = self.scene.camera.target;
                self.orbit.sync_from_camera(&self.scene.camera);
            }
            let delta = response.drag_delta();
            self.orbit.orbit(delta.x, delta.y);
            self.orbit.apply(&mut self.scene.camera);
        }

        if !self.is_3d() && !self.camera_fly && !ui.ctx().egui_wants_keyboard_input() {
            let (forward_axis, right_axis) = ui.input(|input| {
                let axis = |negative: egui::Key, positive: egui::Key| {
                    f32::from(input.key_down(positive)) - f32::from(input.key_down(negative))
                };
                (
                    axis(egui::Key::ArrowDown, egui::Key::ArrowUp)
                        + axis(egui::Key::S, egui::Key::W),
                    axis(egui::Key::ArrowLeft, egui::Key::ArrowRight)
                        + axis(egui::Key::A, egui::Key::D),
                )
            });
            if forward_axis.abs() > f32::EPSILON || right_axis.abs() > f32::EPSILON {
                let camera = &mut self.scene.camera;
                let size = match camera.projection {
                    ProjectionMode::Orthographic { size, .. } => size,
                    ProjectionMode::Perspective { .. } => 10.0,
                };
                let (_, right, up) = camera.basis();
                let pan = (right * right_axis + up * forward_axis) * size * 0.9 * dt;
                camera.position += pan;
                camera.target += pan;
            }
        }

        // Wheel: dolly normally, or adjust fly speed while RMB is held.
        if response.hovered() {
            let scroll = ui.ctx().input(|input| input.smooth_scroll_delta.y);
            if scroll.abs() > f32::EPSILON {
                // egui reports line-wheel input as points (40 points per notch).
                // Convert back to wheel lines so one notch changes the camera
                // distance by a comfortable percentage instead of several times.
                const POINTS_PER_SCROLL_LINE: f32 = 40.0;
                let scroll_lines = scroll / POINTS_PER_SCROLL_LINE;
                if secondary_down {
                    if self.camera_fly {
                        self.fly_camera.speed =
                            (self.fly_camera.speed * 1.1_f32.powf(scroll_lines)).clamp(0.1, 100.0);
                    }
                } else {
                    let camera = &mut self.scene.camera;
                    let offset = camera.position - camera.target;
                    let distance = offset.length();
                    if distance > 1.0e-4 {
                        let step = scroll_lines * distance * self.orbit.zoom_sensitivity;
                        let new_distance = (distance - step)
                            .clamp(self.orbit.min_distance, self.orbit.max_distance);
                        camera.position = camera.target + offset / distance * new_distance;
                    }
                }
            }
        }
    }

    /// Q/W/E/R switch the active transform tool while the viewport is focused.
    ///
    /// W/Q/E double as fly-camera controls, so the shortcuts are ignored while
    /// the camera is being flown or orbited: moving around must never change
    /// the active transform mode.
    fn gizmo_hotkeys(&mut self, ui: &mut egui::Ui) {
        if self.game_tab_has_focus || ui.ctx().egui_wants_keyboard_input() {
            return;
        }
        let navigating = self.camera_fly
            || ui.input(|input| {
                input.pointer.button_down(egui::PointerButton::Secondary)
                    || input.pointer.button_down(egui::PointerButton::Middle)
            });
        if navigating {
            return;
        }
        let mut requested = None;
        let mut toggle_2d = false;
        let mut frame = false;
        ui.ctx().input(|input| {
            for candidate in GizmoMode::ALL {
                if input.key_pressed(candidate.shortcut()) {
                    requested = Some(candidate);
                }
            }
            toggle_2d = input.key_pressed(egui::Key::Num2);
            frame = input.key_pressed(egui::Key::F);
        });
        if let Some(mode) = requested {
            self.set_gizmo_mode(mode);
        }
        if toggle_2d {
            let perspective = !self.is_3d();
            self.set_projection_mode(perspective);
        }
        if frame {
            self.frame_selected();
        }
    }

    fn frame_selected(&mut self) {
        let Some(selected) = self.selected_entity else {
            return;
        };
        if let Some(canvas) = self.scene.ui_canvas_of(selected) {
            let reference = self
                .scene
                .find_by_id(canvas)
                .and_then(|entity| self.scene.world().get::<&UiCanvas>(entity).ok())
                .map(|canvas| canvas.reference_resolution)
                .unwrap_or(Vec2::new(1280.0, 720.0));
            let matrix = self.scene.canvas_world_matrix(canvas);
            let center =
                matrix.transform_point3(Vec3::new(reference.x * 0.5, reference.y * 0.5, 0.0));
            let distance = reference.y.max(1.0) * 1.15;
            self.orbit.target = center;
            self.orbit.yaw = 0.0;
            self.orbit.pitch = 0.0;
            self.orbit.distance = distance.clamp(self.orbit.min_distance, self.orbit.max_distance);
            if self.is_3d() {
                if let ProjectionMode::Perspective { near, far, .. } = self.scene.camera.projection
                {
                    self.scene.camera.projection = ProjectionMode::Perspective {
                        fov_y: DEFAULT_FOV_Y,
                        near,
                        far: far.max(20000.0),
                    };
                }
            } else {
                self.scene.camera.projection = ProjectionMode::Orthographic {
                    size: distance,
                    near: 0.1,
                    far: 20000.0,
                };
                self.orbit.yaw = 0.0;
                self.orbit.pitch = 0.0;
            }
            self.orbit.apply(&mut self.scene.camera);
            return;
        }
        let mut roots = self.selected_entity_roots();
        if roots.is_empty() {
            roots.push(selected);
        }
        let mut bounds = None;
        for root in roots {
            if let Some((min, max)) = self.entity_focus_bounds(root) {
                extend_focus_bounds(&mut bounds, min, max);
            }
        }
        let Some((min, max)) = bounds else {
            return;
        };
        let center = (min + max) * 0.5;
        let radius = ((max - min) * 0.5).length().max(0.1);
        let aspect = if self.viewport_pixels[1] > 0 {
            self.viewport_pixels[0] as f32 / self.viewport_pixels[1] as f32
        } else {
            16.0 / 9.0
        }
        .max(0.01);

        let camera = &self.scene.camera;
        let offset = camera.position - camera.target;
        let direction = offset.normalize_or(Vec3::Z);
        let mut distance = offset.length().max(0.1);
        match camera.projection {
            ProjectionMode::Perspective { fov_y, .. } => {
                let half_vertical = (fov_y * 0.5).max(0.01);
                let half_horizontal = (half_vertical.tan() * aspect).atan();
                let limiting = half_vertical.min(half_horizontal).max(0.01);
                distance = radius / limiting.sin() * 1.15;
            }
            ProjectionMode::Orthographic { near, far, .. } => {
                let size = (2.0 * radius * 1.15) / aspect.min(1.0);
                self.scene.camera.projection = ProjectionMode::Orthographic {
                    size: size.max(0.1),
                    near,
                    far,
                };
                distance = distance.max(radius * 2.0).max(1.0);
            }
        }

        self.orbit.target = center;
        self.orbit.yaw = direction.x.atan2(direction.z);
        self.orbit.pitch = direction
            .y
            .clamp(-1.0, 1.0)
            .asin()
            .clamp(self.orbit.min_pitch, self.orbit.max_pitch);
        self.orbit.distance = distance
            .max(self.orbit.min_distance)
            .min(self.orbit.max_distance);
        self.orbit.apply(&mut self.scene.camera);
    }

    fn entity_focus_bounds(&self, id: EntityId) -> Option<(Vec3, Vec3)> {
        let Some(entity) = self.scene.find_by_id(id) else {
            return None;
        };
        let world = self.world_matrix_of(id);
        let mut bounds = None;

        if let Some(world) = world {
            if let Ok(mesh) = self.scene.world().get::<&MeshRenderer>(entity) {
                let (local_min, local_max) = mesh
                    .mesh_path
                    .as_deref()
                    .and_then(|path| self.scene.mesh_asset(path))
                    .map(|mesh| (mesh.aabb_min, mesh.aabb_max))
                    .unwrap_or_else(|| primitive_focus_bounds(mesh.primitive));
                for corner in 0..8 {
                    let point = Vec3::new(
                        if corner & 1 == 0 {
                            local_min.x
                        } else {
                            local_max.x
                        },
                        if corner & 2 == 0 {
                            local_min.y
                        } else {
                            local_max.y
                        },
                        if corner & 4 == 0 {
                            local_min.z
                        } else {
                            local_max.z
                        },
                    );
                    let point = world.transform_point3(point);
                    extend_focus_bounds(&mut bounds, point, point);
                }
            }
            if let Ok(character) = self.scene.world().get::<&CharacterComponent>(entity) {
                if let Ok(asset) = load_character_cached(Path::new("."), &character.character_path)
                {
                    let min = asset.mesh.aabb_min;
                    let max = asset.mesh.aabb_max;
                    for corner in 0..8 {
                        let point = Vec3::new(
                            if corner & 1 == 0 { min.x } else { max.x },
                            if corner & 2 == 0 { min.y } else { max.y },
                            if corner & 4 == 0 { min.z } else { max.z },
                        );
                        let point = world.transform_point3(point);
                        extend_focus_bounds(&mut bounds, point, point);
                    }
                }
            }
            if let Ok(collider) = self.scene.world().get::<&Collider>(entity) {
                let collider_bounds = collider.world_bounds(&world);
                extend_focus_bounds(&mut bounds, collider_bounds.min(), collider_bounds.max());
            }
        }

        for child in self.scene.children_of(id) {
            if let Some((child_min, child_max)) = self.entity_focus_bounds(child) {
                extend_focus_bounds(&mut bounds, child_min, child_max);
            }
        }

        if bounds.is_none() {
            if let Some(world) = world {
                let point = world.w_axis.truncate();
                extend_focus_bounds(
                    &mut bounds,
                    point - Vec3::splat(0.5),
                    point + Vec3::splat(0.5),
                );
            }
        }
        bounds
    }

    fn set_gizmo_mode(&mut self, mode: GizmoMode) {
        if self.gizmo_mode == mode {
            return;
        }
        self.gizmo_mode = mode;
        self.gizmo_drag = None;
        self.gizmo_hover = None;
        self.logs.info(format!("Gizmo mode: {}", mode.name()));
    }

    /// Sculpt the selected dynamic-mesh terrain with the primary mouse button.
    #[allow(clippy::too_many_arguments)]
    fn terrain_sculpt_ui(
        &mut self,
        ui: &mut egui::Ui,
        rect: egui::Rect,
        aspect: f32,
        pointer: Option<egui::Pos2>,
        primary_pressed: bool,
        primary_down: bool,
        primary_released: bool,
    ) -> bool {
        if !self.terrain_sculpt_active {
            self.terrain_stroke = None;
            self.terrain_hover = None;
            return false;
        }
        let Some(entity_id) = self.selected_entity else {
            self.terrain_stroke = None;
            self.terrain_hover = None;
            return false;
        };
        let Some(entity) = self.scene.find_by_id(entity_id) else {
            return false;
        };
        let Some(terrain) = self
            .scene
            .world()
            .get::<&TerrainComponent>(entity)
            .ok()
            .map(|terrain| (*terrain).clone())
        else {
            self.terrain_stroke = None;
            self.terrain_hover = None;
            return false;
        };
        // Only an already-running stroke may keep receiving pointer input
        // outside the viewport. A fresh click in the Inspector must never
        // sculpt the terrain behind it.
        let pointer = if self.terrain_stroke.is_some() {
            ui.ctx().pointer_interact_pos().or(pointer)
        } else {
            pointer
        };
        let frame_dt = (self.stats.frame_time_ms() / 1000.0).clamp(1.0e-4, 0.1);
        if primary_down && (self.terrain_stroke.is_some() || terrain.stroke_active) {
            ui.ctx().request_repaint();
        }
        let Some(pointer) = pointer else {
            if primary_released {
                self.relax_finished_terrain_stroke(entity_id, &terrain);
                self.end_terrain_sculpt_stroke(entity_id);
                self.terrain_stroke = None;
                self.terrain_stroke_path.clear();
                self.clear_terrain_flatten_plane(entity_id);
            }
            return self.terrain_stroke.is_some();
        };
        let ray = self.pointer_ray(pointer, rect, aspect);
        let world = self.world_matrix_of(entity_id).unwrap_or(Mat4::IDENTITY);
        let inverse_world = world.inverse();
        let local_ray = ray.in_local_space(&inverse_world);
        let camera_forward_local = inverse_world
            .transform_vector3(self.viewport_camera().forward())
            .normalize_or(Vec3::NEG_Z);
        let invert = ui.input(|input| input.modifiers.shift);
        let is_grab = terrain.tool == SculptTool::Move;
        let ray_tracked_tool = !matches!(
            terrain.tool,
            SculptTool::Move
                | SculptTool::Stamp
                | SculptTool::PaintLayer
                | SculptTool::PaintMesh
                | SculptTool::EraseMesh
        );
        let is_stamp = terrain.tool == SculptTool::Stamp;
        let hit = terrain.raycast_local(local_ray);
        let ray_local_dir = local_ray.direction.normalize_or(Vec3::Z);
        let mut consumed = false;
        if primary_pressed {
            if let Some((_, local_pos, normal)) = hit {
                self.edit_history
                    .checkpoint(&self.scene, self.selected_entity);
                self.clear_terrain_flatten_plane(entity_id);
                self.begin_terrain_sculpt_stroke(
                    entity_id,
                    local_pos,
                    normal,
                    camera_forward_local,
                    invert,
                );
                self.terrain_stroke_path.clear();
                self.terrain_stroke_path.push(local_pos);
                let grab_last_plane = local_ray
                    .intersect_plane(local_pos, ray_local_dir)
                    .unwrap_or(local_pos);
                self.terrain_stroke = Some(TerrainStroke {
                    entity: entity_id,
                    last_local: local_pos,
                    grab_anchor: local_pos,
                    plane_normal: ray_local_dir,
                    grab_last_plane,
                });
                self.terrain_hover = Some(TerrainHover {
                    entity: entity_id,
                    local_pos,
                    normal,
                });
                if is_stamp {
                    self.apply_terrain_stamp(entity_id, local_pos, invert);
                    self.record_terrain_stroke_point(local_pos, terrain.brush_radius);
                } else if ray_tracked_tool {
                    if terrain.tool == SculptTool::Flatten {
                        if let Some((stroke_pos, stroke_normal)) =
                            self.apply_terrain_stroke_ray(entity_id, local_ray, frame_dt, invert)
                        {
                            self.terrain_hover = Some(TerrainHover {
                                entity: entity_id,
                                local_pos: stroke_pos,
                                normal: stroke_normal,
                            });
                            self.record_terrain_stroke_point(stroke_pos, terrain.brush_radius);
                        }
                    } else {
                        // `begin_stroke` already stamped the first dab.
                        self.record_terrain_stroke_point(local_pos, terrain.brush_radius);
                    }
                } else {
                    self.apply_terrain_brush(
                        entity_id,
                        local_pos,
                        local_pos,
                        Vec3::ZERO,
                        0.03,
                        invert,
                        Some(normal),
                        ray_local_dir,
                    );
                }
                consumed = true;
            } else {
                self.terrain_stroke = None;
            }
        } else if primary_down {
            if let Some(stroke) = self.terrain_stroke {
                if stroke.entity == entity_id {
                    if is_grab {
                        if let Some(plane_point) =
                            local_ray.intersect_plane(stroke.grab_anchor, stroke.plane_normal)
                        {
                            let delta = plane_point - stroke.grab_last_plane;
                            let mut next_stroke = TerrainStroke {
                                grab_last_plane: plane_point,
                                ..stroke
                            };
                            if delta.length_squared() > 1.0e-10 {
                                let center = stroke.last_local + delta;
                                let normal = terrain.surface_normal(center).normalize_or(Vec3::Y);
                                self.terrain_hover = Some(TerrainHover {
                                    entity: entity_id,
                                    local_pos: center,
                                    normal,
                                });
                                self.apply_terrain_brush(
                                    entity_id,
                                    center,
                                    center,
                                    delta,
                                    0.06,
                                    invert,
                                    Some(normal),
                                    ray_local_dir,
                                );
                                next_stroke.last_local = center;
                            }
                            self.terrain_stroke = Some(next_stroke);
                            consumed = true;
                        }
                    } else if is_stamp {
                        // Stamp Terrain fires once on mouse-down. Holding the
                        // button must not keep stamping.
                        consumed = true;
                    } else if ray_tracked_tool {
                        if let Some((stroke_pos, stroke_normal)) =
                            self.apply_terrain_stroke_ray(entity_id, local_ray, frame_dt, invert)
                        {
                            self.terrain_hover = Some(TerrainHover {
                                entity: entity_id,
                                local_pos: stroke_pos,
                                normal: stroke_normal,
                            });
                            self.record_terrain_stroke_point(stroke_pos, terrain.brush_radius);
                            self.terrain_stroke = Some(TerrainStroke {
                                last_local: stroke_pos,
                                ..stroke
                            });
                            consumed = true;
                        }
                    } else if let Some((_, local_pos, normal)) = hit {
                        self.terrain_hover = Some(TerrainHover {
                            entity: entity_id,
                            local_pos,
                            normal,
                        });
                        self.apply_terrain_brush(
                            entity_id,
                            local_pos,
                            stroke.last_local,
                            local_pos - stroke.last_local,
                            0.03,
                            invert,
                            Some(normal),
                            ray_local_dir,
                        );
                        self.record_terrain_stroke_point(local_pos, terrain.brush_radius);
                        self.terrain_stroke = Some(TerrainStroke {
                            last_local: local_pos,
                            ..stroke
                        });
                        consumed = true;
                    }
                }
            }
        } else {
            if primary_released && self.terrain_stroke.is_some() {
                consumed = true;
            }
            if primary_released {
                self.relax_finished_terrain_stroke(entity_id, &terrain);
                self.end_terrain_sculpt_stroke(entity_id);
                self.terrain_stroke = None;
                self.terrain_stroke_path.clear();
                self.clear_terrain_flatten_plane(entity_id);
            }
            self.terrain_hover = hit.map(|(_, local_pos, normal)| TerrainHover {
                entity: entity_id,
                local_pos,
                normal,
            });
        }

        let preview = self.terrain_hover.or_else(|| {
            self.terrain_stroke.map(|stroke| TerrainHover {
                entity: stroke.entity,
                local_pos: stroke.last_local,
                normal: Vec3::Y,
            })
        });
        if let Some(preview) = preview.filter(|preview| preview.entity == entity_id) {
            let live_terrain = self
                .scene
                .world()
                .get::<&TerrainComponent>(entity)
                .ok()
                .map(|terrain| (*terrain).clone());
            let preview_terrain = live_terrain.as_ref().unwrap_or(&terrain);
            self.draw_terrain_brush_preview(ui, rect, aspect, world, preview_terrain, preview);
        }
        if primary_down && self.terrain_stroke.is_some() {
            ui.ctx().request_repaint();
        }
        consumed
    }

    fn begin_terrain_sculpt_stroke(
        &mut self,
        entity_id: EntityId,
        hit_pos: Vec3,
        hit_normal: Vec3,
        ray_dir: Vec3,
        invert: bool,
    ) {
        let Some(entity) = self.scene.find_by_id(entity_id) else {
            return;
        };
        let Some(mut terrain) = self
            .scene
            .world()
            .get::<&TerrainComponent>(entity)
            .ok()
            .map(|terrain| (*terrain).clone())
        else {
            return;
        };
        terrain.begin_stroke_with_invert(hit_pos, hit_normal, ray_dir, invert);
        self.scene.insert_component(entity_id, terrain);
    }

    fn end_terrain_sculpt_stroke(&mut self, entity_id: EntityId) {
        let Some(entity) = self.scene.find_by_id(entity_id) else {
            return;
        };
        let Some(mut terrain) = self
            .scene
            .world()
            .get::<&TerrainComponent>(entity)
            .ok()
            .map(|terrain| (*terrain).clone())
        else {
            return;
        };
        if terrain.stroke_active {
            terrain.end_stroke();
            self.scene.insert_component(entity_id, terrain);
        }
    }

    fn record_terrain_stroke_point(&mut self, point: Vec3, radius: f32) {
        let spacing = (radius * 0.4).max(0.05);
        if self
            .terrain_stroke_path
            .last()
            .is_some_and(|last| last.distance(point) < spacing)
        {
            return;
        }
        if self.terrain_stroke_path.len() >= 96 {
            self.terrain_stroke_path.remove(1);
        }
        self.terrain_stroke_path.push(point);
    }

    fn relax_finished_terrain_stroke(&mut self, entity_id: EntityId, terrain: &TerrainComponent) {
        if matches!(
            terrain.tool,
            SculptTool::Move
                | SculptTool::Stamp
                | SculptTool::PaintLayer
                | SculptTool::PaintMesh
                | SculptTool::EraseMesh
        ) || terrain.build_smoothing <= 0.0
            || terrain.brush_lock_axis.is_some()
        {
            return;
        }
        let Some(stroke) = self.terrain_stroke else {
            return;
        };
        if stroke.entity != entity_id {
            return;
        }
        let centers = if self.terrain_stroke_path.is_empty() {
            vec![stroke.last_local]
        } else {
            self.terrain_stroke_path.clone()
        };
        self.relax_terrain_surface_path(
            entity_id,
            &centers,
            terrain.brush_radius * 1.15,
            terrain.build_smoothing * 0.5,
        );
    }

    fn relax_terrain_surface_path(
        &mut self,
        entity_id: EntityId,
        centers: &[Vec3],
        radius: f32,
        strength: f32,
    ) {
        let Some(entity) = self.scene.find_by_id(entity_id) else {
            return;
        };
        let Some(mut terrain) = self
            .scene
            .world()
            .get::<&TerrainComponent>(entity)
            .ok()
            .map(|terrain| (*terrain).clone())
        else {
            return;
        };
        if terrain.relax_surface_path(centers, radius, strength) {
            self.scene.insert_component(entity_id, terrain);
            self.mark_dirty();
        }
    }

    fn clear_terrain_flatten_plane(&mut self, entity_id: EntityId) {
        let Some(entity) = self.scene.find_by_id(entity_id) else {
            return;
        };
        let Some(mut terrain) = self
            .scene
            .world()
            .get::<&TerrainComponent>(entity)
            .ok()
            .map(|terrain| (*terrain).clone())
        else {
            return;
        };
        let had_state =
            terrain.flatten_plane.take().is_some() | terrain.brush_basis.take().is_some();
        if had_state {
            terrain.revision = terrain.revision.wrapping_add(1);
            self.scene.insert_component(entity_id, terrain);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_terrain_brush(
        &mut self,
        entity_id: EntityId,
        local_pos: Vec3,
        last_local: Vec3,
        stroke_delta: Vec3,
        dt: f32,
        invert: bool,
        normal: Option<Vec3>,
        ray_dir: Vec3,
    ) {
        let Some(entity) = self.scene.find_by_id(entity_id) else {
            return;
        };
        let Some(mut terrain) = self
            .scene
            .world()
            .get::<&TerrainComponent>(entity)
            .ok()
            .map(|terrain| (*terrain).clone())
        else {
            return;
        };
        let _ = last_local;
        let _ = normal;
        let _ = ray_dir;
        terrain.sculpt_at(local_pos, stroke_delta, dt, invert);
        self.scene.insert_component(entity_id, terrain);
        self.mark_dirty();
    }

    fn apply_terrain_stamp(&mut self, entity_id: EntityId, local_pos: Vec3, invert: bool) {
        let Some(entity) = self.scene.find_by_id(entity_id) else {
            return;
        };
        let Some(mut terrain) = self
            .scene
            .world()
            .get::<&TerrainComponent>(entity)
            .ok()
            .map(|terrain| (*terrain).clone())
        else {
            return;
        };
        if terrain.stamp_terrain(local_pos, invert) {
            self.scene.insert_component(entity_id, terrain);
            self.mark_dirty();
        }
    }

    fn apply_terrain_stroke_ray(
        &mut self,
        entity_id: EntityId,
        local_ray: Ray,
        dt: f32,
        invert: bool,
    ) -> Option<(Vec3, Vec3)> {
        let entity = self.scene.find_by_id(entity_id)?;
        let mut terrain = self
            .scene
            .world()
            .get::<&TerrainComponent>(entity)
            .ok()
            .map(|terrain| (*terrain).clone())?;
        if !terrain.stroke_active {
            return None;
        }
        terrain.sculpt_stroke_ray(local_ray, dt, invert);
        let stroke_pos = terrain.stroke_pos;
        let stroke_normal = terrain.stroke_normal;
        self.scene.insert_component(entity_id, terrain);
        self.mark_dirty();
        Some((stroke_pos, stroke_normal))
    }

    fn draw_terrain_brush_preview(
        &self,
        ui: &egui::Ui,
        rect: egui::Rect,
        aspect: f32,
        world: Mat4,
        terrain: &TerrainComponent,
        hover: TerrainHover,
    ) {
        let view_proj = self.viewport_view_proj(aspect);
        let active = self.terrain_stroke.is_some();
        let local_center = hover.local_pos;
        let world_pos = world.transform_point3(local_center);
        let Some(center) = project_point(&view_proj, rect, world_pos) else {
            return;
        };
        let painter = ui.painter().with_clip_rect(rect);
        let color = if active {
            egui::Color32::from_rgb(255, 170, 70)
        } else {
            egui::Color32::from_rgb(235, 235, 235)
        };
        let normal = if terrain.tool == SculptTool::Flatten {
            terrain
                .flatten_plane
                .map(|(_, normal)| normal)
                .unwrap_or_else(|| hover.normal.normalize_or(Vec3::Y))
        } else if terrain.tool.category() == TerrainToolCategory::Terrain {
            Vec3::Y
        } else {
            terrain
                .brush_lock_axis
                .map(TerrainBrushAxis::vector)
                .unwrap_or_else(|| hover.normal.normalize_or(Vec3::Y))
        };
        let tangent = nuts_core::orthonormal_tangent(normal);
        let bitangent = normal.cross(tangent).normalize_or(Vec3::X);
        let radius = terrain.brush_radius;
        for (scale, stroke_width, alpha) in [(1.0, 1.8, 1.0), (0.5, 1.0, 0.55)] {
            let mut points = Vec::new();
            for segment in 0..=48 {
                let angle = segment as f32 / 48.0 * std::f32::consts::TAU;
                let local = local_center
                    + (tangent * angle.cos() + bitangent * angle.sin()) * radius * scale;
                if let Some(point) = project_point(&view_proj, rect, world.transform_point3(local))
                {
                    points.push(point);
                }
            }
            if points.len() > 1 {
                painter.add(egui::Shape::line(
                    points,
                    egui::Stroke::new(stroke_width, color.gamma_multiply(alpha)),
                ));
            }
        }
        painter.circle_filled(center, 2.5, color);
        let normal_end = world.transform_point3(local_center + normal * 0.75);
        if let Some(normal_end) = project_point(&view_proj, rect, normal_end) {
            painter.line_segment([center, normal_end], egui::Stroke::new(2.0, color));
        }
        if let Some(layer) = terrain.layers.get(terrain.selected_layer) {
            painter.text(
                center + egui::vec2(12.0, -8.0),
                egui::Align2::LEFT_CENTER,
                &layer.name,
                egui::FontId::proportional(12.0),
                color,
            );
        }
    }

    /// Return the selected entity's collider, if it has one.
    fn collider_of(&self, id: EntityId) -> Option<Collider> {
        let entity = self.scene.find_by_id(id)?;
        self.scene
            .world()
            .get::<&Collider>(entity)
            .ok()
            .map(|collider| *collider)
    }

    /// Read-only source description for a Mesh collider Inspector row.
    fn mesh_collider_source(&self, id: EntityId) -> (String, bool) {
        let Some(entity) = self.scene.find_by_id(id) else {
            return ("No Mesh Renderer".to_owned(), true);
        };
        let Ok(renderer) = self.scene.world().get::<&MeshRenderer>(entity) else {
            return ("No Mesh Renderer".to_owned(), true);
        };
        let triangles = self
            .scene
            .resolve_mesh_collider_geometry(id)
            .map(|geometry| geometry.triangle_count())
            .unwrap_or(0);
        let source = renderer
            .mesh_path
            .as_deref()
            .map(str::trim)
            .filter(|path| !path.is_empty())
            .map(|path| {
                Path::new(path)
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or(path)
                    .to_owned()
            })
            .unwrap_or_else(|| renderer.primitive.label().to_owned());
        (
            format!("{source} ({} tris)", format_with_commas(triangles)),
            false,
        )
    }

    /// Clear the collider edit session and its transient drag state.
    fn exit_collider_edit_mode(&mut self) {
        let had_drag = self.active_collider_drag.is_some();
        if !self.collider_edit_mode {
            self.collider_edit_entity = None;
            self.collider_handle_hover = None;
            self.active_collider_drag = None;
        } else {
            self.collider_edit_mode = false;
            self.collider_edit_entity = None;
            self.collider_handle_hover = None;
            self.active_collider_drag = None;
            self.logs.info("Collider edit mode off");
        }
        if had_drag {
            // Finish a drag interrupted by Esc, Play Mode or selection changes
            // as a single undoable state.
            self.commit_history_state();
        }
    }

    /// Keep edit mode valid as selection, components or Play Mode change.
    fn sync_collider_edit_mode(&mut self) {
        if !self.collider_edit_mode {
            return;
        }
        if self.play_state != PlayState::Stopped {
            self.exit_collider_edit_mode();
            return;
        }
        let selected = self.selected_entity;
        let valid = selected.is_some()
            && selected == self.collider_edit_entity
            && selected
                .and_then(|id| self.collider_of(id))
                .map(|collider| collider.is_editable_bounds())
                .unwrap_or(false);
        if !valid {
            self.exit_collider_edit_mode();
        }
    }

    /// Six world-space handles matching the rendered collider wireframe.
    fn collider_handle_worlds(&self, collider: &Collider, world: Mat4) -> Vec<ColliderHandleWorld> {
        let scale = Vec3::new(
            world.x_axis.truncate().length(),
            world.y_axis.truncate().length(),
            world.z_axis.truncate().length(),
        );
        match collider.shape {
            ColliderShape::Box { half_extents } => {
                let half = half_extents.abs();
                ColliderHandleId::ALL
                    .into_iter()
                    .map(|id| {
                        let dir = id.local_dir();
                        let position =
                            world.transform_point3(collider.offset + dir * half[id.axis_index()]);
                        let axis_vector = world.transform_vector3(dir);
                        let axis_scale = axis_vector.length().max(1.0e-4);
                        ColliderHandleWorld {
                            id,
                            position,
                            axis: axis_vector / axis_scale,
                            axis_scale,
                        }
                    })
                    .collect()
            }
            ColliderShape::Sphere { radius } => {
                let radius = radius.abs() * scale.max_element().max(1.0e-4);
                let center = world.transform_point3(collider.offset);
                ColliderHandleId::ALL
                    .into_iter()
                    .map(|id| ColliderHandleWorld {
                        id,
                        position: center + id.local_dir() * radius,
                        axis: id.local_dir(),
                        axis_scale: scale.max_element().max(1.0e-4),
                    })
                    .collect()
            }
            ColliderShape::Capsule {
                radius,
                half_height,
            } => {
                let x_axis = world.x_axis.truncate().normalize_or(Vec3::X);
                let y_axis = world.y_axis.truncate().normalize_or(Vec3::Y);
                let z_axis = world.z_axis.truncate().normalize_or(Vec3::Z);
                let radial_scale = scale.x.max(scale.z).max(1.0e-4);
                let radius = radius.abs() * radial_scale;
                let total_half_height = half_height.abs().max(0.0) * scale.y + radius;
                let center = world.transform_point3(collider.offset);
                ColliderHandleId::ALL
                    .into_iter()
                    .map(|id| match id {
                        ColliderHandleId::PosY | ColliderHandleId::NegY => {
                            let dir = id.local_dir();
                            ColliderHandleWorld {
                                id,
                                position: center + y_axis * total_half_height * dir.y,
                                axis: y_axis * dir.y,
                                axis_scale: scale.y.max(1.0e-4),
                            }
                        }
                        _ => {
                            let axis = match id {
                                ColliderHandleId::PosX => x_axis,
                                ColliderHandleId::NegX => -x_axis,
                                ColliderHandleId::PosZ => z_axis,
                                _ => -z_axis,
                            };
                            ColliderHandleWorld {
                                id,
                                position: center + axis * radius,
                                axis,
                                axis_scale: radial_scale,
                            }
                        }
                    })
                    .collect()
            }
            ColliderShape::Mesh => Vec::new(),
        }
    }

    /// Draw the six collider handles and service hover/press/drag input.
    fn collider_edit_ui(
        &mut self,
        ui: &mut egui::Ui,
        rect: egui::Rect,
        response: &egui::Response,
        aspect: f32,
    ) -> bool {
        self.sync_collider_edit_mode();
        if !self.collider_edit_mode {
            return false;
        }
        let Some(entity) = self
            .selected_entity
            .filter(|id| self.scene.find_by_id(*id).is_some())
        else {
            self.exit_collider_edit_mode();
            return false;
        };
        let Some(collider) = self.collider_of(entity) else {
            self.exit_collider_edit_mode();
            return false;
        };
        if !collider.is_editable_bounds() {
            self.exit_collider_edit_mode();
            return false;
        }
        let Some(world) = self.world_matrix_of(entity) else {
            self.exit_collider_edit_mode();
            return false;
        };

        let escaped =
            ui.input_mut(|input| input.consume_key(egui::Modifiers::NONE, egui::Key::Escape));
        if escaped {
            self.exit_collider_edit_mode();
            return false;
        }

        let view_proj = self.viewport_view_proj(aspect);
        let handles = self.collider_handle_worlds(&collider, world);
        let projected: Vec<(ColliderHandleWorld, egui::Pos2, f32)> = handles
            .iter()
            .filter_map(|handle| {
                project_with_depth(&view_proj, rect, handle.position)
                    .map(|(screen, depth)| (*handle, screen, depth))
            })
            .collect();

        let pointer = ui
            .ctx()
            .pointer_interact_pos()
            .or_else(|| response.hover_pos());
        let primary_pressed =
            ui.input(|input| input.pointer.button_pressed(egui::PointerButton::Primary));
        let primary_down = ui.input(|input| input.pointer.primary_down());
        let alt_held = ui.input(|input| input.modifiers.alt);

        if let Some(drag) = self.active_collider_drag.clone() {
            if primary_down {
                if let Some(pointer) = pointer {
                    self.apply_collider_handle_drag(&drag, pointer, rect, aspect, alt_held);
                }
            } else {
                self.active_collider_drag = None;
                // Publish the final size immediately so redo works even before
                // the delayed history coalescer runs.
                self.commit_history_state();
            }
        } else {
            let hover = pointer.and_then(|pointer| hit_test_collider_handles(&projected, pointer));
            self.collider_handle_hover = hover;
            if primary_pressed && response.contains_pointer() {
                if let (Some(handle_id), Some(pointer)) = (hover, pointer) {
                    if let Some(handle) = handles.iter().find(|handle| handle.id == handle_id) {
                        let ray = self.pointer_ray(pointer, rect, aspect);
                        let start_axis_t = axis_ray_parameter(handle.position, handle.axis, &ray);
                        self.edit_history
                            .checkpoint(&self.scene, self.selected_entity);
                        self.active_collider_drag = Some(ColliderHandleDragState {
                            entity,
                            handle: handle_id,
                            initial_collider: collider,
                            drag_origin_world: handle.position,
                            drag_axis_world: handle.axis,
                            start_axis_t,
                            axis_scale: handle.axis_scale,
                        });
                    }
                }
            }
        }

        let active_drag = self.active_collider_drag.as_ref();
        let active_handle = active_drag.map(|drag| drag.handle);
        let painter = ui.painter().with_clip_rect(rect);

        if let Some(drag) = active_drag {
            let guide = self.gizmo_scale(drag.drag_origin_world).max(0.25);
            let start = drag.drag_origin_world - drag.drag_axis_world * guide;
            let end = drag.drag_origin_world + drag.drag_axis_world * guide;
            if let (Some(start), Some(end)) = (
                project_point(&view_proj, rect, start),
                project_point(&view_proj, rect, end),
            ) {
                painter.line_segment(
                    [start, end],
                    egui::Stroke::new(
                        1.0,
                        egui::Color32::from_rgba_unmultiplied(255, 228, 94, 110),
                    ),
                );
            }
        }

        for (handle, screen, _) in &projected {
            let is_active =
                Some(handle.id) == active_handle || Some(handle.id) == self.collider_handle_hover;
            let size = if is_active { 10.0 } else { 8.0 };
            let handle_rect = egui::Rect::from_center_size(*screen, egui::vec2(size, size));
            let fill = if is_active {
                egui::Color32::from_rgb(255, 228, 94)
            } else {
                egui::Color32::from_rgb(76, 224, 104)
            };
            painter.rect_filled(handle_rect, 1.0, fill);
            painter.rect_stroke(
                handle_rect,
                1.0,
                egui::Stroke::new(1.5, egui::Color32::from_rgb(18, 22, 26)),
                egui::StrokeKind::Outside,
            );
        }

        active_drag.is_some() || self.collider_handle_hover.is_some()
    }

    /// Apply one frame of collider resize from the current pointer ray.
    fn apply_collider_handle_drag(
        &mut self,
        drag: &ColliderHandleDragState,
        pointer: egui::Pos2,
        rect: egui::Rect,
        aspect: f32,
        symmetric_alt: bool,
    ) {
        let ray = self.pointer_ray(pointer, rect, aspect);
        let current_axis_t = axis_ray_parameter(drag.drag_origin_world, drag.drag_axis_world, &ray);
        let world_delta = current_axis_t - drag.start_axis_t;
        if !world_delta.is_finite() {
            return;
        }
        let local_delta = world_delta / drag.axis_scale.max(1.0e-4);
        let mut updated = drag.initial_collider;
        nuts_core::apply_collider_handle_drag(
            &mut updated,
            drag.handle,
            local_delta,
            symmetric_alt,
        );
        self.scene.insert_component(drag.entity, updated);
        self.scene.update_world_transforms();
        self.mark_dirty();
    }

    /// Draw and interact with the transform gizmo of the selected entity.
    fn gizmo_ui(
        &mut self,
        ui: &mut egui::Ui,
        rect: egui::Rect,
        response: &egui::Response,
        aspect: f32,
    ) {
        if matches!(self.gizmo_mode, GizmoMode::Select | GizmoMode::Rect) {
            self.gizmo_drag = None;
            self.gizmo_hover = None;
            return;
        }
        if self.terrain_sculpt_active
            && self.selected_entity.is_some_and(|id| {
                self.scene.find_by_id(id).is_some_and(|entity| {
                    self.scene.world().get::<&TerrainComponent>(entity).is_ok()
                })
            })
        {
            self.gizmo_drag = None;
            self.gizmo_hover = None;
            return;
        }

        let Some(id) = self
            .selected_entity
            .filter(|id| self.scene.find_by_id(*id).is_some())
        else {
            self.gizmo_drag = None;
            self.gizmo_hover = None;
            return;
        };
        if self.local_transform_of(id).is_none() {
            self.gizmo_drag = None;
            self.gizmo_hover = None;
            return;
        }

        let world = self.world_matrix_of(id).unwrap_or(Mat4::IDENTITY);
        let origin = world.transform_point3(Vec3::ZERO);
        let view_proj = self.viewport_view_proj(aspect);
        let Some(origin_screen) = project_point(&view_proj, rect, origin) else {
            self.gizmo_drag = None;
            self.gizmo_hover = None;
            return;
        };

        let gizmo_scale = self.gizmo_scale(origin);
        let tips = [
            project_point(&view_proj, rect, origin + Vec3::X * gizmo_scale),
            project_point(&view_proj, rect, origin + Vec3::Y * gizmo_scale),
            project_point(&view_proj, rect, origin + Vec3::Z * gizmo_scale),
        ];
        let plane_points = [
            project_point(&view_proj, rect, plane_handle_point(origin, 0, gizmo_scale)),
            project_point(&view_proj, rect, plane_handle_point(origin, 1, gizmo_scale)),
            project_point(&view_proj, rect, plane_handle_point(origin, 2, gizmo_scale)),
        ];

        // An active drag keeps following the pointer, even outside the viewport.
        let pointer_held = response.is_pointer_button_down_on()
            && ui.ctx().input(|input| input.pointer.primary_down());
        if let Some(drag) = self.gizmo_drag.clone() {
            if pointer_held {
                if let Some(pointer) = ui.ctx().pointer_interact_pos() {
                    self.apply_gizmo_drag(&drag, pointer, rect, aspect);
                }
                self.gizmo_hover = Some(drag.handle);
            } else {
                self.gizmo_drag = None;
            }
        } else if pointer_held {
            let pointer = ui.ctx().pointer_interact_pos();
            if let (Some(pointer), Some(handle)) = (pointer, self.gizmo_hover) {
                self.gizmo_drag = Some(self.begin_gizmo_drag(
                    handle,
                    pointer,
                    origin_screen,
                    origin,
                    &tips,
                    gizmo_scale,
                    rect,
                    aspect,
                ));
            }
        } else {
            self.gizmo_hover = response.hover_pos().and_then(|pointer| {
                self.hit_test_gizmo(pointer, origin_screen, &tips, &plane_points, rect, aspect)
            });
        }

        let hovered = self.gizmo_hover;
        let dragged = self.gizmo_drag.as_ref().map(|drag| drag.handle);
        let is_active = |handle: GizmoHandle| hovered == Some(handle) || dragged == Some(handle);
        let painter = ui.painter().with_clip_rect(rect);
        match self.gizmo_mode {
            GizmoMode::Move => {
                // Plane squares sit behind the axis shafts.
                for normal in 0..3 {
                    if let Some(center) = plane_points[normal] {
                        draw_plane_handle(
                            &painter,
                            center,
                            normal,
                            is_active(GizmoHandle::Plane(normal)),
                        );
                    }
                }
                for (axis, tip) in tips.iter().enumerate() {
                    let Some(tip) = *tip else {
                        continue;
                    };
                    let active = is_active(GizmoHandle::Axis(axis));
                    let color = axis_color(axis, active);
                    painter.line_segment(
                        [origin_screen, tip],
                        egui::Stroke::new(if active { 3.0 } else { 2.0 }, color),
                    );
                    draw_arrow_head(&painter, origin_screen, tip, color);
                }
                draw_center_handle(&painter, origin_screen, is_active(GizmoHandle::Screen));
            }
            GizmoMode::Rotate => {
                for (axis, axis_vector) in axis_vectors().iter().enumerate() {
                    let active = is_active(GizmoHandle::Axis(axis));
                    let color = axis_color(axis, active);
                    let points = ring_points(&view_proj, rect, origin, *axis_vector, gizmo_scale);
                    for window in points.windows(2) {
                        painter.line_segment(
                            [window[0], window[1]],
                            egui::Stroke::new(if active { 3.0 } else { 2.0 }, color),
                        );
                    }
                }

                // Outer ring: rotation around the camera view axis.
                let camera = self.viewport_camera();
                let forward = (camera.target - camera.position).normalize_or_zero();
                let active = is_active(GizmoHandle::Screen);
                let color = if active {
                    gizmo_highlight_color()
                } else {
                    egui::Color32::from_gray(190)
                };
                let points = ring_points(
                    &view_proj,
                    rect,
                    origin,
                    forward,
                    gizmo_scale * GIZMO_SCREEN_RING_SCALE,
                );
                for window in points.windows(2) {
                    painter.line_segment(
                        [window[0], window[1]],
                        egui::Stroke::new(if active { 3.0 } else { 1.5 }, color),
                    );
                }
            }
            GizmoMode::Scale => {
                // Plane squares scale two axes at once.
                for normal in 0..3 {
                    if let Some(center) = plane_points[normal] {
                        draw_plane_handle(
                            &painter,
                            center,
                            normal,
                            is_active(GizmoHandle::Plane(normal)),
                        );
                    }
                }
                for (axis, tip) in tips.iter().enumerate() {
                    let Some(tip) = *tip else {
                        continue;
                    };
                    let active = is_active(GizmoHandle::Axis(axis));
                    let color = axis_color(axis, active);
                    painter.line_segment([origin_screen, tip], egui::Stroke::new(2.0, color));
                    painter.rect_filled(
                        egui::Rect::from_center_size(tip, egui::vec2(12.0, 12.0)),
                        1.0,
                        color,
                    );
                }
                draw_center_handle(&painter, origin_screen, is_active(GizmoHandle::Screen));
            }
            GizmoMode::Select | GizmoMode::Rect => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn rect_tool_ui(
        &mut self,
        ui: &mut egui::Ui,
        rect: egui::Rect,
        aspect: f32,
        pointer: Option<egui::Pos2>,
        primary_pressed: bool,
        primary_down: bool,
        primary_released: bool,
    ) -> bool {
        if self.gizmo_mode != GizmoMode::Rect {
            return false;
        }
        let Some(entity_id) = self.selected_entity else {
            return false;
        };
        let Some(canvas_id) = self.scene.ui_canvas_of(entity_id) else {
            return false;
        };
        let world_space_canvas_root = self
            .scene
            .find_by_id(canvas_id)
            .and_then(|entity| self.scene.world().get::<&UiCanvas>(entity).ok())
            .is_some_and(|canvas| {
                canvas.render_mode == CanvasRenderMode::WorldSpace && canvas_id == entity_id
            });
        if world_space_canvas_root {
            return false;
        }
        let Some(rect_transform) = self.scene.find_by_id(entity_id).and_then(|entity| {
            self.scene
                .world()
                .get::<&RectTransform>(entity)
                .ok()
                .map(|value| (*value).clone())
        }) else {
            return false;
        };
        let layout = self.resolve_ui_element(entity_id, canvas_id);
        let Some(element) = layout else {
            return false;
        };
        let ui_rect = element.virtual_rect;
        let world_matrix = self.scene.canvas_world_matrix(canvas_id);
        let view_proj = self.viewport_view_proj(aspect);
        let project_ui = |point: Vec2| {
            project_point(
                &view_proj,
                rect,
                world_matrix.transform_point3(Vec3::new(point.x, point.y, 0.0)),
            )
        };
        let corners = [
            Vec2::new(ui_rect.x, ui_rect.y),
            Vec2::new(ui_rect.right(), ui_rect.y),
            Vec2::new(ui_rect.right(), ui_rect.bottom()),
            Vec2::new(ui_rect.x, ui_rect.bottom()),
        ];
        let Some(screen_corners) = corners
            .into_iter()
            .map(project_ui)
            .collect::<Option<Vec<_>>>()
        else {
            return false;
        };
        let handle_points = [
            (RectHandle::TopLeft, screen_corners[0]),
            (
                RectHandle::Top,
                egui::pos2(
                    (screen_corners[0].x + screen_corners[1].x) * 0.5,
                    (screen_corners[0].y + screen_corners[1].y) * 0.5,
                ),
            ),
            (RectHandle::TopRight, screen_corners[1]),
            (
                RectHandle::Right,
                egui::pos2(
                    (screen_corners[1].x + screen_corners[2].x) * 0.5,
                    (screen_corners[1].y + screen_corners[2].y) * 0.5,
                ),
            ),
            (RectHandle::BottomRight, screen_corners[2]),
            (
                RectHandle::Bottom,
                egui::pos2(
                    (screen_corners[2].x + screen_corners[3].x) * 0.5,
                    (screen_corners[2].y + screen_corners[3].y) * 0.5,
                ),
            ),
            (RectHandle::BottomLeft, screen_corners[3]),
            (
                RectHandle::Left,
                egui::pos2(
                    (screen_corners[3].x + screen_corners[0].x) * 0.5,
                    (screen_corners[3].y + screen_corners[0].y) * 0.5,
                ),
            ),
        ];
        let pointer_ui = pointer.and_then(|pointer| {
            self.scene
                .canvas_ui_point(canvas_id, self.pointer_ray(pointer, rect, aspect))
        });
        let hover = pointer.and_then(|pointer| {
            handle_points
                .iter()
                .find(|(_, point)| (*point - pointer).length() <= 8.0)
                .map(|(handle, _)| *handle)
                .or_else(|| {
                    pointer_ui
                        .filter(|point| ui_rect.contains(*point))
                        .map(|_| RectHandle::Move)
                })
        });
        let painter = ui.painter();
        let outline = egui::Color32::from_rgb(70, 205, 255);
        for index in 0..4 {
            painter.line_segment(
                [screen_corners[index], screen_corners[(index + 1) % 4]],
                egui::Stroke::new(1.5, outline),
            );
        }
        for (handle, point) in &handle_points {
            let hovered = hover == Some(*handle);
            let color = if hovered {
                egui::Color32::from_rgb(255, 225, 80)
            } else {
                egui::Color32::from_rgb(75, 195, 255)
            };
            painter.rect_filled(
                egui::Rect::from_center_size(*point, egui::vec2(8.0, 8.0)),
                1.0,
                color,
            );
            painter.rect_stroke(
                egui::Rect::from_center_size(*point, egui::vec2(8.0, 8.0)),
                1.0,
                egui::Stroke::new(1.0, egui::Color32::from_gray(20)),
                egui::StrokeKind::Outside,
            );
        }
        let pivot_ui = Vec2::new(
            ui_rect.x + ui_rect.width * rect_transform.pivot.x,
            ui_rect.y + ui_rect.height * rect_transform.pivot.y,
        );
        if let Some(pivot) = project_ui(pivot_ui) {
            painter.circle_filled(pivot, 4.0, egui::Color32::from_rgb(80, 140, 255));
            painter.circle_stroke(pivot, 4.0, egui::Stroke::new(1.0, egui::Color32::WHITE));
        }
        if let Some(parent_id) = element.parent {
            if let Some(parent) = self.resolve_ui_element(parent_id, canvas_id) {
                let parent_rect = parent.virtual_rect;
                for (anchor_x, anchor_y) in [
                    (rect_transform.anchor_min.x, rect_transform.anchor_min.y),
                    (rect_transform.anchor_max.x, rect_transform.anchor_min.y),
                    (rect_transform.anchor_max.x, rect_transform.anchor_max.y),
                    (rect_transform.anchor_min.x, rect_transform.anchor_max.y),
                ] {
                    let point = Vec2::new(
                        parent_rect.x + parent_rect.width * anchor_x,
                        parent_rect.y + parent_rect.height * anchor_y,
                    );
                    if let Some(point) = project_ui(point) {
                        painter.add(egui::Shape::convex_polygon(
                            vec![
                                point + egui::vec2(0.0, -5.0),
                                point + egui::vec2(-5.0, 4.0),
                                point + egui::vec2(5.0, 4.0),
                            ],
                            egui::Color32::from_rgb(255, 215, 70),
                            egui::Stroke::NONE,
                        ));
                    }
                }
            }
        }
        if primary_pressed {
            if let (Some(handle), Some(ui_point)) = (hover, pointer_ui) {
                self.edit_history
                    .checkpoint(&self.scene, self.selected_entity);
                self.rect_drag = Some(RectDragState {
                    entity: entity_id,
                    canvas: canvas_id,
                    handle,
                    start_ui: ui_point,
                    start_rect: rect_transform,
                });
                return true;
            }
        }
        if primary_down {
            if let Some(drag) = self.rect_drag.as_ref() {
                let ray = pointer.map(|pointer| self.pointer_ray(pointer, rect, aspect));
                if let Some(ui_point) =
                    ray.and_then(|ray| self.scene.canvas_ui_point(drag.canvas, ray))
                {
                    let delta = ui_point - drag.start_ui;
                    let mut updated = drag.start_rect.clone();
                    if drag.handle == RectHandle::Move {
                        updated.anchored_position += delta;
                    } else {
                        let (dl, dr, dt, db) = match drag.handle {
                            RectHandle::TopLeft => (delta.x, 0.0, delta.y, 0.0),
                            RectHandle::Top => (0.0, 0.0, delta.y, 0.0),
                            RectHandle::TopRight => (0.0, delta.x, delta.y, 0.0),
                            RectHandle::Right => (0.0, delta.x, 0.0, 0.0),
                            RectHandle::BottomRight => (0.0, delta.x, 0.0, delta.y),
                            RectHandle::Bottom => (0.0, 0.0, 0.0, delta.y),
                            RectHandle::BottomLeft => (delta.x, 0.0, 0.0, delta.y),
                            RectHandle::Left => (delta.x, 0.0, 0.0, 0.0),
                            RectHandle::Move => (0.0, 0.0, 0.0, 0.0),
                        };
                        updated.resize_from_edges(dl, dr, dt, db);
                    }
                    self.scene.insert_component(drag.entity, updated);
                    self.scene.update_world_transforms();
                    self.mark_dirty();
                }
                return true;
            }
        }
        if primary_released {
            if self.rect_drag.is_some() {
                self.rect_drag = None;
                return true;
            }
        }
        hover.is_some()
    }

    fn draw_post_volume_gizmo(&self, ui: &mut egui::Ui, rect: egui::Rect, aspect: f32) {
        let Some(id) = self.selected_entity else {
            return;
        };
        let Some(volume) = self
            .scene
            .find_by_id(id)
            .and_then(|entity| self.scene.world().get::<&PostProcessVolume>(entity).ok())
            .map(|value| *value)
        else {
            return;
        };
        if volume.global {
            return;
        }
        let Some(world) = self.world_matrix_of(id) else {
            return;
        };
        let view_proj = self.viewport_view_proj(aspect);
        let half = volume.size.abs() * 0.5;
        let corners = [
            Vec3::new(-half.x, -half.y, -half.z),
            Vec3::new(half.x, -half.y, -half.z),
            Vec3::new(half.x, -half.y, half.z),
            Vec3::new(-half.x, -half.y, half.z),
            Vec3::new(-half.x, half.y, -half.z),
            Vec3::new(half.x, half.y, -half.z),
            Vec3::new(half.x, half.y, half.z),
            Vec3::new(-half.x, half.y, half.z),
        ];
        let Some(points) = corners
            .into_iter()
            .map(|corner| project_point(&view_proj, rect, world.transform_point3(corner)))
            .collect::<Option<Vec<_>>>()
        else {
            return;
        };
        let color = if volume.enabled {
            egui::Color32::from_rgb(95, 215, 255)
        } else {
            egui::Color32::from_rgb(110, 115, 125)
        };
        let painter = ui.painter();
        for (a, b) in [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ] {
            painter.line_segment([points[a], points[b]], egui::Stroke::new(1.2, color));
        }
        painter.text(
            points[4],
            egui::Align2::LEFT_BOTTOM,
            "Post FX Volume",
            egui::FontId::monospace(10.0),
            color,
        );
    }

    /// Draw a compact, screen-constant 3D camera symbol at each camera entity.
    /// The protruding lens points along the camera's local -Z forward axis, so
    /// orientation is readable without long world-space guide lines.
    fn draw_camera_gizmos(&self, ui: &mut egui::Ui, rect: egui::Rect, aspect: f32) {
        let view_proj = self.viewport_view_proj(aspect);
        let selected = self.selected_entity;
        let main_camera = self.scene.main_camera_id();
        let mut cameras: Vec<(EntityId, Mat4)> = self
            .scene
            .world()
            .query::<(&EntityId, &CameraComponent, &WorldTransform)>()
            .iter()
            .filter(|(id, _, _)| self.scene.is_entity_active(**id))
            .map(|(id, _, world)| (*id, world.0))
            .collect();
        cameras.sort_by_key(|(id, _)| *id);
        let painter = ui.painter().with_clip_rect(rect);
        for (id, world) in cameras {
            let (_, rotation, translation) = world.to_scale_rotation_translation();
            let scale = CAMERA_GIZMO_WORLD_SCALE;
            // Local camera-space points, relative to the camera body centre:
            // four rear body corners, four front body corners, then the four
            // protruding lens corners at local -Z.
            let w = 1.0;
            let h = 0.68;
            let depth = 0.52;
            let lens_depth = 0.42;
            let lens_w = 0.46;
            let lens_h = 0.38;
            let local = [
                Vec3::new(-w, -h, depth),
                Vec3::new(w, -h, depth),
                Vec3::new(w, h, depth),
                Vec3::new(-w, h, depth),
                Vec3::new(-w, -h, -depth),
                Vec3::new(w, -h, -depth),
                Vec3::new(w, h, -depth),
                Vec3::new(-w, h, -depth),
                Vec3::new(-lens_w, -lens_h, -depth - lens_depth),
                Vec3::new(lens_w, -lens_h, -depth - lens_depth),
                Vec3::new(lens_w, lens_h, -depth - lens_depth),
                Vec3::new(-lens_w, lens_h, -depth - lens_depth),
            ];
            let points = local
                .iter()
                .map(|local| {
                    project_point(&view_proj, rect, translation + rotation * (*local * scale))
                })
                .collect::<Option<Vec<_>>>();
            let Some(points) = points else {
                continue;
            };
            if !points
                .iter()
                .any(|point| rect.expand(40.0).contains(*point))
            {
                continue;
            }
            let is_selected = selected == Some(id);
            let is_main = main_camera == Some(id);
            let color = if is_selected {
                egui::Color32::from_rgb(255, 210, 95)
            } else if is_main {
                egui::Color32::from_rgb(105, 205, 255)
            } else {
                egui::Color32::from_rgb(165, 178, 195)
            };
            let stroke = egui::Stroke::new(if is_selected { 2.0 } else { 1.4 }, color);
            for (a, b) in [
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 0),
                (4, 5),
                (5, 6),
                (6, 7),
                (7, 4),
                (0, 4),
                (1, 5),
                (2, 6),
                (3, 7),
                (4, 8),
                (5, 9),
                (6, 10),
                (7, 11),
                (8, 9),
                (9, 10),
                (10, 11),
                (11, 8),
            ] {
                painter.line_segment([points[a], points[b]], stroke);
            }
            painter.add(egui::Shape::convex_polygon(
                vec![points[8], points[9], points[10], points[11]],
                egui::Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 44),
                stroke,
            ));
        }
    }

    fn resolve_ui_element(
        &self,
        entity_id: EntityId,
        canvas_id: EntityId,
    ) -> Option<ResolvedUiElement> {
        let reference = self
            .scene
            .find_by_id(canvas_id)
            .and_then(|entity| self.scene.world().get::<&UiCanvas>(entity).ok())
            .map(|canvas| canvas.reference_resolution)
            .unwrap_or(Vec2::new(1280.0, 720.0));
        self.scene
            .resolve_ui_layout(reference)
            .into_iter()
            .find(|element| element.entity_id == entity_id)
    }

    /// World length of the gizmo drawn at `origin`.
    ///
    /// The gizmo keeps a roughly constant screen size: it scales with the
    /// camera distance in perspective mode and with the ortho height in 2D.
    fn gizmo_scale(&self, origin: Vec3) -> f32 {
        let camera = self.viewport_camera();
        match camera.projection {
            ProjectionMode::Perspective { .. } => {
                let distance = (origin - camera.position).length().max(0.5);
                distance * 0.18
            }
            ProjectionMode::Orthographic { size, .. } => (size * 0.18).max(0.05),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn begin_gizmo_drag(
        &self,
        handle: GizmoHandle,
        pointer: egui::Pos2,
        origin_screen: egui::Pos2,
        origin: Vec3,
        tips: &[Option<egui::Pos2>; 3],
        gizmo_scale: f32,
        rect: egui::Rect,
        aspect: f32,
    ) -> GizmoDrag {
        let mut roots = self.selected_entity_roots();
        if roots.is_empty() {
            if let Some(selected) = self.selected_entity {
                roots.push(selected);
            }
        }
        let selection = roots
            .into_iter()
            .filter_map(|entity| {
                let local = self.local_transform_of(entity)?;
                let world_position = self.world_matrix_of(entity)?.w_axis.truncate();
                let parent_inverse = self
                    .scene
                    .parent_of(entity)
                    .and_then(|parent| self.world_matrix_of(parent))
                    .map(|world| world.inverse())
                    .unwrap_or(Mat4::IDENTITY);
                Some(GizmoSelection {
                    entity,
                    local,
                    world_position,
                    parent_inverse,
                })
            })
            .collect();
        let camera = self.viewport_camera();
        let camera_forward = (camera.target - camera.position).normalize_or_zero();
        let axis_screen = handle
            .axis()
            .and_then(|axis| tips.get(axis).copied().flatten())
            .map(|tip| tip - origin_screen)
            .unwrap_or_default();
        let offset = pointer - origin_screen;

        let mut drag = GizmoDrag {
            mode: self.gizmo_mode,
            handle,
            selection,
            pivot: origin,
            origin_screen,
            axis_screen,
            gizmo_scale,
            start_value: 0.0,
            facing: 1.0,
            world_axis: Vec3::ZERO,
            plane_normal: Vec3::ZERO,
            plane_point: origin,
            start_world: origin,
            plane_valid: true,
        };

        match (self.gizmo_mode, handle) {
            (GizmoMode::Move | GizmoMode::Scale, GizmoHandle::Axis(_)) => {
                drag.start_value = screen_parameter(pointer, origin_screen, axis_screen);
            }
            (GizmoMode::Rotate, GizmoHandle::Axis(axis)) => {
                drag.start_value = f32::atan2(offset.y, offset.x);
                drag.world_axis = axis_vectors()[axis];
                // A positive screen angle maps to a positive world rotation
                // when the axis points away from the camera.
                drag.facing = if camera_forward.dot(drag.world_axis) >= 0.0 {
                    1.0
                } else {
                    -1.0
                };
            }
            (GizmoMode::Rotate, GizmoHandle::Screen) => {
                drag.start_value = f32::atan2(offset.y, offset.x);
                // The view axis points into the screen, so screen-clockwise
                // movement is a positive rotation around it.
                drag.world_axis = camera_forward;
                drag.facing = 1.0;
            }
            (GizmoMode::Scale, GizmoHandle::Screen) => {
                drag.start_value = offset.length();
            }
            (GizmoMode::Scale, GizmoHandle::Plane(normal)) => {
                // Dragging along the projected plane diagonal scales both axes.
                let handle = plane_handle_point(origin, normal, gizmo_scale);
                let view_proj = self.viewport_view_proj(aspect);
                drag.axis_screen = project_point(&view_proj, rect, handle)
                    .map(|point| point - origin_screen)
                    .unwrap_or_default();
                drag.start_value = screen_parameter(pointer, origin_screen, drag.axis_screen);
            }
            (GizmoMode::Move, GizmoHandle::Plane(normal)) => {
                drag.plane_normal = axis_vectors()[normal];
                if let Some(hit) = self
                    .pointer_ray(pointer, rect, aspect)
                    .intersect_plane(origin, drag.plane_normal)
                {
                    drag.start_world = hit;
                } else {
                    drag.plane_valid = false;
                }
            }
            (GizmoMode::Move, GizmoHandle::Screen) => {
                drag.plane_normal = camera_forward;
                if let Some(hit) = self
                    .pointer_ray(pointer, rect, aspect)
                    .intersect_plane(origin, drag.plane_normal)
                {
                    drag.start_world = hit;
                } else {
                    drag.plane_valid = false;
                }
            }
            _ => {}
        }

        drag
    }

    /// Apply the in-progress drag to the entity's transform.
    fn apply_gizmo_drag(
        &mut self,
        drag: &GizmoDrag,
        pointer: egui::Pos2,
        rect: egui::Rect,
        aspect: f32,
    ) {
        let offset = pointer - drag.origin_screen;
        let mut world_delta = Vec3::ZERO;
        let mut rotation: Option<(Vec3, f32)> = None;
        let mut scale_axes = Vec3::ONE;

        match (drag.mode, drag.handle) {
            (GizmoMode::Move, GizmoHandle::Axis(axis)) => {
                let parameter = screen_parameter(pointer, drag.origin_screen, drag.axis_screen);
                let delta = (parameter - drag.start_value) * drag.gizmo_scale;
                world_delta = axis_vectors()[axis] * delta;
            }
            (GizmoMode::Move, GizmoHandle::Plane(normal)) => {
                if !drag.plane_valid {
                    return;
                }
                let Some(hit) = self
                    .pointer_ray(pointer, rect, aspect)
                    .intersect_plane(drag.plane_point, axis_vectors()[normal])
                else {
                    return;
                };
                world_delta = hit - drag.start_world;
            }
            (GizmoMode::Move, GizmoHandle::Screen) => {
                if !drag.plane_valid {
                    return;
                }
                let Some(hit) = self
                    .pointer_ray(pointer, rect, aspect)
                    .intersect_plane(drag.plane_point, drag.plane_normal)
                else {
                    return;
                };
                world_delta = hit - drag.start_world;
            }
            (GizmoMode::Rotate, _) => {
                let angle =
                    wrap_angle(f32::atan2(offset.y, offset.x) - drag.start_value) * drag.facing;
                rotation = Some((drag.world_axis, angle));
            }
            (GizmoMode::Scale, GizmoHandle::Screen) => {
                let factor =
                    (1.0 + (offset.length() - drag.start_value) / 100.0).clamp(0.01, 100.0);
                scale_axes = Vec3::splat(factor);
            }
            (GizmoMode::Scale, GizmoHandle::Axis(axis)) => {
                let parameter = screen_parameter(pointer, drag.origin_screen, drag.axis_screen);
                let factor = (1.0 + (parameter - drag.start_value)).clamp(0.01, 100.0);
                scale_axes[axis] = factor;
            }
            (GizmoMode::Scale, GizmoHandle::Plane(normal)) => {
                let parameter = screen_parameter(pointer, drag.origin_screen, drag.axis_screen);
                let factor = (1.0 + (parameter - drag.start_value)).clamp(0.01, 100.0);
                let (first, second) = plane_axis_indices(normal);
                scale_axes[first] = factor;
                scale_axes[second] = factor;
            }
            (GizmoMode::Select, _) | (GizmoMode::Rect, _) => return,
        }

        for selection in &drag.selection {
            let mut transform = selection.local;
            if let Some((axis, angle)) = rotation {
                let rotation = Quat::from_axis_angle(axis.normalize_or(Vec3::Y), angle);
                let new_world = drag.pivot + rotation * (selection.world_position - drag.pivot);
                transform.position = selection.parent_inverse.transform_point3(new_world);
                self.rotate_entity(&mut transform, selection.entity, axis, angle);
            } else if scale_axes != Vec3::ONE {
                let new_world = drag.pivot + (selection.world_position - drag.pivot) * scale_axes;
                transform.position = selection.parent_inverse.transform_point3(new_world);
                for axis in 0..3 {
                    transform.scale[axis] =
                        (selection.local.scale[axis] * scale_axes[axis]).clamp(0.01, 100.0);
                }
            } else {
                let new_world = selection.world_position + world_delta;
                transform.position = selection.parent_inverse.transform_point3(new_world);
            }
            self.scene.insert_component(selection.entity, transform);
        }
        self.scene.update_world_transforms();
        self.mark_dirty();
    }

    /// Rotate an entity around a world axis by `angle` radians.
    ///
    /// Uses quaternions instead of tweaking one Euler angle, so ring rotations
    /// stay correct for already-rotated and parented entities.
    fn rotate_entity(&self, transform: &mut Transform, id: EntityId, world_axis: Vec3, angle: f32) {
        if world_axis.length_squared() < 1.0e-8 {
            return;
        }
        let parent_rotation = self
            .scene
            .parent_of(id)
            .and_then(|parent| self.world_matrix_of(parent))
            .map(|world| world.to_scale_rotation_translation().1)
            .unwrap_or(Quat::IDENTITY);
        let start_world = parent_rotation * transform.rotation_quat();
        let rotated = Quat::from_axis_angle(world_axis.normalize(), angle) * start_world;
        let local = parent_rotation.inverse() * rotated;
        let (x, y, z) = local.to_euler(EulerRot::XYZ);
        transform.rotation_euler_deg = Vec3::new(x.to_degrees(), y.to_degrees(), z.to_degrees());
    }

    /// Ray from the active viewport camera through a viewport-space point.
    fn pointer_ray(&self, pointer: egui::Pos2, rect: egui::Rect, aspect: f32) -> Ray {
        let uv = glam::Vec2::new(
            ((pointer.x - rect.min.x) / rect.width().max(1.0)).clamp(0.0, 1.0),
            ((pointer.y - rect.min.y) / rect.height().max(1.0)).clamp(0.0, 1.0),
        );
        self.viewport_camera().viewport_ray(uv, aspect)
    }

    /// Screen-space hit test for the current gizmo mode.
    ///
    /// Axis tips win over plane squares, which win over the thinner shafts and
    /// the centre handle. The screen-space rotate ring is checked last.
    fn hit_test_gizmo(
        &self,
        pointer: egui::Pos2,
        origin_screen: egui::Pos2,
        tips: &[Option<egui::Pos2>; 3],
        plane_points: &[Option<egui::Pos2>; 3],
        rect: egui::Rect,
        aspect: f32,
    ) -> Option<GizmoHandle> {
        if matches!(self.gizmo_mode, GizmoMode::Select | GizmoMode::Rect) {
            return None;
        }

        match self.gizmo_mode {
            GizmoMode::Rotate => {
                let Some(id) = self.selected_entity else {
                    return None;
                };
                let world = self.world_matrix_of(id).unwrap_or(Mat4::IDENTITY);
                let origin = world.transform_point3(Vec3::ZERO);
                let view_proj = self.viewport_view_proj(aspect);
                let radius = self.gizmo_scale(origin);

                let mut best: Option<(usize, f32)> = None;
                for (axis, axis_vector) in axis_vectors().iter().enumerate() {
                    let points = ring_points(&view_proj, rect, origin, *axis_vector, radius);
                    for window in points.windows(2) {
                        let distance = distance_to_segment(pointer, window[0], window[1]);
                        if distance <= GIZMO_HANDLE_RADIUS
                            && best.map(|(_, best)| distance < best).unwrap_or(true)
                        {
                            best = Some((axis, distance));
                        }
                    }
                }
                if let Some((axis, _)) = best {
                    return Some(GizmoHandle::Axis(axis));
                }

                // Outer screen-space ring, lower priority than the axis rings.
                let camera = self.viewport_camera();
                let forward = (camera.target - camera.position).normalize_or_zero();
                let points = ring_points(
                    &view_proj,
                    rect,
                    origin,
                    forward,
                    radius * GIZMO_SCREEN_RING_SCALE,
                );
                for window in points.windows(2) {
                    if distance_to_segment(pointer, window[0], window[1]) <= GIZMO_HANDLE_RADIUS {
                        return Some(GizmoHandle::Screen);
                    }
                }
                None
            }
            GizmoMode::Move | GizmoMode::Scale => {
                if (pointer - origin_screen).length() <= GIZMO_CENTER_RADIUS {
                    return Some(GizmoHandle::Screen);
                }

                // Tip handles win over the thinner axis shafts, so grabbing the
                // end of an arrow or a scale box stays forgiving.
                let mut best_tip: Option<(usize, f32)> = None;
                for (axis, tip) in tips.iter().enumerate() {
                    let Some(tip) = *tip else {
                        continue;
                    };
                    let distance = (pointer - tip).length();
                    if distance <= GIZMO_TIP_RADIUS
                        && best_tip.map(|(_, best)| distance < best).unwrap_or(true)
                    {
                        best_tip = Some((axis, distance));
                    }
                }
                if let Some((axis, _)) = best_tip {
                    return Some(GizmoHandle::Axis(axis));
                }

                for (normal, point) in plane_points.iter().enumerate() {
                    let Some(point) = *point else {
                        continue;
                    };
                    if (pointer - point).length() <= GIZMO_PLANE_RADIUS {
                        return Some(GizmoHandle::Plane(normal));
                    }
                }

                let mut best: Option<(usize, f32)> = None;
                for (axis, tip) in tips.iter().enumerate() {
                    let Some(tip) = *tip else {
                        continue;
                    };
                    let distance = distance_to_segment(pointer, origin_screen, tip);
                    if distance <= GIZMO_HANDLE_RADIUS
                        && best.map(|(_, best)| distance < best).unwrap_or(true)
                    {
                        best = Some((axis, distance));
                    }
                }
                best.map(|(axis, _)| GizmoHandle::Axis(axis))
            }
            GizmoMode::Select | GizmoMode::Rect => None,
        }
    }

    /// Raycast into the viewport and select the entity under the pointer.
    fn pick_at(
        &mut self,
        pointer: egui::Pos2,
        rect: egui::Rect,
        aspect: f32,
        modifiers: egui::Modifiers,
    ) {
        self.inspector_asset_focus = false;
        let ray = self.pointer_ray(pointer, rect, aspect);
        let hit = self.scene.pick_entity(ray).map(|(id, _)| id);
        let additive = modifiers.command || modifiers.shift;
        if hit == self.selected_entity && self.selected_entities.len() <= 1 && !additive {
            return;
        }

        self.focused_panel = EditorPanel::Viewport;
        match hit {
            Some(id) => {
                if modifiers.command {
                    self.toggle_entity_selection(id);
                } else if modifiers.shift {
                    if !self.selected_entities.contains(&id) {
                        self.selected_entities.push(id);
                    }
                    self.selected_entity = Some(id);
                    self.selection_anchor = Some(id);
                } else {
                    self.select_single_entity(id);
                }
                self.expand_selection(id);
                if let Some(name) = self.scene.name_of(id) {
                    self.logs.info(format!("Selected {name}"));
                }
            }
            None => {
                if !additive {
                    self.clear_entity_selection();
                    self.logs.info("Selection cleared");
                }
            }
        }
    }

    fn normalize_selection(&mut self) {
        self.selected_entities
            .retain(|id| self.scene.find_by_id(*id).is_some());
        if let Some(primary) = self.selected_entity {
            if self.scene.find_by_id(primary).is_none() {
                self.selected_entity = None;
                self.selected_entities.clear();
                self.selection_anchor = None;
            } else if !self.selected_entities.contains(&primary) {
                self.selected_entities = vec![primary];
                self.selection_anchor = Some(primary);
            }
        } else {
            self.selected_entities.clear();
            self.selection_anchor = None;
        }
    }

    fn select_single_entity(&mut self, id: EntityId) {
        self.selected_entity = Some(id);
        self.selected_entities = vec![id];
        self.selection_anchor = Some(id);
        self.inspector_asset_focus = false;
    }

    fn clear_entity_selection(&mut self) {
        self.selected_entity = None;
        self.selected_entities.clear();
        self.selection_anchor = None;
        self.inspector_asset_focus = false;
    }

    fn toggle_entity_selection(&mut self, id: EntityId) {
        if let Some(index) = self
            .selected_entities
            .iter()
            .position(|selected| *selected == id)
        {
            self.selected_entities.remove(index);
            if self.selected_entity == Some(id) {
                self.selected_entity = self.selected_entities.last().copied();
            }
        } else {
            self.selected_entities.push(id);
            self.selected_entity = Some(id);
        }
        self.selection_anchor = Some(id);
        self.inspector_asset_focus = false;
    }

    fn select_entity_range(&mut self, id: EntityId) {
        let order = self.visible_hierarchy_ids();
        let anchor = self.selection_anchor.unwrap_or(id);
        let Some(anchor_index) = order.iter().position(|entity| *entity == anchor) else {
            self.select_single_entity(id);
            return;
        };
        let Some(clicked_index) = order.iter().position(|entity| *entity == id) else {
            self.select_single_entity(id);
            return;
        };
        let start = anchor_index.min(clicked_index);
        let end = anchor_index.max(clicked_index);
        self.selected_entities = order[start..=end].to_vec();
        self.selected_entity = Some(id);
        self.selection_anchor = Some(anchor);
        self.inspector_asset_focus = false;
    }

    fn visible_hierarchy_ids(&self) -> Vec<EntityId> {
        fn visit(
            scene: &Scene,
            id: EntityId,
            expanded: &HashSet<EntityId>,
            order: &mut Vec<EntityId>,
            visited: &mut HashSet<EntityId>,
        ) {
            if !visited.insert(id) || scene.find_by_id(id).is_none() {
                return;
            }
            order.push(id);
            if expanded.contains(&id) {
                for child in scene.children_of(id) {
                    visit(scene, child, expanded, order, visited);
                }
            }
        }

        let mut order = Vec::new();
        let mut visited = HashSet::new();
        for root in self.scene.root_entities() {
            visit(
                &self.scene,
                root,
                &self.expanded_entities,
                &mut order,
                &mut visited,
            );
        }
        for id in self.scene.entity_ids() {
            visit(
                &self.scene,
                id,
                &self.expanded_entities,
                &mut order,
                &mut visited,
            );
        }
        order
    }

    fn selected_entity_roots(&self) -> Vec<EntityId> {
        self.selected_entities
            .iter()
            .copied()
            .filter(|candidate| {
                !self.selected_entities.iter().any(|other| {
                    *other != *candidate && self.scene.is_descendant_of(*candidate, *other)
                })
            })
            .collect()
    }

    fn copy_selected_entities(&mut self) {
        let roots = self.selected_entity_roots();
        if roots.is_empty() {
            self.logs.warn("[Hierarchy] Nothing selected to copy");
            return;
        }
        let mut clipboard = Vec::new();
        let mut entity_count = 0usize;
        for root in roots {
            if let Some(snapshot) = self.scene.subtree_snapshot(root) {
                entity_count += snapshot.entities.len();
                clipboard.push(snapshot);
            }
        }
        if clipboard.is_empty() {
            self.logs.warn("[Hierarchy] Selection could not be copied");
            return;
        }
        self.entity_clipboard = clipboard;
        self.logs.info(format!(
            "[Hierarchy] Copied {} root(s), {entity_count} entity/entities",
            self.entity_clipboard.len()
        ));
    }

    fn paste_entity_clipboard(&mut self, parent: Option<EntityId>) {
        if self.entity_clipboard.is_empty() {
            self.logs.warn("[Hierarchy] Nothing to paste");
            return;
        }
        let clipboard = self.entity_clipboard.clone();
        let mut inserted = Vec::new();
        for (index, mut snapshot) in clipboard.into_iter().enumerate() {
            if let Some(root) = snapshot.entities.first_mut() {
                if let Some(transform) = root.transform.as_mut() {
                    transform.position.x += index as f32 * 0.5;
                }
            }
            if let Some(new_id) = self.scene.insert_subtree(snapshot, parent, None) {
                inserted.push(new_id);
            }
        }
        if inserted.is_empty() {
            return;
        }
        self.scene.update_world_transforms();
        self.selected_entities = inserted.clone();
        self.selected_entity = inserted.last().copied();
        self.selection_anchor = self.selected_entity;
        self.inspector_asset_focus = false;
        if let Some(primary) = self.selected_entity {
            self.expand_selection(primary);
        }
        if let Some(parent) = parent {
            self.expanded_entities.insert(parent);
        }
        self.mark_dirty();
        self.logs
            .info(format!("[Hierarchy] Pasted {} root(s)", inserted.len()));
    }

    fn copy_selected_asset(&mut self) {
        let Some(path) = self.assets_selected.clone() else {
            self.logs.warn("[Assets] Nothing selected to copy");
            return;
        };
        self.asset_clipboard = Some(path.clone());
        self.logs.info(format!("[Assets] Copied {path}"));
    }

    fn expand_selection(&mut self, id: EntityId) {
        let mut current = self.scene.parent_of(id);
        let mut guard = 0;
        while let Some(parent) = current {
            if !self.expanded_entities.insert(parent) || guard > 64 {
                break;
            }
            guard += 1;
            current = self.scene.parent_of(parent);
        }
    }

    /// Local transform of an entity, if it still exists.
    fn local_transform_of(&self, id: EntityId) -> Option<Transform> {
        let entity = self.scene.find_by_id(id)?;
        self.scene
            .world()
            .get::<&Transform>(entity)
            .ok()
            .map(|transform| *transform)
    }

    /// Cached world matrix of an entity, if it still exists.
    fn world_matrix_of(&self, id: EntityId) -> Option<Mat4> {
        let entity = self.scene.find_by_id(id)?;
        self.scene
            .world()
            .get::<&WorldTransform>(entity)
            .ok()
            .map(|world| world.0)
    }

    fn inspector_ui(&mut self, ui: &mut egui::Ui) {
        self.inspector_rect = Some(ui.max_rect());
        self.material_drop_rect = None;
        self.material_albedo_drop_rect = None;
        self.material_normal_drop_rect = None;
        self.script_drop_targets.clear();
        self.script_variable_drop_targets.clear();

        if self.inspector_asset_focus {
            if let Some(selected) = self.assets_selected.clone() {
                if self.asset_catalog.find(&selected).is_some() {
                    egui::ScrollArea::vertical()
                        .id_salt("inspector-asset-scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.heading("Asset");
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui.button("Back to Entity").clicked() {
                                            self.inspector_asset_focus = false;
                                        }
                                    },
                                );
                            });
                            ui.separator();
                            self.asset_details_ui(ui);
                        });
                    return;
                }
            }
            self.inspector_asset_focus = false;
        }

        if self.selected_entities.len() > 1 {
            ui.label(
                egui::RichText::new(format!(
                    "{} entities selected. Showing the last selected entity.",
                    self.selected_entities.len()
                ))
                .weak(),
            );
            ui.separator();
        }

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if let Some(id) = self.selected_entity {
                    if self.scene.find_by_id(id).is_some() {
                        self.selected_inspector(ui, id);
                    } else {
                        self.clear_entity_selection();
                        self.no_selection_inspector(ui);
                    }
                } else {
                    self.no_selection_inspector(ui);
                }
            });
    }

    fn tag_layer_editor(&mut self, ui: &mut egui::Ui, id: EntityId) -> bool {
        let info = self.scene.game_object_info(id).unwrap_or_default();
        let tags = self.scene.tags.clone();
        let layers = self.scene.layers.clone();
        let mut changed = false;
        let mut selected_tag = info.tag.clone();
        let mut selected_layer = info.layer.clone();
        let mut create_tag = false;
        let mut create_layer = false;
        let current_parent = self.scene.parent_of(id);
        let mut parent_choice = current_parent;
        let parent_text = current_parent
            .and_then(|parent| self.scene.name_of(parent))
            .unwrap_or_else(|| "None".to_owned());
        let candidates: Vec<(EntityId, String)> = self
            .scene
            .entity_ids()
            .into_iter()
            .filter(|candidate| *candidate != id && !self.scene.is_descendant_of(*candidate, id))
            .filter_map(|candidate| {
                self.scene
                    .name_of(candidate)
                    .map(|candidate_name| (candidate, candidate_name))
            })
            .collect();

        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Tag").weak());
            egui::ComboBox::from_id_salt(format!("entity-tag-{id}"))
                .selected_text(&selected_tag)
                .show_ui(ui, |ui| {
                    for tag in &tags {
                        ui.selectable_value(&mut selected_tag, tag.clone(), tag);
                    }
                    ui.separator();
                    if ui.button("+ Create New Tag...").clicked() {
                        create_tag = true;
                        ui.close();
                    }
                });
            ui.label(egui::RichText::new("Layer").weak());
            egui::ComboBox::from_id_salt(format!("entity-layer-{id}"))
                .selected_text(&selected_layer)
                .show_ui(ui, |ui| {
                    for layer in &layers {
                        ui.selectable_value(&mut selected_layer, layer.clone(), layer);
                    }
                    ui.separator();
                    if ui.button("+ Create New Layer...").clicked() {
                        create_layer = true;
                        ui.close();
                    }
                });
            ui.separator();
            ui.label(egui::RichText::new("Parent").weak());
            egui::ComboBox::from_id_salt(format!("entity-parent-{id}"))
                .selected_text(parent_text)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut parent_choice, None, "None");
                    for (candidate, candidate_name) in &candidates {
                        ui.selectable_value(
                            &mut parent_choice,
                            Some(*candidate),
                            candidate_name.as_str(),
                        );
                    }
                });
        });
        if selected_tag != info.tag {
            changed |= self.scene.set_tag(id, selected_tag);
            self.mark_dirty();
        }
        if selected_layer != info.layer {
            changed |= self.scene.set_layer(id, selected_layer);
            self.mark_dirty();
        }
        if parent_choice != current_parent {
            if self.scene.set_parent(id, parent_choice) {
                if let Some(parent) = parent_choice {
                    self.expanded_entities.insert(parent);
                }
                changed = true;
                self.mark_dirty();
            }
        }
        if create_tag {
            self.creating_tag = true;
            self.new_tag_name.clear();
        }
        if create_layer {
            self.creating_layer = true;
            self.new_layer_name.clear();
        }
        if self.creating_tag {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("New Tag").weak());
                ui.add(
                    egui::TextEdit::singleline(&mut self.new_tag_name)
                        .desired_width(140.0)
                        .hint_text("Player"),
                );
                if ui.button("Add Tag").clicked() {
                    let tag = self.new_tag_name.trim().to_owned();
                    if !tag.is_empty() {
                        self.scene.add_tag(tag.clone());
                        self.scene.set_tag(id, tag);
                        changed = true;
                        self.mark_dirty();
                    }
                    self.creating_tag = false;
                }
                if ui.button("Cancel").clicked() {
                    self.creating_tag = false;
                }
            });
        }
        if self.creating_layer {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("New Layer").weak());
                ui.add(
                    egui::TextEdit::singleline(&mut self.new_layer_name)
                        .desired_width(140.0)
                        .hint_text("Player"),
                );
                if ui.button("Add Layer").clicked() {
                    let layer = self.new_layer_name.trim().to_owned();
                    if !layer.is_empty() {
                        self.scene.add_layer(layer.clone());
                        self.scene.set_layer(id, layer);
                        changed = true;
                        self.mark_dirty();
                    }
                    self.creating_layer = false;
                }
                if ui.button("Cancel").clicked() {
                    self.creating_layer = false;
                }
            });
        }
        changed
    }

    fn script_public_variables_cached(&mut self, path: &str) -> Vec<PublicVariable> {
        let path = path.trim();
        if path.is_empty() {
            return Vec::new();
        }
        let modified = fs::metadata(path)
            .and_then(|metadata| metadata.modified())
            .ok();
        if let Some((cached_modified, variables)) = self.script_public_cache.get(path) {
            if *cached_modified == modified {
                return variables.clone();
            }
        }
        let variables = discover_public_variables(path).unwrap_or_default();
        self.script_public_cache
            .insert(path.to_owned(), (modified, variables.clone()));
        variables
    }

    fn script_target_label(
        &self,
        target: Option<EntityId>,
        component: Option<&str>,
    ) -> (String, bool) {
        let Some(target) = target else {
            return ("Drop entity here".to_owned(), false);
        };
        let Some(name) = self.scene.name_of(target) else {
            return ("Missing entity".to_owned(), false);
        };
        if let Some(component) = component {
            if self.scene.has_component_named(target, component) {
                (format!("{name} ({component})"), true)
            } else {
                (format!("{name} (missing {component})"), false)
            }
        } else {
            (name, true)
        }
    }

    fn public_variable_ui(
        &mut self,
        ui: &mut egui::Ui,
        owner: EntityId,
        script_index: usize,
        script: &mut LuaScript,
        variable: &PublicVariable,
    ) -> bool {
        let stored = script.variables.get(&variable.name).cloned();
        let value = public_value_for(variable, stored.as_ref());
        let mut changed = false;
        ui.horizontal(|ui| {
            ui.allocate_ui_with_layout(
                egui::vec2(96.0, 32.0),
                egui::Layout::top_down(egui::Align::LEFT),
                |ui| {
                    ui.label(egui::RichText::new(&variable.name).strong());
                    ui.label(egui::RichText::new(variable.kind.label()).weak().small());
                },
            );
            match &variable.kind {
                PublicVariableKind::Bool => {
                    let mut checked = matches!(value, LuaScriptValue::Bool(true));
                    if ui.checkbox(&mut checked, "").changed() {
                        script
                            .variables
                            .insert(variable.name.clone(), LuaScriptValue::Bool(checked));
                        changed = true;
                    }
                }
                PublicVariableKind::String => {
                    let mut text = match value {
                        LuaScriptValue::String(value) => value,
                        _ => String::new(),
                    };
                    if ui
                        .add(
                            egui::TextEdit::singleline(&mut text)
                                .desired_width(150.0)
                                .hint_text("value"),
                        )
                        .changed()
                    {
                        script
                            .variables
                            .insert(variable.name.clone(), LuaScriptValue::String(text));
                        changed = true;
                    }
                }
                PublicVariableKind::Integer => {
                    let key = format!("{owner}:{script_index}:{}", variable.name);
                    let mut text = self.script_variable_text.get(&key).cloned().unwrap_or_else(
                        || match value {
                            LuaScriptValue::Integer(value) => value.to_string(),
                            _ => "0".to_owned(),
                        },
                    );
                    let response = ui.add(
                        egui::TextEdit::singleline(&mut text)
                            .desired_width(150.0)
                            .hint_text("int"),
                    );
                    if response.has_focus() {
                        self.script_variable_text.insert(key.clone(), text.clone());
                    } else {
                        self.script_variable_text.remove(&key);
                    }
                    if (response.changed() || response.lost_focus())
                        && text.trim().parse::<i64>().is_ok()
                    {
                        if let Ok(value) = text.trim().parse::<i64>() {
                            script
                                .variables
                                .insert(variable.name.clone(), LuaScriptValue::Integer(value));
                            changed = true;
                        }
                    }
                }
                PublicVariableKind::Number => {
                    let key = format!("{owner}:{script_index}:{}", variable.name);
                    let mut text = self.script_variable_text.get(&key).cloned().unwrap_or_else(
                        || match value {
                            LuaScriptValue::Number(value) => format_number(value),
                            _ => "0".to_owned(),
                        },
                    );
                    let response = ui.add(
                        egui::TextEdit::singleline(&mut text)
                            .desired_width(150.0)
                            .hint_text("float"),
                    );
                    if response.has_focus() {
                        self.script_variable_text.insert(key.clone(), text.clone());
                    } else {
                        self.script_variable_text.remove(&key);
                    }
                    if (response.changed() || response.lost_focus())
                        && text.trim().parse::<f64>().is_ok()
                    {
                        if let Ok(value) = text.trim().parse::<f64>() {
                            script
                                .variables
                                .insert(variable.name.clone(), LuaScriptValue::Number(value));
                            changed = true;
                        }
                    }
                }
                PublicVariableKind::GameObject => {
                    let target = match value {
                        LuaScriptValue::GameObject(target) => target,
                        _ => None,
                    };
                    let (label, valid) = self.script_target_label(target, None);
                    let response = ui.add(
                        egui::Button::new(egui::RichText::new(label).color(if valid {
                            egui::Color32::from_rgb(205, 225, 245)
                        } else {
                            egui::Color32::from_rgb(235, 185, 90)
                        }))
                        .min_size(egui::vec2(145.0, 20.0)),
                    );
                    self.script_variable_drop_targets
                        .push(ScriptVariableDropTarget {
                            rect: response.rect,
                            owner,
                            script_index,
                            name: variable.name.clone(),
                            kind: variable.kind.clone(),
                        });
                    if self.dragged_hierarchy_entity.is_some()
                        && ui
                            .ctx()
                            .pointer_hover_pos()
                            .is_some_and(|pointer| response.rect.contains(pointer))
                    {
                        ui.painter().rect_stroke(
                            response.rect,
                            3.0,
                            egui::Stroke::new(1.5, egui::Color32::from_rgb(120, 200, 255)),
                            egui::StrokeKind::Inside,
                        );
                    }
                    if target.is_some() && ui.small_button("Clear").clicked() {
                        script
                            .variables
                            .insert(variable.name.clone(), LuaScriptValue::GameObject(None));
                        changed = true;
                    }
                }
                PublicVariableKind::Component(component) => {
                    let target = match &value {
                        LuaScriptValue::Component { entity, .. } => *entity,
                        _ => None,
                    };
                    let (label, valid) = self.script_target_label(target, Some(component));
                    let response = ui.add(
                        egui::Button::new(egui::RichText::new(label).color(if valid {
                            egui::Color32::from_rgb(205, 225, 245)
                        } else {
                            egui::Color32::from_rgb(235, 185, 90)
                        }))
                        .min_size(egui::vec2(145.0, 20.0)),
                    );
                    self.script_variable_drop_targets
                        .push(ScriptVariableDropTarget {
                            rect: response.rect,
                            owner,
                            script_index,
                            name: variable.name.clone(),
                            kind: variable.kind.clone(),
                        });
                    if self.dragged_hierarchy_entity.is_some()
                        && ui
                            .ctx()
                            .pointer_hover_pos()
                            .is_some_and(|pointer| response.rect.contains(pointer))
                    {
                        ui.painter().rect_stroke(
                            response.rect,
                            3.0,
                            egui::Stroke::new(1.5, egui::Color32::from_rgb(120, 200, 255)),
                            egui::StrokeKind::Inside,
                        );
                    }
                    if target.is_some() && ui.small_button("Clear").clicked() {
                        script.variables.insert(
                            variable.name.clone(),
                            LuaScriptValue::Component {
                                entity: None,
                                component: component.clone(),
                            },
                        );
                        changed = true;
                    }
                }
            }
        });
        changed
    }

    fn assign_script_variable_entity(
        &mut self,
        target: &ScriptVariableDropTarget,
        dropped: EntityId,
    ) {
        let value = match &target.kind {
            PublicVariableKind::GameObject => LuaScriptValue::GameObject(Some(dropped)),
            PublicVariableKind::Component(component) => {
                if !self.scene.has_component_named(dropped, component) {
                    self.logs.warn(format!(
                        "Entity '{}' has no {component} component",
                        self.scene
                            .name_of(dropped)
                            .unwrap_or_else(|| format!("Entity #{dropped}"))
                    ));
                    return;
                }
                LuaScriptValue::Component {
                    entity: Some(dropped),
                    component: component.clone(),
                }
            }
            _ => return,
        };
        let mut scripts = self.scene.scripts_of(target.owner);
        let Some(script) = scripts.get_mut(target.script_index) else {
            return;
        };
        script.variables.insert(target.name.clone(), value);
        self.scene.set_entity_scripts(target.owner, scripts);
        self.mark_dirty();
        self.logs.info(format!(
            "Assigned {} to {}.{}",
            self.scene
                .name_of(dropped)
                .unwrap_or_else(|| format!("Entity #{dropped}")),
            self.scene
                .name_of(target.owner)
                .unwrap_or_else(|| format!("Entity #{}", target.owner)),
            target.name
        ));
    }

    fn attach_script_to_component(&mut self, owner: EntityId, index: usize, path: &str) {
        let mut scripts = self.scene.scripts_of(owner);
        let Some(script) = scripts.get_mut(index) else {
            return;
        };
        if script.script_path == path {
            return;
        }
        script.script_path = path.to_owned();
        script.variables.clear();
        self.scene.set_entity_scripts(owner, scripts);
        self.mark_dirty();
        self.logs
            .info(format!("Attached Lua script {path} to entity #{owner}"));
    }

    fn terrain_brush_texture(
        &mut self,
        context: &egui::Context,
        brush: &TerrainBrush,
    ) -> egui::TextureHandle {
        let key = brush.preview_hash();
        if let Some(texture) = self.terrain_brush_previews.get(&key) {
            return texture.clone();
        }
        let size = 48;
        let rgba = brush.preview_rgba(size);
        let pixels = rgba
            .chunks_exact(4)
            .map(|pixel| {
                egui::Color32::from_rgba_unmultiplied(pixel[0], pixel[1], pixel[2], pixel[3])
            })
            .collect();
        let texture = context.load_texture(
            format!("terrain-brush-preview-{key}"),
            egui::ColorImage::new([size, size], pixels),
            egui::TextureOptions::LINEAR,
        );
        self.terrain_brush_previews.insert(key, texture.clone());
        texture
    }

    fn pick_terrain_brush_image(&mut self, name: &str) -> Option<TerrainBrush> {
        let project_root = std::env::current_dir().ok()?;
        let start = project_root.join("assets/textures");
        let picked = crate::file_dialog::pick_import_file(&start)?;
        let relative = if let Ok(relative) = picked.strip_prefix(&project_root) {
            relative.to_string_lossy().replace('\\', "/")
        } else {
            match import_file_to_folder(&picked, &project_root, "assets/textures") {
                Ok(entry) => entry.relative_path,
                Err(error) => {
                    self.logs
                        .warn(format!("[Terrain] Could not import brush PNG: {error}"));
                    return None;
                }
            }
        };
        match TerrainBrush::from_image_file(
            name,
            Some(relative.clone()),
            &project_root.join(&relative),
        ) {
            Ok(brush) => {
                self.logs
                    .info(format!("[Terrain] Loaded brush PNG '{relative}'"));
                Some(brush)
            }
            Err(error) => {
                self.logs
                    .warn(format!("[Terrain] Could not load brush PNG: {error}"));
                None
            }
        }
    }

    /// Sculpt-first inspector for the dynamic-mesh terrain component.
    fn terrain_inspector(&mut self, ui: &mut egui::Ui, id: EntityId) {
        let Some(entity) = self.scene.find_by_id(id) else {
            return;
        };
        let Some(mut terrain) = self
            .scene
            .world()
            .get::<&TerrainComponent>(entity)
            .ok()
            .map(|terrain| (*terrain).clone())
        else {
            return;
        };
        let mut changed = false;
        let mut layers_changed = false;
        let mut remove_component = false;
        let mut remove_layer: Option<usize> = None;
        let mut remove_prototype: Option<usize> = None;
        let mut generate_normal_for: Option<usize> = None;
        let mut add_layer = false;
        let mut add_prototype = false;
        let mut reset_flat = false;
        let mut optimize_flat = false;
        let mut remesh_all = false;
        let mut remesh_now = false;
        let mut new_brush = false;
        let mut select_layer: Option<usize> = None;
        let mut sample_height = false;

        // Keep the active tab and the shared active tool in sync even when a
        // script or another panel changes the tool.
        let current_category = terrain.tool.category();
        self.terrain_category_tools[current_category.index()] = terrain.tool;
        self.terrain_inspector_tab = current_category;

        let card_id = ui.make_persistent_id(("inspector-component", ("terrain", id.0)));
        let state = egui::collapsing_header::CollapsingState::load_with_default_open(
            ui.ctx(),
            card_id,
            true,
        );
        egui::Frame::group(ui.style())
            .fill(egui::Color32::from_rgb(28, 30, 34))
            .corner_radius(4.0)
            .inner_margin(8.0)
            .show(ui, |ui| {
                let response = state.show_header(ui, |ui| {
                    ui.label(egui::RichText::new("Terrain").strong());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .small_button("×")
                            .on_hover_text("Remove Terrain")
                            .clicked()
                        {
                            remove_component = true;
                        }
                        changed |= ui
                            .checkbox(&mut self.terrain_sculpt_active, "Edit")
                            .changed();
                    });
                });
                response.body(|ui| {
                    if remove_component {
                        return;
                    }
                    ui.add_space(4.0);
                    let available = ui.available_width();
                    let tab_width = ((available - 12.0) / 4.0).max(48.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        for category in TerrainToolCategory::ALL {
                            let selected = self.terrain_inspector_tab == category;
                            if ui
                                .add_sized(
                                    [tab_width, 24.0],
                                    egui::Button::new(
                                        egui::RichText::new(category.label()).small(),
                                    )
                                    .selected(selected),
                                )
                                .clicked()
                                && !selected
                            {
                                self.terrain_inspector_tab = category;
                                let last = self.terrain_category_tools[category.index()];
                                if terrain.tool != last {
                                    terrain.tool = last;
                                    terrain.flatten_plane = None;
                                    terrain.brush_basis = None;
                                    changed = true;
                                }
                            }
                        }
                    });

                    let active_category = self.terrain_inspector_tab;
                    let tools: Vec<SculptTool> = SculptTool::ALL
                        .iter()
                        .copied()
                        .filter(|tool| tool.category() == active_category)
                        .collect();
                    let tool_width = ((ui.available_width() - 8.0) / 3.0).max(52.0);
                    egui::Grid::new(("terrain-tool-grid", id.0, active_category.index()))
                        .num_columns(3)
                        .spacing([4.0, 4.0])
                        .show(ui, |ui| {
                            for (index, tool) in tools.iter().copied().enumerate() {
                                let selected = terrain.tool == tool;
                                if ui
                                    .add_sized(
                                        [tool_width, 24.0],
                                        egui::Button::new(
                                            egui::RichText::new(tool.label()).small(),
                                        )
                                        .selected(selected),
                                    )
                                    .clicked()
                                    && !selected
                                {
                                    terrain.tool = tool;
                                    terrain.flatten_plane = None;
                                    terrain.brush_basis = None;
                                    self.terrain_category_tools[active_category.index()] = tool;
                                    changed = true;
                                }
                                if index % 3 == 2 {
                                    ui.end_row();
                                }
                            }
                        });

                    let show_brush_size = active_category != TerrainToolCategory::Foliage;
                    if show_brush_size {
                        inspector_row(ui, "Brush Size", |ui| {
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut terrain.brush_radius, 0.3..=25.0)
                                        .text(""),
                                )
                                .changed();
                        });
                    }
                    match active_category {
                        TerrainToolCategory::Terrain => match terrain.tool {
                            SculptTool::SetHeight => {
                                inspector_row(ui, "Target Height", |ui| {
                                    changed |= ui
                                        .add(
                                            egui::DragValue::new(&mut terrain.target_height)
                                                .speed(0.05)
                                                .range(-1000.0..=1000.0)
                                                .suffix(" m"),
                                        )
                                        .changed();
                                });
                                if ui
                                    .button("Sample Height")
                                    .on_hover_text("Pick the surface height under the cursor")
                                    .clicked()
                                {
                                    sample_height = true;
                                }
                            }
                            SculptTool::Stamp => {
                                inspector_row(ui, "Stamp Height", |ui| {
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(
                                                &mut terrain.stamp_height,
                                                0.5..=30.0,
                                            )
                                            .text(""),
                                        )
                                        .changed();
                                });
                                changed |= ui
                                    .checkbox(&mut terrain.stamp_subtract, "Subtract")
                                    .changed();
                            }
                            _ => {}
                        },
                        TerrainToolCategory::Foliage => {
                            inspector_row(ui, "Brush Size", |ui| {
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut terrain.brush_radius, 0.3..=25.0)
                                            .text(""),
                                    )
                                    .changed();
                            });
                            inspector_row(ui, "Density", |ui| {
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut terrain.foliage_density, 0.0..=1.0)
                                            .text(""),
                                    )
                                    .changed();
                            });
                        }
                        _ => {
                            inspector_row(ui, "Strength", |ui| {
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut terrain.brush_strength, 0.05..=5.0)
                                            .text(""),
                                    )
                                    .changed();
                            });
                            if active_category == TerrainToolCategory::Sculpt3D {
                                inspector_row(ui, "Hardness", |ui| {
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(
                                                &mut terrain.brush_hardness,
                                                0.0..=0.90,
                                            )
                                            .text(""),
                                        )
                                        .on_hover_text(
                                            "Flat-top fraction of the brush radius; higher values keep pulled columns at full width",
                                        )
                                        .changed();
                                });
                            }
                        }
                    }
                    if active_category == TerrainToolCategory::Sculpt3D {
                        inspector_row(ui, "Axis Lock", |ui| {
                            let mut axis = terrain.brush_lock_axis;
                            egui::ComboBox::from_id_salt(("terrain-axis", id))
                                .selected_text(
                                    axis.map(TerrainBrushAxis::label).unwrap_or("Surface"),
                                )
                                .show_ui(ui, |ui| {
                                    if ui.selectable_value(&mut axis, None, "Surface").changed() {
                                        changed = true;
                                    }
                                    for candidate in TerrainBrushAxis::ALL {
                                        if ui
                                            .selectable_value(
                                                &mut axis,
                                                Some(candidate),
                                                candidate.label(),
                                            )
                                            .changed()
                                        {
                                            changed = true;
                                        }
                                    }
                                });
                            if terrain.brush_lock_axis != axis {
                                terrain.brush_lock_axis = axis;
                                terrain.brush_basis = None;
                                changed = true;
                            }
                        });
                        if terrain.tool == SculptTool::Move {
                            ui.label(
                                egui::RichText::new(
                                    "Drag on the surface to pull the captured vertices.",
                                )
                                .weak()
                                .small(),
                            );
                        }
                        inspector_row(ui, "Auto Merge", |ui| {
                            changed |= ui
                                .checkbox(&mut terrain.auto_merge_collisions, "")
                                .on_hover_text(
                                    "Automatically weld touching or nearby opposing surfaces into a watertight arch",
                                )
                                .changed();
                        });
                        if terrain.auto_merge_collisions {
                            inspector_row(ui, "Merge Dist", |ui| {
                                changed |= ui
                                    .add(
                                        egui::Slider::new(
                                            &mut terrain.merge_distance,
                                            0.15..=2.0,
                                        )
                                        .text("")
                                        .suffix(" m"),
                                    )
                                    .on_hover_text(
                                        "Distance at which two opposing surfaces are fused",
                                    )
                                    .changed();
                            });
                        }
                    }

                    ui.add_space(2.0);
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Brushes").strong().small());
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("+ Import").clicked() {
                                new_brush = true;
                            }
                            let name = terrain
                                .brushes
                                .get(terrain.active_brush)
                                .map(|brush| brush.name.as_str())
                                .unwrap_or("None");
                            ui.label(egui::RichText::new(truncate_label(name, 18)).weak().small());
                        });
                    });
                    let brush_count = terrain.brushes.len();
                    let available = ui.available_width();
                    let columns = (((available + 4.0) / 34.0).floor() as usize).clamp(3, 8);
                    egui::Grid::new(("terrain-brush-grid", id.0, active_category.index()))
                        .num_columns(columns)
                        .spacing([4.0, 4.0])
                        .show(ui, |ui| {
                            for index in 0..brush_count {
                                let brush = terrain.brushes[index].clone();
                                let texture = self.terrain_brush_texture(ui.ctx(), &brush);
                                let selected = index == terrain.active_brush;
                                let response = ui
                                    .add(
                                        egui::Button::image(egui::Image::new((
                                            texture.id(),
                                            egui::vec2(30.0, 30.0),
                                        )))
                                        .selected(selected)
                                        .frame(true),
                                    )
                                    .on_hover_text(brush.name.clone());
                                if response.clicked() {
                                    terrain.active_brush = index;
                                    changed = true;
                                }
                                if index % columns == columns - 1 {
                                    ui.end_row();
                                }
                            }
                        });

                    if active_category == TerrainToolCategory::Paint {
                        ui.add_space(2.0);
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Material Layers").strong().small());
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui
                                        .add_enabled(
                                            terrain.layers.len() < 4,
                                            egui::Button::new("+ Add Layer").small(),
                                        )
                                        .clicked()
                                    {
                                        add_layer = true;
                                    }
                                },
                            );
                        });
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
                            for (index, layer) in terrain.layers.iter().enumerate() {
                                let (rect, response) = ui.allocate_exact_size(
                                    egui::vec2(62.0, 74.0),
                                    egui::Sense::click(),
                                );
                                let painter = ui.painter();
                                let swatch = egui::Rect::from_min_size(
                                    rect.min + egui::vec2(5.0, 4.0),
                                    egui::vec2(52.0, 52.0),
                                );
                                let tint = layer.tint_color;
                                let fill = egui::Color32::from_rgba_unmultiplied(
                                    (tint[0].clamp(0.0, 1.0) * 255.0) as u8,
                                    (tint[1].clamp(0.0, 1.0) * 255.0) as u8,
                                    (tint[2].clamp(0.0, 1.0) * 255.0) as u8,
                                    255,
                                );
                                painter.rect_filled(swatch, 3.0, fill);
                                if let Some(entry) = self.asset_catalog.find(&layer.texture_path) {
                                    if let Some(texture) =
                                        self.asset_thumbnails.thumbnail(ui.ctx(), entry)
                                    {
                                        painter.image(
                                            texture.id(),
                                            swatch.shrink(1.0),
                                            egui::Rect::from_min_max(
                                                egui::pos2(0.0, 0.0),
                                                egui::pos2(1.0, 1.0),
                                            ),
                                            egui::Color32::WHITE,
                                        );
                                    }
                                }
                                if index == terrain.selected_layer {
                                    painter.rect_stroke(
                                        swatch,
                                        3.0,
                                        egui::Stroke::new(
                                            2.0,
                                            egui::Color32::from_rgb(120, 200, 255),
                                        ),
                                        egui::StrokeKind::Outside,
                                    );
                                }
                                painter.text(
                                    egui::pos2(rect.center().x, rect.bottom() - 2.0),
                                    egui::Align2::CENTER_BOTTOM,
                                    truncate_label(&layer.name, 10),
                                    egui::FontId::proportional(10.0),
                                    egui::Color32::from_rgb(205, 210, 220),
                                );
                                if response
                                    .on_hover_text(format!(
                                        "{} | {}",
                                        layer.name,
                                        if layer.texture_path.is_empty() {
                                            "No albedo"
                                        } else {
                                            layer.texture_path.as_str()
                                        }
                                    ))
                                    .clicked()
                                {
                                    select_layer = Some(index);
                                }
                            }
                        });
                        let layer_count = terrain.layers.len();
                        let selected_index =
                            terrain.selected_layer.min(layer_count.saturating_sub(1));
                        if let Some(layer) = terrain.layers.get_mut(selected_index) {
                            ui.add_space(2.0);
                            egui::Frame::group(ui.style())
                                .fill(egui::Color32::from_rgb(24, 26, 30))
                                .inner_margin(6.0)
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(egui::RichText::new(&layer.name).strong().small());
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                if ui
                                                    .add_enabled(
                                                        layer_count > 1,
                                                        egui::Button::new("×").small(),
                                                    )
                                                    .on_hover_text("Remove layer")
                                                    .clicked()
                                                {
                                                    remove_layer = Some(selected_index);
                                                }
                                            },
                                        );
                                    });
                                    inspector_row(ui, "Name", |ui| {
                                        changed |= ui
                                            .add(
                                                egui::TextEdit::singleline(&mut layer.name)
                                                    .desired_width(ui.available_width().min(170.0)),
                                            )
                                            .changed();
                                    });
                                    inspector_row(ui, "Albedo", |ui| {
                                        let previous = layer.texture_path.clone();
                                        let mut chosen = if previous.trim().is_empty() {
                                            None
                                        } else {
                                            Some(previous.clone())
                                        };
                                        let selected = chosen
                                            .as_deref()
                                            .and_then(|path| Path::new(path).file_name())
                                            .and_then(|name| name.to_str())
                                            .unwrap_or("None");
                                        egui::ComboBox::from_id_salt((
                                            "terrain-albedo",
                                            id,
                                            selected_index,
                                        ))
                                        .width(140.0)
                                        .selected_text(selected)
                                        .show_ui(
                                            ui,
                                            |ui| {
                                                self.searchable_asset_picker(
                                                    ui,
                                                    "terrain-albedo-assets",
                                                    &mut chosen,
                                                    "None",
                                                    AssetKind::Texture2D,
                                                );
                                            },
                                        );
                                        let next = chosen.unwrap_or_default();
                                        if next != previous {
                                            layer.texture_path = next;
                                            changed = true;
                                            layers_changed = true;
                                        }
                                    });
                                    inspector_row(ui, "Normal Map", |ui| {
                                        ui.horizontal(|ui| {
                                            let previous = layer.normal_map_path.clone();
                                            let mut chosen = previous.clone();
                                            let selected = chosen
                                                .as_deref()
                                                .and_then(|path| Path::new(path).file_name())
                                                .and_then(|name| name.to_str())
                                                .unwrap_or("None");
                                            egui::ComboBox::from_id_salt((
                                                "terrain-normal-map",
                                                id,
                                                selected_index,
                                            ))
                                            .width(112.0)
                                            .selected_text(selected)
                                            .show_ui(
                                                ui,
                                                |ui| {
                                                    self.searchable_asset_picker(
                                                        ui,
                                                        "terrain-normal-assets",
                                                        &mut chosen,
                                                        "None",
                                                        AssetKind::Texture2D,
                                                    );
                                                },
                                            );
                                            if chosen != previous {
                                                layer.normal_map_path = chosen;
                                                changed = true;
                                                layers_changed = true;
                                            }
                                            if ui
                                                .add_enabled(
                                                    !layer.texture_path.trim().is_empty(),
                                                    egui::Button::new("AI Gen").small(),
                                                )
                                                .on_hover_text("Generate a normal map from Albedo")
                                                .clicked()
                                            {
                                                generate_normal_for = Some(selected_index);
                                            }
                                        });
                                    });
                                    inspector_row(ui, "Tint", |ui| {
                                        if ui
                                            .color_edit_button_rgba_unmultiplied(
                                                &mut layer.tint_color,
                                            )
                                            .changed()
                                        {
                                            changed = true;
                                            layers_changed = true;
                                        }
                                    });
                                    inspector_row(ui, "Roughness", |ui| {
                                        if ui
                                            .add(
                                                egui::Slider::new(&mut layer.roughness, 0.05..=1.0)
                                                    .text(""),
                                            )
                                            .changed()
                                        {
                                            changed = true;
                                            layers_changed = true;
                                        }
                                    });
                                    inspector_row(ui, "Metallic", |ui| {
                                        if ui
                                            .add(
                                                egui::Slider::new(&mut layer.metallic, 0.0..=1.0)
                                                    .text(""),
                                            )
                                            .changed()
                                        {
                                            changed = true;
                                            layers_changed = true;
                                        }
                                    });
                                    inspector_row(ui, "Normal Strength", |ui| {
                                        if ui
                                            .add(
                                                egui::Slider::new(
                                                    &mut layer.normal_strength,
                                                    0.0..=3.0,
                                                )
                                                .text(""),
                                            )
                                            .changed()
                                        {
                                            changed = true;
                                            layers_changed = true;
                                        }
                                    });
                                    inspector_row(ui, "UV Scale", |ui| {
                                        if ui
                                            .add(
                                                egui::Slider::new(&mut layer.uv_scale, 0.01..=4.0)
                                                    .text(""),
                                            )
                                            .changed()
                                        {
                                            changed = true;
                                            layers_changed = true;
                                            remesh_all = true;
                                        }
                                    });
                                });
                        }
                    }

                    if active_category == TerrainToolCategory::Foliage {
                        ui.add_space(2.0);
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Mesh Prototypes").strong().small());
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.small_button("+ Add").clicked() {
                                        add_prototype = true;
                                    }
                                },
                            );
                        });
                        let can_remove_prototype = !terrain.mesh_prototypes.is_empty();
                        for (index, prototype) in terrain.mesh_prototypes.iter_mut().enumerate() {
                            ui.push_id(("terrain-prototype", id, index), |ui| {
                                egui::CollapsingHeader::new(if prototype.name.trim().is_empty() {
                                    format!("Prototype {index}")
                                } else {
                                    prototype.name.clone()
                                })
                                .id_salt(("terrain-prototype-header", id, index))
                                .show(ui, |ui| {
                                    inspector_row(ui, "Name", |ui| {
                                        changed |= ui
                                            .add(
                                                egui::TextEdit::singleline(&mut prototype.name)
                                                    .desired_width(ui.available_width().min(160.0)),
                                            )
                                            .changed();
                                    });
                                    inspector_row(ui, "Mesh", |ui| {
                                        let previous = prototype.mesh_path.clone();
                                        let mut chosen = previous.clone();
                                        let selected = chosen
                                            .as_deref()
                                            .and_then(|path| Path::new(path).file_name())
                                            .and_then(|name| name.to_str())
                                            .unwrap_or("None");
                                        egui::ComboBox::from_id_salt((
                                            "terrain-prototype-mesh",
                                            id,
                                            index,
                                        ))
                                        .width(140.0)
                                        .selected_text(selected)
                                        .show_ui(
                                            ui,
                                            |ui| {
                                                self.searchable_asset_picker(
                                                    ui,
                                                    "terrain-prototype-mesh-assets",
                                                    &mut chosen,
                                                    "None",
                                                    AssetKind::Model3D,
                                                );
                                            },
                                        );
                                        if chosen != previous {
                                            prototype.mesh_path = chosen;
                                            changed = true;
                                        }
                                    });
                                    inspector_row(ui, "Material", |ui| {
                                        let previous = prototype.material_path.clone();
                                        let mut chosen = previous.clone();
                                        let selected = chosen
                                            .as_deref()
                                            .and_then(|path| Path::new(path).file_name())
                                            .and_then(|name| name.to_str())
                                            .unwrap_or("None");
                                        egui::ComboBox::from_id_salt((
                                            "terrain-prototype-material",
                                            id,
                                            index,
                                        ))
                                        .width(140.0)
                                        .selected_text(selected)
                                        .show_ui(
                                            ui,
                                            |ui| {
                                                self.searchable_asset_picker(
                                                    ui,
                                                    "terrain-prototype-material-assets",
                                                    &mut chosen,
                                                    "None",
                                                    AssetKind::Material,
                                                );
                                            },
                                        );
                                        if chosen != previous {
                                            prototype.material_path = chosen;
                                            changed = true;
                                        }
                                    });
                                    inspector_row(ui, "Primitive", |ui| {
                                        egui::ComboBox::from_id_salt((
                                            "terrain-prototype-primitive",
                                            id,
                                            index,
                                        ))
                                        .selected_text(prototype.primitive.label())
                                        .show_ui(
                                            ui,
                                            |ui| {
                                                for primitive in PrimitiveKind::ALL {
                                                    if ui
                                                        .selectable_value(
                                                            &mut prototype.primitive,
                                                            primitive,
                                                            primitive.label(),
                                                        )
                                                        .changed()
                                                    {
                                                        changed = true;
                                                    }
                                                }
                                            },
                                        );
                                    });
                                    inspector_row(ui, "Scale", |ui| {
                                        changed |= ui
                                            .add(
                                                egui::DragValue::new(&mut prototype.scale_min)
                                                    .speed(0.05)
                                                    .range(0.01..=20.0)
                                                    .prefix("min "),
                                            )
                                            .changed();
                                        changed |= ui
                                            .add(
                                                egui::DragValue::new(&mut prototype.scale_max)
                                                    .speed(0.05)
                                                    .range(0.01..=20.0)
                                                    .prefix("max "),
                                            )
                                            .changed();
                                    });
                                    inspector_row(ui, "Min Spacing", |ui| {
                                        changed |= ui
                                            .add(
                                                egui::DragValue::new(&mut prototype.min_spacing)
                                                    .speed(0.05)
                                                    .range(0.05..=50.0),
                                            )
                                            .changed();
                                    });
                                    if ui
                                        .add_enabled(
                                            can_remove_prototype,
                                            egui::Button::new("× Remove").small(),
                                        )
                                        .clicked()
                                    {
                                        remove_prototype = Some(index);
                                    }
                                });
                            });
                        }
                    }

                    ui.add_space(2.0);
                    egui::CollapsingHeader::new(egui::RichText::new("Mesh Settings").small())
                        .id_salt(("terrain-settings", id))
                        .default_open(true)
                        .show(ui, |ui| {
                            inspector_row(ui, "Dynamic Remesh", |ui| {
                                changed |= ui
                                    .checkbox(&mut terrain.dynamic_remesh, "")
                                    .on_hover_text(
                                        "Split, collapse and relax triangles while sculpting",
                                    )
                                    .changed();
                            });
                            inspector_row(ui, "Auto Optimize", |ui| {
                                changed |= ui
                                    .checkbox(&mut terrain.auto_decimate_flat, "")
                                    .on_hover_text(
                                        "Collapse redundant coplanar triangles while flattening or smoothing",
                                    )
                                    .changed();
                            });
                            if terrain.auto_decimate_flat {
                                inspector_row(ui, "Flat Angle", |ui| {
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(
                                                &mut terrain.flat_decimate_angle_deg,
                                                0.5..=8.0,
                                            )
                                            .suffix(" deg"),
                                        )
                                        .on_hover_text(
                                            "Maximum normal deviation allowed for coplanar decimation",
                                        )
                                        .changed();
                                });
                            }
                            inspector_row(ui, "Detail Size", |ui| {
                                if ui
                                    .add(
                                        egui::Slider::new(&mut terrain.detail_size, 0.15..=2.0)
                                            .text("m"),
                                    )
                                    .changed()
                                {
                                    changed = true;
                                    remesh_now = true;
                                }
                            });
                            if terrain.dynamic_remesh && terrain.tool == SculptTool::Smooth {
                                inspector_row(ui, "Subdivide Corners", |ui| {
                                    changed |= ui
                                        .checkbox(&mut terrain.smooth_subdivide_corners, "")
                                        .on_hover_text(
                                            "Split sharp corners before smoothing so they round into clean fillets",
                                        )
                                        .changed();
                                });
                            }
                            inspector_row(ui, "Relative Detail", |ui| {
                                changed |= ui
                                    .checkbox(&mut terrain.relative_detail, "")
                                    .on_hover_text("Scale the target edge length with brush radius")
                                    .changed();
                            });
                            inspector_row(ui, "Max Triangles", |ui| {
                                changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut terrain.max_triangles)
                                            .speed(1000.0)
                                            .range(1024..=nuts_core::MAX_TERRAIN_TRIANGLES),
                                    )
                                    .changed();
                            });
                            inspector_row(ui, "Wireframe", |ui| {
                                changed |= ui
                                    .checkbox(&mut terrain.show_wireframe, "")
                                    .on_hover_text("Draw every live triangle edge")
                                    .changed();
                            });
                            ui.horizontal(|ui| {
                                if ui.button("Reset Flat").clicked() {
                                    reset_flat = true;
                                }
                                if ui.button("Remesh Now").clicked() {
                                    remesh_now = true;
                                }
                            });
                            if ui
                                .add_sized(
                                    [ui.available_width(), 24.0],
                                    egui::Button::new("Optimize Flat Mesh"),
                                )
                                .on_hover_text(
                                    "Collapse redundant flat triangles across the whole terrain",
                                )
                                .clicked()
                            {
                                optimize_flat = true;
                            }
                        });
                    let triangles = terrain.mesh.alive_triangle_count();
                    let vertices = terrain.mesh.vertices.len();
                    ui.label(
                        egui::RichText::new(format!(
                            "{vertices} verts | {triangles} tris | rev {} | {} scattered",
                            terrain.revision,
                            terrain.scattered_meshes.len()
                        ))
                        .weak()
                        .small(),
                    );
                });
            });
        ui.add_space(6.0);

        if remove_component {
            let _ = self
                .scene
                .world_mut()
                .remove_one::<TerrainComponent>(entity);
            self.terrain_stroke = None;
            self.terrain_hover = None;
            self.terrain_stroke_path.clear();
            self.mark_dirty();
            return;
        }
        if let Some(index) = select_layer {
            if index < terrain.layers.len() {
                terrain.selected_layer = index;
                terrain.tool = SculptTool::PaintLayer;
                terrain.flatten_plane = None;
                terrain.brush_basis = None;
                self.terrain_category_tools[TerrainToolCategory::Paint.index()] =
                    SculptTool::PaintLayer;
                self.terrain_inspector_tab = TerrainToolCategory::Paint;
                changed = true;
            }
        }
        if sample_height {
            if let Some(hover) = self.terrain_hover {
                if hover.entity == id {
                    terrain.target_height = hover.local_pos.y.clamp(-1000.0, 1000.0);
                    changed = true;
                }
            }
        }
        if let Some(index) = generate_normal_for {
            let texture_path = terrain
                .layers
                .get(index)
                .map(|layer| layer.texture_path.clone())
                .unwrap_or_default();
            match generate_normal_map_for_asset(
                Path::new("."),
                &texture_path,
                &self.normal_gen_params,
            ) {
                Ok(asset) => {
                    if let Some(layer) = terrain.layers.get_mut(index) {
                        layer.normal_map_path = Some(asset.relative_path.clone());
                    }
                    changed = true;
                    layers_changed = true;
                    self.logs.info(format!(
                        "[Terrain] Generated normal map {}",
                        asset.relative_path
                    ));
                }
                Err(error) => self.logs.warn(format!(
                    "[Terrain] Could not generate normal map for {texture_path}: {error}"
                )),
            }
        }
        if new_brush {
            let name = format!("Custom Brush {}", terrain.brushes.len() + 1);
            let brush = self
                .pick_terrain_brush_image(&name)
                .unwrap_or_else(|| TerrainBrush::new_custom(name));
            terrain.brushes.push(brush);
            terrain.active_brush = terrain.brushes.len() - 1;
            changed = true;
        }
        if optimize_flat {
            self.commit_history_state();
            let collapsed = terrain.optimize_flat_mesh();
            if collapsed > 0 {
                terrain.ensure_valid();
                changed = true;
                self.logs.info(format!(
                    "[Terrain] Optimized flat mesh: {collapsed} edge collapses"
                ));
            }
        }
        if reset_flat {
            terrain.reset_flat();
            terrain.ensure_valid();
            self.terrain_stroke = None;
            self.terrain_hover = None;
            changed = true;
        }
        if remesh_now {
            terrain.remesh_entire_terrain();
            changed = true;
        }
        if add_layer && terrain.layers.len() < 4 {
            let name = format!("Layer {}", terrain.layers.len() + 1);
            terrain.layers.push(TerrainLayer::new(name, ""));
            terrain.selected_layer = terrain.layers.len() - 1;
            changed = true;
            layers_changed = true;
            remesh_all = true;
        }
        if let Some(index) = remove_layer {
            if terrain.layers.len() > 1 && index < terrain.layers.len() {
                terrain.layers.remove(index);
                terrain.selected_layer = terrain
                    .selected_layer
                    .min(terrain.layers.len().saturating_sub(1));
                changed = true;
                layers_changed = true;
                remesh_all = true;
            }
        }
        if add_prototype {
            let index = terrain.mesh_prototypes.len();
            terrain.mesh_prototypes.push(nuts_core::TerrainMeshEntry {
                name: format!("Scatter {}", index + 1),
                primitive: PrimitiveKind::Cube,
                scale_min: 0.75,
                scale_max: 1.45,
                min_spacing: 1.2,
                ..nuts_core::TerrainMeshEntry::default()
            });
            changed = true;
        }
        if let Some(index) = remove_prototype {
            if index < terrain.mesh_prototypes.len() {
                terrain.mesh_prototypes.remove(index);
                terrain.scattered_meshes.retain_mut(|instance| {
                    if instance.mesh_entry_index == index {
                        return false;
                    }
                    if instance.mesh_entry_index > index {
                        instance.mesh_entry_index -= 1;
                    }
                    true
                });
                changed = true;
            }
        }
        if changed {
            if layers_changed {
                terrain.revision = terrain.revision.wrapping_add(1).max(1);
            }
            terrain.ensure_valid();
            if remesh_all {
                terrain.remesh_entire_terrain();
            }
            self.scene.insert_component(id, terrain);
            self.mark_dirty();
        }
    }

    fn selected_inspector(&mut self, ui: &mut egui::Ui, id: EntityId) {
        let Some(entity) = self.scene.find_by_id(id) else {
            self.clear_entity_selection();
            return;
        };

        let mut changed = false;
        let mut delete_requested = false;

        let mut name = self
            .scene
            .name_of(id)
            .unwrap_or_else(|| format!("Entity {id}"));
        let mut enabled = self.scene.entity_enabled(id).unwrap_or(true);
        ui.horizontal(|ui| {
            if ui.checkbox(&mut enabled, "").changed() {
                self.scene.set_entity_enabled(id, enabled);
                changed = true;
            }
            let name_width = (ui.available_width() - 70.0).max(80.0);
            if ui
                .add_sized([name_width, 22.0], egui::TextEdit::singleline(&mut name))
                .changed()
            {
                self.scene.insert_component(id, nuts_core::Name(name));
                changed = true;
            }
            if ui
                .button(egui::RichText::new("Delete").color(egui::Color32::LIGHT_RED))
                .clicked()
            {
                delete_requested = true;
            }
        });
        ui.add_space(4.0);
        changed |= self.tag_layer_editor(ui, id);
        ui.add_space(8.0);

        let mut transform = self
            .scene
            .world()
            .get::<&Transform>(entity)
            .ok()
            .map(|value| *value)
            .unwrap_or_default();
        let screen_space_canvas = self
            .scene
            .world()
            .get::<&UiCanvas>(entity)
            .ok()
            .is_some_and(|canvas| canvas.render_mode != CanvasRenderMode::WorldSpace);
        let mut transform_changed = false;
        let (reset_transform, _) = component_card(
            ui,
            ("transform", id.0),
            "Transform",
            true,
            true,
            false,
            |ui| {
                if screen_space_canvas {
                    ui.label(
                        egui::RichText::new(
                            "Managed by Screen-Space Canvas. Use WorldSpace to edit in 3D.",
                        )
                        .color(egui::Color32::from_rgb(235, 185, 90)),
                    );
                } else {
                    transform_changed |=
                        vector3_editor(ui, "Position", &mut transform.position, 0.05);
                    transform_changed |=
                        vector3_editor(ui, "Rotation", &mut transform.rotation_euler_deg, 0.5);
                    transform_changed |= vector3_editor(ui, "Scale", &mut transform.scale, 0.01);
                }
            },
        );
        if reset_transform {
            transform = Transform::default();
            transform_changed = true;
        }
        if transform_changed {
            self.scene.insert_component(id, transform);
            changed = true;
        }

        ui.add_space(6.0);

        ui.add_space(6.0);
        self.terrain_inspector(ui, id);

        ui.add_space(6.0);
        self.ui_inspector(ui, id);

        ui.add_space(6.0);
        self.particle_emitter_inspector(ui, id);

        ui.add_space(6.0);
        self.light_inspector(ui, id);

        ui.add_space(6.0);
        self.post_process_volume_inspector(ui, id);

        ui.add_space(6.0);
        let mesh_renderer = self
            .scene
            .world()
            .get::<&MeshRenderer>(entity)
            .ok()
            .map(|value| (*value).clone());
        let has_mesh = mesh_renderer.is_some();
        if let Some(mut mesh_renderer) = mesh_renderer {
            let mut mesh_changed = false;
            let mut remove_mesh = false;

            let mut model_entries: Vec<(String, String)> = self
                .asset_catalog
                .all_models_3d()
                .iter()
                .map(|entry| (entry.relative_path.clone(), entry.name.clone()))
                .collect();
            if let Some(path) = mesh_renderer.mesh_path.clone() {
                if !model_entries
                    .iter()
                    .any(|(candidate, _)| *candidate == path)
                {
                    model_entries.push((path.clone(), path));
                }
            }
            let mut new_material_requested = false;

            let (_, remove_mesh_header) = component_card(
                ui,
                ("mesh", id.0),
                "Mesh Renderer",
                true,
                false,
                true,
                |ui| {
                    inspector_row(ui, "3D Mesh", |ui| {
                        let selected_name = mesh_renderer
                            .mesh_path
                            .as_deref()
                            .and_then(|path| Path::new(path).file_name())
                            .and_then(|name| name.to_str())
                            .map(|name| name.to_owned())
                            .unwrap_or_else(|| "None (Use Primitive)".to_owned());
                        let mut chosen = mesh_renderer.mesh_path.clone();
                        egui::ComboBox::from_id_salt("inspector-mesh-asset")
                            .selected_text(selected_name)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut chosen, None, "None (Use Primitive)");
                                for (path, label) in &model_entries {
                                    ui.selectable_value(&mut chosen, Some(path.clone()), label);
                                }
                            });
                        if chosen != mesh_renderer.mesh_path {
                            mesh_renderer.mesh_path = chosen;
                            mesh_changed = true;
                        }
                    });
                    inspector_row(ui, "Primitive", |ui| {
                        egui::ComboBox::from_id_salt("inspector-primitive")
                            .selected_text(mesh_renderer.primitive.label())
                            .show_ui(ui, |ui| {
                                for primitive in PrimitiveKind::ALL {
                                    let response = ui.selectable_value(
                                        &mut mesh_renderer.primitive,
                                        primitive,
                                        primitive.label(),
                                    );
                                    if response.changed() {
                                        mesh_renderer.mesh_path = None;
                                        mesh_changed = true;
                                    }
                                }
                            });
                    });
                    inspector_row(ui, "Visible", |ui| {
                        mesh_changed |= ui.checkbox(&mut mesh_renderer.visible, "").changed();
                    });
                    let material_row = ui
                        .horizontal(|ui| {
                            inspector_row(ui, "Material", |ui| {
                                let selected_name = mesh_renderer
                                    .material_path
                                    .as_deref()
                                    .and_then(|path| Path::new(path).file_name())
                                    .and_then(|name| name.to_str())
                                    .unwrap_or("None (Default Lit)");
                                egui::ComboBox::from_id_salt("inspector-material")
                                    .selected_text(selected_name)
                                    .show_ui(ui, |ui| {
                                        mesh_changed |= self.searchable_asset_picker(
                                            ui,
                                            "inspector-material-list",
                                            &mut mesh_renderer.material_path,
                                            "None (Default Lit)",
                                            AssetKind::Material,
                                        );
                                    });
                                if ui.small_button("+ New").clicked() {
                                    new_material_requested = true;
                                }
                            });
                        })
                        .response;
                    self.material_drop_rect = Some(material_row.rect);
                    if let Some(dragged) = &self.dragged_asset {
                        if dragged.kind == AssetKind::Material
                            && ui
                                .ctx()
                                .pointer_hover_pos()
                                .is_some_and(|pointer| material_row.rect.contains(pointer))
                        {
                            ui.painter().rect_stroke(
                                material_row.rect,
                                3.0,
                                egui::Stroke::new(2.0, egui::Color32::from_rgb(120, 200, 255)),
                                egui::StrokeKind::Inside,
                            );
                        }
                    }
                },
            );
            remove_mesh |= remove_mesh_header;
            if new_material_requested {
                if let Some(path) = self.create_material_asset_in_default_folder() {
                    mesh_renderer.material_path = Some(path);
                    mesh_changed = true;
                }
            }
            if remove_mesh {
                let _ = self.scene.world_mut().remove_one::<MeshRenderer>(entity);
                changed = true;
            } else if mesh_changed {
                self.scene.insert_component(id, mesh_renderer);
                changed = true;
            }
        }

        ui.add_space(6.0);
        let body_collider = self
            .scene
            .world()
            .get::<&Collider>(entity)
            .ok()
            .map(|collider| *collider);
        let rigid_body = self
            .scene
            .world()
            .get::<&RigidBody>(entity)
            .ok()
            .map(|value| *value);
        if let Some(mut rigid_body) = rigid_body {
            let mut body_changed = false;
            let mut remove_body = false;
            let (_, remove_body_header) = component_card(
                ui,
                ("rigidbody", id.0),
                "Rigid Body",
                true,
                false,
                true,
                |ui| {
                    inspector_row(ui, "Body Type", |ui| {
                        for body_type in BodyType::ALL {
                            if ui
                                .selectable_value(
                                    &mut rigid_body.body_type,
                                    body_type,
                                    body_type.label(),
                                )
                                .changed()
                            {
                                rigid_body.is_kinematic = body_type == BodyType::Kinematic;
                                body_changed = true;
                            }
                        }
                    });
                    ui.horizontal(|ui| {
                        body_changed |= ui
                            .checkbox(&mut rigid_body.use_gravity, "Use Gravity")
                            .changed();
                    });

                    egui::Grid::new("inspector-rigidbody-grid")
                        .num_columns(2)
                        .spacing([8.0, 4.0])
                        .show(ui, |ui| {
                            ui.add_sized(
                                [INSPECTOR_LABEL_WIDTH, 18.0],
                                egui::Label::new(
                                    egui::RichText::new("Mass").color(INSPECTOR_LABEL_COLOR),
                                ),
                            );
                            body_changed |= ui
                                .add(
                                    egui::DragValue::new(&mut rigid_body.mass)
                                        .speed(0.05)
                                        .range(0.001..=10_000.0),
                                )
                                .changed();
                            ui.end_row();

                            ui.add_sized(
                                [INSPECTOR_LABEL_WIDTH, 18.0],
                                egui::Label::new(
                                    egui::RichText::new("Gravity Scale")
                                        .color(INSPECTOR_LABEL_COLOR),
                                ),
                            );
                            body_changed |= ui
                                .add(
                                    egui::DragValue::new(&mut rigid_body.gravity_scale)
                                        .speed(0.05)
                                        .range(-10.0..=10.0),
                                )
                                .changed();
                            ui.end_row();

                            ui.add_sized(
                                [INSPECTOR_LABEL_WIDTH, 18.0],
                                egui::Label::new(
                                    egui::RichText::new("Drag").color(INSPECTOR_LABEL_COLOR),
                                ),
                            );
                            body_changed |= ui
                                .add(
                                    egui::DragValue::new(&mut rigid_body.linear_damping)
                                        .speed(0.01)
                                        .range(0.0..=50.0),
                                )
                                .changed();
                            ui.end_row();

                            ui.add_sized(
                                [INSPECTOR_LABEL_WIDTH, 18.0],
                                egui::Label::new(
                                    egui::RichText::new("Angular Drag")
                                        .color(INSPECTOR_LABEL_COLOR),
                                ),
                            );
                            body_changed |= ui
                                .add(
                                    egui::DragValue::new(&mut rigid_body.angular_damping)
                                        .speed(0.01)
                                        .range(0.0..=50.0),
                                )
                                .changed();
                            ui.end_row();

                            ui.add_sized(
                                [INSPECTOR_LABEL_WIDTH, 18.0],
                                egui::Label::new(
                                    egui::RichText::new("Bounciness").color(INSPECTOR_LABEL_COLOR),
                                ),
                            );
                            body_changed |= ui
                                .add(
                                    egui::DragValue::new(&mut rigid_body.restitution)
                                        .speed(0.01)
                                        .range(0.0..=1.0),
                                )
                                .changed();
                            ui.end_row();

                            ui.add_sized(
                                [INSPECTOR_LABEL_WIDTH, 18.0],
                                egui::Label::new(
                                    egui::RichText::new("Friction").color(INSPECTOR_LABEL_COLOR),
                                ),
                            );
                            body_changed |= ui
                                .add(
                                    egui::DragValue::new(&mut rigid_body.friction)
                                        .speed(0.01)
                                        .range(0.0..=1.0),
                                )
                                .changed();
                            ui.end_row();
                        });

                    inspector_row(ui, "Interpolate", |ui| {
                        egui::ComboBox::from_id_salt("inspector-interpolation")
                            .selected_text(rigid_body.interpolation.label())
                            .show_ui(ui, |ui| {
                                for mode in RigidbodyInterpolation::ALL {
                                    body_changed |= ui
                                        .selectable_value(
                                            &mut rigid_body.interpolation,
                                            mode,
                                            mode.label(),
                                        )
                                        .changed();
                                }
                            });
                    });
                    inspector_row(ui, "Collision Detection", |ui| {
                        egui::ComboBox::from_id_salt("inspector-collision-mode")
                            .selected_text(rigid_body.collision_detection_mode.label())
                            .show_ui(ui, |ui| {
                                for mode in CollisionDetectionMode::ALL {
                                    body_changed |= ui
                                        .selectable_value(
                                            &mut rigid_body.collision_detection_mode,
                                            mode,
                                            mode.label(),
                                        )
                                        .changed();
                                }
                            });
                    });

                    egui::CollapsingHeader::new("Constraints")
                        .default_open(true)
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new("Freeze Position").weak());
                                body_changed |= ui
                                    .checkbox(&mut rigid_body.constraints.freeze_position_x, "X")
                                    .changed();
                                body_changed |= ui
                                    .checkbox(&mut rigid_body.constraints.freeze_position_y, "Y")
                                    .changed();
                                body_changed |= ui
                                    .checkbox(&mut rigid_body.constraints.freeze_position_z, "Z")
                                    .changed();
                            });
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new("Freeze Rotation").weak());
                                body_changed |= ui
                                    .checkbox(&mut rigid_body.constraints.freeze_rotation_x, "X")
                                    .changed();
                                body_changed |= ui
                                    .checkbox(&mut rigid_body.constraints.freeze_rotation_y, "Y")
                                    .changed();
                                body_changed |= ui
                                    .checkbox(&mut rigid_body.constraints.freeze_rotation_z, "Z")
                                    .changed();
                            });
                        });

                    egui::CollapsingHeader::new("Info / Advanced Rigidbody Settings")
                        .default_open(false)
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                let state = if rigid_body.is_sleeping {
                                    "Sleeping"
                                } else {
                                    "Awake"
                                };
                                ui.label(
                                    egui::RichText::new(format!("State: {state}"))
                                        .strong()
                                        .color(if rigid_body.is_sleeping {
                                            egui::Color32::from_rgb(160, 180, 200)
                                        } else {
                                            egui::Color32::from_rgb(120, 210, 150)
                                        }),
                                );
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Speed: {:.2} m/s",
                                        rigid_body.linear_velocity.length()
                                    ))
                                    .weak(),
                                );
                            });
                            ui.horizontal(|ui| {
                                if ui.button("Wake Up").clicked() {
                                    rigid_body.wake_up();
                                    body_changed = true;
                                }
                                if ui.button("Sleep").clicked() {
                                    rigid_body.sleep();
                                    body_changed = true;
                                }
                            });
                            body_changed |= ui
                                .checkbox(
                                    &mut rigid_body.automatic_center_of_mass,
                                    "Automatic Center of Mass",
                                )
                                .changed();
                            if rigid_body.automatic_center_of_mass {
                                rigid_body.center_of_mass = Vec3::ZERO;
                            } else {
                                body_changed |= vector3_editor(
                                    ui,
                                    "Center of Mass",
                                    &mut rigid_body.center_of_mass,
                                    0.01,
                                );
                            }
                            body_changed |= ui
                                .checkbox(&mut rigid_body.automatic_tensor, "Automatic Tensor")
                                .changed();
                            if rigid_body.automatic_tensor {
                                rigid_body.reset_inertia_tensor(body_collider.as_ref());
                            } else {
                                body_changed |= vector3_editor(
                                    ui,
                                    "Inertia Tensor",
                                    &mut rigid_body.inertia_tensor,
                                    0.01,
                                );
                            }
                            ui.horizontal(|ui| {
                                ui.add_sized(
                                    [INSPECTOR_LABEL_WIDTH, 18.0],
                                    egui::Label::new(
                                        egui::RichText::new("Max Linear Velocity")
                                            .color(INSPECTOR_LABEL_COLOR),
                                    ),
                                );
                                body_changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut rigid_body.max_linear_velocity)
                                            .speed(1.0)
                                            .range(0.0..=100_000.0),
                                    )
                                    .changed();
                            });
                            ui.horizontal(|ui| {
                                ui.add_sized(
                                    [INSPECTOR_LABEL_WIDTH, 18.0],
                                    egui::Label::new(
                                        egui::RichText::new("Max Angular Velocity")
                                            .color(INSPECTOR_LABEL_COLOR),
                                    ),
                                );
                                body_changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut rigid_body.max_angular_velocity)
                                            .speed(1.0)
                                            .range(0.0..=100_000.0),
                                    )
                                    .changed();
                            });
                            ui.horizontal(|ui| {
                                ui.add_sized(
                                    [INSPECTOR_LABEL_WIDTH, 18.0],
                                    egui::Label::new(
                                        egui::RichText::new("Sleep Threshold")
                                            .color(INSPECTOR_LABEL_COLOR),
                                    ),
                                );
                                body_changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut rigid_body.sleep_threshold)
                                            .speed(0.001)
                                            .range(0.0..=10.0),
                                    )
                                    .changed();
                            });
                            body_changed |= ui
                                .checkbox(&mut rigid_body.detect_collisions, "Detect Collisions")
                                .changed();
                            let linear = rigid_body.linear_velocity;
                            ui.label(
                                egui::RichText::new(format!(
                                    "Linear Velocity ({:.2}, {:.2}, {:.2})",
                                    linear.x, linear.y, linear.z
                                ))
                                .weak(),
                            );
                            let angular = rigid_body.angular_velocity;
                            ui.label(
                                egui::RichText::new(format!(
                                    "Angular Velocity ({:.2}, {:.2}, {:.2})",
                                    angular.x, angular.y, angular.z
                                ))
                                .weak(),
                            );
                        });
                },
            );
            remove_body |= remove_body_header;
            if body_changed {
                rigid_body.sync_body_type();
                // The constraint checkboxes are authoritative in the Phase 13
                // Inspector. Mirror the legacy fields without letting stale
                // `lock_z`/`freeze_rotation` values re-enable unchecked axes.
                rigid_body.lock_z = rigid_body.constraints.freeze_position_z;
                rigid_body.freeze_rotation.x = rigid_body.constraints.freeze_rotation_x;
                rigid_body.freeze_rotation.y = rigid_body.constraints.freeze_rotation_y;
                rigid_body.freeze_rotation.z = rigid_body.constraints.freeze_rotation_z;
            }
            if remove_body {
                let _ = self.scene.world_mut().remove_one::<RigidBody>(entity);
                changed = true;
            } else if body_changed {
                self.scene.insert_component(id, rigid_body);
                changed = true;
            }
        }

        ui.add_space(6.0);
        let collider = self
            .scene
            .world()
            .get::<&Collider>(entity)
            .ok()
            .map(|value| *value);
        if let Some(mut collider) = collider {
            let mut collider_changed = false;
            let mut remove_collider = false;
            let edit_active = self.collider_edit_mode
                && self.collider_edit_entity == Some(id)
                && self.selected_entity == Some(id);
            let mut toggle_collider_edit = false;
            let mut editable_bounds = collider.is_editable_bounds();
            let collider_title = if matches!(collider.shape, ColliderShape::Mesh) {
                "Mesh Collider"
            } else {
                "Collider"
            };
            let mut mesh_source = if matches!(collider.shape, ColliderShape::Mesh) {
                Some(self.mesh_collider_source(id))
            } else {
                None
            };
            let (_, remove_collider_header) = component_card(
                ui,
                ("collider", id.0),
                collider_title,
                true,
                false,
                true,
                |ui| {
                    if editable_bounds {
                        inspector_row(ui, "Edit Bounds", |ui| {
                            let label = if edit_active {
                                "Editing..."
                            } else {
                                "Edit Collider"
                            };
                            let fill = if edit_active {
                                egui::Color32::from_rgb(45, 110, 190)
                            } else {
                                egui::Color32::from_rgb(42, 45, 52)
                            };
                            let text = if edit_active {
                                egui::Color32::from_rgb(238, 246, 255)
                            } else {
                                egui::Color32::from_rgb(200, 206, 215)
                            };
                            let button =
                                egui::Button::new(egui::RichText::new(label).color(text).strong())
                                    .fill(fill);
                            if ui.add_sized([140.0, 20.0], button).clicked() {
                                toggle_collider_edit = true;
                            }
                        });
                    }
                    inspector_row(ui, "Shape", |ui| {
                        egui::ComboBox::from_id_salt("inspector-collider-shape")
                            .selected_text(collider.shape.label())
                            .show_ui(ui, |ui| {
                                for shape in ColliderShape::ALL {
                                    if ui
                                        .selectable_label(
                                            collider.shape.label() == shape.label(),
                                            shape.label(),
                                        )
                                        .clicked()
                                        && collider.shape.label() != shape.label()
                                    {
                                        collider.shape =
                                            collider_shape_preserving_size(collider.shape, shape);
                                        editable_bounds = collider.is_editable_bounds();
                                        if matches!(collider.shape, ColliderShape::Mesh) {
                                            collider.offset = Vec3::ZERO;
                                            mesh_source = Some(self.mesh_collider_source(id));
                                        }
                                        collider_changed = true;
                                    }
                                }
                            });
                    });
                    match &mut collider.shape {
                        ColliderShape::Box { half_extents } => {
                            collider_changed |=
                                vector3_editor(ui, "Half Extents", half_extents, 0.01);
                        }
                        ColliderShape::Sphere { radius } => {
                            inspector_row(ui, "Radius", |ui| {
                                collider_changed |= ui
                                    .add(
                                        egui::DragValue::new(radius)
                                            .speed(0.01)
                                            .range(0.01..=100.0),
                                    )
                                    .changed();
                            });
                        }
                        ColliderShape::Capsule {
                            radius,
                            half_height,
                        } => {
                            inspector_row(ui, "Radius", |ui| {
                                collider_changed |= ui
                                    .add(
                                        egui::DragValue::new(radius)
                                            .speed(0.01)
                                            .range(0.01..=100.0),
                                    )
                                    .changed();
                            });
                            inspector_row(ui, "Half Height", |ui| {
                                collider_changed |= ui
                                    .add(
                                        egui::DragValue::new(half_height)
                                            .speed(0.01)
                                            .range(0.0..=100.0),
                                    )
                                    .changed();
                            });
                        }
                        ColliderShape::Mesh => {
                            let (source, missing) = mesh_source
                                .clone()
                                .unwrap_or_else(|| ("No Mesh Renderer".to_owned(), true));
                            inspector_row(ui, "Source Mesh", |ui| {
                                let mut text = egui::RichText::new(source);
                                if missing {
                                    text = text.color(egui::Color32::from_rgb(235, 176, 68));
                                }
                                ui.label(text);
                            });
                        }
                    }
                    if editable_bounds {
                        collider_changed |=
                            vector3_editor(ui, "Offset", &mut collider.offset, 0.01);
                    }
                    inspector_row(ui, "Is Trigger", |ui| {
                        collider_changed |= ui.checkbox(&mut collider.is_trigger, "").changed();
                    });
                },
            );
            remove_collider |= remove_collider_header;
            if toggle_collider_edit && editable_bounds {
                if self.collider_edit_mode && self.collider_edit_entity == Some(id) {
                    self.exit_collider_edit_mode();
                } else {
                    self.exit_collider_edit_mode();
                    self.collider_edit_mode = true;
                    self.collider_edit_entity = Some(id);
                    self.collider_handle_hover = None;
                    self.active_collider_drag = None;
                    self.logs.info("Collider edit mode on");
                }
            }
            if matches!(collider.shape, ColliderShape::Mesh) {
                self.exit_collider_edit_mode();
            }
            if remove_collider {
                let _ = self.scene.world_mut().remove_one::<Collider>(entity);
                self.exit_collider_edit_mode();
                changed = true;
            } else if collider_changed {
                self.scene.insert_component(id, collider);
                changed = true;
            }
        }

        ui.add_space(6.0);
        let camera_component = self
            .scene
            .world()
            .get::<&CameraComponent>(entity)
            .ok()
            .map(|value| *value);
        if let Some(mut camera_component) = camera_component {
            let mut camera_changed = false;
            let mut remove_camera = false;
            let (_, remove_camera_header) =
                component_card(ui, ("camera", id.0), "Camera", true, false, true, |ui| {
                    camera_changed |= projection_editor(ui, &mut camera_component.projection);
                    inspector_row(ui, "Main Camera", |ui| {
                        camera_changed |= ui.checkbox(&mut camera_component.is_main, "").changed();
                    });
                });
            remove_camera |= remove_camera_header;
            if remove_camera {
                let _ = self.scene.world_mut().remove_one::<CameraComponent>(entity);
                changed = true;
            } else if camera_changed {
                self.scene.insert_component(id, camera_component);
                if camera_component.is_main {
                    let _ = self.scene.set_main_camera(id);
                }
                changed = true;
            }
        }

        let character = self
            .scene
            .world()
            .get::<&CharacterComponent>(entity)
            .ok()
            .map(|value| (*value).clone());
        if let Some(mut character) = character {
            changed |= self.character_component_ui(ui, id, &mut character);
            if changed {
                self.scene.insert_component(id, character);
            }
        }

        let animator = self
            .scene
            .world()
            .get::<&AnimatorComponent>(entity)
            .ok()
            .map(|value| (*value).clone());
        if let Some(mut animator) = animator {
            let (animator_changed, remove_animator) =
                self.animator_component_ui(ui, id, &mut animator);
            if remove_animator {
                let _ = self
                    .scene
                    .world_mut()
                    .remove_one::<AnimatorComponent>(entity);
                changed = true;
            } else if animator_changed {
                self.scene.insert_component(id, animator);
                changed = true;
            }
        }

        ui.add_space(6.0);
        let mut scripts = self.scene.scripts_of(id);
        if !scripts.is_empty() {
            let mut scripts_changed = false;
            let mut remove_script: Option<usize> = None;
            let mut reload_requested = false;
            let mut open_script_path: Option<String> = None;
            let script_files = discover_lua_scripts();
            let script_total = scripts.len();

            for (index, script) in scripts.iter_mut().enumerate() {
                let mut script_changed = false;
                let old_path = script.script_path.clone();
                let mut files = script_files.clone();
                if !script.script_path.trim().is_empty()
                    && !files.iter().any(|path| path == &script.script_path)
                {
                    files.push(script.script_path.clone());
                    files.sort();
                }
                let public_variables = self.script_public_variables_cached(&script.script_path);
                let title = if script_total > 1 {
                    format!("Lua Script {}", index + 1)
                } else {
                    "Lua Script".to_owned()
                };
                let (_, remove_header) = component_card(
                    ui,
                    ("lua-script", id.0, index),
                    &title,
                    true,
                    false,
                    true,
                    |ui| {
                        let mut chosen = script.script_path.clone();
                        let selected_name = if script.script_path.trim().is_empty() {
                            "Select .lua file"
                        } else {
                            Path::new(&script.script_path)
                                .file_name()
                                .and_then(|name| name.to_str())
                                .unwrap_or(script.script_path.as_str())
                        };
                        let script_row = ui
                            .horizontal(|ui| {
                                inspector_row(ui, "Script", |ui| {
                                    egui::ComboBox::from_id_salt(format!(
                                        "lua-script-picker-{index}"
                                    ))
                                    .selected_text(selected_name)
                                    .width(ui.available_width().min(260.0))
                                    .show_ui(ui, |ui| {
                                        for path in &files {
                                            ui.selectable_value(&mut chosen, path.clone(), path);
                                        }
                                    });
                                });
                            })
                            .response;
                        self.script_drop_targets.push((script_row.rect, index));
                        if chosen != script.script_path {
                            script.script_path = chosen;
                            script.variables.clear();
                            script_changed = true;
                        }
                        if !script.script_path.trim().is_empty() {
                            ui.horizontal(|ui| {
                                script_changed |=
                                    ui.checkbox(&mut script.enabled, "Enabled").changed();
                                if ui.button("Edit in Script IDE").clicked() {
                                    open_script_path = Some(script.script_path.clone());
                                }
                                if ui
                                    .add_enabled(
                                        self.script_runtime.is_some(),
                                        egui::Button::new("Reload"),
                                    )
                                    .clicked()
                                {
                                    reload_requested = true;
                                }
                            });
                            if !public_variables.is_empty() {
                                ui.add_space(4.0);
                                ui.label(egui::RichText::new("Public Variables").strong());
                                for variable in &public_variables {
                                    script_changed |=
                                        self.public_variable_ui(ui, id, index, script, variable);
                                }
                            }
                        }
                    },
                );
                if remove_header {
                    remove_script = Some(index);
                }

                if script.script_path != old_path {
                    script.variables.clear();
                }
                scripts_changed |= script_changed;
            }

            if let Some(index) = remove_script {
                scripts.remove(index);
                scripts_changed = true;
            }
            if scripts_changed {
                self.scene.set_entity_scripts(id, scripts.clone());
                changed = true;
            }
            if let Some(path) = open_script_path {
                self.open_script_in_ide(&path);
            }
            if reload_requested {
                self.reload_script(id);
            }
        }

        ui.add_space(12.0);
        let has_camera = camera_component.is_some();
        let has_body = rigid_body.is_some();
        let has_collider = collider.is_some();
        let has_particles = self.scene.world().get::<&ParticleEmitter>(entity).is_ok();
        let has_terrain = self.scene.world().get::<&TerrainComponent>(entity).is_ok();
        let has_water = self.scene.world().get::<&WaterComponent>(entity).is_ok();
        let has_light = self.scene.world().get::<&LightComponent>(entity).is_ok();
        let has_character = self
            .scene
            .world()
            .get::<&CharacterComponent>(entity)
            .is_ok();
        let has_animator = self.scene.world().get::<&AnimatorComponent>(entity).is_ok();
        let mut add_mesh = false;
        let mut add_terrain = false;
        let mut add_camera = false;
        let mut add_script = false;
        let mut add_body = false;
        let mut add_collider = false;
        let mut add_mesh_collider = false;
        let mut add_particles = false;
        let mut add_water = false;
        let mut add_light = false;
        let mut add_animator = false;
        let has_canvas = self.scene.world().get::<&UiCanvas>(entity).is_ok();
        let has_rect = self.scene.world().get::<&RectTransform>(entity).is_ok();
        let has_ui_image = self.scene.world().get::<&UiImage>(entity).is_ok();
        let has_ui_text = self.scene.world().get::<&UiText>(entity).is_ok();
        let has_ui_button = self.scene.world().get::<&UiButton>(entity).is_ok();
        let has_ui_slider = self.scene.world().get::<&UiSlider>(entity).is_ok();
        let has_ui_toggle = self.scene.world().get::<&UiToggle>(entity).is_ok();
        let has_ui_layout = self.scene.world().get::<&UiLayoutGroup>(entity).is_ok();
        let has_ui_layout_element = self.scene.world().get::<&UiLayoutElement>(entity).is_ok();
        let mut add_canvas = false;
        let mut add_rect = false;
        let mut add_ui_image = false;
        let mut add_ui_text = false;
        let mut add_ui_button = false;
        let mut add_ui_slider = false;
        let mut add_ui_toggle = false;
        let mut add_ui_layout = false;
        let mut add_ui_layout_element = false;
        ui.menu_button("+ Add Component", |ui| {
            let search_id = ui.make_persistent_id("add-component-search");
            let mut search =
                ui.data_mut(|data| data.get_temp::<String>(search_id).unwrap_or_default());
            ui.add(
                egui::TextEdit::singleline(&mut search)
                    .hint_text("Search components...")
                    .desired_width(190.0),
            );
            ui.separator();
            let query = search.trim().to_lowercase();
            let matches = |name: &str| query.is_empty() || name.to_lowercase().contains(&query);
            let mut picked = false;
            let mut matches_any = false;
            if !has_mesh && matches("Mesh Renderer") {
                matches_any = true;
                if ui.button("Mesh Renderer").clicked() {
                    add_mesh = true;
                    picked = true;
                    ui.close();
                }
            }
            if !has_camera && matches("Camera") {
                matches_any = true;
                if ui.button("Camera").clicked() {
                    add_camera = true;
                    picked = true;
                    ui.close();
                }
            }
            if matches("Lua Script") {
                matches_any = true;
                if ui.button("Lua Script").clicked() {
                    add_script = true;
                    picked = true;
                    ui.close();
                }
            }
            if !has_body && matches("Rigid Body") {
                matches_any = true;
                if ui.button("Rigid Body").clicked() {
                    add_body = true;
                    picked = true;
                    ui.close();
                }
            }
            if !has_collider && matches("Collider") {
                matches_any = true;
                if ui.button("Collider").clicked() {
                    add_collider = true;
                    picked = true;
                    ui.close();
                }
            }
            if !has_collider && matches("Mesh Collider") {
                matches_any = true;
                if ui.button("Mesh Collider").clicked() {
                    add_mesh_collider = true;
                    picked = true;
                    ui.close();
                }
            }
            if !has_particles && matches("Particle Emitter") {
                matches_any = true;
                if ui.button("Particle Emitter").clicked() {
                    add_particles = true;
                    picked = true;
                    ui.close();
                }
            }
            if !has_terrain && matches("3D Sculpt Terrain") {
                matches_any = true;
                if ui.button("3D Sculpt Terrain").clicked() {
                    add_terrain = true;
                    picked = true;
                    ui.close();
                }
            }
            if !has_water && matches("Water") {
                matches_any = true;
                if ui.button("Water").clicked() {
                    add_water = true;
                    picked = true;
                    ui.close();
                }
            }
            if !has_light && matches("Light") {
                matches_any = true;
                if ui.button("Light").clicked() {
                    add_light = true;
                    picked = true;
                    ui.close();
                }
            }
            if has_character && !has_animator && matches("Animator") {
                matches_any = true;
                if ui.button("Animator").clicked() {
                    add_animator = true;
                    picked = true;
                    ui.close();
                }
            }
            if !has_canvas && matches("Canvas") {
                matches_any = true;
                if ui.button("Canvas").clicked() {
                    add_canvas = true;
                    picked = true;
                    ui.close();
                }
            }
            if !has_rect && matches("Rect Transform") {
                matches_any = true;
                if ui.button("Rect Transform").clicked() {
                    add_rect = true;
                    picked = true;
                    ui.close();
                }
            }
            if !has_ui_image && matches("UI Image") {
                matches_any = true;
                if ui.button("UI Image").clicked() {
                    add_ui_image = true;
                    picked = true;
                    ui.close();
                }
            }
            if !has_ui_text && matches("UI Text") {
                matches_any = true;
                if ui.button("UI Text").clicked() {
                    add_ui_text = true;
                    picked = true;
                    ui.close();
                }
            }
            if !has_ui_button && matches("UI Button") {
                matches_any = true;
                if ui.button("UI Button").clicked() {
                    add_ui_button = true;
                    picked = true;
                    ui.close();
                }
            }
            if !has_ui_slider && matches("UI Slider") {
                matches_any = true;
                if ui.button("UI Slider").clicked() {
                    add_ui_slider = true;
                    picked = true;
                    ui.close();
                }
            }
            if !has_ui_toggle && matches("UI Checkbox") {
                matches_any = true;
                if ui.button("UI Checkbox (Toggle)").clicked() {
                    add_ui_toggle = true;
                    picked = true;
                    ui.close();
                }
            }
            if !has_ui_layout && matches("Layout Group") {
                matches_any = true;
                if ui.button("Layout Group").clicked() {
                    add_ui_layout = true;
                    picked = true;
                    ui.close();
                }
            }
            if !has_ui_layout_element && matches("Layout Element") {
                matches_any = true;
                if ui.button("Layout Element").clicked() {
                    add_ui_layout_element = true;
                    picked = true;
                    ui.close();
                }
            }
            if !matches_any {
                if query.is_empty() {
                    ui.weak("All available components are present.");
                } else {
                    ui.weak("No matching components.");
                }
            }
            if picked {
                search.clear();
            }
            ui.data_mut(|data| data.insert_temp(search_id, search));
        });

        if add_mesh {
            self.scene.insert_component(id, MeshRenderer::default());
            changed = true;
        }
        if add_camera {
            let mut camera = CameraComponent::default();
            camera.is_main = self.scene.main_camera_id().is_none();
            self.scene.insert_component(id, camera);
            if camera.is_main {
                let _ = self.scene.set_main_camera(id);
            }
            changed = true;
        }
        if add_script {
            let mut scripts = self.scene.scripts_of(id);
            scripts.push(LuaScript {
                script_path: String::new(),
                enabled: true,
                ..Default::default()
            });
            self.scene.set_entity_scripts(id, scripts);
            changed = true;
        }
        if add_body {
            self.scene.insert_component(id, RigidBody::dynamic());
            changed = true;
        }
        if add_collider {
            self.scene.insert_component(id, Collider::default());
            changed = true;
        }
        if add_mesh_collider {
            self.scene.insert_component(id, Collider::mesh_collider());
            changed = true;
        }
        if add_particles {
            self.scene.insert_component(id, ParticleEmitter::default());
            self.scene.restart_particles(id);
            changed = true;
        }
        if add_terrain {
            self.scene.insert_component(
                id,
                TerrainComponent::new_flat(
                    nuts_core::DEFAULT_TERRAIN_SIZE,
                    nuts_core::DEFAULT_TERRAIN_SIZE,
                    nuts_core::DEFAULT_TERRAIN_SUBDIVISIONS,
                    nuts_core::DEFAULT_TERRAIN_SUBDIVISIONS,
                ),
            );
            self.terrain_sculpt_active = true;
            changed = true;
        }
        if add_water {
            self.scene.insert_component(id, WaterComponent::default());
            changed = true;
        }
        if add_light {
            self.scene
                .insert_component(id, LightComponent::directional());
            changed = true;
        }
        if add_animator {
            let mut animator = AnimatorComponent::default();
            if let Some(entry) = self.asset_catalog.all_animators().first() {
                animator.controller_path = entry.relative_path.clone();
            }
            self.scene.insert_component(id, animator);
            changed = true;
        }
        if add_canvas {
            self.scene.insert_component(id, UiCanvas::default());
            if !has_rect {
                self.scene.insert_component(id, RectTransform::default());
            }
            changed = true;
        }
        if add_rect {
            self.scene.insert_component(id, RectTransform::default());
            changed = true;
        }
        if add_ui_image {
            self.scene.insert_component(id, UiImage::default());
            changed = true;
        }
        if add_ui_text {
            self.scene.insert_component(id, UiText::default());
            changed = true;
        }
        if add_ui_button {
            self.scene.insert_component(id, UiButton::default());
            changed = true;
        }
        if add_ui_slider {
            self.scene.insert_component(id, UiSlider::default());
            changed = true;
        }
        if add_ui_toggle {
            self.scene.insert_component(id, UiToggle::default());
            changed = true;
        }
        if add_ui_layout {
            self.scene.insert_component(id, UiLayoutGroup::default());
            changed = true;
        }
        if add_ui_layout_element {
            self.scene.insert_component(id, UiLayoutElement::default());
            changed = true;
        }

        if changed {
            self.mark_dirty();
        }
        if delete_requested {
            self.delete_selected();
        }
    }

    /// Unity-style modular editor for `ParticleEmitter` components.
    #[allow(clippy::too_many_lines)]
    fn ui_inspector(&mut self, ui: &mut egui::Ui, id: EntityId) {
        let Some(entity) = self.scene.find_by_id(id) else {
            return;
        };
        let mut changed = false;

        let water = self
            .scene
            .world()
            .get::<&WaterComponent>(entity)
            .ok()
            .map(|water| *water);
        if let Some(mut water) = water {
            let mut water_changed = false;
            let (reset, remove_header) =
                component_card(ui, ("water", id.0), "Water", true, true, true, |ui| {
                    inspector_row(ui, "Enabled", |ui| {
                        water_changed |= ui.checkbox(&mut water.enabled, "").changed();
                    });
                    inspector_row(ui, "Size", |ui| {
                        water_changed |= ui
                            .add(
                                egui::DragValue::new(&mut water.size[0])
                                    .speed(0.25)
                                    .range(0.5..=2_000.0)
                                    .prefix("X "),
                            )
                            .changed();
                        water_changed |= ui
                            .add(
                                egui::DragValue::new(&mut water.size[1])
                                    .speed(0.25)
                                    .range(0.5..=2_000.0)
                                    .prefix("Z "),
                            )
                            .changed();
                    });
                    inspector_row(ui, "Subdivisions", |ui| {
                        water_changed |= ui
                            .add(
                                egui::Slider::new(&mut water.subdivisions, 2..=128)
                                    .integer()
                                    .text(""),
                            )
                            .changed();
                    });
                    inspector_row(ui, "Wave Amplitude", |ui| {
                        water_changed |= ui
                            .add(egui::Slider::new(&mut water.wave_amplitude, 0.0..=2.0).text(""))
                            .changed();
                    });
                    inspector_row(ui, "Wave Frequency", |ui| {
                        water_changed |= ui
                            .add(egui::Slider::new(&mut water.wave_frequency, 0.0..=4.0).text(""))
                            .changed();
                    });
                    inspector_row(ui, "Wave Speed", |ui| {
                        water_changed |= ui
                            .add(egui::Slider::new(&mut water.wave_speed, 0.0..=8.0).text(""))
                            .changed();
                    });
                    inspector_row(ui, "Ripple Strength", |ui| {
                        water_changed |= ui
                            .add(egui::Slider::new(&mut water.ripple_strength, 0.0..=2.0).text(""))
                            .changed();
                    });
                    inspector_row(ui, "Shallow Color", |ui| {
                        water_changed |=
                            ui.color_edit_button_rgb(&mut water.shallow_color).changed();
                    });
                    inspector_row(ui, "Deep Color", |ui| {
                        water_changed |= ui.color_edit_button_rgb(&mut water.deep_color).changed();
                    });
                    inspector_row(ui, "Foam Color", |ui| {
                        water_changed |= ui.color_edit_button_rgb(&mut water.foam_color).changed();
                    });
                    inspector_row(ui, "Depth Absorption", |ui| {
                        water_changed |= ui
                            .add(egui::Slider::new(&mut water.depth_absorption, 0.0..=4.0).text(""))
                            .changed();
                    });
                    inspector_row(ui, "Foam Depth", |ui| {
                        water_changed |= ui
                            .add(egui::Slider::new(&mut water.foam_depth, 0.0..=4.0).text(""))
                            .changed();
                    });
                    inspector_row(ui, "Refraction", |ui| {
                        water_changed |= ui
                            .add(
                                egui::Slider::new(&mut water.refraction_strength, 0.0..=0.5)
                                    .text(""),
                            )
                            .changed();
                    });
                    inspector_row(ui, "Reflection", |ui| {
                        water_changed |= ui
                            .add(
                                egui::Slider::new(&mut water.reflection_strength, 0.0..=2.0)
                                    .text(""),
                            )
                            .changed();
                    });
                    inspector_row(ui, "Smoothness", |ui| {
                        water_changed |= ui
                            .add(egui::Slider::new(&mut water.smoothness, 0.0..=1.0).text(""))
                            .changed();
                    });
                });
            if reset {
                water = WaterComponent::default();
                water_changed = true;
            }
            if remove_header {
                let _ = self.scene.world_mut().remove_one::<WaterComponent>(entity);
                self.mark_dirty();
                return;
            }
            if water_changed {
                water.ensure_valid();
                self.scene.insert_component(id, water);
                self.mark_dirty();
            }
        }

        let canvas = self
            .scene
            .world()
            .get::<&UiCanvas>(entity)
            .ok()
            .map(|value| (*value).clone());
        if let Some(mut canvas) = canvas {
            let previous_render_mode = canvas.render_mode;
            component_card(ui, ("canvas", id.0), "Canvas", true, false, false, |ui| {
                changed |= combo_canvas_render_mode(ui, &mut canvas.render_mode);
                changed |= ui
                    .add(egui::DragValue::new(&mut canvas.sorting_order).speed(1.0))
                    .changed();
                changed |= ui
                    .checkbox(&mut canvas.pixel_perfect, "Pixel Perfect")
                    .changed();
                changed |= combo_canvas_scale_mode(ui, &mut canvas.scale_mode);
                changed |= vec2_field(
                    ui,
                    "Reference Resolution",
                    &mut canvas.reference_resolution,
                    1.0,
                );
                inspector_row(ui, "Match Width/Height", |ui| {
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut canvas.match_width_or_height, 0.0..=1.0)
                                .text(""),
                        )
                        .changed();
                });
                inspector_row(ui, "Scale Factor", |ui| {
                    changed |= ui
                        .add(egui::DragValue::new(&mut canvas.scale_factor).speed(0.05))
                        .changed();
                });
                inspector_row(ui, "Enabled", |ui| {
                    changed |= ui.checkbox(&mut canvas.enabled, "").changed();
                });
            });
            if changed {
                if canvas.render_mode == CanvasRenderMode::WorldSpace
                    && previous_render_mode != CanvasRenderMode::WorldSpace
                {
                    if let Some(mut transform) = self
                        .scene
                        .world()
                        .get::<&Transform>(entity)
                        .ok()
                        .map(|value| *value)
                    {
                        if (transform.scale - Vec3::ONE).length_squared() < 1.0e-6 {
                            transform.scale = Vec3::splat(0.01);
                            transform.position = Vec3::new(0.0, 2.0, 0.0);
                            self.scene.insert_component(id, transform);
                            self.scene.update_world_transforms();
                        }
                    }
                }
                self.scene.insert_component(id, canvas);
            }
        }

        let rect_transform = self
            .scene
            .world()
            .get::<&RectTransform>(entity)
            .ok()
            .map(|value| (*value).clone());
        if let Some(mut rect) = rect_transform {
            let mut rect_changed = false;
            component_card(
                ui,
                ("rect-transform", id.0),
                "Rect Transform",
                true,
                false,
                false,
                |ui| {
                    rect_changed |= anchor_preset_grid(ui, &mut rect);
                    rect_changed |=
                        vec2_field(ui, "Anchored Position", &mut rect.anchored_position, 0.5);
                    rect_changed |= vec2_field(ui, "Size Delta", &mut rect.size_delta, 0.5);
                    rect_changed |= vec2_field(ui, "Anchor Min", &mut rect.anchor_min, 0.01);
                    rect_changed |= vec2_field(ui, "Anchor Max", &mut rect.anchor_max, 0.01);
                    rect_changed |= vec2_field(ui, "Pivot", &mut rect.pivot, 0.01);
                    rect_changed |= ui
                        .add(egui::DragValue::new(&mut rect.rotation_deg).speed(0.5))
                        .changed();
                    rect_changed |= vec2_field(ui, "Scale", &mut rect.scale, 0.01);
                    rect_changed |= ui.checkbox(&mut rect.visible, "Visible").changed();
                },
            );
            if rect_changed {
                self.scene.insert_component(id, rect);
                changed = true;
            }
        }

        let ui_image = self
            .scene
            .world()
            .get::<&UiImage>(entity)
            .ok()
            .map(|value| (*value).clone());
        if let Some(mut image) = ui_image {
            let mut image_changed = false;
            component_card(
                ui,
                ("ui-image", id.0),
                "UI Image",
                true,
                false,
                false,
                |ui| {
                    ui.horizontal(|ui| {
                        ui.label("Source Texture");
                        egui::ComboBox::from_id_salt("ui-image-texture")
                            .selected_text(
                                image
                                    .texture_path
                                    .as_deref()
                                    .and_then(|path| Path::new(path).file_name())
                                    .and_then(|name| name.to_str())
                                    .unwrap_or("None (White)"),
                            )
                            .show_ui(ui, |ui| {
                                image_changed |= self.searchable_asset_picker(
                                    ui,
                                    "ui-image-texture-picker",
                                    &mut image.texture_path,
                                    "None (White)",
                                    AssetKind::Texture2D,
                                );
                            });
                    });
                    ui.horizontal(|ui| {
                        ui.label("Color");
                        image_changed |= ui
                            .color_edit_button_rgba_unmultiplied(&mut image.color)
                            .changed();
                    });
                    let mut kind = match image.image_type {
                        UiImageType::Simple => 0,
                        UiImageType::Sliced { .. } => 1,
                        UiImageType::Tiled { .. } => 2,
                        UiImageType::Filled { .. } => 3,
                    };
                    egui::ComboBox::from_id_salt("ui-image-type")
                        .selected_text(["Simple", "Sliced", "Tiled", "Filled"][kind])
                        .show_ui(ui, |ui| {
                            if ui.selectable_value(&mut kind, 0, "Simple").changed() {
                                image.image_type = UiImageType::Simple;
                                image_changed = true;
                            }
                            if ui.selectable_value(&mut kind, 1, "Sliced").changed() {
                                image.image_type = UiImageType::Sliced { border: 8.0 };
                                image_changed = true;
                            }
                            if ui.selectable_value(&mut kind, 2, "Tiled").changed() {
                                image.image_type = UiImageType::Tiled {
                                    tiles_per_100px: 1.0,
                                };
                                image_changed = true;
                            }
                            if ui.selectable_value(&mut kind, 3, "Filled").changed() {
                                image.image_type = UiImageType::Filled {
                                    fill_method: UiFillMethod::Horizontal,
                                    fill_amount: 1.0,
                                };
                                image_changed = true;
                            }
                        });
                    match &mut image.image_type {
                        UiImageType::Sliced { border } => {
                            image_changed |= ui
                                .add(
                                    egui::DragValue::new(border)
                                        .speed(0.1)
                                        .range(0.0..=100.0)
                                        .prefix("Border "),
                                )
                                .changed();
                        }
                        UiImageType::Tiled { tiles_per_100px } => {
                            image_changed |= ui
                                .add(
                                    egui::DragValue::new(tiles_per_100px)
                                        .speed(0.05)
                                        .range(0.1..=20.0)
                                        .prefix("Tiles / 100px "),
                                )
                                .changed();
                        }
                        UiImageType::Filled {
                            fill_method,
                            fill_amount,
                        } => {
                            egui::ComboBox::from_id_salt("ui-image-fill-method")
                                .selected_text(format!("{fill_method:?}"))
                                .show_ui(ui, |ui| {
                                    image_changed |= ui
                                        .selectable_value(
                                            fill_method,
                                            UiFillMethod::Horizontal,
                                            "Horizontal",
                                        )
                                        .changed();
                                    image_changed |= ui
                                        .selectable_value(
                                            fill_method,
                                            UiFillMethod::Vertical,
                                            "Vertical",
                                        )
                                        .changed();
                                });
                            inspector_row(ui, "Fill Amount", |ui| {
                                image_changed |= ui
                                    .add(egui::Slider::new(fill_amount, 0.0..=1.0).text(""))
                                    .changed();
                            });
                        }
                        UiImageType::Simple => {}
                    }
                    ui.horizontal(|ui| {
                        ui.label("Border");
                        image_changed |= ui
                            .color_edit_button_rgba_unmultiplied(&mut image.border_color)
                            .changed();
                        image_changed |= ui
                            .add(
                                egui::DragValue::new(&mut image.border_thickness)
                                    .speed(0.1)
                                    .range(0.0..=20.0),
                            )
                            .changed();
                    });
                    image_changed |= ui
                        .checkbox(&mut image.preserve_aspect, "Preserve Aspect")
                        .changed();
                    image_changed |= ui
                        .checkbox(&mut image.raycast_target, "Raycast Target")
                        .changed();
                },
            );
            if image_changed {
                self.scene.insert_component(id, image);
                changed = true;
            }
        }

        let ui_text = self
            .scene
            .world()
            .get::<&UiText>(entity)
            .ok()
            .map(|value| (*value).clone());
        if let Some(mut text) = ui_text {
            let mut text_changed = false;
            component_card(ui, ("ui-text", id.0), "UI Text", true, false, false, |ui| {
                text_changed |= ui
                    .add(egui::TextEdit::multiline(&mut text.text).desired_rows(2))
                    .changed();
                inspector_row(ui, "Font Size", |ui| {
                    text_changed |= ui
                        .add(egui::Slider::new(&mut text.font_size, 8.0..=120.0).text(""))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Color");
                    text_changed |= ui
                        .color_edit_button_rgba_unmultiplied(&mut text.color)
                        .changed();
                });
                text_changed |= alignment_grid(ui, &mut text.alignment);
                text_changed |= ui.checkbox(&mut text.bold, "Bold").changed();
                text_changed |= ui.checkbox(&mut text.wrap, "Word Wrap").changed();
                text_changed |= ui.checkbox(&mut text.drop_shadow, "Drop Shadow").changed();
                text_changed |= ui
                    .checkbox(&mut text.raycast_target, "Raycast Target")
                    .changed();
            });
            if text_changed {
                self.scene.insert_component(id, text);
                changed = true;
            }
        }

        let mut test_click = false;
        let ui_button = self
            .scene
            .world()
            .get::<&UiButton>(entity)
            .ok()
            .map(|value| (*value).clone());
        if let Some(mut button) = ui_button {
            let mut button_changed = false;
            component_card(
                ui,
                ("ui-button", id.0),
                "UI Button",
                true,
                false,
                false,
                |ui| {
                    button_changed |= ui
                        .checkbox(&mut button.interactable, "Interactable")
                        .changed();
                    ui.horizontal(|ui| {
                        ui.label("Normal");
                        button_changed |= ui
                            .color_edit_button_rgba_unmultiplied(&mut button.colors.normal_color)
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label("Highlighted");
                        button_changed |= ui
                            .color_edit_button_rgba_unmultiplied(
                                &mut button.colors.highlighted_color,
                            )
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label("Pressed");
                        button_changed |= ui
                            .color_edit_button_rgba_unmultiplied(&mut button.colors.pressed_color)
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label("Disabled");
                        button_changed |= ui
                            .color_edit_button_rgba_unmultiplied(&mut button.colors.disabled_color)
                            .changed();
                    });
                    button_changed |= ui
                        .add(
                            egui::TextEdit::singleline(&mut button.on_click_action)
                                .hint_text("Action tag"),
                        )
                        .changed();
                    test_click = ui.button("Test Click Event").clicked();
                },
            );
            if button_changed {
                self.scene.insert_component(id, button);
                changed = true;
            }
        }
        if test_click {
            let name = self
                .scene
                .name_of(id)
                .unwrap_or_else(|| format!("Entity {id}"));
            let action = self
                .scene
                .world()
                .get::<&UiButton>(entity)
                .ok()
                .map(|button| button.on_click_action.clone())
                .unwrap_or_default();
            let event = UiEvent::ButtonClicked {
                entity_id: id,
                name,
                action,
            };
            if let Some(runtime) = self.script_runtime.as_mut() {
                let logs = runtime.dispatch_ui_events(&mut self.scene, &self.input, &[event]);
                self.flush_script_logs(logs);
            } else {
                self.logs
                    .info("UI button test event (start Play Mode to call Lua)");
            }
        }

        let ui_slider = self
            .scene
            .world()
            .get::<&UiSlider>(entity)
            .ok()
            .map(|value| (*value).clone());
        if let Some(mut slider) = ui_slider {
            let mut slider_changed = false;
            component_card(
                ui,
                ("ui-slider", id.0),
                "UI Slider",
                true,
                false,
                false,
                |ui| {
                    slider_changed |= ui
                        .checkbox(&mut slider.interactable, "Interactable")
                        .changed();
                    egui::ComboBox::from_id_salt("ui-slider-direction")
                        .selected_text(format!("{:?}", slider.direction))
                        .show_ui(ui, |ui| {
                            for direction in [
                                nuts_core::SliderDirection::LeftToRight,
                                nuts_core::SliderDirection::RightToLeft,
                                nuts_core::SliderDirection::BottomToTop,
                                nuts_core::SliderDirection::TopToBottom,
                            ] {
                                slider_changed |= ui
                                    .selectable_value(
                                        &mut slider.direction,
                                        direction,
                                        format!("{direction:?}"),
                                    )
                                    .changed();
                            }
                        });
                    slider_changed |= ui
                        .add(
                            egui::DragValue::new(&mut slider.min_value)
                                .speed(0.01)
                                .prefix("Min "),
                        )
                        .changed();
                    slider_changed |= ui
                        .add(
                            egui::DragValue::new(&mut slider.max_value)
                                .speed(0.01)
                                .prefix("Max "),
                        )
                        .changed();
                    inspector_row(ui, "Value", |ui| {
                        slider_changed |= ui
                            .add(
                                egui::Slider::new(
                                    &mut slider.value,
                                    slider.min_value..=slider.max_value,
                                )
                                .text(""),
                            )
                            .changed();
                    });
                    slider_changed |= ui
                        .checkbox(&mut slider.whole_numbers, "Whole Numbers")
                        .changed();
                    ui.horizontal(|ui| {
                        ui.label("Track");
                        slider_changed |= ui
                            .color_edit_button_rgba_unmultiplied(&mut slider.background_color)
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label("Fill");
                        slider_changed |= ui
                            .color_edit_button_rgba_unmultiplied(&mut slider.fill_color)
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label("Handle");
                        slider_changed |= ui
                            .color_edit_button_rgba_unmultiplied(&mut slider.handle_color)
                            .changed();
                    });
                },
            );
            if slider_changed {
                self.scene.insert_component(id, slider);
                changed = true;
            }
        }

        let ui_toggle = self
            .scene
            .world()
            .get::<&UiToggle>(entity)
            .ok()
            .map(|value| (*value).clone());
        if let Some(mut toggle) = ui_toggle {
            let mut toggle_changed = false;
            component_card(
                ui,
                ("ui-toggle", id.0),
                "UI Checkbox (Toggle)",
                true,
                false,
                false,
                |ui| {
                    toggle_changed |= ui
                        .checkbox(&mut toggle.interactable, "Interactable")
                        .changed();
                    toggle_changed |= ui.checkbox(&mut toggle.is_on, "Is On (Checked)").changed();
                    toggle_changed |= ui
                        .add(egui::TextEdit::singleline(&mut toggle.label))
                        .changed();
                    inspector_row(ui, "Font Size", |ui| {
                        toggle_changed |= ui
                            .add(egui::Slider::new(&mut toggle.font_size, 8.0..=120.0).text(""))
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label("Box");
                        toggle_changed |= ui
                            .color_edit_button_rgba_unmultiplied(&mut toggle.box_color)
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label("Checkmark");
                        toggle_changed |= ui
                            .color_edit_button_rgba_unmultiplied(&mut toggle.checkmark_color)
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label("Text");
                        toggle_changed |= ui
                            .color_edit_button_rgba_unmultiplied(&mut toggle.text_color)
                            .changed();
                    });
                },
            );
            if toggle_changed {
                self.scene.insert_component(id, toggle);
                changed = true;
            }
        }

        let ui_layout = self
            .scene
            .world()
            .get::<&UiLayoutGroup>(entity)
            .ok()
            .map(|value| (*value).clone());
        if let Some(mut layout) = ui_layout {
            let mut layout_changed = false;
            component_card(
                ui,
                ("layout-group", id.0),
                "Layout Group",
                true,
                false,
                false,
                |ui| {
                    let mut kind = match layout.kind {
                        LayoutGroupKind::Horizontal { .. } => 0,
                        LayoutGroupKind::Vertical { .. } => 1,
                        LayoutGroupKind::Grid { .. } => 2,
                    };
                    egui::ComboBox::from_id_salt("ui-layout-kind")
                        .selected_text(["Horizontal", "Vertical", "Grid"][kind])
                        .show_ui(ui, |ui| {
                            if ui
                                .selectable_value(&mut kind, 0, "Horizontal Layout Group")
                                .clicked()
                            {
                                layout.kind = LayoutGroupKind::Horizontal {
                                    spacing: 8.0,
                                    child_control_width: true,
                                    child_control_height: true,
                                    child_force_expand_width: false,
                                    child_force_expand_height: false,
                                };
                                layout_changed = true;
                            }
                            if ui
                                .selectable_value(&mut kind, 1, "Vertical Layout Group")
                                .clicked()
                            {
                                layout.kind = LayoutGroupKind::Vertical {
                                    spacing: 8.0,
                                    child_control_width: true,
                                    child_control_height: true,
                                    child_force_expand_width: false,
                                    child_force_expand_height: false,
                                };
                                layout_changed = true;
                            }
                            if ui
                                .selectable_value(&mut kind, 2, "Grid Layout Group")
                                .clicked()
                            {
                                layout.kind = LayoutGroupKind::Grid {
                                    cell_size: Vec2::new(120.0, 80.0),
                                    spacing: Vec2::splat(8.0),
                                    constraint: GridConstraint::Flexible,
                                    start_axis: GridAxis::Horizontal,
                                };
                                layout_changed = true;
                            }
                        });
                    ui.horizontal(|ui| {
                        ui.label("Padding");
                        layout_changed |= ui
                            .add(egui::DragValue::new(&mut layout.padding.left).prefix("L "))
                            .changed();
                        layout_changed |= ui
                            .add(egui::DragValue::new(&mut layout.padding.right).prefix("R "))
                            .changed();
                        layout_changed |= ui
                            .add(egui::DragValue::new(&mut layout.padding.top).prefix("T "))
                            .changed();
                        layout_changed |= ui
                            .add(egui::DragValue::new(&mut layout.padding.bottom).prefix("B "))
                            .changed();
                    });
                    layout_changed |= alignment_grid(ui, &mut layout.child_alignment);
                    match &mut layout.kind {
                        LayoutGroupKind::Horizontal {
                            spacing,
                            child_control_width,
                            child_control_height,
                            child_force_expand_width,
                            child_force_expand_height,
                        }
                        | LayoutGroupKind::Vertical {
                            spacing,
                            child_control_width,
                            child_control_height,
                            child_force_expand_width,
                            child_force_expand_height,
                        } => {
                            layout_changed |= ui
                                .add(egui::DragValue::new(spacing).prefix("Spacing "))
                                .changed();
                            layout_changed |= ui
                                .checkbox(child_control_width, "Child Control Width")
                                .changed();
                            layout_changed |= ui
                                .checkbox(child_control_height, "Child Control Height")
                                .changed();
                            layout_changed |= ui
                                .checkbox(child_force_expand_width, "Child Force Expand Width")
                                .changed();
                            layout_changed |= ui
                                .checkbox(child_force_expand_height, "Child Force Expand Height")
                                .changed();
                        }
                        LayoutGroupKind::Grid {
                            cell_size,
                            spacing,
                            constraint,
                            start_axis,
                        } => {
                            layout_changed |= vec2_field(ui, "Cell Size", cell_size, 0.5);
                            layout_changed |= vec2_field(ui, "Spacing", spacing, 0.5);
                            egui::ComboBox::from_id_salt("ui-grid-axis")
                                .selected_text(format!("{start_axis:?}"))
                                .show_ui(ui, |ui| {
                                    layout_changed |= ui
                                        .selectable_value(
                                            start_axis,
                                            GridAxis::Horizontal,
                                            "Horizontal",
                                        )
                                        .changed();
                                    layout_changed |= ui
                                        .selectable_value(
                                            start_axis,
                                            GridAxis::Vertical,
                                            "Vertical",
                                        )
                                        .changed();
                                });
                            let mut constraint_kind = match constraint {
                                GridConstraint::Flexible => 0,
                                GridConstraint::FixedColumnCount(_) => 1,
                                GridConstraint::FixedRowCount(_) => 2,
                            };
                            egui::ComboBox::from_id_salt("ui-grid-constraint")
                                .selected_text(match constraint_kind {
                                    0 => "Flexible",
                                    1 => "Fixed Column Count",
                                    _ => "Fixed Row Count",
                                })
                                .show_ui(ui, |ui| {
                                    if ui
                                        .selectable_value(&mut constraint_kind, 0, "Flexible")
                                        .clicked()
                                    {
                                        *constraint = GridConstraint::Flexible;
                                        layout_changed = true;
                                    }
                                    if ui
                                        .selectable_value(
                                            &mut constraint_kind,
                                            1,
                                            "Fixed Column Count",
                                        )
                                        .clicked()
                                    {
                                        *constraint = GridConstraint::FixedColumnCount(2);
                                        layout_changed = true;
                                    }
                                    if ui
                                        .selectable_value(
                                            &mut constraint_kind,
                                            2,
                                            "Fixed Row Count",
                                        )
                                        .clicked()
                                    {
                                        *constraint = GridConstraint::FixedRowCount(2);
                                        layout_changed = true;
                                    }
                                });
                            match constraint {
                                GridConstraint::FixedColumnCount(count) => {
                                    layout_changed |= ui
                                        .add(
                                            egui::DragValue::new(count)
                                                .range(1..=32)
                                                .prefix("Columns "),
                                        )
                                        .changed();
                                }
                                GridConstraint::FixedRowCount(count) => {
                                    layout_changed |= ui
                                        .add(
                                            egui::DragValue::new(count)
                                                .range(1..=32)
                                                .prefix("Rows "),
                                        )
                                        .changed();
                                }
                                GridConstraint::Flexible => {}
                            }
                        }
                    }
                    layout_changed |= ui.checkbox(&mut layout.enabled, "Enabled").changed();
                },
            );
            if layout_changed {
                self.scene.insert_component(id, layout);
                changed = true;
            }
        }

        let ui_layout_element = self
            .scene
            .world()
            .get::<&UiLayoutElement>(entity)
            .ok()
            .map(|value| (*value).clone());
        if let Some(mut element) = ui_layout_element {
            let mut element_changed = false;
            component_card(
                ui,
                ("layout-element", id.0),
                "Layout Element",
                true,
                false,
                false,
                |ui| {
                    element_changed |= ui
                        .checkbox(&mut element.ignore_layout, "Ignore Layout")
                        .changed();
                    element_changed |= ui
                        .add(egui::DragValue::new(&mut element.min_width).prefix("Min Width "))
                        .changed();
                    element_changed |= ui
                        .add(egui::DragValue::new(&mut element.min_height).prefix("Min Height "))
                        .changed();
                    element_changed |= ui
                        .add(
                            egui::DragValue::new(&mut element.preferred_width)
                                .prefix("Preferred Width "),
                        )
                        .changed();
                    element_changed |= ui
                        .add(
                            egui::DragValue::new(&mut element.preferred_height)
                                .prefix("Preferred Height "),
                        )
                        .changed();
                    element_changed |= ui
                        .add(
                            egui::DragValue::new(&mut element.flexible_width)
                                .prefix("Flexible Width "),
                        )
                        .changed();
                    element_changed |= ui
                        .add(
                            egui::DragValue::new(&mut element.flexible_height)
                                .prefix("Flexible Height "),
                        )
                        .changed();
                },
            );
            if element_changed {
                self.scene.insert_component(id, element);
                changed = true;
            }
        }

        if changed {
            self.mark_dirty();
        }
    }

    fn particle_emitter_inspector(&mut self, ui: &mut egui::Ui, id: EntityId) {
        let Some(entity) = self.scene.find_by_id(id) else {
            return;
        };
        let Some(mut emitter) = self
            .scene
            .world()
            .get::<&ParticleEmitter>(entity)
            .ok()
            .map(|value| (*value).clone())
        else {
            return;
        };

        let entity_name = self
            .scene
            .name_of(id)
            .unwrap_or_else(|| "Particle Effect".to_owned());
        let textures: Vec<String> = self
            .asset_catalog
            .all_textures_2d()
            .iter()
            .map(|entry| entry.relative_path.clone())
            .collect();
        let meshes: Vec<String> = self
            .asset_catalog
            .all_models_3d()
            .iter()
            .map(|entry| entry.relative_path.clone())
            .collect();
        let texture_preview = emitter
            .config
            .renderer
            .texture_path
            .as_deref()
            .and_then(|path| {
                let entry = self.asset_catalog.find(path)?.clone();
                let ctx = ui.ctx().clone();
                self.asset_thumbnails
                    .thumbnail(&ctx, &entry)
                    .map(|texture| texture.id())
            });

        let active = self.scene.active_particle_count(id);
        let playback = self.scene.particle_playback_time(id);
        let mut changed = false;
        let mut remove = false;
        let mut restart = false;
        let mut stop_clear = false;
        let mut emit_burst = false;
        let mut save_open = self.particle_save_open;
        let mut save_name = self.particle_save_name.clone();
        let save_folder = self.assets_folder.clone();
        let mut save_requested = false;

        let (_, remove_header) = component_card(
            ui,
            ("particle-emitter", id.0),
            "Particle Emitter",
            true,
            false,
            true,
            |ui| {
                ui.horizontal(|ui| {
                    let current = emitter
                        .asset_path
                        .as_deref()
                        .and_then(|path| Path::new(path).file_name())
                        .and_then(|name| name.to_str())
                        .unwrap_or("Custom configuration");
                    ui.label(egui::RichText::new(current).weak().small());
                });

                ui.horizontal(|ui| {
                    let play_label = if emitter.playing { "Pause" } else { "Play" };
                    if ui.button(play_label).clicked() {
                        emitter.playing = !emitter.playing;
                        changed = true;
                    }
                    if ui.button("Restart").clicked() {
                        emitter.playing = true;
                        changed = true;
                        restart = true;
                    }
                    if ui.button("Stop (Clear)").clicked() {
                        emitter.playing = false;
                        changed = true;
                        stop_clear = true;
                    }
                    if ui.button("Emit +25").clicked() {
                        emit_burst = true;
                    }
                });
                ui.label(format!(
                    "Active Particles: {active} / {}",
                    emitter.config.main.max_particles
                ));
                ui.label(format!("Playback Time: {playback:.2}s"));

                ui.horizontal(|ui| {
                    if ui.button("Save as .nutfx Asset...").clicked() {
                        save_open = !save_open;
                        save_name = entity_name.clone();
                    }
                });
                if save_open {
                    ui.horizontal(|ui| {
                        ui.label("Name");
                        ui.add(egui::TextEdit::singleline(&mut save_name).desired_width(170.0));
                    });
                    ui.horizontal(|ui| {
                        if ui.button("Save .nutfx").clicked() {
                            save_requested = true;
                        }
                        if ui.button("Cancel").clicked() {
                            save_open = false;
                        }
                    });
                    ui.label(
                        egui::RichText::new(format!("Saves into {save_folder}"))
                            .weak()
                            .small(),
                    );
                }

                ui.separator();
                let config = &mut emitter.config;

                egui::CollapsingHeader::new("Main Module")
                    .default_open(true)
                    .show(ui, |ui| {
                        egui::Grid::new("particle-main-grid")
                            .num_columns(2)
                            .spacing([10.0, 4.0])
                            .show(ui, |ui| {
                                ui.label("Duration");
                                changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut config.main.duration)
                                            .speed(0.05)
                                            .range(0.05..=120.0),
                                    )
                                    .changed();
                                ui.end_row();

                                ui.label("Start Delay");
                                changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut config.main.start_delay)
                                            .speed(0.05)
                                            .range(0.0..=60.0),
                                    )
                                    .changed();
                                ui.end_row();

                                ui.label("Max Particles");
                                let mut max_particles = config.main.max_particles as i32;
                                if ui
                                    .add(
                                        egui::DragValue::new(&mut max_particles)
                                            .speed(5.0)
                                            .range(1..=20000),
                                    )
                                    .changed()
                                {
                                    config.main.max_particles = max_particles as usize;
                                    changed = true;
                                }
                                ui.end_row();

                                ui.label("Simulation Speed");
                                changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut config.main.simulation_speed)
                                            .speed(0.02)
                                            .range(0.0..=8.0),
                                    )
                                    .changed();
                                ui.end_row();

                                ui.label("Gravity Modifier");
                                changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut config.main.gravity_modifier)
                                            .speed(0.01)
                                            .range(-10.0..=10.0),
                                    )
                                    .changed();
                                ui.end_row();
                            });

                        changed |= ui.checkbox(&mut config.main.looping, "Looping").changed();
                        changed |= ui.checkbox(&mut config.main.prewarm, "Prewarm").changed();
                        changed |= ui
                            .checkbox(&mut config.main.play_on_awake, "Play on Awake")
                            .changed();

                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Simulation Space").weak());
                            for space in SimulationSpace::ALL {
                                changed |= ui
                                    .selectable_value(
                                        &mut config.main.simulation_space,
                                        space,
                                        space.label(),
                                    )
                                    .changed();
                            }
                        });

                        changed |= range_value_editor(
                            ui,
                            "Start Lifetime",
                            &mut config.main.start_lifetime,
                            0.02,
                            0.01..=120.0,
                        );
                        changed |= range_value_editor(
                            ui,
                            "Start Speed",
                            &mut config.main.start_speed,
                            0.02,
                            -100.0..=100.0,
                        );
                        changed |= range_value_editor(
                            ui,
                            "Start Size",
                            &mut config.main.start_size,
                            0.005,
                            0.0..=20.0,
                        );
                        changed |= range_value_editor(
                            ui,
                            "Start Rotation",
                            &mut config.main.start_rotation_deg,
                            1.0,
                            -360.0..=360.0,
                        );
                        changed |= range_value_editor(
                            ui,
                            "Angular Velocity",
                            &mut config.main.angular_velocity_deg,
                            1.0,
                            -1440.0..=1440.0,
                        );

                        ui.horizontal(|ui| {
                            ui.label("Start Color");
                            changed |= ui
                                .color_edit_button_rgba_unmultiplied(&mut config.main.start_color_a)
                                .changed();
                            changed |= ui
                                .checkbox(&mut config.main.randomize_start_color, "Randomize")
                                .changed();
                        });
                        if config.main.randomize_start_color {
                            ui.horizontal(|ui| {
                                ui.label("Start Color B");
                                changed |= ui
                                    .color_edit_button_rgba_unmultiplied(
                                        &mut config.main.start_color_b,
                                    )
                                    .changed();
                            });
                        } else {
                            ui.label(
                                egui::RichText::new(
                                    "Fixed color mode: every particle uses the Start Color.",
                                )
                                .weak()
                                .small(),
                            );
                        }
                    });

                egui::CollapsingHeader::new("Emission")
                    .default_open(true)
                    .show(ui, |ui| {
                        changed |= ui
                            .checkbox(&mut config.emission.enabled, "Enabled")
                            .changed();
                        egui::Grid::new("particle-emission-grid")
                            .num_columns(2)
                            .spacing([10.0, 4.0])
                            .show(ui, |ui| {
                                ui.label("Rate over Time");
                                changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut config.emission.rate_over_time)
                                            .speed(0.5)
                                            .range(0.0..=5000.0),
                                    )
                                    .changed();
                                ui.end_row();

                                ui.label("Rate over Distance");
                                changed |= ui
                                    .add(
                                        egui::DragValue::new(
                                            &mut config.emission.rate_over_distance,
                                        )
                                        .speed(0.1)
                                        .range(0.0..=500.0),
                                    )
                                    .changed();
                                ui.end_row();
                            });

                        ui.separator();
                        ui.label(egui::RichText::new("Bursts").strong());
                        let mut remove_burst = None;
                        for (index, burst) in config.emission.bursts.iter_mut().enumerate() {
                            ui.push_id(("particle-burst", index), |ui| {
                                egui::Grid::new(("particle-burst-grid", index))
                                    .num_columns(2)
                                    .spacing([8.0, 3.0])
                                    .show(ui, |ui| {
                                        ui.label("Time");
                                        changed |= ui
                                            .add(
                                                egui::DragValue::new(&mut burst.time)
                                                    .speed(0.01)
                                                    .range(0.0..=120.0),
                                            )
                                            .changed();
                                        ui.end_row();

                                        ui.label("Count Min / Max");
                                        ui.horizontal(|ui| {
                                            changed |= ui
                                                .add(
                                                    egui::DragValue::new(&mut burst.count_min)
                                                        .speed(1.0)
                                                        .range(0..=20000),
                                                )
                                                .changed();
                                            changed |= ui
                                                .add(
                                                    egui::DragValue::new(&mut burst.count_max)
                                                        .speed(1.0)
                                                        .range(0..=20000),
                                                )
                                                .changed();
                                        });
                                        ui.end_row();

                                        ui.label("Cycles / Interval");
                                        ui.horizontal(|ui| {
                                            changed |= ui
                                                .add(
                                                    egui::DragValue::new(&mut burst.cycles)
                                                        .speed(1.0)
                                                        .range(1..=100),
                                                )
                                                .changed();
                                            changed |= ui
                                                .add(
                                                    egui::DragValue::new(&mut burst.interval)
                                                        .speed(0.01)
                                                        .range(0.0..=60.0),
                                                )
                                                .changed();
                                        });
                                        ui.end_row();

                                        ui.label("Probability");
                                        changed |= ui
                                            .add(
                                                egui::Slider::new(
                                                    &mut burst.probability,
                                                    0.0..=1.0,
                                                )
                                                .show_value(true),
                                            )
                                            .changed();
                                        ui.end_row();

                                        if ui.small_button("Remove Burst").clicked() {
                                            remove_burst = Some(index);
                                        }
                                    });
                            });
                        }
                        if let Some(index) = remove_burst {
                            config.emission.bursts.remove(index);
                            changed = true;
                        }
                        if ui.button("+ Add Burst").clicked() {
                            config.emission.bursts.push(ParticleBurst {
                                time: 0.0,
                                count_min: 20,
                                count_max: 20,
                                cycles: 1,
                                interval: 0.0,
                                probability: 1.0,
                            });
                            changed = true;
                        }
                    });

                egui::CollapsingHeader::new("Shape")
                    .default_open(true)
                    .show(ui, |ui| {
                        let current = emitter_shape_index(config.shape.shape);
                        inspector_row(ui, "Shape", |ui| {
                            egui::ComboBox::from_id_salt("particle-shape")
                                .selected_text(config.shape.shape.label())
                                .show_ui(ui, |ui| {
                                    for (index, label) in
                                        ["Cone", "Sphere", "Hemisphere", "Box", "Circle", "Edge"]
                                            .iter()
                                            .enumerate()
                                    {
                                        if ui.selectable_label(current == index, *label).clicked() {
                                            config.shape.shape = default_emitter_shape(index);
                                            changed = true;
                                        }
                                    }
                                });
                        });

                        match &mut config.shape.shape {
                            EmitterShape::Cone {
                                angle_deg,
                                radius,
                                length,
                                emit_from_volume,
                            } => {
                                inspector_row(ui, "Angle", |ui| {
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(angle_deg, 0.0..=90.0)
                                                .suffix(" deg")
                                                .text(""),
                                        )
                                        .changed();
                                });
                                changed |= labeled_drag(ui, "Radius", radius, 0.005, 0.0, 50.0);
                                changed |= labeled_drag(ui, "Length", length, 0.005, 0.0, 50.0);
                                changed |=
                                    ui.checkbox(emit_from_volume, "Emit from Volume").changed();
                            }
                            EmitterShape::Sphere {
                                radius,
                                shell_thickness,
                            }
                            | EmitterShape::Hemisphere {
                                radius,
                                shell_thickness,
                            } => {
                                changed |= labeled_drag(ui, "Radius", radius, 0.005, 0.0, 50.0);
                                inspector_row(ui, "Shell Thickness", |ui| {
                                    changed |= ui
                                        .add(egui::Slider::new(shell_thickness, 0.0..=1.0).text(""))
                                        .changed();
                                });
                            }
                            EmitterShape::Box { half_extents } => {
                                changed |= vector3_editor(ui, "Half Extents", half_extents, 0.01);
                            }
                            EmitterShape::Circle { radius, arc_deg } => {
                                changed |= labeled_drag(ui, "Radius", radius, 0.005, 0.0, 50.0);
                                inspector_row(ui, "Arc", |ui| {
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(arc_deg, 0.0..=360.0)
                                                .suffix(" deg")
                                                .text(""),
                                        )
                                        .changed();
                                });
                            }
                            EmitterShape::Edge { half_length } => {
                                changed |=
                                    labeled_drag(ui, "Half Length", half_length, 0.005, 0.0, 50.0);
                            }
                        }

                        inspector_row(ui, "Randomize Direction", |ui| {
                            changed |= ui
                                .add(
                                    egui::Slider::new(
                                        &mut config.shape.randomize_direction,
                                        0.0..=1.0,
                                    )
                                    .text(""),
                                )
                                .changed();
                        });
                    });

                egui::CollapsingHeader::new("Velocity & Force over Lifetime")
                    .default_open(false)
                    .show(ui, |ui| {
                        changed |= ui
                            .checkbox(&mut config.velocity.enabled, "Enabled")
                            .changed();
                        changed |= vector3_editor(
                            ui,
                            "Linear Force",
                            &mut config.velocity.linear_force,
                            0.01,
                        );
                        changed |= vector3_editor(
                            ui,
                            "Orbital Velocity",
                            &mut config.velocity.orbital_velocity,
                            0.02,
                        );
                        changed |= labeled_drag(
                            ui,
                            "Radial Velocity",
                            &mut config.velocity.radial_velocity,
                            0.01,
                            -50.0,
                            50.0,
                        );
                        changed |=
                            labeled_drag(ui, "Drag", &mut config.velocity.drag, 0.01, 0.0, 10.0);
                        changed |= labeled_drag(
                            ui,
                            "Turbulence Strength",
                            &mut config.velocity.turbulence_strength,
                            0.01,
                            0.0,
                            10.0,
                        );
                        changed |= labeled_drag(
                            ui,
                            "Turbulence Frequency",
                            &mut config.velocity.turbulence_frequency,
                            0.02,
                            0.0,
                            30.0,
                        );
                    });

                egui::CollapsingHeader::new("Color over Lifetime")
                    .default_open(true)
                    .show(ui, |ui| {
                        changed |= ui.checkbox(&mut config.color.enabled, "Enabled").changed();
                        draw_gradient_bar(ui, &config.color.gradient, 240.0);
                        for (index, stop) in config.color.gradient.stops.iter_mut().enumerate() {
                            ui.horizontal(|ui| {
                                ui.label(format!("Stop {}", index + 1));
                                changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut stop.0)
                                            .speed(0.005)
                                            .range(0.0..=1.0),
                                    )
                                    .changed();
                                changed |= ui
                                    .color_edit_button_rgba_unmultiplied(&mut stop.1)
                                    .changed();
                            });
                        }
                    });

                egui::CollapsingHeader::new("Size over Lifetime")
                    .default_open(true)
                    .show(ui, |ui| {
                        changed |= ui.checkbox(&mut config.size.enabled, "Enabled").changed();
                        let current = config.size.curve;
                        egui::ComboBox::from_id_salt("particle-size-curve")
                            .selected_text(current.label())
                            .show_ui(ui, |ui| {
                                for candidate in SizeCurveMode::ALL {
                                    let selected = std::mem::discriminant(&current)
                                        == std::mem::discriminant(&candidate);
                                    if ui.selectable_label(selected, candidate.label()).clicked() {
                                        config.size.curve = candidate;
                                        changed = true;
                                    }
                                }
                            });
                        if let SizeCurveMode::CustomKeyframes(keys) = &mut config.size.curve {
                            for (index, key) in keys.iter_mut().enumerate() {
                                ui.horizontal(|ui| {
                                    ui.label(format!("Key {}", index + 1));
                                    changed |= ui
                                        .add(
                                            egui::DragValue::new(&mut key.0)
                                                .speed(0.005)
                                                .range(0.0..=1.0),
                                        )
                                        .changed();
                                    changed |= ui
                                        .add(
                                            egui::DragValue::new(&mut key.1)
                                                .speed(0.01)
                                                .range(0.0..=4.0),
                                        )
                                        .changed();
                                });
                            }
                        }
                    });

                egui::CollapsingHeader::new("Texture Sheet Animation")
                    .default_open(false)
                    .show(ui, |ui| {
                        changed |= ui
                            .checkbox(&mut config.texture_sheet.enabled, "Enabled")
                            .changed();
                        ui.horizontal(|ui| {
                            ui.label("Tiles X / Y");
                            changed |= ui
                                .add(
                                    egui::DragValue::new(&mut config.texture_sheet.tiles_x)
                                        .speed(1.0)
                                        .range(1..=16),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::DragValue::new(&mut config.texture_sheet.tiles_y)
                                        .speed(1.0)
                                        .range(1..=16),
                                )
                                .changed();
                        });
                        changed |= labeled_drag(
                            ui,
                            "Cycles",
                            &mut config.texture_sheet.cycles,
                            0.02,
                            0.0,
                            50.0,
                        );
                        changed |= ui
                            .checkbox(
                                &mut config.texture_sheet.random_start_frame,
                                "Random Start Frame",
                            )
                            .changed();
                    });

                egui::CollapsingHeader::new("Collision & Renderer")
                    .default_open(true)
                    .show(ui, |ui| {
                        changed |= ui
                            .checkbox(
                                &mut config.renderer.collide_with_ground,
                                "Collide with Ground",
                            )
                            .changed();
                        if config.renderer.collide_with_ground {
                            changed |= labeled_drag(
                                ui,
                                "Ground Y",
                                &mut config.renderer.ground_y,
                                0.01,
                                -100.0,
                                100.0,
                            );
                        }
                        changed |= ui
                            .checkbox(
                                &mut config.renderer.collide_with_scene_colliders,
                                "Collide with Scene Colliders",
                            )
                            .changed();
                        egui::Grid::new("particle-collision-grid")
                            .num_columns(2)
                            .spacing([10.0, 4.0])
                            .show(ui, |ui| {
                                ui.label("Bounce");
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut config.renderer.bounce, 0.0..=1.0)
                                            .show_value(true),
                                    )
                                    .changed();
                                ui.end_row();
                                ui.label("Dampen");
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut config.renderer.dampen, 0.0..=1.0)
                                            .show_value(true),
                                    )
                                    .changed();
                                ui.end_row();
                                ui.label("Lifetime Loss on Hit");
                                changed |= ui
                                    .add(
                                        egui::Slider::new(
                                            &mut config.renderer.lifetime_loss_on_hit,
                                            0.0..=1.0,
                                        )
                                        .show_value(true),
                                    )
                                    .changed();
                                ui.end_row();
                            });

                        let render_index = particle_render_mode_index(&config.renderer.render_mode);
                        egui::ComboBox::from_id_salt("particle-render-mode")
                            .selected_text(config.renderer.render_mode.label())
                            .show_ui(ui, |ui| {
                                for (index, label) in [
                                    "Billboard",
                                    "Stretched Billboard",
                                    "Horizontal Billboard",
                                    "3D Mesh",
                                ]
                                .iter()
                                .enumerate()
                                {
                                    if ui.selectable_label(render_index == index, *label).clicked()
                                    {
                                        config.renderer.render_mode =
                                            default_particle_render_mode(index);
                                        changed = true;
                                    }
                                }
                            });
                        match &mut config.renderer.render_mode {
                            ParticleRenderMode::StretchedBillboard {
                                speed_scale,
                                length_scale,
                            } => {
                                changed |=
                                    labeled_drag(ui, "Speed Scale", speed_scale, 0.01, 0.0, 10.0);
                                changed |=
                                    labeled_drag(ui, "Length Scale", length_scale, 0.01, 0.0, 10.0);
                            }
                            ParticleRenderMode::Mesh3D {
                                primitive,
                                mesh_path,
                            } => {
                                ui.horizontal(|ui| {
                                    ui.label("Primitive");
                                    egui::ComboBox::from_id_salt("particle-mesh-primitive")
                                        .selected_text(primitive.label())
                                        .show_ui(ui, |ui| {
                                            for candidate in PrimitiveKind::ALL {
                                                if ui
                                                    .selectable_label(
                                                        *primitive == candidate,
                                                        candidate.label(),
                                                    )
                                                    .clicked()
                                                {
                                                    *primitive = candidate;
                                                    changed = true;
                                                }
                                            }
                                        });
                                });
                                ui.horizontal(|ui| {
                                    ui.label("Mesh");
                                    let current = mesh_path
                                        .as_deref()
                                        .and_then(|path| Path::new(path).file_name())
                                        .and_then(|name| name.to_str())
                                        .unwrap_or("None");
                                    egui::ComboBox::from_id_salt("particle-mesh-picker")
                                        .selected_text(current)
                                        .show_ui(ui, |ui| {
                                            if ui
                                                .selectable_label(mesh_path.is_none(), "None")
                                                .clicked()
                                            {
                                                *mesh_path = None;
                                                changed = true;
                                            }
                                            for path in &meshes {
                                                let label = Path::new(path)
                                                    .file_name()
                                                    .and_then(|name| name.to_str())
                                                    .unwrap_or(path);
                                                if ui
                                                    .selectable_label(
                                                        mesh_path.as_deref() == Some(path.as_str()),
                                                        label,
                                                    )
                                                    .clicked()
                                                {
                                                    *mesh_path = Some(path.clone());
                                                    changed = true;
                                                }
                                            }
                                        });
                                });
                            }
                            _ => {}
                        }

                        ui.horizontal(|ui| {
                            ui.label("Blend Mode");
                            for mode in ParticleBlendMode::ALL {
                                changed |= ui
                                    .selectable_value(
                                        &mut config.renderer.blend_mode,
                                        mode,
                                        mode.label(),
                                    )
                                    .changed();
                            }
                        });

                        ui.horizontal(|ui| {
                            if let Some(texture) = texture_preview {
                                ui.add(egui::Image::new((texture, egui::vec2(22.0, 22.0))));
                            }
                            ui.label("Texture");
                            let current = config
                                .renderer
                                .texture_path
                                .as_deref()
                                .and_then(|path| Path::new(path).file_name())
                                .and_then(|name| name.to_str())
                                .unwrap_or("None");
                            egui::ComboBox::from_id_salt("particle-texture")
                                .selected_text(current)
                                .show_ui(ui, |ui| {
                                    if ui
                                        .selectable_label(
                                            config.renderer.texture_path.is_none(),
                                            "None",
                                        )
                                        .clicked()
                                    {
                                        config.renderer.texture_path = None;
                                        changed = true;
                                    }
                                    for path in &textures {
                                        let label = Path::new(path)
                                            .file_name()
                                            .and_then(|name| name.to_str())
                                            .unwrap_or(path);
                                        if ui
                                            .selectable_label(
                                                config.renderer.texture_path.as_deref()
                                                    == Some(path.as_str()),
                                                label,
                                            )
                                            .clicked()
                                        {
                                            config.renderer.texture_path = Some(path.clone());
                                            changed = true;
                                        }
                                    }
                                });
                        });
                    });
            },
        );
        remove |= remove_header;

        self.particle_save_open = save_open;
        self.particle_save_name = save_name.clone();

        if save_requested {
            if let Some(path) = self.save_particle_asset(&emitter.config, &save_name) {
                emitter.asset_path = Some(path);
                changed = true;
                self.particle_save_open = false;
            }
        }

        if remove {
            let _ = self.scene.world_mut().remove_one::<ParticleEmitter>(entity);
            self.scene.clear_particles(id);
            self.mark_dirty();
            return;
        }
        if changed {
            self.scene.insert_component(id, emitter);
            self.mark_dirty();
        }
        if stop_clear {
            self.scene.clear_particles(id);
        }
        if restart {
            self.scene.restart_particles(id);
        }
        if emit_burst {
            self.scene.emit_particles(id, 25);
        }
    }

    /// Compact editor for `LightComponent`.
    fn light_inspector(&mut self, ui: &mut egui::Ui, id: EntityId) {
        let Some(entity) = self.scene.find_by_id(id) else {
            return;
        };
        let Some(mut light) = self
            .scene
            .world()
            .get::<&LightComponent>(entity)
            .ok()
            .map(|value| *value)
        else {
            return;
        };

        let mut changed = false;
        let mut remove = false;
        let (_, remove_header) =
            component_card(ui, ("light", id.0), "Light", true, false, true, |ui| {
                let mut choice = match light.kind {
                    LightKind::Directional => 0,
                    LightKind::Point { .. } => 1,
                    LightKind::Spot { .. } => 2,
                };
                inspector_row(ui, "Light Type", |ui| {
                    egui::ComboBox::from_id_salt("inspector-light-kind")
                        .selected_text(light.kind.label())
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut choice, 0, "Directional");
                            ui.selectable_value(&mut choice, 1, "Point");
                            ui.selectable_value(&mut choice, 2, "Spot");
                        });
                });
                let next_kind = match choice {
                    0 => LightKind::Directional,
                    1 => LightKind::Point {
                        range: if light.kind.range() > 0.0 {
                            light.kind.range()
                        } else {
                            10.0
                        },
                    },
                    _ => match light.kind {
                        LightKind::Spot {
                            range,
                            inner_angle_deg,
                            outer_angle_deg,
                        } => LightKind::Spot {
                            range,
                            inner_angle_deg,
                            outer_angle_deg,
                        },
                        _ => LightKind::Spot {
                            range: if light.kind.range() > 0.0 {
                                light.kind.range()
                            } else {
                                12.0
                            },
                            inner_angle_deg: 22.0,
                            outer_angle_deg: 35.0,
                        },
                    },
                };
                if next_kind != light.kind {
                    light.kind = next_kind;
                    changed = true;
                }

                inspector_row(ui, "Enabled", |ui| {
                    changed |= ui.checkbox(&mut light.enabled, "").changed();
                });
                inspector_row(ui, "Color", |ui| {
                    changed |= ui.color_edit_button_rgb(&mut light.color).changed();
                });
                inspector_row(ui, "Intensity", |ui| {
                    changed |= ui
                        .add(egui::Slider::new(&mut light.intensity, 0.0..=20.0).text(""))
                        .changed();
                });

                match &mut light.kind {
                    LightKind::Directional => {}
                    LightKind::Point { range } => {
                        inspector_row(ui, "Range", |ui| {
                            changed |= ui
                                .add(egui::Slider::new(range, 0.5..=100.0).text(""))
                                .changed();
                        });
                    }
                    LightKind::Spot {
                        range,
                        inner_angle_deg,
                        outer_angle_deg,
                    } => {
                        inspector_row(ui, "Range", |ui| {
                            changed |= ui
                                .add(egui::Slider::new(range, 0.5..=100.0).text(""))
                                .changed();
                        });
                        inspector_row(ui, "Inner Angle", |ui| {
                            changed |= ui
                                .add(
                                    egui::Slider::new(inner_angle_deg, 1.0..=89.0)
                                        .suffix(" deg")
                                        .text(""),
                                )
                                .changed();
                        });
                        inspector_row(ui, "Outer Angle", |ui| {
                            changed |= ui
                                .add(
                                    egui::Slider::new(outer_angle_deg, 2.0..=90.0)
                                        .suffix(" deg")
                                        .text(""),
                                )
                                .changed();
                        });
                        if *inner_angle_deg > *outer_angle_deg {
                            *inner_angle_deg = *outer_angle_deg;
                            changed = true;
                        }
                    }
                }

                inspector_row(ui, "Cast Shadows", |ui| {
                    changed |= ui.checkbox(&mut light.cast_shadows, "").changed();
                });
            });
        remove |= remove_header;

        if remove {
            let _ = self.scene.world_mut().remove_one::<LightComponent>(entity);
            self.mark_dirty();
            return;
        }
        if changed {
            self.scene.insert_component(id, light);
            self.mark_dirty();
        }
    }

    fn post_process_volume_inspector(&mut self, ui: &mut egui::Ui, id: EntityId) {
        let Some(entity) = self.scene.find_by_id(id) else {
            return;
        };
        let Some(mut volume) = self
            .scene
            .world()
            .get::<&PostProcessVolume>(entity)
            .ok()
            .map(|value| *value)
        else {
            return;
        };

        let mut changed = false;
        let mut remove = false;
        let mut reset = false;
        let header = if volume.global {
            "Global Post Processing Volume"
        } else {
            "Post Processing Volume"
        };
        let (reset_header, remove_header) =
            component_card(ui, ("post-process", id.0), header, true, true, true, |ui| {
                changed |= ui.checkbox(&mut volume.enabled, "Enabled").changed();
                changed |= ui
                    .checkbox(&mut volume.global, "Global (affects the whole scene)")
                    .changed();
                if !volume.global {
                    changed |= vector3_editor(ui, "Box Size", &mut volume.size, 0.1);
                }
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Priority").weak());
                    changed |= ui
                        .add(egui::DragValue::new(&mut volume.priority).range(-100..=100))
                        .on_hover_text(
                            "When several volumes contain the camera, the highest priority wins.",
                        )
                        .changed();
                });

                ui.separator();
                egui::CollapsingHeader::new("Bloom")
                    .default_open(false)
                    .show(ui, |ui| {
                        changed |= ui
                            .checkbox(&mut volume.settings.bloom.enabled, "Enabled")
                            .changed();
                        inspector_row(ui, "Intensity", |ui| {
                            changed |= ui
                                .add(egui::Slider::new(
                                    &mut volume.settings.bloom.intensity,
                                    0.0..=4.0,
                                ))
                                .changed();
                        });
                        inspector_row(ui, "Threshold", |ui| {
                            changed |= ui
                                .add(egui::Slider::new(
                                    &mut volume.settings.bloom.threshold,
                                    0.0..=8.0,
                                ))
                                .changed();
                        });
                        inspector_row(ui, "Soft Knee", |ui| {
                            changed |= ui
                                .add(egui::Slider::new(
                                    &mut volume.settings.bloom.soft_knee,
                                    0.0..=2.0,
                                ))
                                .changed();
                        });
                        inspector_row(ui, "Radius", |ui| {
                            changed |= ui
                                .add(egui::Slider::new(
                                    &mut volume.settings.bloom.radius,
                                    0.0..=8.0,
                                ))
                                .changed();
                        });
                    });
                egui::CollapsingHeader::new("Vignette")
                    .default_open(false)
                    .show(ui, |ui| {
                        changed |= ui
                            .checkbox(&mut volume.settings.vignette.enabled, "Enabled")
                            .changed();
                        inspector_row(ui, "Intensity", |ui| {
                            changed |= ui
                                .add(egui::Slider::new(
                                    &mut volume.settings.vignette.intensity,
                                    0.0..=1.0,
                                ))
                                .changed();
                        });
                        inspector_row(ui, "Smoothness", |ui| {
                            changed |= ui
                                .add(egui::Slider::new(
                                    &mut volume.settings.vignette.smoothness,
                                    0.01..=1.0,
                                ))
                                .changed();
                        });
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Color").weak());
                            changed |= ui
                                .color_edit_button_rgb(&mut volume.settings.vignette.color)
                                .changed();
                        });
                    });
                egui::CollapsingHeader::new("Color Grading")
                    .default_open(false)
                    .show(ui, |ui| {
                        changed |= ui
                            .checkbox(&mut volume.settings.color_grading.enabled, "Enabled")
                            .changed();
                        inspector_row(ui, "Saturation", |ui| {
                            changed |= ui
                                .add(egui::Slider::new(
                                    &mut volume.settings.color_grading.saturation,
                                    0.0..=2.0,
                                ))
                                .changed();
                        });
                        inspector_row(ui, "Contrast", |ui| {
                            changed |= ui
                                .add(egui::Slider::new(
                                    &mut volume.settings.color_grading.contrast,
                                    0.0..=2.0,
                                ))
                                .changed();
                        });
                        inspector_row(ui, "Brightness", |ui| {
                            changed |= ui
                                .add(egui::Slider::new(
                                    &mut volume.settings.color_grading.brightness,
                                    0.0..=2.0,
                                ))
                                .changed();
                        });
                    });
                egui::CollapsingHeader::new("Chromatic Aberration")
                    .default_open(false)
                    .show(ui, |ui| {
                        changed |= ui
                            .checkbox(&mut volume.settings.chromatic_aberration.enabled, "Enabled")
                            .changed();
                        inspector_row(ui, "Intensity", |ui| {
                            changed |= ui
                                .add(egui::Slider::new(
                                    &mut volume.settings.chromatic_aberration.intensity,
                                    0.0..=1.0,
                                ))
                                .changed();
                        });
                    });
                egui::CollapsingHeader::new("Film Grain")
                    .default_open(false)
                    .show(ui, |ui| {
                        changed |= ui
                            .checkbox(&mut volume.settings.film_grain.enabled, "Enabled")
                            .changed();
                        inspector_row(ui, "Intensity", |ui| {
                            changed |= ui
                                .add(egui::Slider::new(
                                    &mut volume.settings.film_grain.intensity,
                                    0.0..=1.0,
                                ))
                                .changed();
                        });
                    });
            });
        reset |= reset_header;
        remove |= remove_header;

        if reset {
            volume.settings = Default::default();
            changed = true;
        }
        if remove {
            let _ = self
                .scene
                .world_mut()
                .remove_one::<PostProcessVolume>(entity);
            self.mark_dirty();
            return;
        }
        if changed {
            volume.settings = volume.settings.clamped();
            self.scene.insert_component(id, volume);
            self.mark_dirty();
        }
    }

    /// Save the current config under `assets/particles/<name>.nutfx`.
    fn save_particle_asset(&mut self, config: &ParticleConfig, name: &str) -> Option<String> {
        let sanitized: String = name
            .trim()
            .chars()
            .map(|character| {
                if matches!(
                    character,
                    '\\' | '/' | ':' | '*' | '?' | '"' | '<' | '>' | '|'
                ) {
                    '_'
                } else {
                    character
                }
            })
            .collect();
        let stem = sanitized.trim().trim_end_matches('.').trim();
        if stem.is_empty() {
            self.logs
                .warn("[Particles] Enter a file name before saving");
            return None;
        }

        // Any asset can live in any folder: save into the folder currently
        // shown in the Assets tab.
        let folder = self.assets_folder.trim_end_matches('/').to_owned();
        if let Err(error) = std::fs::create_dir_all(&folder) {
            self.logs
                .error(format!("[Particles] Could not create {folder}: {error}"));
            return None;
        }

        let mut path = format!("{folder}/{stem}.nutfx");
        let mut index = 2;
        while Path::new(&path).exists() {
            path = format!("{folder}/{stem} {index}.nutfx");
            index += 1;
        }

        match config.save_to_file(&path) {
            Ok(()) => {
                self.logs.info(format!("[Particles] Saved {path}"));
                self.refresh_assets();
                self.assets_folder = folder.clone();
                self.assets_expand_ancestors(&folder);
                Some(path)
            }
            Err(error) => {
                self.logs
                    .error(format!("[Particles] Failed to save {path}: {error}"));
                None
            }
        }
    }

    fn no_selection_inspector(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.inspector_no_selection_tab, 0, "World & Lighting");
            ui.selectable_value(&mut self.inspector_no_selection_tab, 1, "Editor Camera");
            ui.selectable_value(&mut self.inspector_no_selection_tab, 2, "Stats");
        });
        ui.separator();
        let tab = self.inspector_no_selection_tab;
        if tab == 1 {
            let mut camera_changed = false;
            ui.add_space(8.0);
            camera_changed |= vector3_editor(ui, "Position", &mut self.scene.camera.position, 0.05);
            camera_changed |= vector3_editor(ui, "Target", &mut self.scene.camera.target, 0.05);
            inspector_row(ui, "Speed", |ui| {
                ui.add(
                    egui::DragValue::new(&mut self.fly_camera.speed)
                        .speed(0.1)
                        .range(0.1..=100.0)
                        .suffix(" u/s"),
                );
            });
            let mut perspective = self.is_3d();
            let previous = perspective;
            inspector_row(ui, "Projection", |ui| {
                ui.selectable_value(&mut perspective, true, "Perspective");
                ui.selectable_value(&mut perspective, false, "Ortho");
            });
            if perspective != previous {
                self.set_projection_mode(perspective);
            }
            match &mut self.scene.camera.projection {
                ProjectionMode::Perspective { fov_y, near, far } => {
                    inspector_row(ui, "FOV", |ui| {
                        camera_changed |= ui
                            .add(egui::Slider::new(fov_y, 0.1..=2.0).text(""))
                            .changed();
                    });
                    inspector_row(ui, "Near", |ui| {
                        camera_changed |= ui
                            .add(egui::DragValue::new(near).speed(0.01).range(0.001..=10.0))
                            .changed();
                    });
                    inspector_row(ui, "Far", |ui| {
                        camera_changed |= ui
                            .add(egui::DragValue::new(far).speed(1.0).range(10.0..=100000.0))
                            .changed();
                    });
                }
                ProjectionMode::Orthographic { size, near, far } => {
                    inspector_row(ui, "Size", |ui| {
                        camera_changed |= ui
                            .add(egui::DragValue::new(size).speed(0.1).range(0.1..=1000.0))
                            .changed();
                    });
                    inspector_row(ui, "Near", |ui| {
                        camera_changed |= ui
                            .add(egui::DragValue::new(near).speed(0.01).range(0.001..=10.0))
                            .changed();
                    });
                    inspector_row(ui, "Far", |ui| {
                        camera_changed |= ui
                            .add(egui::DragValue::new(far).speed(1.0).range(10.0..=100000.0))
                            .changed();
                    });
                }
            }
            ui.add_space(4.0);
            if ui.button("Reset Camera").clicked() {
                self.reset_camera();
                camera_changed = true;
            }
            if camera_changed {
                self.mark_dirty();
            }
        }

        if tab == 0 {
            let mut render_changed = false;
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                ui.add_sized(
                    [INSPECTOR_LABEL_WIDTH, 20.0],
                    egui::Label::new(
                        egui::RichText::new("Quality Preset").color(INSPECTOR_LABEL_COLOR),
                    ),
                );
                for preset in ["Low", "Medium", "High", "Ultra"] {
                    if ui.button(preset).clicked() {
                        self.scene.environment.apply_preset(preset);
                        render_changed = true;
                    }
                }
            });
            ui.add_space(4.0);

            egui::CollapsingHeader::new("Sky & Ambient")
                .default_open(true)
                .show(ui, |ui| {
                    let env = &mut self.scene.environment;
                    inspector_row(ui, "Skybox", |ui| {
                        render_changed |= ui.checkbox(&mut env.skybox_enabled, "").changed();
                    });
                    inspector_row(ui, "Sky Colors", |ui| {
                        render_changed |= ui
                            .color_edit_button_rgb(&mut env.sky_zenith_color)
                            .changed();
                        render_changed |= ui
                            .color_edit_button_rgb(&mut env.sky_horizon_color)
                            .changed();
                        render_changed |= ui
                            .color_edit_button_rgb(&mut env.ground_horizon_color)
                            .changed();
                    });
                    inspector_row(ui, "Sun Size", |ui| {
                        render_changed |= ui
                            .add(egui::Slider::new(&mut env.sun_size, 0.0..=0.25).text(""))
                            .changed();
                    });
                    inspector_row(ui, "Ambient Intensity", |ui| {
                        render_changed |= ui
                            .add(egui::Slider::new(&mut env.ambient_intensity, 0.0..=3.0).text(""))
                            .changed();
                    });
                    inspector_row(ui, "IBL Reflections", |ui| {
                        render_changed |=
                            ui.checkbox(&mut env.ibl_reflections_enabled, "").changed();
                    });
                    inspector_row(ui, "Reflection Intensity", |ui| {
                        render_changed |= ui
                            .add(
                                egui::Slider::new(&mut env.reflection_intensity, 0.0..=3.0)
                                    .text(""),
                            )
                            .changed();
                    });
                });

            egui::CollapsingHeader::new("Shadows")
                .default_open(true)
                .show(ui, |ui| {
                    let env = &mut self.scene.environment;
                    inspector_row(ui, "Enable Shadows", |ui| {
                        render_changed |= ui.checkbox(&mut env.shadows_enabled, "").changed();
                    });
                    inspector_row(ui, "Distance", |ui| {
                        render_changed |= ui
                            .add(
                                egui::Slider::new(&mut env.shadow_distance, 5.0..=250.0)
                                    .suffix(" m")
                                    .text(""),
                            )
                            .changed();
                    });
                    inspector_row(ui, "Resolution", |ui| {
                        egui::ComboBox::from_id_salt("environment-shadow-resolution")
                            .selected_text(format!("{}", env.shadow_resolution))
                            .show_ui(ui, |ui| {
                                for resolution in [512u32, 1024, 2048, 4096] {
                                    render_changed |= ui
                                        .selectable_value(
                                            &mut env.shadow_resolution,
                                            resolution,
                                            format!("{resolution}"),
                                        )
                                        .changed();
                                }
                            });
                    });
                    inspector_row(ui, "Filter", |ui| {
                        egui::ComboBox::from_id_salt("environment-shadow-filter")
                            .selected_text(env.shadow_filter.label())
                            .show_ui(ui, |ui| {
                                for mode in [
                                    ShadowFilterMode::Hard,
                                    ShadowFilterMode::MediumPoisson,
                                    ShadowFilterMode::SoftPcf,
                                ] {
                                    render_changed |= ui
                                        .selectable_value(
                                            &mut env.shadow_filter,
                                            mode,
                                            mode.label(),
                                        )
                                        .changed();
                                }
                            });
                    });
                    inspector_row(ui, "Depth Bias", |ui| {
                        render_changed |= ui
                            .add(
                                egui::Slider::new(&mut env.shadow_bias, 0.0001..=0.02)
                                    .logarithmic(true)
                                    .text(""),
                            )
                            .changed();
                    });
                    inspector_row(ui, "Normal Bias", |ui| {
                        render_changed |= ui
                            .add(egui::Slider::new(&mut env.shadow_normal_bias, 0.0..=0.1).text(""))
                            .changed();
                    });
                    inspector_row(ui, "Cascades", |ui| {
                        egui::ComboBox::from_id_salt("environment-shadow-cascades")
                            .selected_text(format!("{}", env.shadow_cascade_count))
                            .show_ui(ui, |ui| {
                                for count in 1..=3u32 {
                                    render_changed |= ui
                                        .selectable_value(
                                            &mut env.shadow_cascade_count,
                                            count,
                                            format!("{count}"),
                                        )
                                        .changed();
                                }
                            });
                    });
                    inspector_row(ui, "Split Lambda", |ui| {
                        render_changed |= ui
                            .add(
                                egui::Slider::new(&mut env.shadow_cascade_split_lambda, 0.0..=1.0)
                                    .text(""),
                            )
                            .changed();
                    });
                    inspector_row(ui, "Cascade Blend", |ui| {
                        render_changed |= ui
                            .add(
                                egui::Slider::new(&mut env.shadow_cascade_blend, 0.0..=0.25)
                                    .text(""),
                            )
                            .changed();
                    });
                    inspector_row(ui, "Debug Cascades", |ui| {
                        render_changed |=
                            ui.checkbox(&mut env.debug_visualize_cascades, "").changed();
                    });
                });

            egui::CollapsingHeader::new("Bloom")
                .default_open(true)
                .show(ui, |ui| {
                    let env = &mut self.scene.environment;
                    inspector_row(ui, "Enable Bloom", |ui| {
                        render_changed |= ui.checkbox(&mut env.bloom_enabled, "").changed();
                    });
                    inspector_row(ui, "Threshold", |ui| {
                        render_changed |= ui
                            .add(egui::Slider::new(&mut env.bloom_threshold, 0.1..=5.0).text(""))
                            .changed();
                    });
                    inspector_row(ui, "Soft Knee", |ui| {
                        render_changed |= ui
                            .add(egui::Slider::new(&mut env.bloom_soft_knee, 0.0..=1.0).text(""))
                            .changed();
                    });
                    inspector_row(ui, "Intensity", |ui| {
                        render_changed |= ui
                            .add(egui::Slider::new(&mut env.bloom_intensity, 0.0..=2.0).text(""))
                            .changed();
                    });
                    inspector_row(ui, "Radius", |ui| {
                        render_changed |= ui
                            .add(egui::Slider::new(&mut env.bloom_radius, 0.25..=2.0).text(""))
                            .changed();
                    });
                    inspector_row(ui, "Mip Count", |ui| {
                        render_changed |= ui
                            .add(
                                egui::Slider::new(&mut env.bloom_mip_count, 2..=5)
                                    .integer()
                                    .text(""),
                            )
                            .changed();
                    });
                });

            egui::CollapsingHeader::new("Lights & Fog")
                .default_open(true)
                .show(ui, |ui| {
                    let env = &mut self.scene.environment;
                    inspector_row(ui, "Max Lights", |ui| {
                        render_changed |= ui
                            .add(egui::Slider::new(&mut env.max_active_lights, 0..=16).text(""))
                            .changed();
                    });
                    inspector_row(ui, "Light Fade Dist", |ui| {
                        render_changed |= ui
                            .add(
                                egui::Slider::new(&mut env.max_light_distance, 5.0..=300.0)
                                    .suffix(" m")
                                    .text(""),
                            )
                            .changed();
                    });
                    inspector_row(ui, "Distance Fog", |ui| {
                        render_changed |= ui.checkbox(&mut env.fog_enabled, "").changed();
                    });
                    render_changed |= color3_editor(ui, "Fog Color", &mut env.fog_color);
                    inspector_row(ui, "Density", |ui| {
                        render_changed |= ui
                            .add(egui::Slider::new(&mut env.fog_density, 0.0..=0.2).text(""))
                            .changed();
                    });
                });

            egui::CollapsingHeader::new("Color Grading & Scale")
                .default_open(true)
                .show(ui, |ui| {
                    let env = &mut self.scene.environment;
                    inspector_row(ui, "Tonemapping", |ui| {
                        egui::ComboBox::from_id_salt("environment-tonemapping")
                            .selected_text(env.tonemapping.label())
                            .show_ui(ui, |ui| {
                                for mode in [
                                    TonemappingMode::AcesFilmic,
                                    TonemappingMode::Reinhard,
                                    TonemappingMode::None,
                                ] {
                                    render_changed |= ui
                                        .selectable_value(&mut env.tonemapping, mode, mode.label())
                                        .changed();
                                }
                            });
                    });
                    inspector_row(ui, "Exposure", |ui| {
                        render_changed |= ui
                            .add(
                                egui::Slider::new(&mut env.exposure, 0.1..=5.0)
                                    .logarithmic(true)
                                    .text(""),
                            )
                            .changed();
                    });
                    inspector_row(ui, "Contrast", |ui| {
                        render_changed |= ui
                            .add(egui::Slider::new(&mut env.contrast, 0.5..=2.0).text(""))
                            .changed();
                    });
                    inspector_row(ui, "Saturation", |ui| {
                        render_changed |= ui
                            .add(egui::Slider::new(&mut env.saturation, 0.0..=2.0).text(""))
                            .changed();
                    });
                    inspector_row(ui, "Render Scale", |ui| {
                        render_changed |= ui
                            .add(egui::Slider::new(&mut env.render_scale, 0.5..=1.0).text(""))
                            .changed();
                    });
                    inspector_row(ui, "Foliage Dist", |ui| {
                        render_changed |= ui
                            .add(
                                egui::Slider::new(&mut env.detail_distance_multiplier, 0.2..=2.0)
                                    .text(""),
                            )
                            .changed();
                    });
                });

            if render_changed {
                self.scene.environment = self.scene.environment.clamped();
                self.mark_dirty();
            }
        }

        if tab == 2 {
            ui.add_space(8.0);
            let mesh_count = self.scene.world().query::<&MeshRenderer>().iter().count();
            let light_count = self.scene.world().query::<&LightComponent>().iter().count();
            let camera_count = self
                .scene
                .world()
                .query::<&CameraComponent>()
                .iter()
                .count();
            let stats = self
                .scene_renderer
                .as_ref()
                .map(SceneRenderer::last_stats)
                .unwrap_or_default();

            egui::CollapsingHeader::new("Scene Statistics")
                .default_open(true)
                .show(ui, |ui| {
                    for (label, value) in [
                        ("Entities", self.scene.entity_count().to_string()),
                        ("Mesh Renderers", mesh_count.to_string()),
                        ("Lights", light_count.to_string()),
                        ("Cameras", camera_count.to_string()),
                    ] {
                        inspector_row(ui, label, |ui| {
                            ui.monospace(value);
                        });
                    }
                });
            egui::CollapsingHeader::new("Performance")
                .default_open(true)
                .show(ui, |ui| {
                    for (label, value) in [
                        ("FPS", format!("{:.1}", self.stats.fps())),
                        (
                            "Frame Time",
                            format!("{:.2} ms", self.stats.frame_time_ms()),
                        ),
                        ("Draw Calls", stats.draw_calls.to_string()),
                        ("Tris", stats.triangles.to_string()),
                    ] {
                        inspector_row(ui, label, |ui| {
                            ui.monospace(value);
                        });
                    }
                });
        }
    }

    /// Unity-style Assets browser: filters, folder tree, list and details.
    fn assets_ui(&mut self, ui: &mut egui::Ui) {
        if ui.rect_contains_pointer(ui.max_rect()) && ui.input(|input| input.pointer.any_pressed())
        {
            ui.ctx().memory_mut(|memory| memory.stop_text_input());
            self.focused_panel = EditorPanel::Assets;
        }
        self.assets_toolbar(ui);
        if self.assets_new_folder_open {
            self.assets_new_folder_bar(ui);
        }
        if self.assets_import_open {
            self.assets_import_bar(ui);
        }
        ui.separator();

        let height = ui.available_height();
        ui.horizontal_top(|ui| {
            ui.allocate_ui_with_layout(
                egui::vec2(184.0, height),
                egui::Layout::top_down(egui::Align::Min),
                |ui| self.assets_folder_tree_ui(ui),
            );
            ui.separator();

            let grid_width = ui.available_width().max(160.0);
            ui.allocate_ui_with_layout(
                egui::vec2(grid_width, height),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    if self.assets_list_view {
                        self.assets_list_ui(ui);
                    } else {
                        self.assets_grid_ui(ui);
                    }
                },
            );
        });
    }

    fn assets_toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.strong("Assets");
            ui.separator();
            self.assets_breadcrumbs(ui);
            ui.separator();
            ui.menu_button("+ Create", |ui| {
                if ui.button("Folder").clicked() {
                    self.assets_new_folder_open = true;
                    ui.close();
                }
                if ui.button("Scene").clicked() {
                    self.create_asset_scene();
                    ui.close();
                }
                if ui.button("Lua Script").clicked() {
                    self.create_asset_script();
                    ui.close();
                }
                if ui.button("Material").clicked() {
                    let _ = self.create_material_asset_in_default_folder();
                    ui.close();
                }
            });
            if ui.button("Import").clicked() {
                self.open_import_dialog();
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Refresh").clicked() {
                    self.refresh_assets();
                }
                if ui.selectable_label(self.assets_list_view, "List").clicked() {
                    self.assets_list_view = true;
                }
                if ui
                    .selectable_label(!self.assets_list_view, "Grid")
                    .clicked()
                {
                    self.assets_list_view = false;
                }
                let mut filter = if self.assets_materials_only {
                    1
                } else if self.assets_particles_only {
                    2
                } else if self.assets_characters_only {
                    3
                } else {
                    0
                };
                egui::ComboBox::from_id_salt("assets-filter")
                    .selected_text(match filter {
                        1 => "Materials",
                        2 => "Particles",
                        3 => "Characters",
                        _ => "All",
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut filter, 0, "All");
                        ui.selectable_value(&mut filter, 1, "Materials");
                        ui.selectable_value(&mut filter, 2, "Particles");
                        ui.selectable_value(&mut filter, 3, "Characters");
                    });
                if filter
                    != (if self.assets_materials_only {
                        1
                    } else if self.assets_particles_only {
                        2
                    } else if self.assets_characters_only {
                        3
                    } else {
                        0
                    })
                {
                    self.assets_materials_only = filter == 1;
                    self.assets_particles_only = filter == 2;
                    self.assets_characters_only = filter == 3;
                }
                if !self.assets_search.is_empty() && ui.small_button("×").clicked() {
                    self.assets_search.clear();
                }
                ui.add(
                    egui::TextEdit::singleline(&mut self.assets_search)
                        .hint_text("Search...")
                        .desired_width(160.0),
                );
            });
        });
    }

    /// Breadcrumb trail for the currently browsed folder.
    fn assets_breadcrumbs(&mut self, ui: &mut egui::Ui) {
        let current = self.assets_folder.clone();
        let mut navigate = None;
        ui.horizontal(|ui| {
            if ui
                .selectable_label(current == ASSETS_ROOT, "assets")
                .clicked()
            {
                navigate = Some(ASSETS_ROOT.to_owned());
            }
            let mut path = ASSETS_ROOT.to_owned();
            let rest = current
                .strip_prefix(&format!("{ASSETS_ROOT}/"))
                .unwrap_or("");
            for segment in rest.split('/').filter(|segment| !segment.is_empty()) {
                path.push('/');
                path.push_str(segment);
                ui.label(egui::RichText::new(">").weak());
                if ui.selectable_label(current == path, segment).clicked() {
                    navigate = Some(path.clone());
                }
            }
        });
        if let Some(folder) = navigate {
            self.assets_navigate(&folder);
        }
    }

    fn assets_navigate(&mut self, folder: &str) {
        self.assets_folder = folder.to_owned();
        self.assets_selected = None;
        self.inspector_asset_focus = false;
        self.assets_expand_ancestors(folder);
    }

    fn assets_expand_ancestors(&mut self, folder: &str) {
        self.assets_expanded.insert(ASSETS_ROOT.to_owned());
        let mut path = ASSETS_ROOT.to_owned();
        let rest = folder
            .strip_prefix(&format!("{ASSETS_ROOT}/"))
            .unwrap_or("");
        for segment in rest.split('/').filter(|segment| !segment.is_empty()) {
            path.push('/');
            path.push_str(segment);
            self.assets_expanded.insert(path.clone());
        }
    }

    fn assets_new_folder_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("Folder name");
            let response = ui.add(
                egui::TextEdit::singleline(&mut self.assets_new_folder_name)
                    .desired_width(220.0)
                    .hint_text("MyProps"),
            );
            let submitted =
                response.lost_focus() && ui.input(|input| input.key_pressed(egui::Key::Enter));
            if ui.button("Create").clicked() || submitted {
                self.create_asset_folder();
            }
            if ui.button("Cancel").clicked() {
                self.assets_new_folder_open = false;
                self.assets_new_folder_name.clear();
            }
            ui.label(
                egui::RichText::new(format!("inside {}", self.assets_folder))
                    .weak()
                    .small(),
            );
        });
    }

    fn assets_import_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("File path");
            let response = ui.add(
                egui::TextEdit::singleline(&mut self.assets_import_path)
                    .desired_width(420.0)
                    .hint_text(r"C:\Models\spaceship.obj"),
            );
            let submitted =
                response.lost_focus() && ui.input(|input| input.key_pressed(egui::Key::Enter));
            if ui.button("Import Here").clicked() || submitted {
                let path = PathBuf::from(self.assets_import_path.trim());
                if path.as_os_str().is_empty() {
                    self.logs.warn("[Assets] Enter a file path to import");
                } else {
                    self.import_asset_path(&path);
                }
            }
            if ui.button("Close").clicked() {
                self.assets_import_open = false;
            }
            ui.label(
                egui::RichText::new(format!("into {}", self.assets_folder))
                    .weak()
                    .small(),
            );
        });
        ui.label(
            egui::RichText::new(
                "Supports .obj, .png, .jpg, .jpeg, .bmp, .nutscene, .lua and any other file - \
                 or drop files onto the window.",
            )
            .weak()
            .small(),
        );
    }

    fn assets_folder_tree_ui(&mut self, ui: &mut egui::Ui) {
        self.folder_drop_targets.clear();
        let mut action: Option<TreeAction> = None;
        egui::ScrollArea::vertical()
            .id_salt("assets-folder-tree")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                self.assets_tree_root_row(ui, &mut action);
                if self.assets_expanded.contains(ASSETS_ROOT) {
                    self.assets_tree_list(ui, ASSETS_ROOT, 1, &[], &mut action);
                }

                // Right-clicking the empty area below the tree creates folders
                // or imports into the folder currently selected in the tree.
                let blank = ui.available_rect_before_wrap();
                if blank.height() > 1.0 {
                    let response = ui.interact(
                        blank,
                        ui.id().with("assets-tree-context"),
                        egui::Sense::click(),
                    );
                    response.context_menu(|ui| {
                        ui.menu_button("Create", |ui| {
                            if ui.button("Folder").clicked() {
                                action = Some(TreeAction::Asset(AssetAction::NewFolder));
                                ui.close();
                            }
                            if ui.button("Scene").clicked() {
                                action = Some(TreeAction::Asset(AssetAction::NewScene));
                                ui.close();
                            }
                            if ui.button("Lua Script").clicked() {
                                action = Some(TreeAction::Asset(AssetAction::NewScript));
                                ui.close();
                            }
                            if ui.button("Animator Controller").clicked() {
                                action = Some(TreeAction::Asset(AssetAction::NewAnimator));
                                ui.close();
                            }
                        });
                        if ui.button("Import Asset...").clicked() {
                            action = Some(TreeAction::Asset(AssetAction::Import));
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("Refresh").clicked() {
                            action = Some(TreeAction::Asset(AssetAction::Refresh));
                            ui.close();
                        }
                    });
                }
            });
        if let Some(action) = action {
            self.apply_tree_action(action);
        }
    }

    /// The fixed `assets` root row at the top of the tree.
    fn assets_tree_root_row(&mut self, ui: &mut egui::Ui, action: &mut Option<TreeAction>) {
        let expanded = self.assets_expanded.contains(ASSETS_ROOT);
        let selected = self.assets_folder == ASSETS_ROOT;
        let has_children = !self.asset_catalog.entries_in_folder(ASSETS_ROOT).is_empty();
        let mut clicked = false;

        let row = ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            if has_children {
                let arrow = if expanded { "v" } else { ">" };
                if ui.small_button(arrow).clicked() {
                    self.toggle_asset_folder(ASSETS_ROOT);
                }
            } else {
                ui.add_space(14.0);
            }
            let response = ui.selectable_label(
                selected,
                egui::RichText::new("assets").color(egui::Color32::from_gray(230)),
            );
            if response.clicked() {
                clicked = true;
            }
            response.context_menu(|ui| {
                if ui.button("New Folder").clicked() {
                    *action = Some(TreeAction::NewFolderIn(ASSETS_ROOT.to_owned()));
                    ui.close();
                }
                if ui.button("Import Asset...").clicked() {
                    *action = Some(TreeAction::ImportInto(ASSETS_ROOT.to_owned()));
                    ui.close();
                }
                ui.separator();
                if ui.button("Refresh").clicked() {
                    *action = Some(TreeAction::Asset(AssetAction::Refresh));
                    ui.close();
                }
            });
        });

        if clicked {
            self.assets_navigate(ASSETS_ROOT);
        }
        self.register_folder_drop_target(ui, row.response.rect, ASSETS_ROOT);
    }

    /// Render one folder level of the tree, including its files.
    fn assets_tree_list(
        &mut self,
        ui: &mut egui::Ui,
        folder: &str,
        depth: usize,
        continues: &[bool],
        action: &mut Option<TreeAction>,
    ) {
        let children: Vec<AssetEntry> = self
            .asset_catalog
            .entries_in_folder(folder)
            .into_iter()
            .cloned()
            .collect();
        let count = children.len();
        for (index, entry) in children.iter().enumerate() {
            let is_last = index + 1 == count;
            self.assets_tree_row(ui, entry, depth, continues, is_last, action);
            if entry.kind == AssetKind::Folder
                && self.assets_expanded.contains(&entry.relative_path)
            {
                let mut next = continues.to_vec();
                next.push(!is_last);
                self.assets_tree_list(ui, &entry.relative_path, depth + 1, &next, action);
            }
        }
    }

    fn assets_tree_row(
        &mut self,
        ui: &mut egui::Ui,
        entry: &AssetEntry,
        depth: usize,
        continues: &[bool],
        is_last: bool,
        action: &mut Option<TreeAction>,
    ) {
        let is_folder = entry.kind == AssetKind::Folder;
        let path = entry.relative_path.clone();
        let has_children = is_folder && !self.asset_catalog.entries_in_folder(&path).is_empty();
        let expanded = self.assets_expanded.contains(&path);
        let selected = if is_folder {
            self.assets_folder == path
        } else {
            self.assets_selected.as_deref() == Some(path.as_str())
        };
        let label = if is_folder {
            Path::new(&path)
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or(&entry.name)
                .to_owned()
        } else {
            entry.name.clone()
        };
        let mut clicked = false;
        let mut double_clicked = false;

        let row = ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;

            let (indent_rect, _) = ui.allocate_exact_size(
                egui::vec2(depth as f32 * TREE_INDENT, TREE_ROW_HEIGHT),
                egui::Sense::hover(),
            );
            if depth > 0 {
                let painter = ui.painter();
                let stroke = egui::Stroke::new(1.0, TREE_LINE_COLOR);
                let left = indent_rect.left();
                let top = indent_rect.top();
                let bottom = indent_rect.bottom();
                let center = indent_rect.center().y;
                for level in 0..(depth - 1) {
                    if continues.get(level).copied().unwrap_or(false) {
                        let x = left + level as f32 * TREE_INDENT + TREE_INDENT * 0.5;
                        painter.vline(x, top..=bottom, stroke);
                    }
                }
                let x = left + (depth - 1) as f32 * TREE_INDENT + TREE_INDENT * 0.5;
                painter.vline(x, top..=center, stroke);
                painter.hline(x..=(x + TREE_INDENT * 0.5), center, stroke);
                if !is_last {
                    painter.vline(x, center..=bottom, stroke);
                }
            }

            if has_children {
                let arrow = if expanded { "v" } else { ">" };
                if ui.small_button(arrow).clicked() {
                    self.toggle_asset_folder(&path);
                }
            } else {
                ui.add_space(14.0);
            }

            let (marker, _) =
                ui.allocate_exact_size(egui::vec2(7.0, TREE_ROW_HEIGHT), egui::Sense::hover());
            ui.painter().rect_filled(
                egui::Rect::from_center_size(marker.center(), egui::vec2(7.0, 7.0)),
                1.5,
                asset_kind_color(entry.kind),
            );

            let color = if is_folder {
                egui::Color32::from_gray(228)
            } else {
                egui::Color32::from_gray(192)
            };
            let response = ui.selectable_label(selected, egui::RichText::new(&label).color(color));
            if response.clicked() {
                clicked = true;
            }
            if response.double_clicked() {
                double_clicked = true;
            }
            response.context_menu(|ui| {
                if is_folder {
                    if ui.button("New Folder").clicked() {
                        *action = Some(TreeAction::NewFolderIn(path.clone()));
                        ui.close();
                    }
                    if ui.button("Import Asset...").clicked() {
                        *action = Some(TreeAction::ImportInto(path.clone()));
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Rename").clicked() {
                        *action = Some(TreeAction::Rename(path.clone()));
                        ui.close();
                    }
                    if ui.button("Delete").clicked() {
                        *action = Some(TreeAction::Asset(AssetAction::Delete(path.clone())));
                        ui.close();
                    }
                } else {
                    if entry.kind == AssetKind::Script && ui.button("Open in Script IDE").clicked()
                    {
                        *action = Some(TreeAction::Asset(AssetAction::OpenInScriptIde(
                            path.clone(),
                        )));
                        ui.close();
                    }
                    if ui.button("Copy").clicked() {
                        *action = Some(TreeAction::Asset(AssetAction::Copy(path.clone())));
                        ui.close();
                    }
                    if ui.button("Duplicate").clicked() {
                        *action = Some(TreeAction::Asset(AssetAction::Duplicate(path.clone())));
                        ui.close();
                    }
                    if ui.button("Rename").clicked() {
                        *action = Some(TreeAction::Rename(path.clone()));
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Delete").clicked() {
                        *action = Some(TreeAction::Asset(AssetAction::Delete(path.clone())));
                        ui.close();
                    }
                }
            });
        });

        if double_clicked && !is_folder {
            self.assets_selected = Some(entry.relative_path.clone());
            self.inspector_asset_focus = true;
            self.assets_activate_entry(entry);
            return;
        }
        if clicked {
            if is_folder {
                self.assets_navigate(&entry.relative_path);
            } else {
                self.assets_selected = Some(entry.relative_path.clone());
                self.inspector_asset_focus = true;
            }
        }
        if is_folder {
            self.register_folder_drop_target(ui, row.response.rect, &entry.relative_path);
        }
    }

    /// Highlight folder rows while dragging and record them as drop targets.
    fn register_folder_drop_target(&mut self, ui: &egui::Ui, content: egui::Rect, folder: &str) {
        let rect = egui::Rect::from_min_max(
            egui::pos2(ui.max_rect().left(), content.top()),
            egui::pos2(ui.max_rect().right(), content.bottom()),
        );
        if self.dragged_asset.is_some()
            && ui
                .ctx()
                .pointer_latest_pos()
                .map(|pointer| rect.contains(pointer))
                .unwrap_or(false)
        {
            ui.painter().rect_stroke(
                rect,
                3.0,
                egui::Stroke::new(1.5, egui::Color32::from_rgb(120, 190, 255)),
                egui::StrokeKind::Inside,
            );
        }
        self.folder_drop_targets.push((rect, folder.to_owned()));
    }

    fn toggle_asset_folder(&mut self, folder: &str) {
        if self.assets_expanded.contains(folder) {
            self.assets_expanded.remove(folder);
        } else {
            self.assets_expanded.insert(folder.to_owned());
        }
    }

    fn apply_tree_action(&mut self, action: TreeAction) {
        match action {
            TreeAction::Asset(action) => self.apply_asset_action(action),
            TreeAction::Rename(path) => {
                if let Some(entry) = self.asset_catalog.find(&path).cloned() {
                    self.asset_rename_popup_buffer = entry.name.clone();
                    self.pending_asset_rename = Some(entry);
                }
            }
            TreeAction::NewFolderIn(folder) => {
                self.assets_folder = folder.clone();
                self.assets_expand_ancestors(&folder);
                self.assets_new_folder_open = true;
                self.assets_new_folder_name.clear();
            }
            TreeAction::ImportInto(folder) => {
                self.assets_folder = folder.clone();
                self.assets_expand_ancestors(&folder);
                self.open_import_dialog();
            }
        }
    }

    fn assets_grid_ui(&mut self, ui: &mut egui::Ui) {
        self.assets_grid_rect = Some(ui.max_rect());
        let search = self.assets_search.trim().to_ascii_lowercase();
        let particles_only = self.assets_particles_only;
        let materials_only = self.assets_materials_only;
        let characters_only = self.assets_characters_only;
        let filter_kind = if characters_only {
            Some(AssetKind::Character)
        } else if particles_only {
            Some(AssetKind::ParticleEffect)
        } else if materials_only {
            Some(AssetKind::Material)
        } else {
            None
        };
        let entries: Vec<AssetEntry> = if search.is_empty() && filter_kind.is_none() {
            self.asset_catalog
                .entries_in_folder(&self.assets_folder)
                .into_iter()
                .cloned()
                .collect()
        } else {
            self.asset_catalog
                .entries()
                .iter()
                .filter(|entry| filter_kind.map_or(true, |kind| entry.kind == kind))
                .filter(|entry| {
                    search.is_empty()
                        || entry.name.to_ascii_lowercase().contains(&search)
                        || entry.relative_path.to_ascii_lowercase().contains(&search)
                })
                .cloned()
                .collect()
        };

        let tile = self.asset_thumb_size;
        let mut double_clicked: Option<AssetEntry> = None;
        let mut asset_action: Option<AssetAction> = None;
        let can_paste = self.asset_clipboard.is_some();

        egui::ScrollArea::vertical()
            .id_salt("assets-grid")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if entries.is_empty() {
                    ui.add_space(12.0);
                    ui.weak(if search.is_empty() && filter_kind.is_none() {
                        "This folder is empty. Right-click here for New Folder or Import Asset..."
                    } else if search.is_empty() && characters_only {
                        "No characters in this folder."
                    } else if search.is_empty() && particles_only {
                        "No particle effects in this folder."
                    } else if search.is_empty() && materials_only {
                        "No materials in this folder."
                    } else {
                        "No assets match the search."
                    });
                } else {
                    // Lay tiles out row by row so every row can end with an
                    // invisible filler: the empty space to the right of a row
                    // is then right-clickable even when the row has tiles.
                    let tile_height = tile + 28.0;
                    let spacing = ui.spacing().item_spacing.x.max(1.0);
                    let grid_width = ui.available_width().max(tile);
                    let per_row =
                        (((grid_width + spacing) / (tile + spacing)).floor() as usize).max(1);

                    for row in entries.chunks(per_row) {
                        ui.horizontal(|ui| {
                            for entry in row {
                                let response = self.assets_tile_ui(ui, entry, tile);
                                if response.clicked() {
                                    self.assets_selected = Some(entry.relative_path.clone());
                                    self.inspector_asset_focus = true;
                                }
                                if response.secondary_clicked() {
                                    self.assets_selected = Some(entry.relative_path.clone());
                                    self.inspector_asset_focus = true;
                                }
                                if response.drag_started() {
                                    self.focused_panel = EditorPanel::Assets;
                                    self.assets_selected = Some(entry.relative_path.clone());
                                    // Keep the entity Inspector visible while dragging so
                                    // drop targets such as the Normal Map row stay alive.
                                    self.dragged_asset = Some(entry.clone());
                                }
                                if response.double_clicked() {
                                    double_clicked = Some(entry.clone());
                                }

                                let path = entry.relative_path.clone();
                                let is_texture = entry.kind == AssetKind::Texture2D;
                                let is_script = entry.kind == AssetKind::Script;
                                let has_selected_mesh = self.selected_entity_has_mesh();
                                response.context_menu(|ui| {
                                    if is_script && ui.button("Open in Script IDE").clicked() {
                                        asset_action =
                                            Some(AssetAction::OpenInScriptIde(path.clone()));
                                        ui.close();
                                    }
                                    if ui.button("Copy").clicked() {
                                        asset_action = Some(AssetAction::Copy(path.clone()));
                                        ui.close();
                                    }
                                    if ui.button("Duplicate").clicked() {
                                        asset_action = Some(AssetAction::Duplicate(path.clone()));
                                        ui.close();
                                    }
                                    if ui.button("Rename").clicked() {
                                        asset_action = Some(AssetAction::BeginRename(path.clone()));
                                        ui.close();
                                    }
                                    if is_texture {
                                        ui.separator();
                                        if ui.button("Generate Normal Map (Local AI)").clicked() {
                                            asset_action =
                                                Some(AssetAction::GenerateNormalMap(path.clone()));
                                            ui.close();
                                        }
                                        if ui
                                            .add_enabled(
                                                has_selected_mesh,
                                                egui::Button::new(
                                                    "Generate & Assign to Selected Entity",
                                                ),
                                            )
                                            .clicked()
                                        {
                                            asset_action =
                                                Some(AssetAction::GenerateAndAssignNormalMap(
                                                    path.clone(),
                                                ));
                                            ui.close();
                                        }
                                        if ui
                                            .add_enabled(
                                                has_selected_mesh,
                                                egui::Button::new(
                                                    "Assign as Normal Map to Selected Entity",
                                                ),
                                            )
                                            .clicked()
                                        {
                                            asset_action =
                                                Some(AssetAction::AssignNormalMap(path.clone()));
                                            ui.close();
                                        }
                                    }
                                    ui.separator();
                                    if ui.button("Delete").clicked() {
                                        asset_action = Some(AssetAction::Delete(path.clone()));
                                        ui.close();
                                    }
                                });
                            }

                            // Blank remainder of this row.
                            let remaining = ui.available_width();
                            if remaining > 1.0 {
                                let (_, response) = ui.allocate_exact_size(
                                    egui::vec2(remaining, tile_height),
                                    egui::Sense::click(),
                                );
                                response.context_menu(|ui| {
                                    assets_blank_context_menu(ui, can_paste, &mut asset_action);
                                });
                            }
                        });
                    }
                }

                // Blank space below the last row.
                let blank = ui.available_rect_before_wrap();
                if blank.height() > 1.0 {
                    let response = ui.interact(
                        blank,
                        ui.id().with("assets-grid-context"),
                        egui::Sense::click(),
                    );
                    response.context_menu(|ui| {
                        assets_blank_context_menu(ui, can_paste, &mut asset_action);
                    });
                }
            });

        if let Some(entry) = double_clicked {
            self.assets_selected = Some(entry.relative_path.clone());
            self.inspector_asset_focus = true;
            self.assets_activate_entry(&entry);
        }
        if let Some(action) = asset_action {
            self.apply_asset_action(action);
        }

        if self.dragged_hierarchy_entity.is_some() {
            let rect = ui.max_rect();
            ui.painter().rect_stroke(
                rect,
                4.0,
                egui::Stroke::new(2.0, egui::Color32::from_rgb(120, 200, 255)),
                egui::StrokeKind::Inside,
            );
            ui.painter().text(
                egui::pos2(rect.center().x, rect.top() + 12.0),
                egui::Align2::CENTER_TOP,
                "Drop to save as .nutprefab",
                egui::FontId::proportional(13.0),
                egui::Color32::from_rgb(150, 220, 255),
            );
        }
    }

    fn assets_list_ui(&mut self, ui: &mut egui::Ui) {
        self.assets_grid_rect = Some(ui.max_rect());
        let search = self.assets_search.trim().to_ascii_lowercase();
        let filter_kind = if self.assets_characters_only {
            Some(AssetKind::Character)
        } else if self.assets_particles_only {
            Some(AssetKind::ParticleEffect)
        } else if self.assets_materials_only {
            Some(AssetKind::Material)
        } else {
            None
        };
        let entries: Vec<AssetEntry> = if search.is_empty() && filter_kind.is_none() {
            self.asset_catalog
                .entries_in_folder(&self.assets_folder)
                .into_iter()
                .cloned()
                .collect()
        } else {
            self.asset_catalog
                .entries()
                .iter()
                .filter(|entry| filter_kind.map_or(true, |kind| entry.kind == kind))
                .filter(|entry| {
                    search.is_empty()
                        || entry.name.to_ascii_lowercase().contains(&search)
                        || entry.relative_path.to_ascii_lowercase().contains(&search)
                })
                .cloned()
                .collect()
        };
        let mut double_clicked: Option<AssetEntry> = None;
        let mut asset_action: Option<AssetAction> = None;
        egui::ScrollArea::vertical()
            .id_salt("assets-list")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if entries.is_empty() {
                    ui.add_space(12.0);
                    ui.weak("No assets match the current folder/search.");
                }
                for entry in &entries {
                    let label = format!("{}    {}", entry.name, entry.kind.label());
                    let selected = self.assets_selected.as_deref() == Some(&entry.relative_path);
                    let response = ui.selectable_label(selected, label);
                    if response.clicked() {
                        self.assets_selected = Some(entry.relative_path.clone());
                        self.inspector_asset_focus = true;
                    }
                    if response.double_clicked() {
                        double_clicked = Some(entry.clone());
                    }
                    let path = entry.relative_path.clone();
                    let is_script = entry.kind == AssetKind::Script;
                    response.context_menu(|ui| {
                        if is_script && ui.button("Open in Script IDE").clicked() {
                            asset_action = Some(AssetAction::OpenInScriptIde(path.clone()));
                            ui.close();
                        }
                        if ui.button("Copy").clicked() {
                            asset_action = Some(AssetAction::Copy(path.clone()));
                            ui.close();
                        }
                        if ui.button("Duplicate").clicked() {
                            asset_action = Some(AssetAction::Duplicate(path.clone()));
                            ui.close();
                        }
                        if ui.button("Rename").clicked() {
                            asset_action = Some(AssetAction::BeginRename(path.clone()));
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("Delete").clicked() {
                            asset_action = Some(AssetAction::Delete(path.clone()));
                            ui.close();
                        }
                    });
                    ui.label(egui::RichText::new(&entry.relative_path).weak().small());
                    ui.separator();
                }
            });
        if let Some(entry) = double_clicked {
            self.assets_selected = Some(entry.relative_path.clone());
            self.inspector_asset_focus = true;
            self.assets_activate_entry(&entry);
        }
        if let Some(action) = asset_action {
            self.apply_asset_action(action);
        }
    }

    /// One Unity-style asset tile with a visual thumbnail and type badge.
    fn assets_tile_ui(
        &mut self,
        ui: &mut egui::Ui,
        entry: &AssetEntry,
        size: f32,
    ) -> egui::Response {
        let tile_size = egui::vec2(size, size + 28.0);
        let (rect, response) = ui.allocate_exact_size(tile_size, egui::Sense::click_and_drag());
        let ctx = ui.ctx().clone();
        let selected = self.assets_selected.as_deref() == Some(entry.relative_path.as_str());
        let hovered = response.hovered();

        let fill = if selected {
            egui::Color32::from_rgb(48, 80, 124)
        } else if hovered {
            egui::Color32::from_rgb(54, 58, 66)
        } else {
            egui::Color32::from_rgb(38, 41, 47)
        };
        let border = if selected {
            egui::Color32::from_rgb(96, 160, 240)
        } else {
            egui::Color32::from_rgb(56, 60, 68)
        };
        let painter = ui.painter();
        painter.rect_filled(rect, 4.0, fill);
        painter.rect_stroke(
            rect,
            4.0,
            egui::Stroke::new(1.0, border),
            egui::StrokeKind::Inside,
        );

        let image_rect = egui::Rect::from_min_size(
            rect.min + egui::vec2(5.0, 5.0),
            egui::vec2(size - 10.0, size - 10.0),
        );
        if let Some(texture) = self.asset_thumbnails.thumbnail(&ctx, entry) {
            painter.image(
                texture.id(),
                image_rect,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                egui::Color32::WHITE,
            );
        }

        let badge = entry.kind.badge();
        let badge_width = 8.0 + badge.len() as f32 * 6.0;
        let badge_rect = egui::Rect::from_min_size(
            egui::pos2(
                image_rect.right() - badge_width - 4.0,
                image_rect.bottom() - 18.0,
            ),
            egui::vec2(badge_width, 14.0),
        );
        painter.rect_filled(
            badge_rect,
            3.0,
            egui::Color32::from_rgba_unmultiplied(12, 14, 18, 190),
        );
        painter.text(
            badge_rect.center(),
            egui::Align2::CENTER_CENTER,
            badge,
            egui::FontId::monospace(9.0),
            egui::Color32::from_gray(220),
        );

        let max_chars = ((size / 6.5) as usize).max(6);
        let renaming = self.assets_renaming.as_deref() == Some(entry.relative_path.as_str());
        if renaming {
            let edit_rect = egui::Rect::from_min_size(
                egui::pos2(rect.left() + 4.0, rect.bottom() - 25.0),
                egui::vec2(size - 8.0, 22.0),
            );
            let response = ui.put(
                edit_rect,
                egui::TextEdit::singleline(&mut self.asset_rename_buffer)
                    .font(egui::FontId::proportional(12.0)),
            );
            if self.asset_rename_focus {
                response.request_focus();
                self.asset_rename_focus = false;
            }
            let entered = ui.input(|input| input.key_pressed(egui::Key::Enter));
            let cancelled = ui.input(|input| input.key_pressed(egui::Key::Escape));
            if cancelled {
                self.assets_renaming = None;
            } else if entered || response.lost_focus() {
                let new_name = self.asset_rename_buffer.trim().to_owned();
                self.assets_renaming = None;
                if !new_name.is_empty() {
                    self.rename_asset_entry(&entry.relative_path, &new_name);
                }
            }
        } else {
            let label = truncate_label(&entry.name, max_chars);
            painter.text(
                egui::pos2(rect.center().x, rect.bottom() - 12.0),
                egui::Align2::CENTER_CENTER,
                label,
                egui::FontId::proportional(12.0),
                egui::Color32::from_gray(226),
            );
        }

        if hovered {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        response.on_hover_text(&entry.relative_path)
    }

    /// Double-click behavior for an asset tile.
    fn assets_activate_entry(&mut self, entry: &AssetEntry) {
        match entry.kind {
            AssetKind::Folder => self.assets_navigate(&entry.relative_path),
            AssetKind::Scene => {
                if self.play_state == PlayState::Stopped {
                    self.open_scene_asset(&entry.relative_path);
                } else {
                    self.logs
                        .warn("[Assets] Stop Play Mode before opening a scene");
                }
            }
            AssetKind::Model3D => self.spawn_model_asset(&entry.relative_path),
            AssetKind::Character => self.spawn_character_asset(&entry.relative_path, None),
            AssetKind::Texture2D => self.spawn_sprite_asset(&entry.relative_path),
            AssetKind::ParticleEffect => self.spawn_particle_asset(&entry.relative_path),
            AssetKind::Prefab => self.spawn_prefab_asset(&entry.relative_path, None),
            AssetKind::Material => {}
            AssetKind::Animator => self.open_animator_asset(&entry.relative_path),
            AssetKind::Script => self.open_script_in_ide(&entry.relative_path),
            AssetKind::Other => {}
        }
    }

    fn project_root(&self) -> PathBuf {
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
    }

    /// Open a `.lua` asset in the built-in Script IDE and focus its window.
    fn open_script_in_ide(&mut self, path: &str) {
        let root = self.project_root();
        let relative = if Path::new(path).is_absolute() {
            match Path::new(path).strip_prefix(&root) {
                Ok(relative) => relative.to_string_lossy().replace('\\', "/"),
                Err(_) => {
                    self.logs.error(format!(
                        "[Script IDE] Script is outside the project root: {path}"
                    ));
                    return;
                }
            }
        } else {
            path.to_owned()
        };
        match self.script_ide.open_file(&root, &relative) {
            Ok(()) => {
                self.script_ide.error = None;
                self.script_ide.status.replace(format!("Opened {relative}"));
                self.request_script_ide_window();
            }
            Err(error) => {
                self.script_ide.status = Some(error.clone());
                self.logs.error(format!("[Script IDE] {error}"));
            }
        }
    }

    /// Poll model-fetch and agent worker channels without blocking rendering.
    fn poll_script_ide_workers(&mut self) {
        let root = self.project_root();
        if self.script_ide.settings_dirty
            && self
                .script_ide
                .settings_save_at
                .is_none_or(|instant| instant.elapsed() >= Duration::from_millis(450))
        {
            match self.script_ide.settings.save(&root) {
                Ok(()) => {
                    self.script_ide.settings_dirty = false;
                    self.script_ide.settings_save_at = None;
                }
                Err(error) => {
                    self.script_ide.error = Some(error.clone());
                    self.logs.warn(format!("[AI Settings] {error}"));
                    self.script_ide.settings_dirty = false;
                }
            }
        }
        let provider = self.script_ide.settings.provider;
        let key = self.script_ide.settings.api_key(provider).to_owned();
        let auto_fetch_due = self
            .script_ide
            .api_edit_at
            .is_some_and(|instant| instant.elapsed() >= Duration::from_millis(700));
        let can_auto_fetch = !key.trim().is_empty() || !provider.requires_api_key();
        if auto_fetch_due
            && can_auto_fetch
            && !self.script_ide.fetching_models
            && !self.script_ide.agent_running
            && self.script_ide.last_auto_fetch_key != key
        {
            self.start_model_fetch();
        }
        if self.script_ide.poll_model_fetch() {
            let _ = self.script_ide.settings.save(&root);
            self.script_ide.refresh_explorer(&root);
        }
        let effect = self.script_ide.poll_agent();
        for (path, previous_content) in effect.file_updates {
            self.script_ide.record_ai_snapshot(&path, previous_content);
        }
        if let Some(snapshot) = effect.scene_snapshot {
            self.edit_history
                .checkpoint(&self.scene, self.selected_entity);
            let editor_camera = self.scene.camera.clone();
            self.scene = Scene::from_snapshot(snapshot);
            self.scene.camera = editor_camera;
            self.scene.update_world_transforms();
            self.normalize_selection();
            self.expanded_entities
                .retain(|id| self.scene.find_by_id(*id).is_some());
            self.mark_dirty();
            self.logs
                .info("[AI] Applied scene changes from agent tools");
        }
        if !effect.changed_paths.is_empty() {
            for path in effect.changed_paths {
                self.script_ide.reload_open_path(&root, &path);
                self.logs.info(format!("[Script IDE] AI updated {path}"));
            }
            self.refresh_assets();
            self.script_ide.refresh_explorer(&root);
        }
        if effect.finished {
            if self.script_ide.error.is_none() {
                self.script_ide.status = Some("Agent finished.".to_owned());
            }
            let _ = self.script_ide.settings.save(&root);
            self.script_ide.refresh_explorer(&root);
        }
    }

    fn save_script_ide_settings(&mut self) {
        let root = self.project_root();
        if let Err(error) = self.script_ide.settings.save(&root) {
            self.script_ide.error = Some(error.clone());
            self.logs.warn(format!("[AI Settings] {error}"));
        } else {
            self.script_ide.settings_dirty = false;
            self.script_ide.settings_save_at = None;
        }
    }

    fn start_model_fetch(&mut self) {
        if self.script_ide.fetching_models {
            return;
        }
        let provider = self.script_ide.settings.provider;
        let key = self.script_ide.settings.api_key(provider).trim().to_owned();
        if key.is_empty() && provider.requires_api_key() {
            let message = format!("{} requires an API key", provider.label());
            self.script_ide.model_fetch_status = Some(Err(message));
            return;
        }
        let custom = self
            .script_ide
            .settings
            .base_url(provider)
            .trim()
            .to_owned();
        let custom = (!custom.is_empty()).then_some(custom);
        self.script_ide.fetching_models = true;
        self.script_ide.error = None;
        self.script_ide.model_fetch_status = None;
        self.script_ide.last_auto_fetch_key = key.clone();
        let (sender, receiver) = std::sync::mpsc::channel();
        self.script_ide.fetch_receiver = Some(receiver);
        self.logs
            .info(format!("[AI] Fetching {} models...", provider.label()));
        std::thread::spawn(move || {
            let result = nuts_core::fetch_available_models(provider, &key, custom.as_deref());
            let _ = sender.send((provider, result));
        });
        self.save_script_ide_settings();
    }

    fn save_active_script(&mut self, hot_reload: bool) {
        let root = self.project_root();
        match self.script_ide.save_active(&root) {
            Ok(Some(path)) => {
                self.logs.info(format!("[Script IDE] Saved {path}"));
                self.script_ide.status = Some(format!("Saved {path}"));
                self.refresh_assets();
                self.script_ide.refresh_explorer(&root);
                if hot_reload {
                    if let Some(runtime) = self.script_runtime.as_mut() {
                        let logs = runtime.reload_all(&mut self.scene, &self.input);
                        self.flush_script_logs(logs);
                        self.script_ide.status = Some(format!("Saved & hot-reloaded {path}"));
                    } else {
                        self.logs
                            .warn("[Script IDE] Start Play Mode to hot-reload running scripts");
                        self.script_ide.status =
                            Some("Saved. Start Play Mode to hot-reload live scripts.".to_owned());
                    }
                }
            }
            Ok(None) => {
                self.script_ide.status = Some("No script is open.".to_owned());
            }
            Err(error) => {
                self.script_ide.error = Some(error.clone());
                self.logs.error(format!("[Script IDE] {error}"));
            }
        }
    }

    fn create_script_ide_file(&mut self, requested_name: &str) {
        let root = self.project_root();
        let mut stem = requested_name.trim().trim_end_matches(".lua").to_owned();
        if stem.is_empty() {
            stem = "new_script".to_owned();
        }
        stem = stem
            .chars()
            .map(|ch| {
                if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | ' ') {
                    ch
                } else {
                    '_'
                }
            })
            .collect();
        let scripts = root.join("assets/scripts");
        if let Err(error) = fs::create_dir_all(&scripts) {
            self.script_ide.error = Some(format!("Could not create assets/scripts: {error}"));
            return;
        }
        let mut relative = format!("assets/scripts/{stem}.lua");
        let mut suffix = 2;
        while root.join(&relative).exists() {
            relative = format!("assets/scripts/{stem}_{suffix}.lua");
            suffix += 1;
        }
        let content =
            format!("-- {stem}\n\nfunction on_start(id)\nend\n\nfunction on_update(id, dt)\nend\n");
        let path = root.join(&relative);
        if let Err(error) = fs::write(&path, content) {
            self.script_ide.error = Some(format!("Could not create {relative}: {error}"));
            return;
        }
        self.logs.info(format!("[Script IDE] Created {relative}"));
        self.refresh_assets();
        self.script_ide.refresh_explorer(&root);
        self.open_script_in_ide(&relative);
        self.script_ide.new_script_open = false;
        self.script_ide.new_script_name.clear();
    }

    fn jump_to_script_error(&mut self, path: &str, line: usize) {
        self.open_script_in_ide(path);
        self.script_ide.jump_line = Some(line.max(1));
        self.script_ide.pending_scroll_line = Some(line.max(1));
        self.script_ide.find_message = Some(format!("Jumped to {path}:{line}"));
        self.request_script_ide_window();
    }

    fn fix_script_error_with_ai(&mut self, path: &str, line: usize, message: &str) {
        self.open_script_in_ide(path);
        self.request_script_ide_window();
        let root = self.project_root();
        let content = fs::read_to_string(root.join(path)).unwrap_or_default();
        let scene_context = nuts_core::summarize_scene(&self.scene);
        let prompt = format!(
            "Fix this live Lua runtime error.\n\nScript: {path}\nLine: {line}\nConsole error:\n{message}\n\nCurrent script content:\n```lua\n{content}\n```\n\nActive scene context:\n{scene_context}\n\nRead the project symbol map and relevant files, apply the smallest safe fix, and verify it with test_script_in_sandbox. Do not stop until the error is fixed or you explain a concrete blocker."
        );
        self.script_ide.prompt = prompt;
        self.script_ide.status = Some(format!("Sent {path}:{line} to AI for repair"));
        self.logs
            .info(format!("[AI] Fix-with-AI requested for {path}:{line}"));
        if !self.script_ide.agent_running {
            self.start_agent_chat();
        }
    }

    fn start_agent_chat(&mut self) {
        if self.script_ide.agent_running {
            return;
        }
        let prompt = self.script_ide.prompt.trim().to_owned();
        if prompt.is_empty() {
            self.script_ide.status = Some("Enter a prompt for the AI Agent.".to_owned());
            return;
        }
        let provider = self.script_ide.settings.provider;
        let api_key = self.script_ide.settings.api_key(provider).trim().to_owned();
        if api_key.is_empty() && provider.requires_api_key() {
            self.script_ide.error = Some(format!("{} requires an API key", provider.label()));
            return;
        }
        let model = self.script_ide.active_model();
        if model.id.trim().is_empty() {
            self.script_ide.error = Some("Select or fetch a model first.".to_owned());
            return;
        }
        let history = self
            .script_ide
            .chat_entries
            .iter()
            .filter_map(|entry| match entry {
                script_ide::AiChatEntry::User(content) => Some(nuts_core::AgentHistoryMessage {
                    role: "user".to_owned(),
                    content: content.clone(),
                }),
                script_ide::AiChatEntry::Assistant(content) => {
                    Some(nuts_core::AgentHistoryMessage {
                        role: "assistant".to_owned(),
                        content: content.clone(),
                    })
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        let active_script_path = self.script_ide.active_tab().map(|tab| tab.path.clone());
        let active_script_content = self.script_ide.active_tab().map(|tab| tab.text.clone());
        let scene_summary = Some(nuts_core::summarize_scene(&self.scene));
        let scene_snapshot = Some(self.scene.snapshot());
        let mut console_errors = self
            .logs
            .iter()
            .rev()
            .take(120)
            .map(|entry| {
                let level = match entry.level {
                    LogLevel::Info => "INFO",
                    LogLevel::Warn => "WARN",
                    LogLevel::Error => "ERROR",
                };
                format!("[{level}] {}", entry.message)
            })
            .collect::<Vec<_>>();
        console_errors.reverse();
        let sandbox_runner = nuts_scripting::agent_sandbox_runner();
        let root = self.project_root();
        let (sender, receiver) = std::sync::mpsc::channel();
        let panic_sender = sender.clone();
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let worker_cancel = cancel.clone();
        let custom_base = self
            .script_ide
            .settings
            .base_url(provider)
            .trim()
            .to_owned();
        let custom_base = (!custom_base.is_empty()).then_some(custom_base);
        let request = nuts_core::AgentRunRequest {
            provider,
            api_key,
            custom_base_url: custom_base,
            model,
            project_root: root,
            scene_summary,
            scene_snapshot,
            console_errors,
            sandbox_runner: Some(sandbox_runner),
            active_script_path,
            active_script_content,
            include_context: self.script_ide.include_context,
            history,
            prompt: prompt.clone(),
            events: sender,
            cancel: worker_cancel,
        };
        self.script_ide
            .chat_entries
            .push(script_ide::AiChatEntry::User(prompt));
        self.script_ide.prompt.clear();
        self.script_ide.agent_running = true;
        self.script_ide.error = None;
        self.script_ide.chat_receiver = Some(receiver);
        self.script_ide.stop_flag = Some(cancel);
        self.script_ide.status = Some("AI Agent is working...".to_owned());
        self.save_script_ide_settings();
        std::thread::spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                nuts_core::run_agent_session(request);
            }));
            if let Err(payload) = result {
                let panic = payload
                    .downcast_ref::<&str>()
                    .map(|value| (*value).to_owned())
                    .or_else(|| payload.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "unknown panic".to_owned());
                let _ = panic_sender.send(nuts_core::AgentEvent::Error(format!(
                    "AI worker crashed: {panic}"
                )));
            }
        });
    }

    fn apply_lua_to_active_script(&mut self, code: &str) {
        let Some(tab) = self.script_ide.active_tab_mut() else {
            self.script_ide.status = Some("Open a Lua script first.".to_owned());
            return;
        };
        tab.text = code.to_owned();
        tab.syntax_error = script_ide::verify_lua(code).err();
        self.script_ide.status = Some(format!("Applied code to {}", tab.path));
    }

    fn apply_script_ide_actions(&mut self, root: &Path, actions: ScriptIdeActions) {
        if let Some(path) = actions.open_path {
            self.open_script_in_ide(&path);
        }
        if let Some(name) = actions.create_script {
            self.create_script_ide_file(&name);
        }
        if actions.save {
            self.save_active_script(false);
        }
        if actions.save_and_reload {
            self.save_active_script(true);
        }
        if let Some(path) = actions.accept_ai {
            self.script_ide.accept_ai_changes(&path);
            self.script_ide.status = Some(format!("Accepted AI changes in {path}"));
        }
        if let Some(path) = actions.revert_ai {
            match self.script_ide.revert_ai_changes(root, &path) {
                Ok(path) => {
                    self.script_ide.status = Some(format!("Reverted AI changes in {path}"));
                    self.script_ide.refresh_explorer(root);
                }
                Err(error) => {
                    self.script_ide.error = Some(error.clone());
                    self.logs.error(format!("[Script IDE] {error}"));
                }
            }
        }
        if actions.verify {
            self.script_ide.verify_active();
            if let Some(error) = self
                .script_ide
                .active_tab()
                .and_then(|tab| tab.syntax_error.clone())
            {
                self.logs.warn(format!("[Script IDE] {error}"));
            }
        }
        if actions.refresh_explorer {
            self.script_ide.refresh_explorer(root);
        }
        if actions.fetch_models {
            self.start_model_fetch();
        }
        if actions.reset_chat {
            if self.script_ide.agent_running {
                self.script_ide.stop_agent();
            }
            self.script_ide.reset_chat();
        }
        if actions.stop_agent {
            self.script_ide.stop_agent();
            self.script_ide.status = Some("Agent stopped.".to_owned());
        }
        if actions.send_prompt {
            self.start_agent_chat();
        }
        if let Some(code) = actions.apply_lua {
            self.apply_lua_to_active_script(&code);
        }
    }

    /// Full layout for the standalone Script IDE window.
    fn script_ide_window_ui(&mut self, ui: &mut egui::Ui) {
        let root = self.project_root();
        self.script_ide.ensure_explorer_fresh(&root);
        let mut actions = ScriptIdeActions::default();

        egui::Panel::top("ide_top_bar")
            .exact_size(36.0)
            .show(ui, |ui| self.ide_top_bar_ui(ui, &mut actions));
        egui::Panel::bottom("ide_status_bar")
            .exact_size(22.0)
            .show(ui, |ui| self.ide_status_bar_ui(ui));
        egui::Panel::right("ide_ai_panel")
            .resizable(true)
            .default_size(360.0)
            .min_size(290.0)
            .max_size(580.0)
            .show(ui, |ui| self.script_ide_ai_ui(ui, &root, &mut actions));
        egui::Panel::left("ide_explorer_panel")
            .resizable(true)
            .default_size(230.0)
            .min_size(170.0)
            .max_size(400.0)
            .show(ui, |ui| {
                self.script_ide_explorer_ui(ui, &root, &mut actions)
            });
        egui::CentralPanel::default()
            .frame(
                egui::Frame::NONE
                    .fill(egui::Color32::from_rgb(23, 25, 31))
                    .inner_margin(6.0),
            )
            .show(ui, |ui| self.script_ide_editor_ui(ui, &mut actions));

        if self.script_ide.show_api_reference {
            let mut open = true;
            egui::Window::new("Lua API Reference")
                .open(&mut open)
                .default_width(560.0)
                .default_height(620.0)
                .resizable(true)
                .show(ui.ctx(), |ui| {
                    egui::ScrollArea::both()
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(script_ide::LUA_API_REFERENCE).monospace(),
                                )
                                .selectable(true),
                            );
                        });
                });
            self.script_ide.show_api_reference = open;
        }
        if self.script_ide.show_ai_diff {
            let previous = self
                .script_ide
                .active_tab()
                .and_then(|tab| self.script_ide.ai_pending_snapshots.get(&tab.path))
                .cloned();
            let current = self
                .script_ide
                .active_tab()
                .map(|tab| tab.text.clone())
                .unwrap_or_default();
            if let Some(previous) = previous {
                let mut open = true;
                egui::Window::new("AI Diff")
                    .open(&mut open)
                    .default_width(720.0)
                    .default_height(480.0)
                    .resizable(true)
                    .show(ui.ctx(), |ui| {
                        egui::ScrollArea::both()
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(script_ide::diff_preview(
                                            &previous, &current,
                                        ))
                                        .monospace(),
                                    )
                                    .selectable(true),
                                );
                            });
                    });
                self.script_ide.show_ai_diff = open;
            } else {
                self.script_ide.show_ai_diff = false;
            }
        }
        self.apply_script_ide_actions(&root, actions);
        if self.script_ide.agent_running || self.script_ide.fetching_models {
            ui.ctx().request_repaint();
        }
    }

    fn ide_top_bar_ui(&mut self, ui: &mut egui::Ui, actions: &mut ScriptIdeActions) {
        let state = &mut self.script_ide;
        if ui.input_mut(|input| input.consume_key(egui::Modifiers::COMMAND, egui::Key::F)) {
            state.show_find_replace = !state.show_find_replace;
        }
        let ctrl_s = ui.input(|input| input.modifiers.command && input.key_pressed(egui::Key::S));
        if ctrl_s && ui.ctx().text_edit_focused() {
            actions.save = true;
        }
        let has_tabs = !state.open_tabs.is_empty();
        ui.horizontal_centered(|ui| {
            ui.label(egui::RichText::new("Lua Script IDE").strong());
            ui.separator();
            if ui
                .add_enabled(has_tabs, egui::Button::new("Save").small())
                .on_hover_text("Ctrl+S")
                .clicked()
            {
                actions.save = true;
            }
            if ui
                .add_enabled(has_tabs, egui::Button::new("Hot-Reload").small())
                .clicked()
            {
                actions.save_and_reload = true;
            }
            if ui
                .add_enabled(has_tabs, egui::Button::new("Check").small())
                .clicked()
            {
                actions.verify = true;
            }
            if ui.small_button("Find").clicked() {
                state.show_find_replace = !state.show_find_replace;
            }
            if ui
                .add_enabled(has_tabs, egui::Button::new("Ask AI").small())
                .clicked()
            {
                if let Some(tab) = state.active_tab() {
                    let snippet = script_ide::selection_or_function(
                        &tab.text,
                        tab.selection,
                        tab.cursor_char,
                    );
                    let start_line = tab
                        .text
                        .chars()
                        .take(
                            tab.selection
                                .map(|(start, _)| start)
                                .unwrap_or(tab.cursor_char),
                        )
                        .filter(|ch| *ch == '\n')
                        .count()
                        + 1;
                    let quoted = format!(
                        "Selected code from {} around line {}:\n```lua\n{}\n```\n\n",
                        tab.path, start_line, snippet
                    );
                    let path = tab.path.clone();
                    state.prompt.push_str(&quoted);
                    state.status = Some(format!("Added selection from {path} to the AI prompt"));
                }
            }
            if ui.small_button("API Docs").clicked() {
                state.show_api_reference = true;
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if let Some(error) = state
                    .active_tab()
                    .and_then(|tab| tab.syntax_error.as_deref())
                {
                    let line = script_ide::lua_error_line(error)
                        .map(|line| format!("Line {line}"))
                        .unwrap_or_else(|| "Error".to_owned());
                    ui.label(
                        egui::RichText::new(format!("Error: {line}"))
                            .color(egui::Color32::from_rgb(240, 110, 110))
                            .small(),
                    );
                } else if has_tabs {
                    ui.label(
                        egui::RichText::new("Syntax OK")
                            .color(egui::Color32::from_rgb(112, 210, 140))
                            .small(),
                    );
                }
            });
        });
    }

    fn ide_status_bar_ui(&mut self, ui: &mut egui::Ui) {
        let state = &self.script_ide;
        ui.horizontal_centered(|ui| {
            if let Some(path) = state.active_tab().map(|tab| tab.path.as_str()) {
                ui.label(egui::RichText::new(truncate_chars(path, 70)).small().weak());
            } else {
                ui.label(egui::RichText::new("No script open").small().weak());
            }
            if let Some(status) = &state.status {
                ui.separator();
                ui.label(
                    egui::RichText::new(truncate_chars(status, 90))
                        .small()
                        .color(egui::Color32::from_rgb(150, 180, 210)),
                );
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if let Some(error) = &state.error {
                    ui.label(
                        egui::RichText::new(truncate_chars(error, 80))
                            .small()
                            .color(egui::Color32::from_rgb(240, 115, 115)),
                    );
                } else {
                    ui.label(
                        egui::RichText::new(format!(
                            "{} \u{2022} ${:.4}",
                            state.settings.provider.label(),
                            state.cost.total_cost_usd
                        ))
                        .small()
                        .weak(),
                    );
                }
            });
        });
    }

    fn script_ide_explorer_ui(
        &mut self,
        ui: &mut egui::Ui,
        root: &Path,
        actions: &mut ScriptIdeActions,
    ) {
        ui.heading("Project");
        ui.horizontal(|ui| {
            let show_all = self.script_ide.explorer_show_all;
            if ui.selectable_label(!show_all, "Scripts").clicked() {
                self.script_ide.explorer_show_all = false;
            }
            if ui.selectable_label(show_all, "All").clicked() {
                self.script_ide.explorer_show_all = true;
            }
            if ui.small_button("Refresh").clicked() {
                actions.refresh_explorer = true;
            }
        });
        ui.add(
            egui::TextEdit::singleline(&mut self.script_ide.explorer_filter)
                .hint_text("Filter files...")
                .desired_width(f32::INFINITY),
        );
        ui.horizontal_wrapped(|ui| {
            if ui.button("+ New Script").clicked() {
                self.script_ide.new_script_open = true;
                self.script_ide.new_script_name.clear();
            }
        });
        if self.script_ide.new_script_open {
            ui.horizontal(|ui| {
                let response = ui.add(
                    egui::TextEdit::singleline(&mut self.script_ide.new_script_name)
                        .hint_text("player_controller")
                        .desired_width(135.0),
                );
                let submitted =
                    response.lost_focus() && ui.input(|input| input.key_pressed(egui::Key::Enter));
                if ui.button("Create").clicked() || submitted {
                    let name = if self.script_ide.new_script_name.trim().is_empty() {
                        "new_script".to_owned()
                    } else {
                        self.script_ide.new_script_name.clone()
                    };
                    actions.create_script = Some(name);
                }
                if ui.small_button("x").clicked() {
                    self.script_ide.new_script_open = false;
                }
            });
        }
        let selected_tree = filter_script_ide_tree(
            &self.script_ide.explorer_tree,
            &self.script_ide.explorer_filter,
            !self.script_ide.explorer_show_all,
        );
        let mut selected = self.script_ide.explorer_selected.clone();
        let mut open_file = None;
        egui::ScrollArea::vertical()
            .id_salt("script-ide-project-tree")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                script_ide_tree_ui(ui, &selected_tree, &mut selected, &mut open_file);
            });
        self.script_ide.explorer_selected = selected;
        if let Some(path) = open_file {
            actions.open_path = Some(path);
        }
        ui.separator();
        if let Some(error) = &self.script_ide.error {
            ui.label(
                egui::RichText::new(error)
                    .color(egui::Color32::from_rgb(240, 115, 115))
                    .small(),
            );
        }
        if let Some(status) = &self.script_ide.status {
            ui.label(
                egui::RichText::new(status)
                    .color(egui::Color32::from_rgb(145, 180, 210))
                    .small(),
            );
        }
        ui.label(
            egui::RichText::new(format!("Root: {}", root.display()))
                .weak()
                .small(),
        );
    }

    fn script_ide_editor_ui(&mut self, ui: &mut egui::Ui, actions: &mut ScriptIdeActions) {
        let state = &mut self.script_ide;
        let mut activate: Option<usize> = None;
        let mut close: Option<usize> = None;
        ui.horizontal_wrapped(|ui| {
            for (index, tab) in state.open_tabs.iter().enumerate() {
                let name = Path::new(&tab.path)
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or(&tab.path);
                let label = if tab.is_dirty() {
                    format!("{name} *")
                } else {
                    name.to_owned()
                };
                let active = state.active_tab == index;
                if ui.selectable_label(active, label).clicked() {
                    activate = Some(index);
                }
                if ui.small_button("x").on_hover_text("Close").clicked() {
                    close = Some(index);
                }
            }
        });
        if let Some(index) = activate {
            state.active_tab = index;
        }
        if let Some(index) = close {
            state.close_tab(index);
        }
        ui.separator();
        // Debounced diagnostics: no syntax verification on every keystroke.
        let now = Instant::now();
        let mut diagnostic_status = None;
        if let Some(tab) = state.active_tab_mut() {
            if let Some(due) = tab.diagnostics_at {
                if due <= now {
                    tab.syntax_error = script_ide::verify_lua(&tab.text).err();
                    tab.error_line = tab
                        .syntax_error
                        .as_deref()
                        .and_then(script_ide::lua_error_line);
                    tab.diagnostics_at = None;
                    diagnostic_status = Some(match &tab.syntax_error {
                        Some(error) => format!("X {}", script_ide::format_lua_error(error)),
                        None => "Syntax OK".to_owned(),
                    });
                } else {
                    ui.ctx().request_repaint_after(due - now);
                }
            }
        }
        if let Some(status) = diagnostic_status {
            state.status = Some(status);
        }

        let active_path = state.active_tab().map(|tab| tab.path.clone());
        let previous = active_path
            .as_ref()
            .and_then(|path| state.ai_pending_snapshots.get(path).cloned());
        if let Some(previous) = previous.as_ref() {
            egui::Frame::NONE
                .fill(egui::Color32::from_rgb(30, 48, 38))
                .inner_margin(7.0)
                .corner_radius(4.0)
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            egui::RichText::new("AI Agent modified this script")
                                .color(egui::Color32::from_rgb(130, 230, 160))
                                .strong(),
                        );
                        if ui.button("Accept AI Changes").clicked() {
                            if let Some(path) = active_path.clone() {
                                actions.accept_ai = Some(path);
                            }
                        }
                        if ui.button("Revert AI Changes").clicked() {
                            if let Some(path) = active_path.clone() {
                                actions.revert_ai = Some(path);
                            }
                        }
                        if ui.button("Show Diff").clicked() {
                            state.show_ai_diff = true;
                        }
                        ui.label(
                            egui::RichText::new(format!(
                                "{} lines in snapshot",
                                previous.lines().count()
                            ))
                            .weak()
                            .small(),
                        );
                    });
                });
            ui.separator();
        }

        if state.show_find_replace {
            let mut find_next = false;
            let mut replace_next = false;
            let mut replace_all = false;
            let mut goto_line = false;
            egui::Frame::NONE
                .fill(egui::Color32::from_rgb(32, 36, 44))
                .inner_margin(6.0)
                .corner_radius(4.0)
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Find");
                        ui.add(
                            egui::TextEdit::singleline(&mut state.find_text)
                                .desired_width(150.0)
                                .hint_text("text"),
                        );
                        ui.label("Replace");
                        ui.add(
                            egui::TextEdit::singleline(&mut state.replace_text)
                                .desired_width(150.0)
                                .hint_text("replacement"),
                        );
                        if ui.button("Find Next").clicked() {
                            find_next = true;
                        }
                        if ui.button("Replace").clicked() {
                            replace_next = true;
                        }
                        if ui.button("Replace All").clicked() {
                            replace_all = true;
                        }
                        ui.separator();
                        ui.label("Go to line");
                        ui.add(
                            egui::TextEdit::singleline(&mut state.goto_line)
                                .desired_width(52.0)
                                .hint_text("N"),
                        );
                        if ui.button("Go").clicked() {
                            goto_line = true;
                        }
                        let matches = state
                            .active_tab()
                            .map(|tab| {
                                if state.find_text.is_empty() {
                                    0
                                } else {
                                    tab.text.matches(&state.find_text).count()
                                }
                            })
                            .unwrap_or(0);
                        ui.label(
                            egui::RichText::new(format!("{matches} match(es)"))
                                .weak()
                                .small(),
                        );
                    });
                    if let Some(message) = &state.find_message {
                        ui.label(
                            egui::RichText::new(message)
                                .small()
                                .color(egui::Color32::from_rgb(150, 190, 225)),
                        );
                    }
                });
            if find_next {
                state.find_next();
            }
            if replace_next {
                state.replace_next();
            }
            if replace_all {
                state.replace_all();
            }
            if goto_line {
                state.goto_line();
            }
            ui.separator();
        }

        ui.separator();
        if state.open_tabs.is_empty() {
            ui.add_space(24.0);
            ui.vertical_centered(|ui| {
                ui.label(
                    egui::RichText::new(
                        "Double-click a .lua file in Assets, or use Edit in Script IDE in the Inspector.",
                    )
                    .weak(),
                );
                ui.add_space(8.0);
                if ui.button("+ New Script").clicked() {
                    state.new_script_open = true;
                    state.new_script_name.clear();
                }
                ui.add_space(12.0);
                let mut lua_files = Vec::new();
                collect_lua_files(&state.explorer_tree, &mut lua_files);
                if !lua_files.is_empty() {
                    ui.label(egui::RichText::new("Quick open").strong().small());
                    ui.add_space(4.0);
                    for path in lua_files.iter().take(10) {
                        let name = Path::new(path)
                            .file_name()
                            .and_then(|name| name.to_str())
                            .unwrap_or(path);
                        if ui
                            .add(egui::Button::new(egui::RichText::new(name).small()))
                            .on_hover_text(path)
                            .clicked()
                        {
                            actions.open_path = Some(path.clone());
                        }
                    }
                }
            });
            return;
        }

        let active_path = state.active_tab().map(|tab| tab.path.clone());
        let previous = active_path
            .as_ref()
            .and_then(|path| state.ai_pending_snapshots.get(path).cloned());
        let jump_line = state.jump_line;
        let pending_scroll_line = state.pending_scroll_line.take();
        let completion_open = !state.completion_items.is_empty();
        let editor_was_focused = state.editor_has_focus;
        let tab_pressed = editor_was_focused
            && ui.input_mut(|input| input.consume_key(egui::Modifiers::NONE, egui::Key::Tab));
        let shift_tab_pressed = editor_was_focused
            && ui.input_mut(|input| input.consume_key(egui::Modifiers::SHIFT, egui::Key::Tab));
        let completion_tab_pressed = tab_pressed && completion_open;
        let indent_tab_pressed = tab_pressed && !completion_open;
        let dedent_tab_pressed = shift_tab_pressed && !completion_open;
        let completion_selected = state.completion_selected;
        let completion_items_before = state.completion_items.clone();
        let completion_query_before = state.completion_query.clone();
        let completion_start_before = state.completion_prefix_start;
        let mut chosen_completion: Option<script_ide::CompletionItem> = None;
        let mut next_completion_items = Vec::new();
        let mut next_completion_query = String::new();
        let mut next_completion_start = 0;
        let mut editor_rect = egui::Rect::NOTHING;
        let mut completion_popup_screen = egui::Pos2::ZERO;
        let mut text_changed = false;
        let mut editor_focused = false;

        if let Some(tab) = state.active_tab_mut() {
            let rows = tab.line_count().max(20);
            let longest_line = tab
                .text
                .lines()
                .map(|line| line.chars().count())
                .max()
                .unwrap_or(0);
            let code_width =
                (longest_line as f32 * 8.0 + 40.0).max((ui.available_width() - 70.0).max(240.0));
            let mut code_scroll = egui::ScrollArea::both()
                .id_salt("script-ide-code-scroll")
                .auto_shrink([false, false]);
            if let Some(line) = pending_scroll_line {
                code_scroll =
                    code_scroll.vertical_scroll_offset((line.saturating_sub(1) as f32) * 18.0);
            }
            code_scroll.show(ui, |ui| {
                ui.horizontal_top(|ui| {
                    let gutter = script_ide::line_number_layout(
                        &tab.text,
                        previous.as_deref(),
                        tab.error_line,
                        jump_line,
                    );
                    let gutter_response = ui
                        .add(egui::Label::new(gutter).selectable(false))
                        .on_hover_text(
                            tab.syntax_error
                                .clone()
                                .unwrap_or_else(|| "No diagnostics".to_owned()),
                        );
                    let _ = gutter_response;
                    ui.separator();
                    let mut layouter =
                        |ui: &egui::Ui, buffer: &dyn egui::TextBuffer, _wrap_width: f32| {
                            let job = script_ide::highlight_lua(buffer.as_str(), 14.0);
                            ui.painter().layout_job(job)
                        };
                    let edit = egui::TextEdit::multiline(&mut tab.text)
                        .id_salt("script-ide-code-edit")
                        .code_editor()
                        .desired_rows(rows)
                        .desired_width(code_width)
                        .layouter(&mut layouter)
                        .show(ui);
                    editor_rect = edit.response.response.rect;
                    let response = &edit.response.response;
                    editor_focused = response.has_focus();
                    if let Some(range) = edit.cursor_range {
                        let primary: usize = range.primary.index.into();
                        let secondary: usize = range.secondary.index.into();
                        let start = primary.min(secondary);
                        let end = primary.max(secondary);
                        tab.cursor_char = primary;
                        tab.selection = (start != end).then_some((start, end));
                        let cursor_rect = edit.galley.pos_from_cursor(range.primary);
                        completion_popup_screen = edit.galley_pos
                            + cursor_rect.left_top().to_vec2()
                            + egui::vec2(12.0, 20.0);
                    }
                    text_changed = response.changed();
                    if text_changed {
                        tab.diagnostics_at = Some(Instant::now() + Duration::from_millis(250));
                    }
                    let (start, token) = script_ide::completion_context(&tab.text, tab.cursor_char);
                    let wants_completion =
                        token.chars().count() >= 2 || token.ends_with('.') || token.ends_with(':');
                    if wants_completion {
                        let mut matches = script_ide::lua_completions(&token, &tab.text);
                        matches.truncate(8);
                        if !matches.is_empty() {
                            next_completion_start = start;
                            next_completion_query = token;
                            next_completion_items = matches;
                        }
                    }
                    let _ = response;
                });
            });
        }

        if editor_focused && (indent_tab_pressed || dedent_tab_pressed) {
            if let Some(tab) = state.active_tab_mut() {
                let cursor = tab.cursor_char;
                let new_cursor =
                    script_ide::indent_at_cursor(&mut tab.text, cursor, dedent_tab_pressed);
                tab.cursor_char = new_cursor;
                tab.diagnostics_at = Some(Instant::now() + Duration::from_millis(250));
            }
        }

        state.editor_has_focus = editor_focused;
        state.completion_items = next_completion_items;
        state.completion_query = next_completion_query;
        state.completion_prefix_start = next_completion_start;
        if !editor_focused {
            state.completion_items.clear();
            state.completion_query.clear();
        }
        if state.completion_query != completion_query_before {
            state.completion_selected = 0;
        }
        state.completion_selected = state
            .completion_selected
            .min(state.completion_items.len().saturating_sub(1));

        // Keyboard navigation for the completion popup.
        if !state.completion_items.is_empty() {
            if ui.input_mut(|input| input.consume_key(egui::Modifiers::NONE, egui::Key::ArrowDown))
            {
                state.completion_selected =
                    (state.completion_selected + 1).min(state.completion_items.len() - 1);
            }
            if ui.input_mut(|input| input.consume_key(egui::Modifiers::NONE, egui::Key::ArrowUp)) {
                state.completion_selected = state.completion_selected.saturating_sub(1);
            }
        }
        let chosen = if completion_tab_pressed {
            completion_items_before
                .get(completion_selected)
                .cloned()
                .map(|item| (item, completion_start_before))
        } else {
            None
        };
        if let Some((item, start)) = chosen {
            if let Some(tab) = state.active_tab_mut() {
                let cursor = tab.cursor_char;
                let new_cursor =
                    script_ide::apply_completion(&mut tab.text, start, cursor, &item.label);
                tab.cursor_char = new_cursor;
                tab.diagnostics_at = Some(Instant::now() + Duration::from_millis(250));
            }
            state.completion_items.clear();
            state.completion_query.clear();
        }

        if !state.completion_items.is_empty() {
            let area_pos = if completion_popup_screen != egui::Pos2::ZERO {
                completion_popup_screen
            } else {
                editor_rect.left_top() + egui::vec2(18.0, 42.0)
            };
            egui::Area::new(egui::Id::new("script-ide-completions"))
                .fixed_pos(area_pos)
                .order(egui::Order::Foreground)
                .show(ui.ctx(), |ui| {
                    egui::Frame::popup(ui.style()).show(ui, |ui| {
                        ui.set_min_width(300.0);
                        for (index, item) in state.completion_items.iter().enumerate() {
                            let selected = index == state.completion_selected;
                            let response = ui.selectable_label(
                                selected,
                                format!("{}    {}", item.label, item.detail),
                            );
                            if response.clicked() {
                                chosen_completion = Some(item.clone());
                            }
                        }
                    });
                });
        }
        if let Some(item) = chosen_completion {
            let start = state.completion_prefix_start;
            if let Some(tab) = state.active_tab_mut() {
                let cursor = tab.cursor_char;
                let new_cursor =
                    script_ide::apply_completion(&mut tab.text, start, cursor, &item.label);
                tab.cursor_char = new_cursor;
                tab.diagnostics_at = Some(Instant::now() + Duration::from_millis(250));
            }
            state.completion_items.clear();
            state.completion_query.clear();
        }

        if text_changed {
            ui.ctx().request_repaint_after(Duration::from_millis(250));
        }
        if let Some(status) = &state.status {
            ui.label(
                egui::RichText::new(status)
                    .monospace()
                    .small()
                    .color(egui::Color32::from_rgb(155, 185, 210)),
            );
        }
    }

    fn script_ide_ai_ui(&mut self, ui: &mut egui::Ui, root: &Path, actions: &mut ScriptIdeActions) {
        let state = &mut self.script_ide;
        ui.heading("AI Coding Agent");
        let settings_id = ui.make_persistent_id("script-ide-model-api-settings");
        let settings_state = egui::collapsing_header::CollapsingState::load_with_default_open(
            ui.ctx(),
            settings_id,
            true,
        );
        let settings_response = settings_state.show_header(ui, |ui| {
            ui.horizontal(|ui| {
                if ui.small_button("Reset Chat").clicked() {
                    actions.reset_chat = true;
                }
                ui.label(
                    egui::RichText::new(format!("${:.4}", state.cost.total_cost_usd))
                        .small()
                        .strong()
                        .color(egui::Color32::from_rgb(255, 210, 95)),
                );
                let title_width = ui.available_width();
                if title_width > 24.0 {
                    ui.add_sized(
                        [title_width, 18.0],
                        egui::Label::new(
                            egui::RichText::new(state.settings.provider.label()).small(),
                        )
                        .truncate(),
                    );
                }
            });
        });
        settings_response.body(|ui| {
            let mut provider = state.settings.provider;
            let previous_provider = provider;
            ui.label(egui::RichText::new("Provider").weak().small());
            egui::ComboBox::from_id_salt("script-ide-ai-provider")
                .selected_text(provider.label())
                .width(ui.available_width())
                .show_ui(ui, |ui| {
                    for candidate in nuts_core::AiProvider::ALL {
                        ui.selectable_value(&mut provider, candidate, candidate.label());
                    }
                });
            if provider != previous_provider {
                state.switch_provider(provider);
                let key = state.settings.api_key(provider).to_owned();
                if !key.trim().is_empty() || !provider.requires_api_key() {
                    state.api_edit_at = Some(Instant::now());
                }
            }
            let provider = state.settings.provider;
            let mut key = state.settings.api_key(provider).to_owned();
            ui.horizontal_wrapped(|ui| {
                ui.label("API Key");
                let response = ui.add(
                    egui::TextEdit::singleline(&mut key)
                        .password(!state.show_api_key)
                        .desired_width(145.0)
                        .hint_text(if provider.requires_api_key() {
                            "sk-..."
                        } else {
                            "not required for Ollama"
                        }),
                );
                if response.changed() {
                    *state.settings.api_key_mut(provider) = key.clone();
                    state.api_edit_at = Some(Instant::now());
                    state.touch_settings();
                }
                if ui
                    .small_button(if state.show_api_key { "Hide" } else { "Show" })
                    .on_hover_text("Show/hide API key")
                    .clicked()
                {
                    state.show_api_key = !state.show_api_key;
                }
                if ui
                    .add_enabled(!state.fetching_models, egui::Button::new("Fetch Models"))
                    .clicked()
                {
                    actions.fetch_models = true;
                }
                if state.fetching_models {
                    ui.spinner();
                }
            });
            ui.collapsing("Custom Base URL", |ui| {
                let mut base = state.settings.base_url(provider).to_owned();
                let response = ui.add(
                    egui::TextEdit::singleline(&mut base)
                        .desired_width(f32::INFINITY)
                        .hint_text(provider.base_url()),
                );
                if response.changed() {
                    *state.settings.base_url_mut(provider) = base;
                    state.touch_settings();
                }
            });
            let models = state.picker_models().to_vec();
            let total_models = models.len();
            let selected_model_id = state.settings.model_id.clone();
            let selected_model = models
                .iter()
                .find(|model| model.id == selected_model_id)
                .cloned();
            let selected_label = selected_model
                .as_ref()
                .map(|model| {
                    truncate_chars(
                        &format!(
                            "{}  ${:.2}/${:.2}",
                            model.display_name, model.input_usd_per_1m, model.output_usd_per_1m
                        ),
                        54,
                    )
                })
                .unwrap_or_else(|| {
                    let id = selected_model_id.trim();
                    if id.is_empty() {
                        "Select model...".to_owned()
                    } else {
                        let (input, output, _) = nuts_core::lookup_model_pricing_by_id(id);
                        truncate_chars(&format!("{id}  ${input:.2}/${output:.2}"), 54)
                    }
                });

            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Model").small().strong());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new(format!("{total_models} available"))
                            .small()
                            .weak(),
                    );
                });
            });

            let indicator = if state.model_picker_open {
                "[^]"
            } else {
                "[v]"
            };
            let selector = ui.add_sized(
                [ui.available_width(), 24.0],
                egui::Button::new(egui::RichText::new(selected_label).small())
                    .right_text(egui::RichText::new(indicator).monospace().strong())
                    .truncate(),
            );
            let was_open = state.model_picker_open;
            if selector.clicked() {
                state.model_picker_open = !state.model_picker_open;
                if state.model_picker_open {
                    state.model_search_query.clear();
                }
            }
            let just_opened = !was_open && state.model_picker_open;

            if state.model_picker_open {
                let mut chosen: Option<String> = None;
                let mut close_drawer = false;
                let mut filtered: Vec<nuts_core::AiModelInfo> = Vec::new();
                let mut custom_query = String::new();
                let mut has_exact_custom = false;
                egui::Frame::NONE
                    .fill(egui::Color32::from_rgb(24, 27, 33))
                    .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(70, 78, 90)))
                    .inner_margin(6.0)
                    .corner_radius(4.0)
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        let search = ui.add_sized(
                            [ui.available_width(), 22.0],
                            egui::TextEdit::singleline(&mut state.model_search_query)
                                .hint_text("Search models...")
                                .desired_width(f32::INFINITY),
                        );
                        if just_opened {
                            search.request_focus();
                        }
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .small_button("[x]")
                                .on_hover_text("Clear search")
                                .clicked()
                            {
                                state.model_search_query.clear();
                                search.request_focus();
                            }
                            filtered = nuts_core::filter_models(&models, &state.model_search_query)
                                .into_iter()
                                .cloned()
                                .collect();
                            custom_query = state.model_search_query.trim().to_owned();
                            has_exact_custom = models
                                .iter()
                                .any(|model| model.id.eq_ignore_ascii_case(&custom_query));
                            ui.label(
                                egui::RichText::new(format!(
                                    "{} / {}",
                                    filtered.len(),
                                    total_models
                                ))
                                .small()
                                .weak(),
                            );
                            if search.has_focus() || search.lost_focus() {
                                let enter = ui.input_mut(|input| {
                                    input.consume_key(egui::Modifiers::NONE, egui::Key::Enter)
                                });
                                if enter {
                                    if let Some(model) = filtered.first() {
                                        chosen = Some(model.id.clone());
                                    } else if !custom_query.is_empty() {
                                        chosen = Some(custom_query.clone());
                                    }
                                }
                            }
                            if ui.input_mut(|input| {
                                input.consume_key(egui::Modifiers::NONE, egui::Key::Escape)
                            }) {
                                close_drawer = true;
                            }
                        });
                        egui::ScrollArea::vertical()
                            .id_salt("ai_model_list_scroll")
                            .max_height(240.0)
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                for model in &filtered {
                                    let selected = model.id == selected_model_id;
                                    let marker = if selected { "* " } else { "  " };
                                    let label = format!(
                                        "{marker}{}",
                                        truncate_chars(&model.display_name, 36)
                                    );
                                    let row = egui::Button::new(egui::RichText::new(label).small())
                                        .right_text(
                                            egui::RichText::new(format!(
                                                "${:.2}/${:.2}",
                                                model.input_usd_per_1m, model.output_usd_per_1m
                                            ))
                                            .small()
                                            .weak(),
                                        )
                                        .selected(selected)
                                        .truncate();
                                    if ui.add_sized([ui.available_width(), 22.0], row).clicked() {
                                        chosen = Some(model.id.clone());
                                    }
                                }
                                if filtered.is_empty() {
                                    ui.label(
                                        egui::RichText::new("No matching models").small().weak(),
                                    );
                                }
                            });
                        if !custom_query.is_empty() && !has_exact_custom {
                            let label = format!(
                                "+ Use custom model: \"{}\"",
                                truncate_chars(&custom_query, 44)
                            );
                            if ui
                                .add_sized(
                                    [ui.available_width(), 22.0],
                                    egui::Button::new(egui::RichText::new(label).small()),
                                )
                                .clicked()
                            {
                                chosen = Some(custom_query.clone());
                            }
                        }
                    });
                if let Some(model_id) = chosen {
                    state.select_model(model_id);
                    state.model_search_query.clear();
                    state.model_picker_open = false;
                } else if close_drawer {
                    state.model_picker_open = false;
                }
            }
            if let Some(result) = &state.model_fetch_status {
                match result {
                    Ok(count) => {
                        ui.label(
                            egui::RichText::new(format!(
                                "Loaded {count} model{}",
                                if *count == 1 { "" } else { "s" }
                            ))
                            .small()
                            .color(egui::Color32::from_rgb(120, 220, 145)),
                        );
                    }
                    Err(error) => {
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(error)
                                    .small()
                                    .color(egui::Color32::from_rgb(245, 120, 120)),
                            )
                            .wrap(),
                        );
                    }
                }
            }
            ui.add(
                egui::Label::new(
                    egui::RichText::new(format!(
                        "Active Provider: {} | Selected Model: {}",
                        provider.label(),
                        state.settings.model_id
                    ))
                    .small()
                    .weak(),
                )
                .wrap(),
            );
            if let Some(verified) = &state.last_verified_model {
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(format!("Runtime model: {verified}"))
                            .small()
                            .weak(),
                    )
                    .wrap(),
                );
            }
            ui.separator();
            let active_model = state.active_model();
            let mut input_enabled = state.settings.input_override.is_some();
            let mut output_enabled = state.settings.output_override.is_some();
            let mut cached_enabled = state.settings.cached_override.is_some();
            let mut input_value = state
                .settings
                .input_override
                .unwrap_or(active_model.input_usd_per_1m);
            let mut output_value = state
                .settings
                .output_override
                .unwrap_or(active_model.output_usd_per_1m);
            let mut cached_value = state
                .settings
                .cached_override
                .unwrap_or(active_model.cached_input_usd_per_1m);
            let pricing_before = (
                input_enabled,
                output_enabled,
                cached_enabled,
                input_value,
                output_value,
                cached_value,
            );
            egui::CollapsingHeader::new("Pricing Rate")
                .id_salt("script-ide-pricing")
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut input_enabled, "Input");
                        ui.add(
                            egui::DragValue::new(&mut input_value)
                                .speed(0.01)
                                .range(0.0..=1000.0),
                        );
                    });
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut output_enabled, "Output");
                        ui.add(
                            egui::DragValue::new(&mut output_value)
                                .speed(0.01)
                                .range(0.0..=1000.0),
                        );
                    });
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut cached_enabled, "Cached input");
                        ui.add(
                            egui::DragValue::new(&mut cached_value)
                                .speed(0.01)
                                .range(0.0..=1000.0),
                        );
                    });
                    ui.label(
                        egui::RichText::new(format!(
                            "Provider list: ${:.3} in / ${:.3} out / ${:.3} cached",
                            active_model.input_usd_per_1m,
                            active_model.output_usd_per_1m,
                            active_model.cached_input_usd_per_1m
                        ))
                        .weak()
                        .small(),
                    );
                    if ui.button("Use provider pricing").clicked() {
                        input_enabled = false;
                        output_enabled = false;
                        cached_enabled = false;
                    }
                });
            if pricing_before
                != (
                    input_enabled,
                    output_enabled,
                    cached_enabled,
                    input_value,
                    output_value,
                    cached_value,
                )
            {
                state.settings.input_override = input_enabled.then_some(input_value);
                state.settings.output_override = output_enabled.then_some(output_value);
                state.settings.cached_override = cached_enabled.then_some(cached_value);
                state.touch_settings();
            }
        });
        if let Some(error) = &state.error {
            ui.label(
                egui::RichText::new(error)
                    .color(egui::Color32::from_rgb(245, 120, 120))
                    .small(),
            );
        }
        let chat_height = (ui.available_height() - 175.0).max(80.0);
        egui::ScrollArea::vertical()
            .id_salt("script-ide-chat")
            .stick_to_bottom(true)
            .max_height(chat_height)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for entry in &state.chat_entries {
                    match entry {
                        script_ide::AiChatEntry::User(text) => {
                            ui.label(
                                egui::RichText::new("You")
                                    .strong()
                                    .color(egui::Color32::from_rgb(130, 195, 255)),
                            );
                            ui.label(text);
                        }
                        script_ide::AiChatEntry::Assistant(text) => {
                            ui.label(
                                egui::RichText::new("NUTS AI")
                                    .strong()
                                    .color(egui::Color32::from_rgb(255, 205, 110)),
                            );
                            ui.label(text);
                            for block in script_ide::extract_lua_blocks(text) {
                                egui::Frame::NONE
                                    .fill(egui::Color32::from_rgb(24, 27, 34))
                                    .inner_margin(6.0)
                                    .corner_radius(4.0)
                                    .show(ui, |ui| {
                                        ui.add(
                                            egui::Label::new(
                                                egui::RichText::new(&block)
                                                    .monospace()
                                                    .color(egui::Color32::from_rgb(180, 225, 180)),
                                            )
                                            .selectable(true),
                                        );
                                        ui.horizontal(|ui| {
                                            if ui.small_button("Copy").clicked() {
                                                ui.ctx().copy_text(block.clone());
                                            }
                                            if ui.small_button("Apply").clicked() {
                                                actions.apply_lua = Some(block.clone());
                                            }
                                        });
                                    });
                            }
                        }
                        script_ide::AiChatEntry::Tool {
                            name,
                            arguments,
                            summary,
                            success,
                        } => {
                            let color = if *success {
                                egui::Color32::from_rgb(38, 65, 46)
                            } else {
                                egui::Color32::from_rgb(68, 34, 34)
                            };
                            egui::Frame::NONE
                                .fill(color)
                                .inner_margin(6.0)
                                .corner_radius(4.0)
                                .show(ui, |ui| {
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "{} {}",
                                            if *success { "OK" } else { "X" },
                                            name
                                        ))
                                        .strong()
                                        .small(),
                                    );
                                    if !arguments.is_empty() {
                                        ui.label(egui::RichText::new(arguments).weak().small());
                                    }
                                    let first_line = summary.lines().next().unwrap_or(summary);
                                    ui.label(egui::RichText::new(first_line).small());
                                    if summary.lines().count() > 1 {
                                        ui.collapsing("Details", |ui| {
                                            ui.add(
                                                egui::Label::new(
                                                    egui::RichText::new(summary)
                                                        .monospace()
                                                        .small(),
                                                )
                                                .selectable(true),
                                            );
                                        });
                                    }
                                });
                        }
                        script_ide::AiChatEntry::System(text) => {
                            ui.label(
                                egui::RichText::new(text)
                                    .color(egui::Color32::from_rgb(240, 130, 130))
                                    .small(),
                            );
                        }
                    }
                    ui.separator();
                }
            });
        ui.separator();
        ui.checkbox(
            &mut state.include_context,
            "Include Active Script & Scene Context",
        );
        let ctrl_enter =
            ui.input(|input| input.modifiers.command && input.key_pressed(egui::Key::Enter));
        ui.add(
            egui::TextEdit::multiline(&mut state.prompt)
                .hint_text("Ask NUTS AI to create, inspect or patch Lua scripts...")
                .desired_rows(3)
                .desired_width(f32::INFINITY),
        );
        let can_send = !state.agent_running && !state.prompt.trim().is_empty();
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(can_send, egui::Button::new("Send"))
                .clicked()
                || (ctrl_enter && can_send)
            {
                actions.send_prompt = true;
            }
            if state.agent_running {
                if ui.button("Stop").clicked() {
                    actions.stop_agent = true;
                }
                ui.spinner();
            }
        });
        if let Some(status) = &state.status {
            ui.label(egui::RichText::new(status).weak().small());
        }
        let _ = root;
    }

    fn apply_asset_action(&mut self, action: AssetAction) {
        match action {
            AssetAction::Copy(path) => {
                self.logs.info(format!("[Assets] Copied {path}"));
                self.asset_clipboard = Some(path);
            }
            AssetAction::Paste => {
                let Some(source) = self.asset_clipboard.clone() else {
                    self.logs.warn("[Assets] Nothing to paste");
                    return;
                };
                let project_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
                match copy_asset_to_folder(&project_root, &source, &self.assets_folder) {
                    Ok(entry) => {
                        self.logs.info(format!(
                            "[Assets] Pasted {} into {}",
                            entry.name, entry.parent_folder
                        ));
                        let folder = entry.parent_folder.clone();
                        self.assets_selected = Some(entry.relative_path);
                        self.inspector_asset_focus = true;
                        self.refresh_assets();
                        self.assets_expand_ancestors(&folder);
                    }
                    Err(error) => self.logs.error(format!("[Assets] Paste failed: {error}")),
                }
            }
            AssetAction::Duplicate(path) => {
                let project_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
                match duplicate_asset(&project_root, &path) {
                    Ok(entry) => {
                        self.logs
                            .info(format!("[Assets] Duplicated {} as {}", path, entry.name));
                        self.assets_folder = entry.parent_folder.clone();
                        self.assets_selected = Some(entry.relative_path);
                        self.inspector_asset_focus = true;
                        self.refresh_assets();
                        self.assets_expand_ancestors(&entry.parent_folder);
                    }
                    Err(error) => self
                        .logs
                        .error(format!("[Assets] Duplicate failed: {error}")),
                }
            }
            AssetAction::BeginRename(path) => {
                self.asset_rename_buffer = Path::new(&path)
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or_default()
                    .to_owned();
                self.assets_renaming = Some(path);
                self.asset_rename_focus = true;
            }
            AssetAction::Delete(path) => {
                self.pending_asset_delete = self.asset_catalog.find(&path).cloned();
            }
            AssetAction::NewFolder => {
                self.assets_new_folder_open = true;
                self.assets_new_folder_name.clear();
            }
            AssetAction::NewScene => self.create_asset_scene(),
            AssetAction::NewScript => self.create_asset_script(),
            AssetAction::NewMaterial => {
                let folder = self.assets_folder.clone();
                self.create_material_asset_in_folder(&folder, true);
            }
            AssetAction::NewAnimator => self.create_and_open_animator(),
            AssetAction::Import => self.open_import_dialog(),
            AssetAction::Refresh => self.refresh_assets(),
            AssetAction::GenerateNormalMap(path) => {
                if let Some(entry) = self.generate_normal_map_asset(&path) {
                    self.assets_selected = Some(entry.relative_path);
                    self.inspector_asset_focus = true;
                }
            }
            AssetAction::GenerateAndAssignNormalMap(path) => {
                if let Some(entry) = self.generate_normal_map_asset(&path) {
                    self.assign_normal_map_to_selection(&entry.relative_path);
                }
            }
            AssetAction::AssignNormalMap(path) => {
                self.assign_normal_map_to_selection(&path);
            }
            AssetAction::OpenInScriptIde(path) => self.open_script_in_ide(&path),
        }
    }

    /// Create an empty `.nutscene` in the folder currently shown in the Assets tab.
    fn create_asset_scene(&mut self) {
        let project_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        match create_scene_asset(&project_root, &self.assets_folder) {
            Ok(entry) => {
                self.logs
                    .info(format!("[Assets] Created scene {}", entry.relative_path));
                self.finish_created_asset(&entry);
            }
            Err(error) => self
                .logs
                .error(format!("[Assets] Create Scene failed: {error}")),
        }
    }

    /// Create a starter `.lua` script in the currently shown folder.
    fn create_asset_script(&mut self) {
        let project_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        match create_script_asset(&project_root, &self.assets_folder) {
            Ok(entry) => {
                self.logs
                    .info(format!("[Assets] Created script {}", entry.relative_path));
                self.finish_created_asset(&entry);
            }
            Err(error) => self
                .logs
                .error(format!("[Assets] Create Script failed: {error}")),
        }
    }

    /// Reveal a freshly created asset in the grid and Inspector.
    fn finish_created_asset(&mut self, entry: &AssetEntry) {
        let folder = entry.parent_folder.clone();
        self.assets_selected = Some(entry.relative_path.clone());
        self.inspector_asset_focus = true;
        self.refresh_assets();
        self.assets_expand_ancestors(&folder);
    }

    /// Validate and copy one external file into the currently open folder.
    fn rename_asset_entry(&mut self, path: &str, new_name: &str) {
        let project_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        match rename_asset(&project_root, path, new_name) {
            Ok(entry) => {
                self.logs.info(format!(
                    "[Assets] Renamed {} to {}",
                    path, entry.relative_path
                ));
                // Keep the tree looking the same across a rename.
                if self.assets_expanded.remove(path) {
                    self.assets_expanded.insert(entry.relative_path.clone());
                }
                self.assets_folder = entry.parent_folder.clone();
                self.assets_selected = Some(entry.relative_path);
                self.inspector_asset_focus = true;
                self.refresh_assets();
                self.assets_expand_ancestors(&entry.parent_folder);
            }
            Err(error) => self.logs.error(format!("[Assets] Rename failed: {error}")),
        }
    }

    fn delete_asset_entry(&mut self, entry: &AssetEntry) {
        let project_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        match delete_asset(&project_root, &entry.relative_path) {
            Ok(()) => {
                self.logs
                    .info(format!("[Assets] Deleted {}", entry.relative_path));
                self.pending_asset_delete = None;
                let removed_prefix = format!("{}/", entry.relative_path);
                self.assets_expanded.retain(|path| {
                    path != &entry.relative_path && !path.starts_with(&removed_prefix)
                });
                self.assets_selected = None;
                self.inspector_asset_focus = false;
                self.assets_folder = entry.parent_folder.clone();
                self.refresh_assets();
                self.assets_expand_ancestors(&entry.parent_folder);
            }
            Err(error) => {
                self.pending_asset_delete = None;
                self.logs.error(format!("[Assets] Delete failed: {error}"));
            }
        }
    }

    /// Confirmation modal for destructive asset deletes.
    fn asset_delete_confirm_ui(&mut self, ctx: &egui::Context) {
        let Some(entry) = self.pending_asset_delete.clone() else {
            return;
        };
        let mut confirm = false;
        let mut cancel = false;
        egui::Window::new("Delete Asset")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .show(ctx, |ui| {
                ui.label(format!("Delete '{}'?", entry.relative_path));
                ui.label(egui::RichText::new("This cannot be undone.").weak());
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.button("Delete").clicked() {
                        confirm = true;
                    }
                    if ui.button("Cancel").clicked() {
                        cancel = true;
                    }
                });
            });
        if confirm {
            self.delete_asset_entry(&entry);
        } else if cancel {
            self.pending_asset_delete = None;
        }
    }

    /// Rename dialog used by the folder tree (the grid renames inline).
    fn asset_rename_popup_ui(&mut self, ctx: &egui::Context) {
        let Some(entry) = self.pending_asset_rename.clone() else {
            return;
        };
        let mut confirm = false;
        let mut cancel = false;
        egui::Window::new("Rename Asset")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .show(ctx, |ui| {
                ui.label(format!("Rename '{}'", entry.name));
                ui.add_space(4.0);
                let response = ui.add(
                    egui::TextEdit::singleline(&mut self.asset_rename_popup_buffer)
                        .desired_width(240.0),
                );
                response.request_focus();
                let entered = ui.input(|input| input.key_pressed(egui::Key::Enter));
                let escaped = ui.input(|input| input.key_pressed(egui::Key::Escape));
                if entered {
                    confirm = true;
                }
                if escaped {
                    cancel = true;
                }
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui.button("Rename").clicked() {
                        confirm = true;
                    }
                    if ui.button("Cancel").clicked() {
                        cancel = true;
                    }
                });
            });
        if confirm {
            let new_name = self.asset_rename_popup_buffer.trim().to_owned();
            self.pending_asset_rename = None;
            if !new_name.is_empty() {
                self.rename_asset_entry(&entry.relative_path, &new_name);
            }
        } else if cancel {
            self.pending_asset_rename = None;
        }
    }

    fn asset_details_ui(&mut self, ui: &mut egui::Ui) {
        let Some(selected) = self.assets_selected.clone() else {
            ui.weak("Select an asset to inspect it.");
            return;
        };
        let Some(entry) = self.asset_catalog.find(&selected).cloned() else {
            self.assets_selected = None;
            ui.weak("The selected asset is gone. Press Refresh.");
            return;
        };

        let ctx = ui.ctx().clone();
        if entry.kind != AssetKind::Material {
            if let Some(texture) = self.asset_thumbnails.thumbnail(&ctx, &entry) {
                ui.add(egui::Image::new((texture.id(), egui::vec2(112.0, 112.0))));
            }
        }
        ui.monospace(&entry.relative_path);
        ui.label(format!("{}  {}", entry.kind.badge(), entry.kind.label()));
        if entry.kind != AssetKind::Folder {
            ui.label(format!("Size: {}", format_bytes(entry.size_bytes)));
        }
        ui.separator();

        match entry.kind {
            AssetKind::Folder => {
                if ui.button("Open Folder").clicked() {
                    self.assets_navigate(&entry.relative_path);
                }
            }
            AssetKind::Model3D => self.asset_model_details(ui, &entry),
            AssetKind::Character => self.asset_character_details(ui, &entry),
            AssetKind::Texture2D => self.asset_texture_details(ui, &entry),
            AssetKind::ParticleEffect => self.asset_particle_details(ui, &entry),
            AssetKind::Prefab => self.asset_prefab_details(ui, &entry),
            AssetKind::Material => {
                let path = entry.relative_path.clone();
                self.material_editor_ui(ui, &path);
            }
            AssetKind::Animator => {
                if ui.button("Open Animator").clicked() {
                    self.open_animator_asset(&entry.relative_path);
                }
                ui.weak("State machine, parameters, blend trees and animation events.");
            }
            AssetKind::Scene => {
                if ui.button("Open Scene").clicked() {
                    self.open_scene_asset(&entry.relative_path);
                }
            }
            AssetKind::Script => {
                if ui
                    .add_enabled(
                        self.selected_entity.is_some(),
                        egui::Button::new("Attach Script to Selected Entity"),
                    )
                    .clicked()
                {
                    self.attach_script_to_selection(&entry.relative_path);
                }
                if self.selected_entity.is_none() {
                    ui.weak("Select an entity in the Hierarchy first.");
                }
            }
            AssetKind::Other => {
                ui.weak("This file is stored in the project but has no special editor preview.");
            }
        }
    }

    fn asset_character_details(&mut self, ui: &mut egui::Ui, entry: &AssetEntry) {
        let path = entry.relative_path.clone();
        let Ok(mut cached) = load_character_cached(Path::new("."), &path) else {
            ui.colored_label(
                egui::Color32::from_rgb(240, 110, 110),
                format!("Could not load {path}"),
            );
            return;
        };
        let asset = Arc::make_mut(&mut cached);
        if ui.button("Open in Animation Editor").clicked() {
            self.open_animation_editor_for_character(&path);
        }
        let changed = self.character_editor(ui, &path, asset, None);
        if changed {
            match asset.save_to_file(Path::new(&path)) {
                Ok(()) => self.logs.info(format!("[Characters] Saved {path}")),
                Err(error) => self
                    .logs
                    .error(format!("[Characters] Failed to save {path}: {error}")),
            }
            invalidate_character_cache(&path);
            self.asset_thumbnails.invalidate_character(&path);
        }
        if let Some(material_path) = asset.material_path.clone() {
            ui.separator();
            self.material_editor_ui(ui, &material_path);
        }
        if ui.button("Spawn Character in Scene").clicked() {
            self.spawn_character_asset(&path, None);
        }
    }

    fn character_component_ui(
        &mut self,
        ui: &mut egui::Ui,
        _entity: EntityId,
        character: &mut CharacterComponent,
    ) -> bool {
        let path = character.character_path.clone();
        let Ok(mut cached) = load_character_cached(Path::new("."), &path) else {
            ui.colored_label(
                egui::Color32::from_rgb(240, 110, 110),
                format!("Missing character asset: {path}"),
            );
            return false;
        };
        let asset = Arc::make_mut(&mut cached);
        let override_material = character.material_override.clone();
        if ui.button("Open in Animation Editor").clicked() {
            self.open_animation_editor_for_character(&path);
        }
        let changed = self.character_editor(ui, &path, asset, Some(character));
        if changed {
            match asset.save_to_file(Path::new(&path)) {
                Ok(()) => self.logs.info(format!("[Characters] Saved {path}")),
                Err(error) => self
                    .logs
                    .error(format!("[Characters] Failed to save {path}: {error}")),
            }
            invalidate_character_cache(&path);
            self.asset_thumbnails.invalidate_character(&path);
            self.mark_dirty();
        }
        if let Some(material_path) = asset.material_path.clone().or(override_material) {
            ui.separator();
            self.material_editor_ui(ui, &material_path);
        }
        changed
    }

    fn character_editor(
        &mut self,
        ui: &mut egui::Ui,
        path: &str,
        asset: &mut CharacterAsset,
        mut component: Option<&mut CharacterComponent>,
    ) -> bool {
        let mut changed = false;
        component_card(
            ui,
            ("character", path.to_owned()),
            "Character & Animations",
            true,
            false,
            false,
            |ui| {
                ui.label(egui::RichText::new(path).monospace().weak());
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Material").weak());
                    let materials = self
                        .asset_catalog
                        .all_materials()
                        .iter()
                        .map(|entry| entry.relative_path.clone())
                        .collect::<Vec<_>>();
                    let selected = asset
                        .material_path
                        .clone()
                        .unwrap_or_else(|| "None".to_owned());
                    egui::ComboBox::from_id_salt(format!("character-material-{path}"))
                        .selected_text(
                            Path::new(&selected)
                                .file_name()
                                .and_then(|n| n.to_str())
                                .unwrap_or("None"),
                        )
                        .show_ui(ui, |ui| {
                            if ui
                                .selectable_label(asset.material_path.is_none(), "None")
                                .clicked()
                            {
                                asset.material_path = None;
                                changed = true;
                            }
                            for material in &materials {
                                if ui
                                    .selectable_label(
                                        asset.material_path.as_deref() == Some(material.as_str()),
                                        material,
                                    )
                                    .clicked()
                                {
                                    asset.material_path = Some(material.clone());
                                    changed = true;
                                }
                            }
                        });
                });

                if let Some(component) = component.as_deref_mut() {
                    changed |= ui
                        .checkbox(&mut component.autoplay_default, "Default Animation on Play")
                        .on_hover_text(
                            "Starts the selected take when gameplay/Play Mode begins. Scripts can override it in on_start or on_update.",
                        )
                        .changed();
                    changed |= ui
                        .checkbox(&mut component.playing, "Preview / Play in Scene")
                        .changed();
                    changed |= ui.checkbox(&mut component.loop_playback, "Loop").changed();
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Speed").weak());
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut component.playback_speed, 0.0..=4.0)
                                    .show_value(true),
                            )
                            .changed();
                    });
                }

                ui.add_space(4.0);
                ui.label(egui::RichText::new("Animations").strong());
                if asset.animations.is_empty() {
                    ui.weak("No animation takes.");
                    if ui.button("+ Add Empty Animation").clicked() {
                        let mut clip = AnimationClip {
                            name: "New Animation 1".to_owned(),
                            ..AnimationClip::default()
                        };
                        for (bone_index, bone) in asset.skeleton.bones.iter().enumerate() {
                            clip.insert_or_update_key(
                                bone_index,
                                &bone.name,
                                0.0,
                                bone.local_bind_transform,
                            );
                        }
                        asset.animations.push(clip);
                        self.character_animation_selected = 0;
                        changed = true;
                    }
                }
                let selected = self
                    .character_animation_selected
                    .min(asset.animations.len().saturating_sub(1));
                for (index, clip) in asset.animations.iter().enumerate() {
                    let label = format!(
                        "#{index} {} ({:.1}s, {:.0} FPS)",
                        clip.name, clip.duration, clip.fps
                    );
                    if ui.selectable_label(index == selected, label).clicked() {
                        self.character_animation_selected = index;
                        if let Some(component) = component.as_deref_mut() {
                            if component.active_animation_index != index {
                                component.active_animation_index = index;
                                component.current_time = 0.0;
                                changed = true;
                            }
                        }
                    }
                }
                if !asset.animations.is_empty() {
                    let index = selected.min(asset.animations.len() - 1);
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Name").weak());
                        changed |= ui
                            .text_edit_singleline(&mut asset.animations[index].name)
                            .changed();
                    });
                    ui.horizontal_wrapped(|ui| {
                        if ui.small_button("+ Add Empty").clicked() {
                            let mut clip = AnimationClip {
                                name: format!("New Animation {}", asset.animations.len() + 1),
                                ..AnimationClip::default()
                            };
                            for (bone_index, bone) in asset.skeleton.bones.iter().enumerate() {
                                clip.insert_or_update_key(
                                    bone_index,
                                    &bone.name,
                                    0.0,
                                    bone.local_bind_transform,
                                );
                            }
                            asset.animations.push(clip);
                            self.character_animation_selected = asset.animations.len() - 1;
                            changed = true;
                        }
                        if ui.small_button("Duplicate").clicked() {
                            let mut duplicate = asset.animations[index].clone();
                            duplicate.name = format!("{} Copy", duplicate.name);
                            asset.animations.push(duplicate);
                            self.character_animation_selected = asset.animations.len() - 1;
                            changed = true;
                        }
                        if ui.small_button("Delete").clicked() {
                            asset.animations.remove(index);
                            self.character_animation_selected =
                                selected.min(asset.animations.len().saturating_sub(1));
                            if let Some(component) = component.as_deref_mut() {
                                component.active_animation_index =
                                    self.character_animation_selected;
                                component.current_time = 0.0;
                            }
                            changed = true;
                        }
                    });
                }
            },
        );
        changed
    }

    fn asset_model_details(&mut self, ui: &mut egui::Ui, entry: &AssetEntry) {
        let relative = entry.relative_path.clone();
        let stats = self
            .asset_thumbnails
            .mesh(&relative)
            .map(|mesh| (mesh.vertex_count(), mesh.triangle_count(), mesh.aabb_size()));
        match stats {
            Some((vertices, triangles, size)) => {
                ui.label(format!("Vertices: {vertices}"));
                ui.label(format!("Triangles: {triangles}"));
                ui.label(format!(
                    "AABB Size: {:.2} x {:.2} x {:.2}",
                    size.x, size.y, size.z
                ));
            }
            None => {
                ui.colored_label(
                    egui::Color32::from_rgb(240, 110, 110),
                    "Could not parse this OBJ file.",
                );
            }
        }

        ui.add_space(8.0);
        if ui.button("Spawn 3D Model in Scene").clicked() {
            self.spawn_model_asset(&relative);
        }
        if ui
            .add_enabled(
                self.selected_entity.is_some(),
                egui::Button::new("Assign Mesh to Selected Entity"),
            )
            .clicked()
        {
            self.assign_mesh_to_selection(&relative);
        }
        if self.selected_entity.is_none() {
            ui.weak("Select an entity in the Hierarchy to assign this mesh.");
        }
        ui.add_space(6.0);
        ui.label(
            egui::RichText::new(
                "Tip: drag this tile into the Scene Viewport to spawn it on the ground, \
                 or onto the Inspector to assign it.",
            )
            .weak()
            .small(),
        );
    }

    fn asset_texture_details(&mut self, ui: &mut egui::Ui, entry: &AssetEntry) {
        match self
            .asset_thumbnails
            .texture_dimensions(&entry.relative_path)
        {
            Some((width, height)) => {
                ui.label(format!("Dimensions: {width} x {height}"));
            }
            None => {
                ui.colored_label(
                    egui::Color32::from_rgb(240, 110, 110),
                    "Could not decode this image.",
                );
            }
        }

        ui.add_space(8.0);
        let target_is_emitter = self
            .selected_entity
            .and_then(|id| self.scene.find_by_id(id))
            .map(|entity| self.scene.world().get::<&ParticleEmitter>(entity).is_ok())
            .unwrap_or(false);
        let has_mesh = self.selected_entity_has_mesh();
        let assign_label = if target_is_emitter {
            "Assign as Particle Texture"
        } else {
            "Assign Texture to Selected Entity"
        };
        if ui
            .add_enabled(
                self.selected_entity.is_some(),
                egui::Button::new(assign_label),
            )
            .clicked()
        {
            self.assign_texture_to_selection(&entry.relative_path);
        }
        if ui.button("Spawn 2D Sprite in Scene").clicked() {
            self.spawn_sprite_asset(&entry.relative_path);
        }
        if self.selected_entity.is_none() {
            ui.weak("Select an entity in the Hierarchy to assign this texture.");
        }
        if target_is_emitter {
            ui.label(
                egui::RichText::new(
                    "The selected entity has a Particle Emitter, so this PNG becomes \
                     its particle texture.",
                )
                .weak()
                .small(),
            );
        }
        ui.add_space(6.0);
        ui.label(
            egui::RichText::new(
                "Tip: drag this tile onto a mesh to texture it, onto a particle emitter \
                 to set its particle image, or drop it on empty ground to spawn a sprite.",
            )
            .weak()
            .small(),
        );

        ui.add_space(10.0);
        ui.separator();
        ui.heading("Local AI Normal Map Generator");
        inspector_row(ui, "Relief Strength", |ui| {
            ui.add(egui::Slider::new(&mut self.normal_gen_params.strength, 0.2..=8.0).text(""));
        });
        inspector_row(ui, "Micro Detail", |ui| {
            ui.add(
                egui::Slider::new(&mut self.normal_gen_params.micro_detail_weight, 0.0..=2.0)
                    .text(""),
            );
        });
        inspector_row(ui, "Macro Bevel", |ui| {
            ui.add(
                egui::Slider::new(&mut self.normal_gen_params.macro_bevel_weight, 0.0..=2.0)
                    .text(""),
            );
        });
        inspector_row(ui, "Invert Height", |ui| {
            ui.checkbox(&mut self.normal_gen_params.invert_height, "");
        });

        let source_path = entry.relative_path.clone();
        let generate = ui
            .add_sized(
                egui::vec2(ui.available_width(), 30.0),
                egui::Button::new(
                    egui::RichText::new("Generate Normal Map (Local AI)")
                        .strong()
                        .color(egui::Color32::from_rgb(255, 236, 170)),
                )
                .fill(egui::Color32::from_rgb(94, 72, 24)),
            )
            .clicked();
        let generate_and_assign = ui
            .add_enabled(
                has_mesh,
                egui::Button::new("Generate & Assign to Selected Entity"),
            )
            .clicked();
        let assign_normal = ui
            .add_enabled(
                has_mesh,
                egui::Button::new("Assign as Normal Map to Selected Entity"),
            )
            .clicked();
        if !has_mesh {
            ui.weak("Select an entity with a Mesh Renderer to assign the normal map.");
        }

        if generate {
            if let Some(generated) = self.generate_normal_map_asset(&source_path) {
                self.assets_selected = Some(generated.relative_path);
                self.inspector_asset_focus = true;
            }
        }
        if generate_and_assign {
            if let Some(generated) = self.generate_normal_map_asset(&source_path) {
                self.assign_normal_map_to_selection(&generated.relative_path);
            }
        }
        if assign_normal {
            self.assign_normal_map_to_selection(&source_path);
        }
    }

    fn asset_particle_details(&mut self, ui: &mut egui::Ui, entry: &AssetEntry) {
        let relative = entry.relative_path.clone();
        let loaded = ParticleConfig::load_from_file(&relative);
        match loaded {
            Ok(config) => {
                ui.label(format!(
                    "Duration: {:.2}s  ({})",
                    config.main.duration,
                    if config.main.looping {
                        "looping"
                    } else {
                        "one shot"
                    }
                ));
                ui.label(format!(
                    "Emission: {:.1}/s   Max: {}",
                    config.emission.rate_over_time, config.main.max_particles
                ));
                ui.label(format!(
                    "{} / {}",
                    config.renderer.blend_mode.label(),
                    config.renderer.render_mode.label()
                ));
                draw_gradient_bar(ui, &config.color.gradient, 220.0);

                ui.add_space(8.0);
                if ui.button("Spawn Particle Effect in Scene").clicked() {
                    self.spawn_particle_asset(&relative);
                }
                if ui
                    .add_enabled(
                        self.selected_entity.is_some(),
                        egui::Button::new("Apply to Selected Entity"),
                    )
                    .clicked()
                {
                    self.apply_particle_to_selection(&relative);
                }
                if self.selected_entity.is_none() {
                    ui.weak("Select an entity in the Hierarchy to attach this effect.");
                }
                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new(
                        "Tip: drag this tile into the viewport to spawn it on the ground, \
                         or onto an entity/Inspector to attach it.",
                    )
                    .weak()
                    .small(),
                );
            }
            Err(error) => {
                ui.colored_label(
                    egui::Color32::from_rgb(240, 110, 110),
                    format!("Could not load this .nutfx file: {error}"),
                );
            }
        }
    }

    /// Prefab asset details: entity count, root and an instantiate button.
    fn asset_prefab_details(&mut self, ui: &mut egui::Ui, entry: &AssetEntry) {
        let relative = entry.relative_path.clone();
        match Prefab::load_from_file(&relative) {
            Ok(prefab) => {
                ui.label(format!("Entities: {}", prefab.entity_count()));
                if let Some(root) = prefab.root_name() {
                    ui.label(format!("Root: {root}"));
                }
                ui.add_space(8.0);
                if ui.button("Instantiate Prefab in Scene").clicked() {
                    self.spawn_prefab_asset(&relative, None);
                }
                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new(
                        "Tip: drag this tile into the viewport to place the prefab under the \
                         cursor, or double-click the tile to add it at its saved transform.",
                    )
                    .weak()
                    .small(),
                );
            }
            Err(error) => {
                ui.colored_label(
                    egui::Color32::from_rgb(240, 110, 110),
                    format!("Could not load this .nutprefab file: {error}"),
                );
            }
        }
    }

    /// Spawn a prefab asset. `position` overrides the saved root position.
    fn spawn_prefab_asset(&mut self, path: &str, position: Option<Vec3>) {
        match Prefab::load_from_file(path) {
            Ok(prefab) => {
                let name = prefab.root_name().unwrap_or("Prefab").to_owned();
                let count = prefab.entity_count();
                match prefab.instantiate(&mut self.scene, None, position) {
                    Some(root) => {
                        self.finish_create(
                            root,
                            format!(
                                "[Prefabs] Instantiated '{name}' from {path} ({count} entities)"
                            ),
                        );
                    }
                    None => self
                        .logs
                        .error(format!("[Prefabs] Could not instantiate {path}")),
                }
            }
            Err(error) => self
                .logs
                .error(format!("[Prefabs] Failed to load {path}: {error}")),
        }
    }

    /// Spawn a particle effect entity at the origin, selected and editable.
    fn spawn_particle_asset(&mut self, path: &str) {
        match ParticleConfig::load_from_file(path) {
            Ok(config) => self.spawn_particle_config_at(
                config,
                Some(path.to_owned()),
                Vec3::new(0.0, 0.6, 0.0),
            ),
            Err(error) => {
                self.logs
                    .error(format!("[Particles] Failed to load {path}: {error}"));
            }
        }
    }

    /// Spawn an already loaded particle configuration at the origin.
    fn spawn_particle_config(&mut self, config: ParticleConfig, asset_path: Option<String>) {
        self.spawn_particle_config_at(config, asset_path, Vec3::new(0.0, 0.6, 0.0));
    }

    /// Spawn a particle configuration at an explicit world position.
    fn spawn_particle_config_at(
        &mut self,
        config: ParticleConfig,
        asset_path: Option<String>,
        position: Vec3,
    ) {
        let name = asset_path
            .as_deref()
            .and_then(|path| Path::new(path).file_stem())
            .and_then(|stem| stem.to_str())
            .map(|stem| format!("{stem} Particles"))
            .unwrap_or_else(|| "Particle Effect".to_owned());
        let id = self
            .scene
            .create_entity(&name, Transform::from_translation(position));
        self.scene.insert_component(
            id,
            ParticleEmitter {
                asset_path,
                config,
                playing: true,
            },
        );
        self.scene.restart_particles(id);
        self.finish_create(
            id,
            format!(
                "[Particles] Spawned '{name}' at ({:.2}, {:.2}, {:.2})",
                position.x, position.y, position.z
            ),
        );
    }

    /// Apply a `.nutfx` preset to the currently selected entity.
    fn apply_particle_to_selection(&mut self, path: &str) {
        if let Some(selected) = self.selected_entity {
            self.apply_particle_to_entity(selected, path);
        }
    }

    /// Apply a `.nutfx` preset to one entity.
    fn apply_particle_to_entity(&mut self, entity: EntityId, path: &str) {
        let config = match ParticleConfig::load_from_file(path) {
            Ok(config) => config,
            Err(error) => {
                self.logs
                    .error(format!("[Particles] Failed to load {path}: {error}"));
                return;
            }
        };
        self.scene.insert_component(
            entity,
            ParticleEmitter {
                asset_path: Some(path.to_owned()),
                config,
                playing: true,
            },
        );
        self.scene.restart_particles(entity);
        self.select_single_entity(entity);
        self.mark_dirty();
        self.logs
            .info(format!("[Particles] Applied {path} to entity #{entity}"));
    }

    /// Rescan `assets/` and drop stale mesh/texture caches.
    fn refresh_assets(&mut self) {
        clear_character_cache();
        self.asset_catalog = AssetCatalog::scan(Path::new("."));
        self.asset_thumbnails.clear();
        self.anim_editor.reload_open_character();
        if let Some(renderer) = self.scene_renderer.as_mut() {
            renderer.reload_meshes();
        }
        if let Some(renderer) = self.anim_scene_renderer.as_mut() {
            renderer.reload_meshes();
        }
        self.scene.reload_meshes();
        self.logs.info(format!(
            "[Assets] Refreshed asset catalog ({} item(s))",
            self.asset_catalog.len()
        ));
    }

    /// Open the native file picker (or the inline path bar off Windows).
    fn open_import_dialog(&mut self) {
        if crate::file_dialog::NATIVE_DIALOG_AVAILABLE {
            let start = std::env::current_dir()
                .unwrap_or_else(|_| PathBuf::from("."))
                .join(&self.assets_folder);
            if let Some(path) = crate::file_dialog::pick_import_file(&start) {
                self.import_asset_path(&path);
            }
        } else {
            self.assets_import_open = !self.assets_import_open;
        }
    }

    /// Validate and copy one external file into the currently open folder.
    fn import_asset_path(&mut self, path: &Path) {
        let project_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        match import_file_to_folder(path, &project_root, &self.assets_folder) {
            Ok(entry) => {
                self.logs.info(format!(
                    "[Assets] Imported {} into {}",
                    entry.name, entry.parent_folder
                ));
                self.assets_folder = entry.parent_folder.clone();
                self.refresh_assets();
                self.assets_expand_ancestors(&entry.parent_folder);
                self.assets_selected = Some(entry.relative_path);
                self.inspector_asset_focus = true;
                self.assets_import_open = false;
                self.assets_import_path.clear();
                self.assets_search.clear();
                self.assets_particles_only = false;
                self.assets_materials_only = false;
                self.assets_characters_only = false;
                self.focus_tab(Tab::Assets);
            }
            Err(error) => {
                self.logs.error(format!(
                    "[Assets] Import failed for {}: {error}",
                    path.display()
                ));
                self.focus_tab(Tab::Console);
            }
        }
    }

    /// Create a folder inside the currently browsed folder.
    fn create_asset_folder(&mut self) {
        let name = self.assets_new_folder_name.clone();
        let project_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        match create_folder(&project_root, &self.assets_folder, &name) {
            Ok(folder) => {
                self.logs.info(format!("[Assets] Created folder {folder}"));
                self.assets_folder = folder.clone();
                self.assets_new_folder_open = false;
                self.assets_new_folder_name.clear();
                self.refresh_assets();
                self.assets_expand_ancestors(&folder);
            }
            Err(error) => self
                .logs
                .error(format!("[Assets] Could not create folder: {error}")),
        }
    }

    /// Save a Hierarchy drag as a prefab when released over the Assets tab.
    fn finish_hierarchy_drag(&mut self, ctx: &egui::Context) {
        let Some(entity) = self.dragged_hierarchy_entity else {
            return;
        };
        let pointer = ctx.pointer_latest_pos();

        if ctx.input(|input| input.pointer.any_down()) {
            if let Some(pointer) = pointer {
                self.hierarchy_drag_ghost(ctx, entity, pointer);
            }
            return;
        }

        self.dragged_hierarchy_entity = None;
        let Some(pointer) = pointer else {
            return;
        };

        if let Some(target) = self
            .script_variable_drop_targets
            .iter()
            .find(|target| target.rect.contains(pointer))
            .cloned()
        {
            self.assign_script_variable_entity(&target, entity);
            return;
        }

        // Dropping on a folder row saves inside that folder; dropping anywhere
        // in the grid uses the folder currently shown in the browser.
        let tree_folder = self
            .folder_drop_targets
            .iter()
            .find(|(rect, _)| rect.contains(pointer))
            .map(|(_, folder)| folder.clone());
        let grid_folder = self
            .assets_grid_rect
            .filter(|rect| rect.contains(pointer))
            .map(|_| self.assets_folder.clone());
        let Some(folder) = tree_folder.or(grid_folder) else {
            return;
        };
        self.save_entity_prefab(entity, &folder);
    }

    fn hierarchy_drag_ghost(&mut self, ctx: &egui::Context, entity: EntityId, pointer: egui::Pos2) {
        let name = self
            .scene
            .name_of(entity)
            .unwrap_or_else(|| format!("Entity {entity}"));
        let count = self
            .scene
            .subtree_snapshot(entity)
            .map(|snapshot| snapshot.entities.len())
            .unwrap_or(1);
        egui::Area::new(egui::Id::new("hierarchy-drag-ghost"))
            .order(egui::Order::Tooltip)
            .fixed_pos(pointer + egui::vec2(18.0, 18.0))
            .interactable(false)
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.strong(&name);
                    ui.weak(format!(
                        "Prefab | {count} entit{} | drop in Assets to save",
                        if count == 1 { "y" } else { "ies" }
                    ));
                });
            });
    }

    /// Serialize one entity subtree into the project's prefab folder.
    fn save_entity_prefab(&mut self, entity: EntityId, folder: &str) {
        let Some(prefab) = Prefab::from_entity(&self.scene, entity) else {
            self.logs
                .warn("[Prefabs] The selected entity could not be captured");
            return;
        };
        let name = self
            .scene
            .name_of(entity)
            .unwrap_or_else(|| "Prefab".to_owned());
        let sanitized: String = name
            .trim()
            .chars()
            .map(|character| {
                if matches!(
                    character,
                    '\\' | '/' | ':' | '*' | '?' | '"' | '<' | '>' | '|'
                ) {
                    '_'
                } else {
                    character
                }
            })
            .collect();
        let stem = sanitized.trim().trim_end_matches('.').trim();
        if stem.is_empty() {
            self.logs.warn("[Prefabs] Enter a valid entity name first");
            return;
        }

        let folder = folder.trim_end_matches('/').to_owned();
        if let Err(error) = std::fs::create_dir_all(&folder) {
            self.logs
                .error(format!("[Prefabs] Could not create {folder}: {error}"));
            return;
        }

        let mut path = format!("{folder}/{stem}.nutprefab");
        let mut index = 2;
        while Path::new(&path).exists() {
            path = format!("{folder}/{stem} {index}.nutprefab");
            index += 1;
        }

        match prefab.save_to_file(&path) {
            Ok(()) => {
                self.logs.info(format!(
                    "[Prefabs] Saved {path} ({} entities)",
                    prefab.entity_count()
                ));
                self.refresh_assets();
                let target_folder = folder.clone();
                self.assets_folder = folder;
                self.assets_expand_ancestors(&target_folder);
                self.assets_particles_only = false;
                self.assets_selected = Some(path);
                self.inspector_asset_focus = true;
            }
            Err(error) => {
                self.logs
                    .error(format!("[Prefabs] Failed to save {path}: {error}"));
            }
        }
    }

    /// Draw the drag ghost and resolve a released asset drag.
    fn finish_asset_drag(&mut self, ctx: &egui::Context) {
        let Some(asset) = self.dragged_asset.clone() else {
            return;
        };
        let pointer = ctx.pointer_latest_pos();

        if ctx.input(|input| input.pointer.any_down()) {
            if let Some(pointer) = pointer {
                self.asset_drag_ghost(ctx, &asset, pointer);
            }
            return;
        }

        self.dragged_asset = None;
        let Some(pointer) = pointer else {
            return;
        };

        if asset.kind == AssetKind::Script {
            let target = self
                .script_drop_targets
                .iter()
                .find(|(rect, _)| rect.contains(pointer))
                .map(|(_, index)| *index);
            if let (Some(index), Some(owner)) = (target, self.selected_entity) {
                self.attach_script_to_component(owner, index, &asset.relative_path);
                return;
            }
        }

        // Dropping on the folder tree moves the asset there.
        if let Some(folder) = self
            .folder_drop_targets
            .iter()
            .find(|(rect, _)| rect.contains(pointer))
            .map(|(_, folder)| folder.clone())
        {
            let project_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            match move_asset_to_folder(&project_root, &asset.relative_path, &folder) {
                Ok(entry) => {
                    self.logs.info(format!(
                        "[Assets] Moved '{}' into {}",
                        entry.name, entry.parent_folder
                    ));
                    self.assets_folder = entry.parent_folder.clone();
                    self.refresh_assets();
                    self.assets_expand_ancestors(&entry.parent_folder);
                    self.assets_selected = Some(entry.relative_path);
                    self.inspector_asset_focus = true;
                }
                Err(error) => self.logs.error(format!("[Assets] Move failed: {error}")),
            }
            return;
        }

        if asset.kind == AssetKind::Material {
            if let Some(rect) = self.material_drop_rect {
                if rect.contains(pointer) {
                    self.assign_material_to_selection(&asset.relative_path);
                    return;
                }
            }
        }
        if asset.kind == AssetKind::Texture2D {
            if let Some((rect, material_path)) = self.material_albedo_drop_rect.clone() {
                if rect.contains(pointer) {
                    self.set_material_texture(&material_path, true, &asset.relative_path);
                    return;
                }
            }
            if let Some((rect, material_path)) = self.material_normal_drop_rect.clone() {
                if rect.contains(pointer) {
                    self.set_material_texture(&material_path, false, &asset.relative_path);
                    return;
                }
            }
        }

        if let Some(rect) = self.viewport_rect {
            if rect.contains(pointer) {
                self.drop_asset_in_viewport(&asset, pointer, rect);
                return;
            }
        }
        if let Some(rect) = self.inspector_rect {
            if rect.contains(pointer) {
                self.assign_asset_to_selection(&asset);
                return;
            }
        }
    }

    fn asset_drag_ghost(&mut self, ctx: &egui::Context, asset: &AssetEntry, pointer: egui::Pos2) {
        let texture = self
            .asset_thumbnails
            .thumbnail(ctx, asset)
            .map(|texture| texture.id());
        egui::Area::new(egui::Id::new("asset-drag-ghost"))
            .order(egui::Order::Tooltip)
            .fixed_pos(pointer + egui::vec2(18.0, 18.0))
            .interactable(false)
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        if let Some(id) = texture {
                            ui.add(egui::Image::new((id, egui::vec2(40.0, 40.0))));
                        }
                        ui.vertical(|ui| {
                            ui.strong(&asset.name);
                            ui.weak(asset.kind.label());
                        });
                    });
                });
            });
    }

    /// World point for an asset dropped into the viewport: the ground plane
    /// under the cursor, or a point 20 units ahead when aiming at the horizon.
    fn asset_drop_point(&self, ray: &Ray) -> Vec3 {
        let camera = self.viewport_camera();
        let hit = ray.intersect_horizontal_plane(0.0).filter(|point| {
            let offset = *point - camera.position;
            offset.dot(ray.direction) > 0.0 && offset.length() <= 120.0
        });
        hit.unwrap_or_else(|| camera.position + camera.forward() * 20.0)
    }

    fn drop_asset_in_viewport(
        &mut self,
        asset: &AssetEntry,
        pointer: egui::Pos2,
        rect: egui::Rect,
    ) {
        let uv = glam::Vec2::new(
            ((pointer.x - rect.min.x) / rect.width().max(1.0)).clamp(0.0, 1.0),
            ((pointer.y - rect.min.y) / rect.height().max(1.0)).clamp(0.0, 1.0),
        );
        let aspect = rect.width() / rect.height().max(1.0);
        let ray = self.viewport_camera().viewport_ray(uv, aspect);
        let name = Path::new(&asset.relative_path)
            .file_stem()
            .and_then(|name| name.to_str())
            .unwrap_or("Asset")
            .to_owned();

        match asset.kind {
            AssetKind::Character => {
                let position = self.asset_drop_point(&ray);
                self.spawn_character_asset(&asset.relative_path, Some(position));
            }
            AssetKind::Model3D => {
                // Rest the model's local AABB on the ground plane.
                let lift = self
                    .asset_thumbnails
                    .mesh(&asset.relative_path)
                    .map(|mesh| -mesh.aabb_min.y)
                    .unwrap_or(0.0);
                let position = self.asset_drop_point(&ray) + Vec3::Y * lift;
                let id = self
                    .scene
                    .create_entity(name.clone(), Transform::from_translation(position));
                let mut renderer = MeshRenderer::new(PrimitiveKind::Cube, [0.9, 0.92, 0.96, 1.0])
                    .with_mesh(&asset.relative_path);
                if asset.relative_path.to_ascii_lowercase().ends_with(".fbx") {
                    let stem = Path::new(&asset.relative_path)
                        .file_stem()
                        .and_then(|value| value.to_str())
                        .unwrap_or("model");
                    renderer =
                        renderer.with_material_path(format!("assets/materials/{stem}.nutmat"));
                }
                self.scene.insert_component(id, renderer);
                self.finish_create(
                    id,
                    format!(
                        "[Assets] Spawned 3D model '{name}' at ({:.2}, {:.2}, {:.2})",
                        position.x, position.y, position.z
                    ),
                );
            }
            AssetKind::Texture2D => {
                if let Some((hit, _)) = self
                    .scene
                    .pick_entity(ray)
                    .filter(|(entity, _)| !self.is_ground_like(*entity))
                {
                    self.select_single_entity(hit);
                    self.assign_texture_to_entity(hit, &asset.relative_path);
                    self.logs.info(format!(
                        "[Assets] Applied texture {} to entity #{hit}",
                        asset.relative_path
                    ));
                } else {
                    let point = self.asset_drop_point(&ray);
                    let position = Vec3::new(point.x, point.y + 0.5, point.z);
                    let id = self
                        .scene
                        .create_entity(name.clone(), Transform::from_translation(position));
                    self.scene.insert_component(
                        id,
                        MeshRenderer::new(PrimitiveKind::SpriteQuad, [1.0; 4])
                            .with_texture(&asset.relative_path)
                            .with_unlit(true),
                    );
                    self.finish_create(
                        id,
                        format!(
                            "[Assets] Spawned sprite '{name}' at ({:.2}, {:.2}, {:.2})",
                            position.x, position.y, position.z
                        ),
                    );
                }
            }
            AssetKind::ParticleEffect => {
                // Dropping on a real object attaches the effect; the ground
                // plane is treated as empty space so effects can be spawned on
                // it instead of being attached to the floor.
                let attach = self
                    .scene
                    .pick_entity(ray)
                    .filter(|(entity, _)| !self.is_ground_like(*entity));
                if let Some((hit, _)) = attach {
                    self.apply_particle_to_entity(hit, &asset.relative_path);
                } else {
                    let point = self.asset_drop_point(&ray);
                    let position = Vec3::new(point.x, point.y + 0.4, point.z);
                    match ParticleConfig::load_from_file(&asset.relative_path) {
                        Ok(config) => self.spawn_particle_config_at(
                            config,
                            Some(asset.relative_path.clone()),
                            position,
                        ),
                        Err(error) => self.logs.error(format!(
                            "[Particles] Failed to load {}: {error}",
                            asset.relative_path
                        )),
                    }
                }
            }
            AssetKind::Prefab => {
                let point = self.asset_drop_point(&ray);
                self.spawn_prefab_asset(&asset.relative_path, Some(point));
            }
            AssetKind::Material => {
                if let Some((hit, _)) = self
                    .scene
                    .pick_entity(ray)
                    .filter(|(entity, _)| !self.is_ground_like(*entity))
                {
                    let has_mesh = self
                        .scene
                        .find_by_id(hit)
                        .map(|entity| self.scene.world().get::<&MeshRenderer>(entity).is_ok())
                        .unwrap_or(false);
                    if has_mesh {
                        self.assign_material_to_entity(hit, &asset.relative_path);
                    } else {
                        self.logs
                            .warn(format!("[Material] Entity #{hit} has no Mesh Renderer."));
                    }
                } else {
                    let point = self.asset_drop_point(&ray);
                    let position = Vec3::new(point.x, point.y + 0.5, point.z);
                    let id = self
                        .scene
                        .create_entity(name, Transform::from_translation(position));
                    self.scene.insert_component(
                        id,
                        MeshRenderer::new(PrimitiveKind::Cube, [1.0; 4])
                            .with_material_path(&asset.relative_path),
                    );
                    self.finish_create(
                        id,
                        format!(
                            "[Material] Spawned preview cube with '{}'",
                            asset.relative_path
                        ),
                    );
                }
            }
            _ => {}
        }
    }
    fn is_ground_like(&self, id: EntityId) -> bool {
        let Some(entity) = self.scene.find_by_id(id) else {
            return false;
        };
        let Ok(mesh) = self.scene.world().get::<&MeshRenderer>(entity) else {
            return false;
        };
        if mesh.primitive != PrimitiveKind::Plane {
            return false;
        }
        let Ok(world) = self.scene.world().get::<&WorldTransform>(entity) else {
            return false;
        };
        world.0.x_axis.length() >= 5.0 || world.0.z_axis.length() >= 5.0
    }

    fn assign_asset_to_selection(&mut self, asset: &AssetEntry) {
        match asset.kind {
            AssetKind::Model3D => self.assign_mesh_to_selection(&asset.relative_path),
            AssetKind::Texture2D => self.assign_texture_to_selection(&asset.relative_path),
            AssetKind::ParticleEffect => self.apply_particle_to_selection(&asset.relative_path),
            AssetKind::Prefab => self.spawn_prefab_asset(&asset.relative_path, None),
            AssetKind::Material => self.assign_material_to_selection(&asset.relative_path),
            AssetKind::Character => self.assign_character_asset_to_selection(&asset.relative_path),
            AssetKind::Animator => self.assign_animator_to_selection(&asset.relative_path),
            _ => self.logs.warn(
                "[Assets] Only 3D models, characters, animator controllers, materials, textures, particle effects and prefabs can be added to entities",
            ),
        }
    }

    fn spawn_character_asset(&mut self, character_path: &str, position: Option<Vec3>) {
        let name = Path::new(character_path)
            .file_stem()
            .and_then(|name| name.to_str())
            .unwrap_or("Character")
            .to_owned();
        let position = position.unwrap_or(Vec3::ZERO);
        let id = self
            .scene
            .create_entity(name.clone(), Transform::from_translation(position));
        let mut component = CharacterComponent {
            character_path: character_path.to_owned(),
            ..CharacterComponent::default()
        };
        if let Ok(asset) = load_character_cached(Path::new("."), character_path) {
            component.current_local_pose = asset.skeleton.bind_pose_local_transforms();
        }
        self.scene.insert_component(id, component);
        self.finish_create(
            id,
            format!(
                "[Assets] Spawned character {character_path} at ({:.2}, {:.2}, {:.2})",
                position.x, position.y, position.z
            ),
        );
    }

    fn assign_character_asset_to_selection(&mut self, character_path: &str) {
        let Some(id) = self.selected_entity else {
            return;
        };
        let Some(entity) = self.scene.find_by_id(id) else {
            return;
        };
        let mut component = self
            .scene
            .world()
            .get::<&CharacterComponent>(entity)
            .ok()
            .map(|value| (*value).clone())
            .unwrap_or_default();
        component.character_path = character_path.to_owned();
        component.active_animation_index = 0;
        component.current_time = 0.0;
        component.current_local_pose.clear();
        self.scene.insert_component(id, component);
        self.mark_dirty();
        self.logs.info(format!(
            "[Assets] Assigned character {character_path} to entity #{id}"
        ));
    }

    fn assign_animator_to_selection(&mut self, controller_path: &str) {
        let Some(id) = self.selected_entity else {
            return;
        };
        let Some(entity) = self.scene.find_by_id(id) else {
            return;
        };
        if self
            .scene
            .world()
            .get::<&CharacterComponent>(entity)
            .is_err()
        {
            self.logs
                .warn("[Animator] Select an entity with a Character component first.");
            return;
        }
        let mut component = self
            .scene
            .world()
            .get::<&AnimatorComponent>(entity)
            .ok()
            .map(|value| (*value).clone())
            .unwrap_or_default();
        component.controller_path = controller_path.to_owned();
        self.scene.insert_component(id, component);
        self.mark_dirty();
        self.logs.info(format!(
            "[Animator] Assigned {controller_path} to entity #{id}"
        ));
    }

    fn spawn_model_asset(&mut self, mesh_path: &str) {
        let name = Path::new(mesh_path)
            .file_stem()
            .and_then(|name| name.to_str())
            .unwrap_or("3D Model")
            .to_owned();
        let lift = self
            .asset_thumbnails
            .mesh(mesh_path)
            .map(|mesh| -mesh.aabb_min.y)
            .unwrap_or(0.0);
        let position = Vec3::new(0.0, lift, 0.0);
        let id = self
            .scene
            .create_entity(name, Transform::from_translation(position));
        let mut renderer =
            MeshRenderer::new(PrimitiveKind::Cube, [0.86, 0.88, 0.94, 1.0]).with_mesh(mesh_path);
        if mesh_path.to_ascii_lowercase().ends_with(".fbx") {
            let stem = Path::new(mesh_path)
                .file_stem()
                .and_then(|value| value.to_str())
                .unwrap_or("model");
            renderer = renderer.with_material_path(format!("assets/materials/{stem}.nutmat"));
        }
        self.scene.insert_component(id, renderer);
        self.finish_create(
            id,
            format!(
                "[Assets] Spawned 3D model {mesh_path} at ({:.2}, {:.2}, {:.2})",
                position.x, position.y, position.z
            ),
        );
    }

    fn assign_mesh_to_selection(&mut self, mesh_path: &str) {
        let Some(id) = self.selected_entity else {
            return;
        };
        let Some(entity) = self.scene.find_by_id(id) else {
            return;
        };
        let mut mesh = self
            .scene
            .world()
            .get::<&MeshRenderer>(entity)
            .ok()
            .map(|mesh| (*mesh).clone())
            .unwrap_or_default();
        mesh.mesh_path = Some(mesh_path.to_owned());
        self.scene.insert_component(id, mesh);
        self.mark_dirty();
        self.logs
            .info(format!("[Assets] Assigned {mesh_path} to entity #{id}"));
    }

    fn assign_texture_to_selection(&mut self, texture_path: &str) {
        let Some(id) = self.selected_entity else {
            return;
        };
        self.assign_texture_to_entity(id, texture_path);
    }

    fn selected_entity_has_mesh(&self) -> bool {
        self.selected_entity
            .and_then(|id| self.scene.find_by_id(id))
            .map(|entity| self.scene.world().get::<&MeshRenderer>(entity).is_ok())
            .unwrap_or(false)
    }

    /// Run the local normal-map generator and refresh the asset browser.
    fn generate_normal_map_asset(&mut self, texture_path: &str) -> Option<AssetEntry> {
        let project_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let params = self.normal_gen_params;
        match generate_normal_map_for_asset(&project_root, texture_path, &params) {
            Ok(entry) => {
                self.logs.info(format!(
                    "[AI Normal Gen] Generated normal map '{}'",
                    entry.relative_path
                ));
                self.assets_folder = entry.parent_folder.clone();
                self.refresh_assets();
                self.assets_expand_ancestors(&entry.parent_folder);
                Some(entry)
            }
            Err(error) => {
                self.logs
                    .error(format!("[AI Normal Gen] Failed to generate: {error}"));
                None
            }
        }
    }

    /// Assign an existing texture as the selected mesh's normal map.
    fn assign_normal_map_to_selection(&mut self, normal_map_path: &str) {
        let Some(id) = self.selected_entity else {
            self.logs
                .warn("[Inspector] Select an entity with a Mesh Renderer first.");
            return;
        };
        let Some(entity) = self.scene.find_by_id(id) else {
            return;
        };
        let Ok(mut mesh) = self
            .scene
            .world()
            .get::<&MeshRenderer>(entity)
            .map(|mesh| (*mesh).clone())
        else {
            self.logs.warn(format!(
                "[Inspector] Entity #{id} has no Mesh Renderer, so it cannot use a normal map."
            ));
            return;
        };
        mesh.normal_map_path = Some(normal_map_path.to_owned());
        self.scene.insert_component(id, mesh);
        self.mark_dirty();
        self.logs.info(format!(
            "[Inspector] Assigned normal map {normal_map_path} to entity #{id}"
        ));
    }

    /// Create a new `.nutmat` in `folder_rel` (under assets/) and optionally
    /// reveal it in the Assets browser.
    fn create_material_asset_in_folder(
        &mut self,
        folder_rel: &str,
        select: bool,
    ) -> Option<String> {
        let project_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let folder = folder_rel.trim_matches('/');
        let folder = if folder.is_empty() { "assets" } else { folder };
        let directory = project_root.join(folder);
        if let Err(error) = fs::create_dir_all(&directory) {
            self.logs
                .error(format!("[Material] Could not create {folder}: {error}"));
            return None;
        }

        let mut index = 1;
        let (stem, path) = loop {
            let stem = if index == 1 {
                "New Material".to_owned()
            } else {
                format!("New Material {index}")
            };
            let path = directory.join(format!("{stem}.nutmat"));
            if !path.exists() {
                break (stem, path);
            }
            index += 1;
        };
        let material = MaterialAsset {
            name: stem,
            ..MaterialAsset::default()
        };
        if let Err(error) = material.save_to_file(&path) {
            self.logs
                .error(format!("[Material] Could not create material: {error}"));
            return None;
        }
        let relative_path =
            format!("{folder}/{}", path.file_name()?.to_string_lossy()).replace('\\', "/");
        self.refresh_assets();
        if select {
            self.assets_folder = folder.to_owned();
            self.assets_selected = Some(relative_path.clone());
            self.inspector_asset_focus = true;
        }
        self.logs
            .info(format!("[Material] Created '{relative_path}'"));
        Some(relative_path)
    }

    fn create_material_asset_in_default_folder(&mut self) -> Option<String> {
        self.create_material_asset_in_folder("assets/materials", false)
    }

    fn assign_material_to_selection(&mut self, material_path: &str) {
        let Some(id) = self.selected_entity else {
            self.logs
                .warn("[Inspector] Select an entity with a Mesh Renderer first.");
            return;
        };
        self.assign_material_to_entity(id, material_path);
    }

    fn assign_material_to_entity(&mut self, id: EntityId, material_path: &str) {
        let Some(entity) = self.scene.find_by_id(id) else {
            return;
        };
        let Ok(mut mesh) = self
            .scene
            .world()
            .get::<&MeshRenderer>(entity)
            .map(|mesh| (*mesh).clone())
        else {
            self.logs
                .warn(format!("[Material] Entity #{id} has no Mesh Renderer."));
            return;
        };
        mesh.material_path = Some(material_path.to_owned());
        self.scene.insert_component(id, mesh);
        self.mark_dirty();
        if let Some(name) = self.scene.name_of(id) {
            self.logs
                .info(format!("[Material] Assigned '{material_path}' to '{name}'"));
        }
    }

    fn set_material_texture(&mut self, material_path: &str, albedo: bool, texture_path: &str) {
        let project_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let fallback = MaterialAsset::starter_for_path(material_path).unwrap_or_default();
        let mut material =
            MaterialAsset::load_from_file(&project_root.join(material_path)).unwrap_or(fallback);
        if albedo {
            material.albedo_texture = Some(texture_path.to_owned());
        } else {
            material.normal_map = Some(texture_path.to_owned());
        }
        if let Err(error) = material.save_to_file(&project_root.join(material_path)) {
            self.logs.error(format!(
                "[Material] Could not save {material_path}: {error}"
            ));
            return;
        }
        self.asset_thumbnails.invalidate_material(material_path);
        self.logs.info(format!(
            "[Material] Assigned {} texture '{texture_path}' to '{material_path}'",
            if albedo { "albedo" } else { "normal-map" }
        ));
    }

    /// Shared Material editor used by the entity Inspector and the Assets tab.
    fn material_editor_ui(&mut self, ui: &mut egui::Ui, material_path: &str) {
        let project_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let fallback = MaterialAsset::starter_for_path(material_path).unwrap_or_default();
        let mut material =
            MaterialAsset::load_from_file(&project_root.join(material_path)).unwrap_or(fallback);
        ui.separator();
        let changed = self.material_controls_ui(ui, material_path, &mut material);

        if changed {
            let path = project_root.join(material_path);
            if let Err(error) = material.save_to_file(&path) {
                self.logs.error(format!(
                    "[Material] Could not save '{material_path}': {error}"
                ));
            } else {
                self.asset_thumbnails.invalidate_material(material_path);
            }
        }
    }

    /// Shared searchable asset list used by Material and texture pickers.
    ///
    /// Each row starts with the generated 18px asset thumbnail; the search field
    /// at the top filters by display name or relative path.
    fn searchable_asset_picker(
        &mut self,
        ui: &mut egui::Ui,
        id_salt: &str,
        selected: &mut Option<String>,
        none_label: &str,
        kind: AssetKind,
    ) -> bool {
        let entries: Vec<AssetEntry> = self
            .asset_catalog
            .entries()
            .iter()
            .filter(|entry| entry.kind == kind)
            .cloned()
            .collect();
        let ctx = ui.ctx().clone();
        let choices: Vec<(String, String, Option<egui::TextureId>)> = entries
            .into_iter()
            .map(|entry| {
                let label =
                    if kind == AssetKind::Texture2D && entry.parent_folder != "assets/textures" {
                        format!("{} ({})", entry.name, entry.relative_path)
                    } else {
                        entry.name.clone()
                    };
                let thumbnail = self
                    .asset_thumbnails
                    .thumbnail(&ctx, &entry)
                    .map(|texture| texture.id());
                (entry.relative_path, label, thumbnail)
            })
            .collect();

        let search_id = ui.make_persistent_id(format!("{id_salt}-search"));
        let mut search = ui.data_mut(|data| data.get_temp::<String>(search_id).unwrap_or_default());
        ui.set_min_width(260.0);
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut search)
                    .hint_text(match kind {
                        AssetKind::Material => "Search materials...",
                        _ => "Search textures...",
                    })
                    .desired_width(220.0),
            );
            if !search.is_empty() && ui.small_button("x").clicked() {
                search.clear();
            }
        });
        ui.separator();

        let search_lower = search.to_lowercase();
        let mut changed = false;
        if ui
            .selectable_label(selected.is_none(), none_label)
            .clicked()
        {
            *selected = None;
            changed = true;
            ui.close();
        }
        for (path, label, thumbnail) in &choices {
            if !search_lower.is_empty()
                && !label.to_lowercase().contains(&search_lower)
                && !path.to_lowercase().contains(&search_lower)
            {
                continue;
            }
            let is_selected = selected.as_deref() == Some(path.as_str());
            let clicked = ui
                .horizontal(|ui| {
                    if let Some(thumbnail) = thumbnail {
                        ui.add(egui::Image::new((*thumbnail, egui::vec2(18.0, 18.0))));
                    } else {
                        ui.add_space(18.0);
                    }
                    ui.selectable_label(is_selected, label).clicked()
                })
                .inner;
            if clicked {
                *selected = Some(path.clone());
                changed = true;
                search.clear();
                ui.close();
            }
        }
        ui.data_mut(|data| data.insert_temp(search_id, search));
        changed
    }

    fn material_controls_ui(
        &mut self,
        ui: &mut egui::Ui,
        material_path: &str,
        material: &mut MaterialAsset,
    ) -> bool {
        let mut changed = false;

        // Header with the CPU-shaded 3D sphere preview.
        let entry = self.asset_catalog.find(material_path).cloned();
        if let Some(entry) = entry {
            let ctx = ui.ctx().clone();
            let texture_id = self
                .asset_thumbnails
                .thumbnail(&ctx, &entry)
                .map(|texture| texture.id());
            if let Some(texture_id) = texture_id {
                ui.horizontal(|ui| {
                    ui.add(egui::Image::new((texture_id, egui::vec2(96.0, 96.0))));
                    ui.vertical(|ui| {
                        ui.strong(material.name.as_str());
                        ui.monospace(material_path);
                    });
                });
            }
        } else {
            ui.strong(material.name.as_str());
            ui.monospace(material_path);
        }
        ui.separator();

        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Shading Mode").weak());
            changed |= ui
                .selectable_value(&mut material.shading_model, ShadingModel::PbrLit, "PBR Lit")
                .changed();
            changed |= ui
                .selectable_value(&mut material.shading_model, ShadingModel::Unlit, "Unlit")
                .changed();
        });

        let mut alpha_choice = match material.alpha_mode {
            AlphaMode::Opaque => 0,
            AlphaMode::Cutout { .. } => 1,
            AlphaMode::Transparent => 2,
        };
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Rendering").weak());
            egui::ComboBox::from_id_salt(format!("material-alpha-{material_path}"))
                .selected_text(material.alpha_mode.label())
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut alpha_choice, 0, "Opaque");
                    ui.selectable_value(&mut alpha_choice, 1, "Cutout");
                    ui.selectable_value(&mut alpha_choice, 2, "Transparent");
                });
        });
        if alpha_choice
            != match material.alpha_mode {
                AlphaMode::Opaque => 0,
                AlphaMode::Cutout { .. } => 1,
                AlphaMode::Transparent => 2,
            }
        {
            material.alpha_mode = match alpha_choice {
                0 => AlphaMode::Opaque,
                1 => AlphaMode::Cutout { cutoff: 0.1 },
                _ => AlphaMode::Transparent,
            };
            changed = true;
        }
        if let AlphaMode::Cutout { cutoff } = &mut material.alpha_mode {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Alpha Cutoff").weak());
                changed |= ui.add(egui::Slider::new(cutoff, 0.01..=0.99)).changed();
            });
        }
        changed |= ui
            .checkbox(&mut material.double_sided, "Double-Sided")
            .on_hover_text(
                "Disable back-face culling for foliage cards, curtains and other one-sided meshes.",
            )
            .changed();

        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Base Color").weak());
            changed |= ui
                .color_edit_button_rgba_unmultiplied(&mut material.base_color)
                .changed();
        });

        let albedo_row = ui
            .horizontal(|ui| {
                ui.label(egui::RichText::new("Albedo Texture").weak());
                let selected_name = material
                    .albedo_texture
                    .as_deref()
                    .map(|path| {
                        Path::new(path)
                            .file_name()
                            .and_then(|name| name.to_str())
                            .unwrap_or(path)
                    })
                    .unwrap_or("None (White)");
                egui::ComboBox::from_id_salt(format!("material-albedo-{material_path}"))
                    .selected_text(selected_name)
                    .show_ui(ui, |ui| {
                        changed |= self.searchable_asset_picker(
                            ui,
                            "material-albedo-list",
                            &mut material.albedo_texture,
                            "None (White)",
                            AssetKind::Texture2D,
                        );
                    });
            })
            .response;
        self.material_albedo_drop_rect = Some((albedo_row.rect, material_path.to_owned()));

        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Metallic").weak());
            changed |= ui
                .add(egui::Slider::new(&mut material.metallic, 0.0..=1.0))
                .changed();
        });
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Smoothness").weak());
            changed |= ui
                .add(egui::Slider::new(&mut material.smoothness, 0.0..=1.0))
                .changed();
        });
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Reflectance").weak());
            changed |= ui
                .add(egui::Slider::new(&mut material.reflectance, 0.0..=1.0))
                .changed();
        });

        let normal_row = ui
            .horizontal(|ui| {
                ui.label(egui::RichText::new("Normal Map").weak());
                let selected_name = material
                    .normal_map
                    .as_deref()
                    .map(|path| {
                        Path::new(path)
                            .file_name()
                            .and_then(|name| name.to_str())
                            .unwrap_or(path)
                    })
                    .unwrap_or("None (Flat)");
                egui::ComboBox::from_id_salt(format!("material-normal-{material_path}"))
                    .selected_text(selected_name)
                    .show_ui(ui, |ui| {
                        changed |= self.searchable_asset_picker(
                            ui,
                            "material-normal-list",
                            &mut material.normal_map,
                            "None (Flat)",
                            AssetKind::Texture2D,
                        );
                    });
            })
            .response;
        self.material_normal_drop_rect = Some((normal_row.rect, material_path.to_owned()));

        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Normal Strength").weak());
            changed |= ui
                .add(egui::Slider::new(&mut material.normal_strength, 0.0..=3.0))
                .changed();
        });
        if ui
            .add_enabled(
                material.albedo_texture.is_some(),
                egui::Button::new("Generate Normal Map from Albedo (Local AI)"),
            )
            .clicked()
        {
            if let Some(source) = material.albedo_texture.clone() {
                if let Some(generated) = self.generate_normal_map_asset(&source) {
                    material.normal_map = Some(generated.relative_path);
                    changed = true;
                }
            }
        }

        changed |= ui
            .checkbox(&mut material.emission_enabled, "Enable Emission")
            .changed();
        if material.emission_enabled {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Emission Color").weak());
                changed |= ui
                    .color_edit_button_rgb(&mut material.emission_color)
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Emission Intensity").weak());
                changed |= ui
                    .add(egui::Slider::new(
                        &mut material.emission_intensity,
                        0.0..=20.0,
                    ))
                    .changed();
            });
        }

        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Tiling").weak());
            changed |= ui
                .add(egui::DragValue::new(&mut material.uv_tiling[0]).speed(0.05))
                .changed();
            changed |= ui
                .add(egui::DragValue::new(&mut material.uv_tiling[1]).speed(0.05))
                .changed();
        });
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Offset").weak());
            changed |= ui
                .add(egui::DragValue::new(&mut material.uv_offset[0]).speed(0.05))
                .changed();
            changed |= ui
                .add(egui::DragValue::new(&mut material.uv_offset[1]).speed(0.05))
                .changed();
        });

        changed
    }

    fn assign_texture_to_entity(&mut self, id: EntityId, texture_path: &str) {
        let Some(entity) = self.scene.find_by_id(id) else {
            return;
        };
        // A PNG dropped on a particle emitter becomes its particle texture.
        let emitter = self
            .scene
            .world()
            .get::<&ParticleEmitter>(entity)
            .ok()
            .map(|value| (*value).clone());
        if let Some(mut emitter) = emitter {
            emitter.config.renderer.texture_path = Some(texture_path.to_owned());
            self.scene.insert_component(id, emitter);
            self.mark_dirty();
            self.logs.info(format!(
                "[Particles] Assigned texture {texture_path} to emitter #{id}"
            ));
            return;
        }

        let mut mesh = self
            .scene
            .world()
            .get::<&MeshRenderer>(entity)
            .ok()
            .map(|mesh| (*mesh).clone())
            .unwrap_or_default();
        mesh.texture_path = Some(texture_path.to_owned());
        self.scene.insert_component(id, mesh);
        self.mark_dirty();
        self.logs.info(format!(
            "[Assets] Assigned texture {texture_path} to entity #{id}"
        ));
    }

    fn spawn_sprite_asset(&mut self, texture_path: &str) {
        let name = Path::new(texture_path)
            .file_stem()
            .and_then(|name| name.to_str())
            .unwrap_or("Sprite")
            .to_owned();
        let id = self
            .scene
            .create_entity(name, Transform::from_translation(Vec3::new(0.0, 1.0, 0.0)));
        self.scene.insert_component(
            id,
            MeshRenderer::new(PrimitiveKind::SpriteQuad, [1.0; 4])
                .with_texture(texture_path)
                .with_unlit(true),
        );
        self.finish_create(id, format!("[Assets] Spawned a sprite with {texture_path}"));
    }

    fn open_scene_asset(&mut self, relative_path: &str) {
        self.load_scene_path(PathBuf::from(relative_path));
    }

    fn attach_script_to_selection(&mut self, script_path: &str) {
        let Some(id) = self.selected_entity else {
            return;
        };
        let mut scripts = self.scene.scripts_of(id);
        if scripts
            .iter()
            .any(|script| script.script_path == script_path)
        {
            self.logs.warn(format!(
                "[Assets] {script_path} is already attached to entity #{id}"
            ));
            return;
        }
        scripts.push(LuaScript {
            script_path: script_path.to_owned(),
            enabled: true,
            ..Default::default()
        });
        self.scene.set_entity_scripts(id, scripts);
        self.mark_dirty();
        self.logs
            .info(format!("[Assets] Attached {script_path} to entity #{id}"));
    }

    fn parse_lua_console_location(message: &str) -> Option<(String, usize)> {
        for marker in [".lua):", ".lua:"] {
            let Some(index) = message.find(marker) else {
                continue;
            };
            let path_end = index + 4;
            let path_start = message[..index]
                .rfind(|ch: char| ch.is_whitespace() || matches!(ch, '(' | '[' | '"' | '\''))
                .map(|position| position + 1)
                .unwrap_or(0);
            let mut path = message[path_start..path_end].trim().replace('\\', "/");
            if let Some(stripped) = path.strip_prefix("([") {
                path = stripped.to_owned();
            }
            let line_text = &message[path_end + marker.len() - 4..];
            let digits: String = line_text
                .trim_start_matches([')', ']', ':'])
                .chars()
                .take_while(|ch| ch.is_ascii_digit())
                .collect();
            if !path.is_empty() {
                let line = digits.parse::<usize>().unwrap_or(1).max(1);
                return Some((path, line));
            }
        }
        None
    }

    fn console_ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.heading("Console");
            if ui.button("Clear").clicked() {
                self.logs.clear();
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(egui::RichText::new(format!("{} messages", self.logs.len())).weak());
            });
        });
        ui.separator();

        let entries: Vec<_> = self.logs.iter().cloned().collect();
        let mut jump_target: Option<(String, usize)> = None;
        let mut fix_target: Option<(String, usize, String)> = None;
        egui::ScrollArea::vertical()
            .stick_to_bottom(true)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if entries.is_empty() {
                    ui.weak("No messages yet.");
                }
                for entry in &entries {
                    let color = match entry.level {
                        LogLevel::Info => egui::Color32::from_gray(205),
                        LogLevel::Warn => egui::Color32::from_rgb(240, 190, 90),
                        LogLevel::Error => egui::Color32::from_rgb(240, 110, 110),
                    };
                    let text = format!("[{:>7.2}s] {}", entry.seconds(), entry.message);
                    if let Some((path, line)) = Self::parse_lua_console_location(&entry.message) {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(egui::RichText::new(&text).monospace().small().color(color));
                            if ui.small_button("Jump to Line").clicked() {
                                jump_target = Some((path.clone(), line));
                            }
                            if ui.small_button("Fix with AI").clicked() {
                                fix_target = Some((path.clone(), line, entry.message.clone()));
                            }
                        });
                    } else {
                        ui.label(egui::RichText::new(&text).monospace().small().color(color));
                    }
                }
            });
        if let Some((path, line)) = jump_target {
            self.jump_to_script_error(&path, line);
        }
        if let Some((path, line, message)) = fix_target {
            self.fix_script_error_with_ai(&path, line, &message);
        }
    }

    fn is_3d(&self) -> bool {
        self.scene.camera.projection.is_perspective()
    }

    fn set_projection_mode(&mut self, perspective: bool) {
        if self.is_3d() == perspective {
            return;
        }
        let previous = self.scene.camera.projection;
        self.scene.camera.projection = if perspective {
            ProjectionMode::Perspective {
                fov_y: DEFAULT_FOV_Y,
                near: 0.1,
                far: 20000.0,
            }
        } else {
            // Keep the current visual scale and target when entering 2D. Do
            // not frame the selection or a Canvas here; scrolling can frame.
            let size = match previous {
                ProjectionMode::Perspective { fov_y, .. } => {
                    let distance = (self.scene.camera.target - self.scene.camera.position)
                        .length()
                        .max(0.1);
                    2.0 * distance * (fov_y * 0.5).tan()
                }
                ProjectionMode::Orthographic { size, .. } => size,
            };
            ProjectionMode::Orthographic {
                size: size.max(0.1),
                near: 0.1,
                far: 20000.0,
            }
        };
        if !perspective {
            let distance = (self.scene.camera.target - self.scene.camera.position)
                .length()
                .max(0.1);
            self.orbit.target = self.scene.camera.target;
            self.orbit.yaw = 0.0;
            self.orbit.pitch = 0.0;
            self.orbit.distance = distance;
            self.orbit.apply(&mut self.scene.camera);
        }
        self.logs.info(format!(
            "Viewport switched to {}",
            self.scene.camera.projection.label()
        ));
    }

    fn set_play_state(&mut self, state: PlayState) {
        match (self.play_state, state) {
            (PlayState::Stopped, PlayState::Playing) => self.start_play(),
            (PlayState::Paused, PlayState::Playing) => self.resume_play(),
            (PlayState::Playing, PlayState::Paused) => self.pause_play(),
            (PlayState::Playing | PlayState::Paused, PlayState::Stopped) => self.stop_play(),
            _ => {}
        }
    }

    fn start_play(&mut self) {
        if self.play_state != PlayState::Stopped {
            return;
        }

        // Record recent edits before snapshotting the play scene.
        self.commit_history_state();
        self.play_snapshot = Some(self.scene.snapshot());
        self.play_dirty = self.dirty;
        self.ui_drag = None;
        self.rect_drag = None;
        self.exit_collider_edit_mode();
        self.input.clear();
        self.scene.update_world_transforms();
        // Default animation playback begins only in Play Mode; scripts receive
        // on_start afterward and may override the selected take.
        self.scene.start_character_animations();

        let mut runtime = ScriptRuntime::new();
        runtime.set_scene_name(scene_display_name(self.scene_path.as_deref()));
        runtime.set_viewport_size(
            self.viewport_pixels[0].max(1) as f32,
            self.viewport_pixels[1].max(1) as f32,
        );
        let logs = runtime.start(&mut self.scene, &self.input);
        self.flush_script_logs(logs);
        self.script_runtime = Some(runtime);
        self.play_scene_path = self.scene_path.clone();
        self.play_state = PlayState::Playing;
        self.last_play_tick = Some(Instant::now());
        self.focus_tab(Tab::Game);
        self.apply_cursor_state();
        self.logs
            .info("Play Mode started - scene snapshot captured");
    }

    fn pause_play(&mut self) {
        if self.play_state != PlayState::Playing {
            return;
        }
        self.play_state = PlayState::Paused;
        self.last_play_tick = None;
        self.logs.info("Playback paused");
    }

    fn resume_play(&mut self) {
        if self.play_state != PlayState::Paused {
            return;
        }
        self.play_state = PlayState::Playing;
        self.last_play_tick = Some(Instant::now());
        self.logs.info("Playback resumed");
    }

    fn clear_terrain_render_cache(&mut self) {
        if let Some(renderer) = self.scene_renderer.as_mut() {
            renderer.clear_terrain_cache();
        }
        self.terrain_stroke = None;
        self.terrain_hover = None;
        self.terrain_stroke_path.clear();
        self.terrain_brush_previews.clear();
    }

    fn apply_cursor_state(&mut self) {
        let locked = self
            .script_runtime
            .as_ref()
            .is_some_and(ScriptRuntime::cursor_locked);
        let visible = self
            .script_runtime
            .as_ref()
            .map_or(true, ScriptRuntime::cursor_visible);
        let Some(window) = self.window.clone() else {
            self.applied_cursor_locked = locked;
            self.applied_cursor_visible = visible;
            return;
        };
        if self.applied_cursor_locked != locked {
            let result = if locked {
                window
                    .set_cursor_grab(winit::window::CursorGrabMode::Locked)
                    .or_else(|_| window.set_cursor_grab(winit::window::CursorGrabMode::Confined))
            } else {
                window.set_cursor_grab(winit::window::CursorGrabMode::None)
            };
            if result.is_ok() {
                self.applied_cursor_locked = locked;
            }
        }
        if self.applied_cursor_visible != visible {
            window.set_cursor_visible(visible);
            self.applied_cursor_visible = visible;
        }
    }

    fn handle_play_scene_request(&mut self, logs: &mut Vec<ScriptLog>) -> bool {
        let Some(request) = self
            .script_runtime
            .as_mut()
            .and_then(ScriptRuntime::take_scene_request)
        else {
            return false;
        };
        let path = match request {
            nuts_scripting::SceneRequest::Load(path) => Some(PathBuf::from(path)),
            nuts_scripting::SceneRequest::Reload => self
                .play_scene_path
                .clone()
                .or_else(|| self.scene_path.clone()),
        };
        let Some(path) = path else {
            self.logs
                .warn("Runtime scene reload requested without a scene path");
            return false;
        };
        let mut scene = match Scene::load_from_file(&path) {
            Ok(scene) => scene,
            Err(error) => {
                let message = format!("Could not load runtime scene {}: {error}", path.display());
                self.logs.error(message.clone());
                logs.push(ScriptLog::error(message));
                return false;
            }
        };
        scene.update_world_transforms();
        let mut runtime = ScriptRuntime::new();
        runtime.set_scene_name(scene_display_name(Some(&path)));
        runtime.set_viewport_size(
            self.viewport_pixels[0].max(1) as f32,
            self.viewport_pixels[1].max(1) as f32,
        );
        logs.extend(runtime.start(&mut scene, &self.input));
        self.scene = scene;
        self.script_runtime = Some(runtime);
        self.play_scene_path = Some(path.clone());
        self.input.clear();
        self.last_play_tick = Some(Instant::now());
        self.clear_terrain_render_cache();
        if self
            .selected_entity
            .map(|id| self.scene.find_by_id(id).is_none())
            .unwrap_or(true)
        {
            self.selected_entity = self
                .scene
                .find_by_name("Hero Cube")
                .or_else(|| self.scene.entity_ids().first().copied());
        }
        self.selected_entities = self.selected_entity.into_iter().collect();
        self.selection_anchor = self.selected_entity;
        self.logs
            .info(format!("Runtime scene switched to {}", path.display()));
        self.apply_cursor_state();
        true
    }

    fn stop_play(&mut self) {
        if self.play_state == PlayState::Stopped {
            return;
        }

        self.script_runtime = None;
        self.play_scene_path = None;
        self.input.clear();
        self.last_play_tick = None;
        self.apply_cursor_state();

        // Keep the editor camera exactly where the user left it.
        let editor_camera = self.scene.camera.clone();
        if let Some(snapshot) = self.play_snapshot.take() {
            self.scene = Scene::from_snapshot(snapshot);
            self.scene.camera = editor_camera;
            self.scene.update_world_transforms();
            self.clear_terrain_render_cache();
        }

        self.play_state = PlayState::Stopped;
        self.dirty = self.play_dirty;
        self.play_dirty = false;
        self.inspector_asset_focus = false;

        if self
            .selected_entity
            .map(|id| self.scene.find_by_id(id).is_none())
            .unwrap_or(true)
        {
            self.selected_entity = self
                .scene
                .find_by_name("Hero Cube")
                .or_else(|| self.scene.entity_ids().first().copied());
        }
        self.selected_entities = self.selected_entity.into_iter().collect();
        self.selection_anchor = self.selected_entity;
        self.expanded_entities
            .retain(|id| self.scene.find_by_id(*id).is_some());
        self.focus_tab(Tab::SceneViewport);

        self.logs
            .info("Playback stopped - scene restored to the pre-play snapshot");
    }

    fn advance_play(&mut self) {
        if self.play_state != PlayState::Playing {
            return;
        }

        let now = Instant::now();
        let dt = self
            .last_play_tick
            .map(|last| {
                now.duration_since(last)
                    .as_secs_f32()
                    .clamp(1.0 / 1000.0, 0.1)
            })
            .unwrap_or(1.0 / 60.0);
        self.last_play_tick = Some(now);

        // Scene-view navigation owns the keyboard while RMB is held, so flying
        // the camera does not also drive the running game.
        if self.camera_fly {
            for key in ["W", "A", "S", "D", "Q", "E"] {
                self.input.release_key(key);
            }
        }

        self.simulate_play_frame(dt);
    }

    fn step_play(&mut self) {
        if self.play_state != PlayState::Paused {
            return;
        }
        self.simulate_play_frame(1.0 / 60.0);
        self.logs.info("Stepped one fixed frame (1/60 s)");
    }

    fn simulate_play_frame(&mut self, raw_dt: f32) {
        if !self.game_input_active() {
            self.input.clear();
        }
        if let Some(runtime) = self.script_runtime.as_mut() {
            runtime.set_viewport_size(
                self.game_render_size[0].max(1) as f32,
                self.game_render_size[1].max(1) as f32,
            );
        }
        let sim_dt = self
            .script_runtime
            .as_ref()
            .map(|runtime| runtime.scaled_delta(raw_dt))
            .unwrap_or(raw_dt);
        let mut logs = Vec::new();
        // Fixed callbacks queue forces before the scaled physics step.
        if let Some(runtime) = self.script_runtime.as_mut() {
            logs.extend(runtime.fixed_update(&mut self.scene, &self.input, sim_dt));
        }
        let gravity = self.scene.environment.gravity_vec3();
        let events = if sim_dt > 0.0 {
            self.scene.step_physics(sim_dt, gravity)
        } else {
            Vec::new()
        };
        if let Some(runtime) = self.script_runtime.as_mut() {
            logs.extend(runtime.dispatch_collisions(&mut self.scene, &self.input, &events));
            logs.extend(runtime.update(&mut self.scene, &self.input, raw_dt));
        }
        let animation_events = self.scene.step_animators(sim_dt);
        self.scene.step_characters(sim_dt);
        self.scene.step_particles(sim_dt, None);
        self.scene.update_world_transforms();
        if let Some(runtime) = self.script_runtime.as_mut() {
            logs.extend(runtime.dispatch_animation_events(&mut self.scene, &animation_events));
            logs.extend(runtime.late_update(&mut self.scene, &self.input, sim_dt));
        }
        self.input.end_frame();
        self.handle_play_scene_request(&mut logs);
        self.flush_script_logs(logs);
        self.apply_cursor_state();
    }

    fn flush_script_logs(&mut self, logs: Vec<ScriptLog>) {
        push_script_logs(&mut self.logs, logs);
    }

    /// Draw one custom Lua tool tab and apply its editor side effects.
    fn lua_tool_ui(&mut self, ui: &mut egui::Ui, id: &str) {
        let previous_selection = self.selected_entity;
        let playing = self.play_state != PlayState::Stopped;
        let mut dirty = false;

        let logs = self.tool_host.tool_ui(
            id,
            ui,
            ToolContext {
                scene: &mut self.scene,
                input: &self.input,
                selected_entity: &mut self.selected_entity,
                playing,
                dirty: &mut dirty,
            },
        );

        self.flush_script_logs(logs);
        self.scene.update_world_transforms();
        if dirty {
            self.mark_dirty();
        }
        if previous_selection != self.selected_entity {
            if let Some(id) = self.selected_entity {
                self.expand_selection(id);
            }
        }
    }

    /// Browser for the discovered Lua tools with a quick source editor.
    fn tool_studio_ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.heading("Lua Tool Studio");
            if ui.button("Reload All Tools").clicked() {
                let logs = self.tool_host.reload_all();
                self.flush_script_logs(logs);
            }
        });
        ui.label(
            egui::RichText::new(format!(
                "Tools are discovered in {EDITOR_TOOLS_DIR} and hot-reload when saved."
            ))
            .weak(),
        );
        ui.separator();

        let tools = self.tool_host.titles();
        if tools.is_empty() {
            ui.weak(format!(
                "No tools found. Create a .lua file in {EDITOR_TOOLS_DIR} that defines on_gui()."
            ));
            return;
        }

        ui.horizontal_wrapped(|ui| {
            for (id, title) in &tools {
                let selected = self.tool_studio_path.as_deref() == Some(id.as_str());
                if ui.selectable_label(selected, title).clicked() {
                    self.ensure_tool_studio(id);
                }
            }
        });
        ui.separator();

        let Some(id) = self.tool_studio_path.clone() else {
            ui.weak("Select a tool above to edit its source.");
            return;
        };
        let Some(path) = self.tool_host.path_for(&id) else {
            ui.colored_label(
                TOOL_ERROR_COLOR,
                format!("Editor tool '{id}' is no longer discovered"),
            );
            self.tool_studio_path = None;
            return;
        };

        ui.horizontal(|ui| {
            ui.monospace(path);
            if ui.button("Save").clicked() {
                self.save_tool_studio();
            }
            if ui.button("Reload From Disk").clicked() {
                self.ensure_tool_studio(&id);
            }
        });
        if let Some(error) = &self.tool_studio_error {
            ui.colored_label(TOOL_ERROR_COLOR, error);
        }

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.add(
                    egui::TextEdit::multiline(&mut self.tool_studio_text)
                        .font(egui::TextStyle::Monospace)
                        .code_editor()
                        .desired_rows(24)
                        .desired_width(f32::INFINITY),
                );
            });
    }

    /// Load a tool's source into the Lua Tool Studio editor.
    fn ensure_tool_studio(&mut self, id: &str) {
        let Some(path) = self.tool_host.path_for(id) else {
            let message = format!("Editor tool '{id}' is not available");
            self.tool_studio_error = Some(message.clone());
            self.logs.warn(message);
            return;
        };

        self.tool_studio_path = Some(id.to_owned());
        match fs::read_to_string(&path) {
            Ok(source) => {
                self.tool_studio_text = source;
                self.tool_studio_error = None;
            }
            Err(error) => {
                self.tool_studio_text.clear();
                let message = format!("Could not read {path}: {error}");
                self.tool_studio_error = Some(message.clone());
                self.logs.warn(message);
            }
        }
    }

    /// Save the Lua Tool Studio buffer; the tool host hot-reloads it next frame.
    fn save_tool_studio(&mut self) {
        let Some(id) = self.tool_studio_path.clone() else {
            return;
        };
        let Some(path) = self.tool_host.path_for(&id) else {
            let message = format!("Editor tool '{id}' is no longer available");
            self.tool_studio_error = Some(message.clone());
            self.logs.warn(message);
            return;
        };

        if let Some(parent) = Path::new(&path).parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(error) = fs::create_dir_all(parent) {
                    let message = format!("Could not create tool directory: {error}");
                    self.tool_studio_error = Some(message.clone());
                    self.logs.error(message);
                    return;
                }
            }
        }

        match fs::write(&path, &self.tool_studio_text) {
            Ok(()) => {
                self.tool_studio_error = None;
                self.logs.info(format!("Saved editor tool: {path}"));
            }
            Err(error) => {
                let message = format!("Failed to save {path}: {error}");
                self.tool_studio_error = Some(message.clone());
                self.logs.error(message);
            }
        }
    }

    /// Bring a dock tab into view, adding it to the focused area when new.
    fn focus_tab(&mut self, tab: Tab) {
        let Some(mut dock_state) = self.dock_state.take() else {
            self.pending_focus_tab = Some(tab);
            return;
        };
        set_dock_tab_focus(&mut dock_state, tab);
        self.dock_state = Some(dock_state);
    }

    fn open_tool_tab(&mut self, id: &str) {
        self.focus_tab(Tab::LuaTool(id.to_owned()));
    }

    fn open_tool_studio(&mut self) {
        self.focus_tab(Tab::ToolStudio);
        if self.tool_studio_path.is_none() {
            if let Some(id) = self.tool_host.ids().into_iter().next() {
                self.ensure_tool_studio(&id);
            }
        }
    }

    fn reload_script(&mut self, id: EntityId) {
        let Some(runtime) = self.script_runtime.as_mut() else {
            self.logs
                .warn("Reload Script is available while Play Mode is active");
            return;
        };
        let logs = runtime.reload_entity(id, &mut self.scene, &self.input);
        self.flush_script_logs(logs);
    }

    /// Undo the last committed scene edit (editing mode only).
    fn undo(&mut self) {
        if self.play_state != PlayState::Stopped {
            self.logs.warn("Stop Play Mode before undoing scene edits");
            return;
        }
        // Include edits made in the last few hundred milliseconds.
        self.commit_history_state();
        let Some(state) = self.edit_history.undo() else {
            self.logs.info("Nothing to undo");
            return;
        };
        self.restore_history_state(&state);
        self.logs.info(format!(
            "Undo ({} undo / {} redo step(s) available)",
            self.edit_history.undo_steps(),
            self.edit_history.redo_steps()
        ));
    }

    /// Redo the last undone edit (editing mode only).
    fn redo(&mut self) {
        if self.play_state != PlayState::Stopped {
            self.logs.warn("Stop Play Mode before redoing scene edits");
            return;
        }
        self.commit_history_state();
        let Some(state) = self.edit_history.redo() else {
            self.logs.info("Nothing to redo");
            return;
        };
        self.restore_history_state(&state);
        self.logs.info(format!(
            "Redo ({} undo / {} redo step(s) available)",
            self.edit_history.undo_steps(),
            self.edit_history.redo_steps()
        ));
    }

    /// Replace the scene with a history snapshot, keeping the editor camera.
    fn restore_history_state(&mut self, state: &HistoryState) {
        let camera = self.scene.camera.clone();
        self.scene = Scene::from_snapshot(state.scene.clone());
        self.scene.camera = camera;
        self.scene.update_world_transforms();

        self.selected_entity = state
            .selection
            .filter(|id| self.scene.find_by_id(*id).is_some());
        self.selected_entities = self.selected_entity.into_iter().collect();
        self.selection_anchor = self.selected_entity;
        self.inspector_asset_focus = false;
        self.expanded_entities = expanded_for_scene(&self.scene);
        self.gizmo_drag = None;
        self.gizmo_hover = None;
        self.active_collider_drag = None;
        self.collider_handle_hover = None;
        self.clear_terrain_render_cache();
        self.dirty = self.edit_history.is_modified();
    }

    /// Push a quiet edit session into the undo stack.
    fn update_edit_history(&mut self) {
        if self.play_state != PlayState::Stopped {
            return;
        }
        // Collider resizes are committed as one undo step by the checkpoint
        // taken at drag start; never split a live drag into several states.
        if self.active_collider_drag.is_some() {
            return;
        }
        let Some(last_edit) = self.history_last_edit else {
            return;
        };
        if last_edit.elapsed() < HISTORY_COMMIT_DELAY {
            return;
        }
        self.commit_history_state();
    }

    /// Record the current scene as one undo step (no-op when nothing changed).
    fn commit_history_state(&mut self) {
        self.history_last_edit = None;
        self.edit_history.push(&self.scene, self.selected_entity);
        self.dirty = self.edit_history.is_modified();
    }

    /// Start a fresh history baseline after loading or creating a scene.
    fn reset_history(&mut self) {
        self.history_last_edit = None;
        self.edit_history
            .reset(&self.scene, self.selected_entity, !self.dirty);
    }

    /// True when the focused dock leaf is showing the Animation Editor tab.
    fn animation_editor_focused(&mut self) -> bool {
        self.dock_state
            .as_mut()
            .and_then(|state| state.find_active_focused())
            .is_some_and(|(_, tab)| matches!(*tab, Tab::AnimationEditor))
    }

    /// True when the focused dock leaf is showing the dedicated Game tab.
    fn game_tab_focused(&mut self) -> bool {
        self.dock_state
            .as_mut()
            .and_then(|state| state.find_active_focused())
            .is_some_and(|(_, tab)| matches!(*tab, Tab::Game))
    }

    /// Runtime input is accepted from the Game tab (focused or hovered) or
    /// whenever gameplay has explicitly grabbed the cursor.
    fn game_input_active(&mut self) -> bool {
        self.play_state != PlayState::Stopped
            && (self.game_tab_focused()
                || self.runtime_cursor_locked()
                || (self.game_view_rect.is_some() && self.game_pointer_inside))
    }

    /// Undo, redo, copy, paste and delete shortcuts for the active panel.
    fn history_hotkeys(&mut self, ui: &mut egui::Ui) {
        if self.game_tab_focused() {
            self.pending_clipboard_shortcut = None;
            return;
        }
        let text_edit_focused = ui.ctx().text_edit_focused();
        let animation_editor_focused = self.animation_editor_focused();
        let pending_copy = matches!(
            self.pending_clipboard_shortcut,
            Some(ClipboardShortcut::Copy)
        );
        let pending_paste = matches!(
            self.pending_clipboard_shortcut,
            Some(ClipboardShortcut::Paste)
        );
        self.pending_clipboard_shortcut = None;
        let (undo, redo, delete) = ui.ctx().input(|input| {
            let command = input.modifiers.command;
            let undo = command && input.key_pressed(egui::Key::Z) && !input.modifiers.shift;
            let redo = command
                && (input.key_pressed(egui::Key::Y)
                    || (input.key_pressed(egui::Key::Z) && input.modifiers.shift));
            let delete = input.key_pressed(egui::Key::Delete);
            (undo, redo, delete)
        });
        let copy = pending_copy;
        let paste = pending_paste;
        if undo && !text_edit_focused {
            if animation_editor_focused {
                self.anim_undo();
            } else {
                self.undo();
            }
            return;
        }
        if redo && !text_edit_focused {
            if animation_editor_focused {
                self.anim_redo();
            } else {
                self.redo();
            }
            return;
        }
        let hierarchy_text_edit = self.renaming_entity.is_some();
        let allow_copy_paste_delete = match self.focused_panel {
            EditorPanel::Hierarchy | EditorPanel::Viewport => !hierarchy_text_edit,
            EditorPanel::Assets => !text_edit_focused,
        };
        if copy && allow_copy_paste_delete {
            match self.focused_panel {
                EditorPanel::Hierarchy | EditorPanel::Viewport => {
                    self.copy_selected_entities();
                }
                EditorPanel::Assets => self.copy_selected_asset(),
            }
        }
        if paste && allow_copy_paste_delete {
            match self.focused_panel {
                EditorPanel::Hierarchy | EditorPanel::Viewport => {
                    let parent = self
                        .selected_entity
                        .and_then(|selected| self.scene.parent_of(selected));
                    self.paste_entity_clipboard(parent);
                }
                EditorPanel::Assets => {
                    self.apply_asset_action(AssetAction::Paste);
                }
            }
        }
        if delete && allow_copy_paste_delete {
            match self.focused_panel {
                EditorPanel::Hierarchy | EditorPanel::Viewport => self.delete_selected(),
                EditorPanel::Assets => {
                    if let Some(path) = self.assets_selected.clone() {
                        self.apply_asset_action(AssetAction::Delete(path));
                    }
                }
            }
        }
    }

    /// Ctrl+S (or Cmd+S on macOS) saves the active scene while editing.
    fn save_hotkey(&mut self, ui: &mut egui::Ui) {
        if ui.ctx().egui_wants_keyboard_input() || self.play_state != PlayState::Stopped {
            return;
        }
        let save = ui
            .ctx()
            .input(|input| input.modifiers.command && input.key_pressed(egui::Key::S));
        if save {
            self.save_scene();
        }
    }

    /// Confirmation shown when the window or File > Exit is used with unsaved edits.
    fn unsaved_changes_modal(&mut self, ctx: &egui::Context) {
        if !self.confirm_close_open {
            return;
        }
        let mut save_and_close = false;
        let mut close_without_saving = false;
        let mut cancel = false;

        egui::Window::new("Unsaved Changes")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .show(ctx, |ui| {
                ui.label("Close NUTSSTUDIO without saving your changes?");
                ui.label(egui::RichText::new("Your unsaved scene edits will be lost.").weak());
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(
                            self.play_state == PlayState::Stopped,
                            egui::Button::new("Save and Close"),
                        )
                        .clicked()
                    {
                        save_and_close = true;
                    }
                    if ui.button("Close Without Saving").clicked() {
                        close_without_saving = true;
                    }
                    if ui.button("Cancel").clicked() {
                        cancel = true;
                    }
                });
                if self.play_state != PlayState::Stopped {
                    ui.label(
                        egui::RichText::new(
                            "Stop Play Mode to save; closing now discards the unsaved edits.",
                        )
                        .weak()
                        .small(),
                    );
                }
            });

        if save_and_close {
            self.save_scene();
            if !self.dirty {
                self.confirm_close_open = false;
                self.exit_requested = true;
            }
        } else if close_without_saving {
            self.confirm_close_open = false;
            self.exit_requested = true;
        } else if cancel {
            self.confirm_close_open = false;
        }
    }

    fn mark_dirty(&mut self) {
        if self.play_state == PlayState::Stopped {
            self.dirty = true;
            self.history_last_edit = Some(Instant::now());
        }
    }

    /// True while Lua has requested an editor cursor grab.
    fn runtime_cursor_locked(&self) -> bool {
        self.script_runtime
            .as_ref()
            .is_some_and(ScriptRuntime::cursor_locked)
    }

    fn feed_input_event(&mut self, event: &WindowEvent) {
        let game_input = self.game_input_active();
        match event {
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state == ElementState::Pressed && self.winit_modifiers.control_key() {
                    match event.physical_key {
                        PhysicalKey::Code(KeyCode::KeyC) => {
                            self.pending_clipboard_shortcut = Some(ClipboardShortcut::Copy);
                        }
                        PhysicalKey::Code(KeyCode::KeyV) => {
                            self.pending_clipboard_shortcut = Some(ClipboardShortcut::Paste);
                        }
                        _ => {}
                    }
                }
                if event.state == ElementState::Pressed
                    && event.physical_key == PhysicalKey::Code(KeyCode::Escape)
                    && self.play_state != PlayState::Stopped
                {
                    if let Some(runtime) = self.script_runtime.as_mut() {
                        runtime.set_cursor_locked(false);
                    }
                    self.apply_cursor_state();
                }
                let Some(key) = physical_key_name(&event.physical_key) else {
                    return;
                };
                if game_input {
                    if event.state == ElementState::Released {
                        self.input.release_key(key);
                    } else if !self.egui_ctx.egui_wants_keyboard_input() {
                        self.input.press_key(key);
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                // Locked/confined cursors do not produce useful absolute
                // motion on every platform; raw DeviceEvent mouse motion is
                // accumulated for that case instead.
                if game_input && !self.runtime_cursor_locked() {
                    if let Some(last) = self.last_cursor_position {
                        self.input.add_mouse_delta(glam::Vec2::new(
                            (position.x - last.x) as f32,
                            (position.y - last.y) as f32,
                        ));
                    }
                }
                self.last_cursor_position = Some(*position);
            }
            WindowEvent::CursorLeft { .. } => {
                self.last_cursor_position = None;
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if game_input {
                    let button = input_mouse_button(*button);
                    self.input
                        .set_mouse_button(button, *state == ElementState::Pressed);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if game_input {
                    self.input.add_mouse_wheel(input_wheel_delta(delta));
                }
            }
            WindowEvent::Focused(false) => {
                self.input.clear();
                self.ui_drag = None;
                self.rect_drag = None;
                self.last_cursor_position = None;
                self.winit_modifiers = ModifiersState::empty();
                self.pending_clipboard_shortcut = None;
            }
            _ => {}
        }
    }

    fn reset_camera(&mut self) {
        self.orbit = OrbitCameraController::default();
        self.orbit.apply(&mut self.scene.camera);
        self.logs.info("Camera reset");
    }

    fn create_empty(&mut self) {
        let id = self.scene.create_entity("Empty", Transform::default());
        self.finish_create(id, "Created Empty entity");
    }

    fn create_camera(&mut self) {
        let mut camera = CameraComponent::default();
        camera.is_main = self.scene.main_camera_id().is_none();
        let id = self.scene.create_entity(
            "Camera",
            Transform::looking_at(Vec3::new(2.6, 2.0, 3.9), Vec3::new(0.0, 0.75, 0.0)),
        );
        self.scene.insert_component(id, camera);
        if camera.is_main {
            let _ = self.scene.set_main_camera(id);
        }
        self.finish_create(id, "Created Camera");
    }

    fn create_light(&mut self, preset: LightPreset) {
        let (name, transform, light) = match preset {
            LightPreset::Directional => (
                "Directional Light",
                Transform {
                    position: Vec3::new(2.0, 6.0, 4.0),
                    rotation_euler_deg: Vec3::new(-45.0, -35.0, 0.0),
                    scale: Vec3::ONE,
                },
                LightComponent::directional(),
            ),
            LightPreset::Point => (
                "Point Light",
                Transform::from_translation(Vec3::new(0.0, 2.0, 0.0)),
                {
                    let mut light = LightComponent::point(8.0);
                    light.intensity = 2.5;
                    light
                },
            ),
            LightPreset::Spot => (
                "Spot Light",
                Transform {
                    position: Vec3::new(0.0, 4.0, 2.0),
                    rotation_euler_deg: Vec3::new(-60.0, 0.0, 0.0),
                    scale: Vec3::ONE,
                },
                {
                    let mut light = LightComponent::spot(12.0, 20.0, 35.0);
                    light.intensity = 3.5;
                    light
                },
            ),
        };
        let id = self.scene.create_entity(name, transform);
        self.scene.insert_component(id, light);
        self.finish_create(id, format!("Created {name}"));
    }

    fn create_primitive(&mut self, primitive: PrimitiveKind) {
        let (name, transform, color) = match primitive {
            PrimitiveKind::Cube => (
                "Cube",
                Transform::from_translation(Vec3::new(0.0, 0.5, 0.0)),
                [0.35, 0.62, 1.0, 1.0],
            ),
            PrimitiveKind::Plane => (
                "Plane",
                Transform::from_translation(Vec3::new(0.0, -0.05, 0.0)),
                [0.36, 0.40, 0.46, 1.0],
            ),
            PrimitiveKind::SpriteQuad => (
                "Sprite Quad",
                Transform::from_translation(Vec3::new(0.0, 0.5, 0.0)),
                [1.0, 0.55, 0.2, 1.0],
            ),
        };
        let id = self
            .scene
            .create_primitive(name, primitive, color, transform);
        self.finish_create(id, format!("Created {}", primitive.label()));
    }

    fn create_terrain(&mut self) {
        let id = self
            .scene
            .create_terrain("3D Sculpt Terrain", Transform::default());
        self.terrain_sculpt_active = true;
        self.finish_create(id, "Created 3D dynamic-mesh sculpt terrain");
    }

    fn create_water(&mut self) {
        let id = self.scene.create_entity(
            "Water Surface",
            Transform::from_translation(Vec3::new(0.0, 0.0, 0.0)),
        );
        self.scene.insert_component(id, WaterComponent::default());
        self.finish_create(id, "Created Water Surface");
    }

    fn create_post_process_volume(&mut self, global: bool) {
        let name = if global {
            "Global Post Processing Volume"
        } else {
            "Post Processing Volume"
        };
        let transform = if global {
            Transform::default()
        } else {
            Transform::from_translation(Vec3::new(0.0, 2.0, 0.0))
        };
        let id = self.scene.create_entity(name, transform);
        self.scene.insert_component(
            id,
            if global {
                PostProcessVolume::global()
            } else {
                PostProcessVolume::local()
            },
        );
        self.finish_create(
            id,
            if global {
                "Created Global Post Processing Volume"
            } else {
                "Created Post Processing Volume"
            },
        );
    }

    fn create_ui(&mut self, kind: UiElementKind) {
        if kind == UiElementKind::Canvas {
            let id = self.create_ui_canvas();
            self.finish_create(id, "Created UI Canvas");
            return;
        }
        let parent = self.ui_parent();
        let id = self.spawn_ui_element(kind, parent);
        self.finish_create(id, format!("Created UI {:?}", kind));
    }

    fn create_ui_canvas(&mut self) -> EntityId {
        let id = self.scene.create_entity("Canvas", Transform::default());
        self.scene.insert_component(id, UiCanvas::default());
        let mut rect = RectTransform::default();
        rect.apply_preset(AnchorPreset::StretchAll, true);
        self.scene.insert_component(id, rect);
        id
    }

    fn ui_has_canvas_ancestor(&self, id: EntityId) -> bool {
        let mut current = Some(id);
        while let Some(entity) = current {
            if let Some(hecs_entity) = self.scene.find_by_id(entity) {
                if self.scene.world().get::<&UiCanvas>(hecs_entity).is_ok() {
                    return true;
                }
            }
            current = self.scene.parent_of(entity);
        }
        false
    }

    fn ui_parent(&mut self) -> EntityId {
        if let Some(selected) = self.selected_entity {
            if self.scene.find_by_id(selected).is_some() {
                let has_rect = self
                    .scene
                    .find_by_id(selected)
                    .and_then(|entity| self.scene.world().get::<&RectTransform>(entity).ok())
                    .is_some();
                if has_rect && self.ui_has_canvas_ancestor(selected) {
                    return selected;
                }
            }
        }
        if let Some(existing) = self
            .scene
            .world()
            .query::<(&EntityId, &UiCanvas)>()
            .iter()
            .filter(|(_, canvas)| canvas.enabled)
            .map(|(id, _)| *id)
            .min()
        {
            return existing;
        }
        self.create_ui_canvas()
    }

    fn spawn_ui_element(&mut self, kind: UiElementKind, parent: EntityId) -> EntityId {
        let name = match kind {
            UiElementKind::Canvas => "Canvas",
            UiElementKind::Panel => "Panel",
            UiElementKind::Text => "Text",
            UiElementKind::Image => "Image",
            UiElementKind::Button => "Button",
            UiElementKind::Slider => "Slider",
            UiElementKind::Toggle => "Checkbox",
            UiElementKind::HorizontalPanel => "Horizontal Layout Panel",
            UiElementKind::VerticalPanel => "Vertical Layout Panel",
            UiElementKind::GridPanel => "Grid Layout Panel",
        };
        let id = self.scene.create_entity(name, Transform::default());
        let mut rect = RectTransform::default();
        rect.apply_preset(AnchorPreset::MiddleCenter, true);
        match kind {
            UiElementKind::Panel
            | UiElementKind::HorizontalPanel
            | UiElementKind::VerticalPanel
            | UiElementKind::GridPanel => {
                rect.size_delta = Vec2::new(420.0, 280.0);
            }
            UiElementKind::Text => rect.size_delta = Vec2::new(260.0, 50.0),
            UiElementKind::Image => rect.size_delta = Vec2::new(220.0, 140.0),
            UiElementKind::Button => rect.size_delta = Vec2::new(180.0, 48.0),
            UiElementKind::Slider => rect.size_delta = Vec2::new(260.0, 30.0),
            UiElementKind::Toggle => rect.size_delta = Vec2::new(260.0, 32.0),
            UiElementKind::Canvas => rect.size_delta = Vec2::new(1280.0, 720.0),
        }
        self.scene.insert_component(id, rect);
        self.scene.set_parent(id, Some(parent));

        match kind {
            UiElementKind::Panel => {
                self.scene.insert_component(id, UiImage::panel());
            }
            UiElementKind::Text => {
                self.scene.insert_component(id, UiText::default());
            }
            UiElementKind::Image => {
                self.scene.insert_component(
                    id,
                    UiImage {
                        color: [0.40, 0.62, 0.95, 1.0],
                        ..UiImage::default()
                    },
                );
            }
            UiElementKind::Button => {
                self.scene.insert_component(
                    id,
                    UiImage {
                        color: [1.0, 1.0, 1.0, 1.0],
                        border_color: [0.55, 0.65, 0.82, 0.85],
                        border_thickness: 1.0,
                        ..UiImage::default()
                    },
                );
                self.scene.insert_component(id, UiButton::default());
                let text = self
                    .scene
                    .create_entity("Button Text", Transform::default());
                let mut text_rect = RectTransform::default();
                text_rect.apply_preset(AnchorPreset::StretchAll, true);
                self.scene.insert_component(text, text_rect);
                self.scene.set_parent(text, Some(id));
                self.scene.insert_component(
                    text,
                    UiText {
                        text: "Button".to_owned(),
                        alignment: TextAlignment::MiddleCenter,
                        ..UiText::default()
                    },
                );
            }
            UiElementKind::Slider => {
                self.scene.insert_component(id, UiSlider::default());
            }
            UiElementKind::Toggle => {
                self.scene.insert_component(id, UiToggle::default());
            }
            UiElementKind::HorizontalPanel => {
                self.scene.insert_component(id, UiImage::panel());
                self.scene.insert_component(id, UiLayoutGroup::horizontal());
            }
            UiElementKind::VerticalPanel => {
                self.scene.insert_component(id, UiImage::panel());
                self.scene.insert_component(id, UiLayoutGroup::vertical());
            }
            UiElementKind::GridPanel => {
                self.scene.insert_component(id, UiImage::panel());
                self.scene.insert_component(id, UiLayoutGroup::grid());
            }
            UiElementKind::Canvas => {}
        }
        id
    }

    fn finish_create(&mut self, id: EntityId, message: impl Into<String>) {
        self.scene.update_world_transforms();
        let mut parent = self.scene.parent_of(id);
        while let Some(current) = parent {
            self.expanded_entities.insert(current);
            parent = self.scene.parent_of(current);
        }
        self.select_single_entity(id);
        self.mark_dirty();
        self.logs.info(message);
    }

    /// Apply a Hierarchy context-menu or Create action.
    fn apply_hierarchy_action(&mut self, action: HierarchyAction) {
        match action {
            HierarchyAction::CreateEmpty => self.create_empty(),
            HierarchyAction::CreateCamera => self.create_camera(),
            HierarchyAction::CreatePostProcessVolume { global } => {
                self.create_post_process_volume(global)
            }
            HierarchyAction::CreateUi(kind) => self.create_ui(kind),
            HierarchyAction::CreatePrimitive(primitive) => self.create_primitive(primitive),
            HierarchyAction::CreateModel(path) => self.spawn_model_asset(&path),
            HierarchyAction::CreateParticles => {
                self.spawn_particle_config(ParticleConfig::default(), None)
            }
            HierarchyAction::CreateTerrain => self.create_terrain(),
            HierarchyAction::CreateWater => self.create_water(),
            HierarchyAction::CreateLight(preset) => self.create_light(preset),
            HierarchyAction::Copy(id) => {
                if self.selected_entities.len() > 1 && self.selected_entities.contains(&id) {
                    self.copy_selected_entities();
                } else {
                    self.entity_clipboard = self.scene.subtree_snapshot(id).into_iter().collect();
                    if let Some(clipboard) = self.entity_clipboard.first() {
                        self.logs.info(format!(
                            "[Hierarchy] Copied {} entity/entities",
                            clipboard.entities.len()
                        ));
                    }
                }
            }
            HierarchyAction::Paste(parent) => self.paste_entity_clipboard(parent),
            HierarchyAction::Duplicate(id) => self.duplicate_entity_by_id(id),
            HierarchyAction::Focus(id) => {
                self.select_single_entity(id);
                self.frame_selected();
            }
            HierarchyAction::BeginRename(id) => {
                self.renaming_entity = Some(id);
                self.rename_buffer = self.scene.name_of(id).unwrap_or_default();
                self.rename_focus = true;
            }
            HierarchyAction::Rename(id, name) => self.rename_entity(id, &name),
            HierarchyAction::Delete(id) => {
                if self.selected_entities.len() > 1 && self.selected_entities.contains(&id) {
                    self.delete_selected();
                } else {
                    self.delete_entity_by_id(id);
                }
            }
        }
    }

    fn duplicate_entity_by_id(&mut self, id: EntityId) {
        let Some(duplicate) = self.scene.duplicate_entity(id) else {
            return;
        };
        self.duplicate_finished(duplicate, format!("Duplicated entity {id} as {duplicate}"));
    }

    fn duplicate_finished(&mut self, new_id: EntityId, message: String) {
        self.select_single_entity(new_id);
        self.expand_selection(new_id);
        if let Some(parent) = self.scene.parent_of(new_id) {
            self.expanded_entities.insert(parent);
        }
        self.mark_dirty();
        self.logs.info(message);
    }

    fn rename_entity(&mut self, id: EntityId, name: &str) {
        let name = name.trim();
        if name.is_empty() || self.scene.name_of(id).as_deref() == Some(name) {
            return;
        }
        if self.scene.find_by_id(id).is_none() {
            return;
        }
        self.scene.insert_component(id, Name::new(name));
        self.renaming_entity = None;
        self.mark_dirty();
        self.logs
            .info(format!("[Hierarchy] Renamed entity #{id} to '{name}'"));
    }

    fn delete_entity_by_id(&mut self, id: EntityId) {
        let name = self
            .scene
            .name_of(id)
            .unwrap_or_else(|| format!("Entity {id}"));
        let selection_removed = self
            .selected_entity
            .map(|selected| self.scene.is_descendant_of(selected, id))
            .unwrap_or(false);
        if !self.scene.delete_entity(id) {
            return;
        }
        self.expanded_entities
            .retain(|expanded| self.scene.find_by_id(*expanded).is_some());
        self.selected_entities
            .retain(|selected| self.scene.find_by_id(*selected).is_some());
        if selection_removed
            || self
                .selected_entity
                .map(|selected| self.scene.find_by_id(selected).is_none())
                .unwrap_or(false)
        {
            self.selected_entity = self.selected_entities.last().copied();
            self.selection_anchor = self.selected_entity;
            self.inspector_asset_focus = false;
        }
        self.mark_dirty();
        self.logs
            .info(format!("Deleted {name} and its descendants"));
    }

    fn delete_selected(&mut self) {
        let roots = self.selected_entity_roots();
        if roots.is_empty() {
            return;
        }
        let mut names = Vec::new();
        for id in roots {
            if let Some(name) = self.scene.name_of(id) {
                names.push(name);
            }
            self.scene.delete_entity(id);
        }
        self.expanded_entities
            .retain(|expanded| self.scene.find_by_id(*expanded).is_some());
        self.clear_entity_selection();
        self.mark_dirty();
        self.logs.info(format!(
            "Deleted {} selected root(s): {}",
            names.len(),
            names.join(", ")
        ));
    }

    fn new_scene(&mut self) {
        if self.play_state != PlayState::Stopped {
            self.stop_play();
        }
        self.scene = Scene::blank_scene();
        self.scene.update_world_transforms();
        self.orbit = OrbitCameraController::default();
        self.orbit.sync_from_camera(&self.scene.camera);
        self.clear_entity_selection();
        self.expanded_entities = expanded_for_scene(&self.scene);
        self.scene_path = None;
        self.dirty = true;
        self.clear_terrain_render_cache();
        self.reset_history();
        self.logs.info("Created a new empty scene");
    }

    fn load_default_scene(&mut self) {
        self.load_scene_path(PathBuf::from(DEFAULT_SCENE_PATH));
    }

    /// Load a `.nutscene` from disk and make it the active editing scene.
    fn load_scene_path(&mut self, path: PathBuf) {
        if self.play_state != PlayState::Stopped {
            self.stop_play();
        }
        match Scene::load_from_file(&path) {
            Ok(mut scene) => {
                scene.update_world_transforms();
                self.scene = scene;
                let selection = self
                    .scene
                    .find_by_name("Hero Cube")
                    .or_else(|| self.scene.entity_ids().first().copied());
                if let Some(selection) = selection {
                    self.select_single_entity(selection);
                } else {
                    self.clear_entity_selection();
                }
                self.expanded_entities = expanded_for_scene(&self.scene);
                self.orbit = OrbitCameraController::default();
                self.orbit.sync_from_camera(&self.scene.camera);
                self.scene_path = Some(path.clone());
                self.dirty = false;
                self.clear_terrain_render_cache();
                self.reset_history();
                self.logs
                    .info(format!("Loaded scene from {}", path.display()));
            }
            Err(error) => {
                self.logs
                    .error(format!("Failed to load {}: {error}", path.display()));
            }
        }
    }

    fn save_scene(&mut self) {
        if self.play_state != PlayState::Stopped {
            self.logs
                .warn("Cannot save the scene while Play Mode is active. Stop playback first.");
            return;
        }
        self.scene.update_world_transforms();
        // Flush edits made just before saving so the saved state is an undo stop.
        self.commit_history_state();
        let path = self
            .scene_path
            .clone()
            .unwrap_or_else(|| PathBuf::from(DEFAULT_SCENE_PATH));
        match self.scene.save_to_file(&path) {
            Ok(()) => {
                self.scene_path = Some(path.clone());
                self.dirty = false;
                self.edit_history.mark_saved();
                self.logs.info(format!("Saved scene to {}", path.display()));
            }
            Err(error) => {
                self.logs
                    .error(format!("Failed to save {}: {error}", path.display()));
            }
        }
    }

    fn reset_layout(&mut self) {
        let initial_tool = self.tool_host.ids().into_iter().next();
        self.dock_state = Some(default_layout(initial_tool.as_deref()));
        self.logs.info("Dock layout reset");
    }

    /// Build Settings tab: manifest fields, export target and the last report.
    fn build_settings_ui(&mut self, ui: &mut egui::Ui) {
        let previous_default = self
            .manifest
            .default_export_dir()
            .to_string_lossy()
            .into_owned();
        let mut directory_edited = false;

        ui.horizontal(|ui| {
            ui.strong("Build Settings");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new(format!("Saved as {GAME_MANIFEST_FILE} on build"))
                        .weak()
                        .small(),
                );
            });
        });
        ui.separator();

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                egui::Grid::new("nuts-build-settings-grid")
                    .num_columns(2)
                    .spacing([10.0, 6.0])
                    .show(ui, |ui| {
                        ui.label("Product Name");
                        ui.text_edit_singleline(&mut self.manifest.product_name);
                        ui.end_row();

                        ui.label("Company Name");
                        ui.text_edit_singleline(&mut self.manifest.company_name);
                        ui.end_row();

                        ui.label("Version");
                        ui.text_edit_singleline(&mut self.manifest.version);
                        ui.end_row();

                        ui.label("Startup Scene");
                        let mut scenes = discover_assets("assets/scenes", "nutscene");
                        let startup_scene = self.manifest.startup_scene.clone();
                        if !scenes.iter().any(|scene| *scene == startup_scene) {
                            scenes.push(startup_scene.clone());
                            scenes.sort();
                        }
                        let selected_name = Path::new(&startup_scene)
                            .file_name()
                            .and_then(|name| name.to_str())
                            .unwrap_or("Select a .nutscene")
                            .to_owned();
                        let mut chosen = startup_scene;
                        egui::ComboBox::from_id_salt("build-startup-scene")
                            .selected_text(selected_name)
                            .show_ui(ui, |ui| {
                                for scene in &scenes {
                                    let label = Path::new(scene)
                                        .file_name()
                                        .and_then(|name| name.to_str())
                                        .unwrap_or(scene);
                                    ui.selectable_value(&mut chosen, scene.clone(), label);
                                }
                            });
                        self.manifest.startup_scene = chosen;
                        ui.end_row();

                        ui.label("Target Platform");
                        egui::ComboBox::from_id_salt("build-target-platform")
                            .selected_text(self.manifest.target_platform.label())
                            .show_ui(ui, |ui| {
                                for target in BuildTarget::ALL {
                                    ui.selectable_value(
                                        &mut self.manifest.target_platform,
                                        target,
                                        target.label(),
                                    );
                                }
                            });
                        ui.end_row();

                        ui.label("Resolution");
                        ui.horizontal(|ui| {
                            for (width, height) in [(1280u32, 720u32), (1600, 900), (1920, 1080)] {
                                let active = self.manifest.window_width == width
                                    && self.manifest.window_height == height;
                                if ui
                                    .selectable_label(active, format!("{width}x{height}"))
                                    .clicked()
                                {
                                    self.manifest.window_width = width;
                                    self.manifest.window_height = height;
                                }
                            }
                        });
                        ui.end_row();

                        ui.label("Window Size");
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::DragValue::new(&mut self.manifest.window_width)
                                    .speed(1.0)
                                    .range(320..=7680),
                            );
                            ui.label("x");
                            ui.add(
                                egui::DragValue::new(&mut self.manifest.window_height)
                                    .speed(1.0)
                                    .range(240..=4320),
                            );
                        });
                        ui.end_row();

                        ui.label("VSync");
                        ui.checkbox(&mut self.manifest.vsync, "Enable vertical sync");
                        ui.end_row();

                        ui.label("Output Directory");
                        ui.horizontal(|ui| {
                            directory_edited |= ui
                                .text_edit_singleline(&mut self.build_output_dir)
                                .changed();
                            if ui.button("Use Default").clicked() {
                                self.build_output_dir = self
                                    .manifest
                                    .default_export_dir()
                                    .to_string_lossy()
                                    .into_owned();
                                directory_edited = true;
                            }
                        });
                        ui.end_row();
                    });

                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    let can_build = self.play_state == PlayState::Stopped;
                    if ui
                        .add_enabled(can_build, egui::Button::new("Build Game Bundle"))
                        .clicked()
                    {
                        self.build_game_bundle(false);
                    }
                    if ui
                        .add_enabled(can_build, egui::Button::new("Build & Run"))
                        .clicked()
                    {
                        self.build_game_bundle(true);
                    }
                    if !can_build {
                        ui.weak("Stop Play Mode to build");
                    }
                });

                ui.add_space(6.0);
                ui.separator();
                self.build_report_ui(ui);
            });

        // Keep the default export folder in sync until the user types their own.
        if !directory_edited && self.build_output_dir == previous_default {
            self.build_output_dir = self
                .manifest
                .default_export_dir()
                .to_string_lossy()
                .into_owned();
        }
    }

    /// Show the last exported bundle, or a hint when nothing was built yet.
    fn build_report_ui(&mut self, ui: &mut egui::Ui) {
        ui.strong("Latest Build");
        let Some(report) = &self.build_report else {
            ui.weak("No bundle has been exported in this session yet.");
            return;
        };

        ui.monospace(format!(
            "Product: {} v{} ({})",
            report.product_name, report.version, report.company_name
        ));
        ui.monospace(format!("Target:  {}", report.target_platform.label()));
        ui.monospace(format!("Startup: {}", report.startup_scene));
        ui.monospace(format!("Output:  {}", report.output_dir));
        ui.monospace(format!(
            "Player:  {}",
            report.player_binary.as_deref().unwrap_or("not included")
        ));
        ui.monospace(format!(
            "Totals:  {} assets | {} files | {} bytes",
            report.asset_count(),
            report.total_files,
            report.total_bytes
        ));
        egui::CollapsingHeader::new(format!("Packed assets ({})", report.asset_count()))
            .default_open(false)
            .show(ui, |ui| {
                for asset in &report.assets {
                    ui.monospace(format!("{} ({} bytes)", asset.path, asset.bytes));
                }
            });
    }

    /// Persist the manifest, pack the bundle and optionally launch it.
    fn build_game_bundle(&mut self, run_after: bool) {
        if self.play_state != PlayState::Stopped {
            self.logs
                .warn("Stop Play Mode before building a standalone bundle");
            return;
        }

        // Bundle the scene currently on screen, not a stale file on disk.
        if self.dirty {
            self.save_scene();
            if self.dirty {
                self.logs
                    .error("[Build] Cancelled: the scene could not be saved");
                return;
            }
        }
        self.scene.update_world_transforms();

        let project_root = match std::env::current_dir() {
            Ok(root) => root,
            Err(error) => {
                self.logs.error(format!(
                    "[Build] Cancelled: cannot read the working directory: {error}"
                ));
                return;
            }
        };

        if let Err(error) = self
            .manifest
            .save_to_file(&project_root.join(GAME_MANIFEST_FILE))
        {
            self.logs.warn(format!(
                "[Build] Could not save {GAME_MANIFEST_FILE}: {error}"
            ));
        }

        let player = self.locate_or_build_player(&project_root);
        if player.is_none() {
            self.logs
                .warn("[Build] No player executable available; exporting assets only");
        }

        let output_dir = PathBuf::from(&self.build_output_dir);
        let report = match export_game_bundle(
            &project_root,
            &output_dir,
            &self.manifest,
            player.as_deref(),
        ) {
            Ok(report) => report,
            Err(error) => {
                self.logs.error(format!("[Build] Export failed: {error}"));
                return;
            }
        };

        self.logs.info(format!(
            "[Build] Exported standalone bundle to {} ({} files, {} bytes)",
            output_dir.display(),
            report.total_files,
            report.total_bytes
        ));
        self.logs.info(format!(
            "[Build] {} | {} assets | player: {}",
            report.target_platform.label(),
            report.asset_count(),
            report.player_binary.as_deref().unwrap_or("not included")
        ));

        if run_after {
            self.launch_bundled_game(&report);
        }
        self.build_report = Some(report);
    }

    /// Rebuild the standalone player and return the freshly produced executable.
    ///
    /// Build & Run must never launch an older binary than the source the editor
    /// was just built from: a stale player silently renders with outdated
    /// shaders (for example the pre-36.5 single-layer terrain path). Always
    /// invoking cargo is cheap when everything is fresh and guarantees the
    /// exported bundle contains the current renderer.
    fn locate_or_build_player(&mut self, project_root: &Path) -> Option<PathBuf> {
        let exe_suffix = std::env::consts::EXE_SUFFIX;
        let release = !cfg!(debug_assertions);
        let profile_dir = if release { "release" } else { "debug" };
        let built_player = project_root
            .join("target")
            .join(profile_dir)
            .join(format!("nuts_player{exe_suffix}"));

        self.logs.info(format!(
            "[Build] Rebuilding nuts_player ({profile_dir}) so the bundle never reuses stale render code"
        ));

        let cargo = cargo_program();
        let mut command = Command::new(&cargo);
        command.args(["build", "-p", "nuts_player"]);
        if release {
            command.arg("--release");
        }
        match command.current_dir(project_root).status() {
            Ok(status) if status.success() => {}
            Ok(status) => {
                self.logs
                    .error(format!("[Build] cargo build failed with {status}"));
                return None;
            }
            Err(error) => {
                self.logs.error(format!(
                    "[Build] Could not run {}: {error}",
                    cargo.display()
                ));
                return None;
            }
        }

        if built_player.is_file() {
            Some(built_player)
        } else {
            self.logs.error(format!(
                "[Build] cargo build finished without producing {}",
                built_player.display()
            ));
            None
        }
    }

    /// Spawn the player from the exported folder to prove the bundle is standalone.
    fn launch_bundled_game(&mut self, report: &BuildReport) {
        let Some(player) = report.player_path() else {
            self.logs
                .error("[Build & Run] The bundle does not include a player executable");
            return;
        };
        let player = if player.is_absolute() {
            player
        } else {
            std::env::current_dir()
                .map(|root| root.join(&player))
                .unwrap_or(player)
        };
        let working_dir = player
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));

        match Command::new(&player).current_dir(&working_dir).spawn() {
            Ok(child) => self.logs.info(format!(
                "[Build & Run] Started {} (pid {})",
                player.display(),
                child.id()
            )),
            Err(error) => self.logs.error(format!(
                "[Build & Run] Could not start {}: {error}",
                player.display()
            )),
        }
    }
}

/// Locate the cargo executable used when the player binary is missing.
fn cargo_program() -> PathBuf {
    if let Some(cargo) = std::env::var_os("CARGO") {
        let path = PathBuf::from(cargo);
        if path.is_file() {
            return path;
        }
    }
    if let Some(home) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
        let candidate = PathBuf::from(home)
            .join(".cargo/bin")
            .join(if cfg!(windows) { "cargo.exe" } else { "cargo" });
        if candidate.is_file() {
            return candidate;
        }
    }
    PathBuf::from("cargo")
}

fn scene_display_name(path: Option<&Path>) -> String {
    path.and_then(Path::file_stem)
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .unwrap_or("Untitled Scene")
        .to_owned()
}

fn physical_key_name(key: &PhysicalKey) -> Option<String> {
    let PhysicalKey::Code(code) = key else {
        return None;
    };
    let raw = format!("{code:?}");
    let name = match raw.as_str() {
        "ArrowUp" => "UP".to_owned(),
        "ArrowDown" => "DOWN".to_owned(),
        "ArrowLeft" => "LEFT".to_owned(),
        "ArrowRight" => "RIGHT".to_owned(),
        "Space" => "SPACE".to_owned(),
        "ShiftLeft" | "ShiftRight" => "SHIFT".to_owned(),
        "ControlLeft" | "ControlRight" => "CONTROL".to_owned(),
        "AltLeft" | "AltRight" => "ALT".to_owned(),
        "SuperLeft" | "SuperRight" => "SUPER".to_owned(),
        _ => raw
            .strip_prefix("Key")
            .or_else(|| raw.strip_prefix("Digit"))
            .unwrap_or(&raw)
            .to_ascii_uppercase(),
    };
    Some(name)
}

fn input_mouse_button(button: WinitMouseButton) -> InputMouseButton {
    match button {
        WinitMouseButton::Left => InputMouseButton::Left,
        WinitMouseButton::Right => InputMouseButton::Right,
        WinitMouseButton::Middle => InputMouseButton::Middle,
        WinitMouseButton::Back => InputMouseButton::Back,
        WinitMouseButton::Forward => InputMouseButton::Forward,
        WinitMouseButton::Other(index) => InputMouseButton::Other(index),
    }
}

fn combo_canvas_render_mode(ui: &mut egui::Ui, value: &mut CanvasRenderMode) -> bool {
    let mut changed = false;
    egui::ComboBox::from_id_salt("ui-canvas-render-mode")
        .selected_text(format!("{value:?}"))
        .show_ui(ui, |ui| {
            for mode in [
                CanvasRenderMode::ScreenSpaceOverlay,
                CanvasRenderMode::ScreenSpaceCamera,
                CanvasRenderMode::WorldSpace,
            ] {
                changed |= ui
                    .selectable_value(value, mode, format!("{mode:?}"))
                    .changed();
            }
        });
    changed
}

fn combo_canvas_scale_mode(ui: &mut egui::Ui, value: &mut CanvasScaleMode) -> bool {
    let mut changed = false;
    egui::ComboBox::from_id_salt("ui-canvas-scale-mode")
        .selected_text(format!("{value:?}"))
        .show_ui(ui, |ui| {
            for mode in [
                CanvasScaleMode::ConstantPixelSize,
                CanvasScaleMode::ScaleWithScreenSize,
                CanvasScaleMode::ConstantPhysicalSize,
            ] {
                changed |= ui
                    .selectable_value(value, mode, format!("{mode:?}"))
                    .changed();
            }
        });
    changed
}

fn vec2_field(ui: &mut egui::Ui, label: &str, value: &mut Vec2, speed: f32) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(label);
        changed |= ui
            .add(egui::DragValue::new(&mut value.x).speed(speed).prefix("X "))
            .changed();
        changed |= ui
            .add(egui::DragValue::new(&mut value.y).speed(speed).prefix("Y "))
            .changed();
    });
    changed
}

fn anchor_preset_grid(ui: &mut egui::Ui, rect: &mut RectTransform) -> bool {
    const ROWS: [[AnchorPreset; 3]; 3] = [
        [
            AnchorPreset::TopLeft,
            AnchorPreset::TopCenter,
            AnchorPreset::TopRight,
        ],
        [
            AnchorPreset::MiddleLeft,
            AnchorPreset::MiddleCenter,
            AnchorPreset::MiddleRight,
        ],
        [
            AnchorPreset::BottomLeft,
            AnchorPreset::BottomCenter,
            AnchorPreset::BottomRight,
        ],
    ];
    let mut changed = false;
    ui.label("Anchor Presets");
    for row in ROWS {
        ui.horizontal(|ui| {
            for preset in row {
                let label = match preset {
                    AnchorPreset::TopLeft => "TL",
                    AnchorPreset::TopCenter => "TC",
                    AnchorPreset::TopRight => "TR",
                    AnchorPreset::MiddleLeft => "ML",
                    AnchorPreset::MiddleCenter => "C",
                    AnchorPreset::MiddleRight => "MR",
                    AnchorPreset::BottomLeft => "BL",
                    AnchorPreset::BottomCenter => "BC",
                    AnchorPreset::BottomRight => "BR",
                    _ => "C",
                };
                if ui.button(label).clicked() {
                    rect.apply_preset(preset, true);
                    changed = true;
                }
            }
        });
    }
    ui.horizontal(|ui| {
        for (preset, label) in [
            (AnchorPreset::StretchTop, "Stretch H Top"),
            (AnchorPreset::StretchMiddle, "Stretch H Mid"),
            (AnchorPreset::StretchAll, "Stretch All"),
        ] {
            if ui
                .button(label)
                .on_hover_text(format!("{preset:?}"))
                .clicked()
            {
                rect.apply_preset(preset, true);
                changed = true;
            }
        }
    });
    changed
}

fn alignment_grid(ui: &mut egui::Ui, value: &mut TextAlignment) -> bool {
    const ROWS: [[TextAlignment; 3]; 3] = [
        [
            TextAlignment::UpperLeft,
            TextAlignment::UpperCenter,
            TextAlignment::UpperRight,
        ],
        [
            TextAlignment::MiddleLeft,
            TextAlignment::MiddleCenter,
            TextAlignment::MiddleRight,
        ],
        [
            TextAlignment::LowerLeft,
            TextAlignment::LowerCenter,
            TextAlignment::LowerRight,
        ],
    ];
    let mut changed = false;
    ui.label("Alignment");
    for row in ROWS {
        ui.horizontal(|ui| {
            for alignment in row {
                let label = format!("{:?}", alignment);
                changed |= ui.selectable_value(value, alignment, label).changed();
            }
        });
    }
    changed
}

fn input_wheel_delta(delta: &MouseScrollDelta) -> glam::Vec2 {
    match delta {
        MouseScrollDelta::LineDelta(x, y) => glam::Vec2::new(*x, *y),
        MouseScrollDelta::PixelDelta(position) => {
            glam::Vec2::new(position.x as f32, position.y as f32)
        }
    }
}

/// Recursively collect files with `extension` below `directory`, sorted.
fn discover_assets(directory: &str, extension: &str) -> Vec<String> {
    fn collect(directory: &Path, extension: &str, files: &mut Vec<String>) {
        let Ok(entries) = fs::read_dir(directory) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                collect(&path, extension, files);
            } else if path
                .extension()
                .and_then(|value| value.to_str())
                .map(|value| value.eq_ignore_ascii_case(extension))
                .unwrap_or(false)
            {
                files.push(path.to_string_lossy().replace('\\', "/"));
            }
        }
    }

    let mut files = Vec::new();
    collect(Path::new(directory), extension, &mut files);
    files.sort();
    files
}

fn discover_lua_scripts() -> Vec<String> {
    discover_assets(ASSETS_ROOT, "lua")
}

fn public_value_for(variable: &PublicVariable, stored: Option<&LuaScriptValue>) -> LuaScriptValue {
    match (&variable.kind, stored) {
        (PublicVariableKind::Bool, Some(LuaScriptValue::Bool(value))) => {
            LuaScriptValue::Bool(*value)
        }
        (PublicVariableKind::Integer, Some(LuaScriptValue::Integer(value))) => {
            LuaScriptValue::Integer(*value)
        }
        (PublicVariableKind::Number, Some(LuaScriptValue::Number(value))) => {
            LuaScriptValue::Number(*value)
        }
        (PublicVariableKind::Number, Some(LuaScriptValue::Integer(value))) => {
            LuaScriptValue::Number(*value as f64)
        }
        (PublicVariableKind::String, Some(LuaScriptValue::String(value))) => {
            LuaScriptValue::String(value.clone())
        }
        (PublicVariableKind::GameObject, Some(LuaScriptValue::GameObject(value))) => {
            LuaScriptValue::GameObject(*value)
        }
        (
            PublicVariableKind::Component(kind),
            Some(LuaScriptValue::Component { entity, component }),
        ) if kind.eq_ignore_ascii_case(component) => LuaScriptValue::Component {
            entity: *entity,
            component: kind.clone(),
        },
        _ => variable.default.clone(),
    }
}

fn format_number(value: f64) -> String {
    if value.fract() == 0.0 {
        format!("{value:.1}")
    } else {
        value.to_string()
    }
}

fn extend_focus_bounds(bounds: &mut Option<(Vec3, Vec3)>, min: Vec3, max: Vec3) {
    if let Some((current_min, current_max)) = bounds {
        *current_min = current_min.min(min);
        *current_max = current_max.max(max);
    } else {
        *bounds = Some((min, max));
    }
}

fn primitive_focus_bounds(kind: PrimitiveKind) -> (Vec3, Vec3) {
    match kind {
        PrimitiveKind::Plane => (Vec3::new(-0.5, 0.0, -0.5), Vec3::new(0.5, 0.0, 0.5)),
        PrimitiveKind::SpriteQuad => (Vec3::new(-0.5, -0.5, 0.0), Vec3::new(0.5, 0.5, 0.0)),
        PrimitiveKind::Cube => (Vec3::splat(-0.5), Vec3::splat(0.5)),
    }
}

/// Human-readable file size for the Assets tab.
fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    let bytes = bytes as f64;
    if bytes >= MB {
        format!("{:.1} MB", bytes / MB)
    } else if bytes >= KB {
        format!("{:.1} KB", bytes / KB)
    } else {
        format!("{bytes:.0} B")
    }
}

/// Middle-truncate a file name so it fits under an asset tile.
fn truncate_label(name: &str, max_chars: usize) -> String {
    let characters: Vec<char> = name.chars().collect();
    if characters.len() <= max_chars {
        return name.to_owned();
    }
    if max_chars <= 3 {
        return characters.into_iter().take(max_chars).collect();
    }
    let head: String = characters.iter().take(max_chars - 2).collect();
    format!("{head}..")
}

fn expanded_for_scene(scene: &Scene) -> HashSet<EntityId> {
    scene
        .entity_ids()
        .into_iter()
        .filter(|id| !scene.children_of(*id).is_empty())
        .collect()
}

const INSPECTOR_LABEL_WIDTH: f32 = 115.0;
const INSPECTOR_LABEL_COLOR: egui::Color32 = egui::Color32::from_rgb(175, 180, 190);

/// One crisp two-column Inspector row: name on the left, control on the right.
fn inspector_row(ui: &mut egui::Ui, label: &str, add_control: impl FnOnce(&mut egui::Ui)) {
    ui.horizontal(|ui| {
        ui.add_sized(
            [INSPECTOR_LABEL_WIDTH, 20.0],
            egui::Label::new(egui::RichText::new(label).color(INSPECTOR_LABEL_COLOR)),
        );
        add_control(ui);
    });
}

/// Convert a collider to `target`'s shape while keeping a sensible size.
fn collider_shape_preserving_size(current: ColliderShape, target: ColliderShape) -> ColliderShape {
    let extent = match current {
        ColliderShape::Box { half_extents } => half_extents.abs(),
        ColliderShape::Sphere { radius } => Vec3::splat(radius.abs()),
        ColliderShape::Capsule {
            radius,
            half_height,
        } => Vec3::new(radius.abs(), half_height.abs() + radius.abs(), radius.abs()),
        ColliderShape::Mesh => Vec3::splat(0.5),
    };
    match target {
        ColliderShape::Box { .. } => ColliderShape::Box {
            half_extents: extent,
        },
        ColliderShape::Sphere { .. } => ColliderShape::Sphere {
            radius: extent.max_element(),
        },
        ColliderShape::Capsule { .. } => {
            let radius = extent.x.max(extent.z);
            ColliderShape::Capsule {
                radius,
                half_height: (extent.y - radius).max(0.0),
            }
        }
        ColliderShape::Mesh => ColliderShape::Mesh,
    }
}

/// Group a triangle count into comma-separated thousands for Inspector rows.
fn format_with_commas(value: usize) -> String {
    let digits = value.to_string();
    let mut output = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index) % 3 == 0 {
            output.push(',');
        }
        output.push(digit);
    }
    output
}

/// A compact component card with right-aligned reset/remove actions in its header.
fn component_card(
    ui: &mut egui::Ui,
    id_source: impl std::hash::Hash + std::fmt::Debug,
    title: &str,
    default_open: bool,
    allow_reset: bool,
    allow_remove: bool,
    add_body: impl FnOnce(&mut egui::Ui),
) -> (bool, bool) {
    let mut reset = false;
    let mut remove = false;
    let id = ui.make_persistent_id(("inspector-component", id_source));
    let state = egui::collapsing_header::CollapsingState::load_with_default_open(
        ui.ctx(),
        id,
        default_open,
    );
    egui::Frame::group(ui.style())
        .fill(egui::Color32::from_rgb(28, 30, 34))
        .corner_radius(4.0)
        .inner_margin(8.0)
        .show(ui, |ui| {
            let response = state.show_header(ui, |ui| {
                ui.label(egui::RichText::new(title).strong());
                if allow_remove || allow_reset {
                    ui.add_space((ui.available_width() - 38.0).max(0.0));
                }
                if allow_reset && ui.small_button("↺").clicked() {
                    reset = true;
                }
                if allow_remove && ui.small_button("×").clicked() {
                    remove = true;
                }
            });
            response.body(|ui| {
                ui.add_space(4.0);
                add_body(ui);
            });
        });
    ui.add_space(6.0);
    (reset, remove)
}

fn vector3_editor(ui: &mut egui::Ui, label: &str, value: &mut Vec3, speed: f32) -> bool {
    let mut changed = false;
    inspector_row(ui, label, |ui| {
        let available = ui.available_width().max(180.0);
        let field_width = ((available - 34.0) / 3.0).max(24.0);
        for (axis, component) in [
            ("X", &mut value.x),
            ("Y", &mut value.y),
            ("Z", &mut value.z),
        ] {
            let color = match axis {
                "X" => egui::Color32::from_rgb(224, 85, 85),
                "Y" => egui::Color32::from_rgb(85, 192, 101),
                _ => egui::Color32::from_rgb(85, 136, 224),
            };
            ui.label(egui::RichText::new(axis).color(color).small().strong());
            changed |= ui
                .add_sized(
                    [field_width - 10.0, 18.0],
                    egui::DragValue::new(component).speed(speed),
                )
                .changed();
        }
    });
    changed
}

fn projection_editor(ui: &mut egui::Ui, projection: &mut ProjectionMode) -> bool {
    let mut changed = false;
    let previous = projection.is_perspective();
    let mut perspective = previous;
    inspector_row(ui, "Projection", |ui| {
        ui.selectable_value(&mut perspective, true, "Perspective");
        ui.selectable_value(&mut perspective, false, "Ortho");
    });
    if perspective != previous {
        *projection = if perspective {
            ProjectionMode::default()
        } else {
            ProjectionMode::Orthographic {
                size: DEFAULT_ORTHO_SIZE,
                near: 0.1,
                far: 20000.0,
            }
        };
        changed = true;
    }

    match projection {
        ProjectionMode::Perspective { fov_y, near, far } => {
            let mut fov_degrees = fov_y.to_degrees();
            inspector_row(ui, "FOV", |ui| {
                changed |= ui
                    .add(
                        egui::DragValue::new(&mut fov_degrees)
                            .speed(0.5)
                            .suffix(" deg"),
                    )
                    .changed();
            });
            if changed {
                *fov_y = fov_degrees.to_radians();
            }
            inspector_row(ui, "Near", |ui| {
                changed |= ui.add(egui::DragValue::new(near).speed(0.01)).changed();
            });
            inspector_row(ui, "Far", |ui| {
                changed |= ui.add(egui::DragValue::new(far).speed(1.0)).changed();
            });
        }
        ProjectionMode::Orthographic { size, near, far } => {
            inspector_row(ui, "Size", |ui| {
                changed |= ui.add(egui::DragValue::new(size).speed(0.1)).changed();
            });
            inspector_row(ui, "Near", |ui| {
                changed |= ui.add(egui::DragValue::new(near).speed(0.01)).changed();
            });
            inspector_row(ui, "Far", |ui| {
                changed |= ui.add(egui::DragValue::new(far).speed(1.0)).changed();
            });
        }
    }

    changed
}

impl EditorApp {
    /// Ask for the Script IDE window from UI code that cannot reach the event loop.
    fn request_script_ide_window(&mut self) {
        if let Some(host) = self.ide_window.as_ref() {
            host.window.set_minimized(false);
            host.window.focus_window();
            host.window.request_redraw();
        } else {
            self.ide_open_requested = true;
        }
    }

    /// Focus the existing Script IDE window or create and configure it.
    fn open_or_focus_script_ide_window(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(host) = self.ide_window.as_ref() {
            host.window.set_minimized(false);
            host.window.focus_window();
            host.window.request_redraw();
            return;
        }

        let attributes = Window::default_attributes()
            .with_title("NUTSSTUDIO \u{2014} Lua Script IDE")
            .with_inner_size(winit::dpi::LogicalSize::new(1360.0, 840.0))
            .with_min_inner_size(winit::dpi::LogicalSize::new(900.0, 560.0))
            .with_resizable(true);
        let window = match event_loop.create_window(attributes) {
            Ok(window) => Arc::new(window),
            Err(error) => {
                log::error!("Could not create the Lua Script IDE window: {error}");
                return;
            }
        };

        let Some(gpu) = self.gpu.as_ref() else {
            log::error!("Cannot open the Lua Script IDE before GPU initialization");
            return;
        };

        let size = window.inner_size();
        let surface = match gpu.instance.create_surface(window.clone()) {
            Ok(surface) => surface,
            Err(error) => {
                log::error!("Could not create the Lua Script IDE surface: {error}");
                return;
            }
        };
        let width = size.width.max(1);
        let height = size.height.max(1);
        let mut surface_config = match surface.get_default_config(&gpu.adapter, width, height) {
            Some(config) => config,
            None => {
                log::error!("The Script IDE window surface is not supported by this adapter");
                return;
            }
        };
        surface_config.format = gpu.surface_format;
        surface_config.view_formats = vec![gpu.surface_format];
        surface_config.present_mode = gpu.config.present_mode;
        surface_config.desired_maximum_frame_latency = 2;
        surface.configure(&gpu.device, &surface_config);

        let egui_ctx = egui::Context::default();
        egui_ctx.set_visuals(egui::Visuals::dark());
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            window.as_ref(),
            Some(window.scale_factor() as f32),
            None,
            Some(gpu.device.limits().max_texture_dimension_2d as usize),
        );
        let egui_renderer = egui_wgpu::Renderer::new(
            &gpu.device,
            gpu.surface_format,
            egui_wgpu::RendererOptions {
                msaa_samples: 1,
                depth_stencil_format: None,
                ..Default::default()
            },
        );

        self.ide_window = Some(IdeWindowHost {
            window: window.clone(),
            surface,
            surface_config,
            egui_ctx,
            egui_state,
            egui_renderer,
        });
        window.focus_window();
        window.request_redraw();
        log::info!("Lua Script IDE window opened ({width}x{height})");
    }

    /// Route an OS event from the Script IDE window without disturbing main-window state.
    fn handle_ide_window_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(mut host) = self.ide_window.take() else {
            return;
        };
        if host.window.id() != window_id {
            self.ide_window = Some(host);
            return;
        }
        let window = host.window.clone();
        let response = host.egui_state.on_window_event(&window, &event);
        if response.repaint {
            window.request_redraw();
        }
        match event {
            WindowEvent::CloseRequested => {
                // Drop only the window host. Script buffers, tabs and AI chat
                // stay alive so reopening restores the exact session.
                log::info!("Lua Script IDE window closed; session state preserved");
                return;
            }
            WindowEvent::Resized(size) => {
                if size.width > 0 && size.height > 0 {
                    host.surface_config.width = size.width.max(1);
                    host.surface_config.height = size.height.max(1);
                    if let Some(gpu) = self.gpu.as_ref() {
                        host.surface.configure(&gpu.device, &host.surface_config);
                    }
                    window.request_redraw();
                }
            }
            WindowEvent::ScaleFactorChanged { .. } => {
                window.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                self.redraw_ide_window(&mut host);
            }
            _ => {}
        }
        self.ide_window = Some(host);
    }

    /// Build and present one frame of the standalone Script IDE window.
    fn redraw_ide_window(&mut self, host: &mut IdeWindowHost) {
        let raw_input = host.egui_state.take_egui_input(&host.window);
        let full_output = host
            .egui_ctx
            .run_ui(raw_input, |ui| self.script_ide_window_ui(ui));
        host.egui_state
            .handle_platform_output(&host.window, full_output.platform_output);

        let paint_jobs = host
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        let mut textures_delta = full_output.textures_delta;

        let Some(gpu) = self.gpu.as_ref() else {
            return;
        };
        for (id, image_deltas) in &textures_delta.set {
            for image_delta in image_deltas {
                host.egui_renderer
                    .update_texture(&gpu.device, &gpu.queue, *id, image_delta);
            }
        }
        textures_delta.set.clear();

        let (surface_texture, suboptimal) = match host.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => (frame, false),
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => (frame, true),
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                for id in &textures_delta.free {
                    host.egui_renderer.free_texture(id);
                }
                return;
            }
            wgpu::CurrentSurfaceTexture::Outdated => {
                host.surface.configure(&gpu.device, &host.surface_config);
                for id in &textures_delta.free {
                    host.egui_renderer.free_texture(id);
                }
                return;
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                host.surface.configure(&gpu.device, &host.surface_config);
                for id in &textures_delta.free {
                    host.egui_renderer.free_texture(id);
                }
                return;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                log::warn!("Script IDE surface texture acquisition failed validation");
                for id in &textures_delta.free {
                    host.egui_renderer.free_texture(id);
                }
                return;
            }
        };

        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [host.surface_config.width, host.surface_config.height],
            pixels_per_point: full_output.pixels_per_point,
        };
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("nuts-script-ide-encoder"),
            });
        let user_command_buffers = host.egui_renderer.update_buffers(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &paint_jobs,
            &screen_descriptor,
        );
        let surface_view = surface_texture
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        {
            let mut render_pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("nuts-script-ide-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &surface_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.025,
                                g: 0.028,
                                b: 0.036,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                })
                .forget_lifetime();
            host.egui_renderer
                .render(&mut render_pass, &paint_jobs, &screen_descriptor);
        }
        drop(surface_view);

        gpu.queue.submit(
            user_command_buffers
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );
        gpu.queue.present(surface_texture);
        for id in &textures_delta.free {
            host.egui_renderer.free_texture(id);
        }
        if suboptimal {
            host.surface.configure(&gpu.device, &host.surface_config);
        }
        host.window.request_redraw();
    }
}

impl ApplicationHandler for EditorApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        if !self.initialize(event_loop) {
            event_loop.exit();
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: winit::event::DeviceId,
        event: DeviceEvent,
    ) {
        if let DeviceEvent::MouseMotion { delta } = event {
            if self.play_state != PlayState::Stopped
                && self.runtime_cursor_locked()
                && self.game_input_active()
            {
                self.input
                    .add_mouse_delta(glam::Vec2::new(delta.0 as f32, delta.1 as f32));
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        if self
            .ide_window
            .as_ref()
            .is_some_and(|host| host.window.id() == window_id)
        {
            self.handle_ide_window_event(event_loop, window_id, event);
            return;
        }
        let Some(window) = self.window.clone() else {
            event_loop.exit();
            return;
        };
        if window.id() != window_id {
            return;
        }

        let suppress_internal_clipboard_key = !self.egui_ctx.text_edit_focused()
            && self.winit_modifiers.control_key()
            && matches!(
                &event,
                WindowEvent::KeyboardInput { event, .. }
                    if event.state == ElementState::Pressed
                        && matches!(
                            event.physical_key,
                            PhysicalKey::Code(KeyCode::KeyC | KeyCode::KeyV)
                        )
            );
        if !suppress_internal_clipboard_key {
            if let Some(egui_state) = self.egui_state.as_mut() {
                let response = egui_state.on_window_event(&window, &event);
                if response.repaint {
                    window.request_redraw();
                }
            }
        }

        self.feed_input_event(&event);

        match event {
            WindowEvent::CloseRequested => {
                if self.dirty {
                    self.confirm_close_open = true;
                    window.request_redraw();
                } else {
                    event_loop.exit();
                }
            }
            WindowEvent::Resized(size) => {
                self.minimized = size.width == 0 || size.height == 0;
                if !self.minimized {
                    if let Some(gpu) = self.gpu.as_mut() {
                        gpu.resize(size.width, size.height);
                    }
                    self.stats.reset_clock();
                    window.request_redraw();
                }
            }
            WindowEvent::Occluded(occluded) => {
                self.occluded = occluded;
                self.stats.reset_clock();
                if !occluded {
                    window.request_redraw();
                }
            }
            WindowEvent::ScaleFactorChanged { .. } => {
                window.request_redraw();
            }
            WindowEvent::ModifiersChanged(modifiers) => {
                self.winit_modifiers = modifiers.state();
            }
            WindowEvent::DroppedFile(path) => {
                self.import_asset_path(&path);
                window.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                self.redraw();
                if self.exit_requested {
                    event_loop.exit();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.exit_requested {
            event_loop.exit();
            return;
        }
        if self.ide_open_requested {
            self.ide_open_requested = false;
            self.open_or_focus_script_ide_window(event_loop);
        }
        if self.ide_window.is_some() {
            // The main window may be occluded/minimized; the IDE still needs
            // streaming and hot-reload updates while it is visible.
            self.poll_script_ide_workers();
            if let Some(host) = &self.ide_window {
                host.window.request_redraw();
            }
        }
        if self.minimized || self.occluded {
            return;
        }
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(runtime) = self.script_runtime.as_mut() {
            runtime.set_cursor_locked(false);
            runtime.set_cursor_visible(true);
        }
        self.apply_cursor_state();
    }
}

struct EditorTabViewer<'a> {
    app: &'a mut EditorApp,
}

impl TabViewer for EditorTabViewer<'_> {
    type Tab = Tab;

    fn id(&mut self, tab: &mut Self::Tab) -> egui::Id {
        tab.id()
    }

    fn title(&mut self, tab: &mut Self::Tab) -> egui::WidgetText {
        match tab {
            Tab::LuaTool(id) => self.app.tool_host.title_for(id).into(),
            other => other.title().into(),
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, tab: &mut Self::Tab) {
        match tab {
            Tab::Hierarchy => self.app.hierarchy_ui(ui),
            Tab::SceneViewport => self.app.viewport_ui(ui),
            Tab::Game => self.app.game_ui(ui),
            Tab::AnimationEditor => self.app.animation_editor_ui(ui),
            Tab::Animator => self.app.animator_editor_ui(ui),
            Tab::Inspector => self.app.inspector_ui(ui),
            Tab::Assets => self.app.assets_ui(ui),
            Tab::Console => self.app.console_ui(ui),
            Tab::LuaTool(id) => {
                let id = id.clone();
                self.app.lua_tool_ui(ui, &id);
            }
            Tab::ToolStudio => self.app.tool_studio_ui(ui),
            Tab::BuildSettings => self.app.build_settings_ui(ui),
        }
    }

    fn is_closeable(&self, tab: &Self::Tab) -> bool {
        tab.closeable()
    }
}

/// Accent used for tool and tool-studio errors.
const TOOL_ERROR_COLOR: egui::Color32 = egui::Color32::from_rgb(240, 110, 110);

/// Append script and editor-tool messages to the Console log.
fn push_script_logs(logs: &mut EditorLog, entries: Vec<ScriptLog>) {
    for entry in entries {
        match entry.level {
            ScriptLogLevel::Info => logs.info(entry.message),
            ScriptLogLevel::Warn => logs.warn(entry.message),
            ScriptLogLevel::Error => logs.error(entry.message),
        }
    }
}

/// World axes used by the gizmo, in X/Y/Z handle order.
fn axis_vectors() -> [Vec3; 3] {
    [Vec3::X, Vec3::Y, Vec3::Z]
}

/// Project a world point into viewport screen coordinates.
///
/// Returns `None` for points at or behind the camera so gizmo lines never
/// stretch across the viewport when geometry sits behind the eye.
fn project_point(view_proj: &Mat4, rect: egui::Rect, world: Vec3) -> Option<egui::Pos2> {
    let clip = *view_proj * world.extend(1.0);
    if clip.w <= 1.0e-5 {
        return None;
    }
    let ndc = clip.truncate() / clip.w;
    if !ndc.x.is_finite() || !ndc.y.is_finite() {
        return None;
    }
    Some(egui::pos2(
        rect.min.x + (ndc.x + 1.0) * 0.5 * rect.width(),
        rect.min.y + (1.0 - ndc.y) * 0.5 * rect.height(),
    ))
}

/// Project a world point and return its screen position plus NDC depth.
fn project_with_depth(
    view_proj: &Mat4,
    rect: egui::Rect,
    world: Vec3,
) -> Option<(egui::Pos2, f32)> {
    let clip = *view_proj * world.extend(1.0);
    if clip.w <= 0.001 {
        return None;
    }
    let ndc = clip.truncate() / clip.w;
    if !ndc.x.is_finite() || !ndc.y.is_finite() || !ndc.z.is_finite() {
        return None;
    }
    Some((
        egui::pos2(
            rect.min.x + (ndc.x + 1.0) * 0.5 * rect.width(),
            rect.min.y + (1.0 - ndc.y) * 0.5 * rect.height(),
        ),
        ndc.z,
    ))
}

/// Closest parameter `t` on the line `(origin, direction)` to a mouse ray.
fn axis_ray_parameter(origin: Vec3, direction: Vec3, ray: &Ray) -> f32 {
    let w0 = origin - ray.origin;
    let b = direction.dot(ray.direction);
    let d_dot = direction.dot(w0);
    let e_dot = ray.direction.dot(w0);
    let denom = 1.0 - b * b;
    if denom.abs() > 1.0e-5 {
        (b * e_dot - d_dot) / denom
    } else {
        0.0
    }
}

/// Nearest projected collider handle within the screen-space grab radius.
fn hit_test_collider_handles(
    handles: &[(ColliderHandleWorld, egui::Pos2, f32)],
    pointer: egui::Pos2,
) -> Option<ColliderHandleId> {
    const GRAB_RADIUS: f32 = 12.0;
    let mut best: Option<(ColliderHandleId, f32, f32)> = None;
    for (handle, screen, depth) in handles {
        let distance = (*screen - pointer).length();
        if distance > GRAB_RADIUS {
            continue;
        }
        best = match best {
            None => Some((handle.id, distance, *depth)),
            Some((_, best_distance, best_depth)) => {
                if distance + 1.5 < best_distance
                    || ((distance - best_distance).abs() <= 1.5 && *depth < best_depth)
                {
                    Some((handle.id, distance, *depth))
                } else {
                    best
                }
            }
        };
    }
    best.map(|(id, _, _)| id)
}

fn color3_editor(ui: &mut egui::Ui, label: &str, color: &mut [f32; 3]) -> bool {
    let mut changed = false;
    inspector_row(ui, label, |ui| {
        changed = ui.color_edit_button_rgb(color).changed();
    });
    changed
}

fn axis_color(axis: usize, highlighted: bool) -> egui::Color32 {
    if highlighted {
        return gizmo_highlight_color();
    }
    match axis {
        0 => egui::Color32::from_rgb(232, 96, 96),
        1 => egui::Color32::from_rgb(110, 208, 120),
        _ => egui::Color32::from_rgb(96, 148, 240),
    }
}

/// Accent shared by hovered and dragged gizmo handles.
fn gizmo_highlight_color() -> egui::Color32 {
    egui::Color32::from_rgb(255, 220, 90)
}

/// Axis indices spanning a plane, selected by the plane's normal axis.
///
/// `0` = YZ, `1` = XZ, `2` = XY.
fn plane_axis_indices(normal_axis: usize) -> (usize, usize) {
    match normal_axis {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    }
}

/// World axes spanning a plane, selected by the plane's normal axis.
///
/// `0` = YZ, `1` = XZ, `2` = XY.
fn plane_axes(normal_axis: usize) -> (Vec3, Vec3) {
    let (first, second) = plane_axis_indices(normal_axis);
    let axes = axis_vectors();
    (axes[first], axes[second])
}

/// World-space centre of a move gizmo's plane handle square.
fn plane_handle_point(origin: Vec3, normal_axis: usize, gizmo_scale: f32) -> Vec3 {
    let (first, second) = plane_axes(normal_axis);
    origin + (first + second) * gizmo_scale * GIZMO_PLANE_OFFSET
}

fn plane_color(normal_axis: usize, highlighted: bool) -> egui::Color32 {
    if highlighted {
        return gizmo_highlight_color();
    }
    match normal_axis {
        0 => egui::Color32::from_rgb(90, 200, 220),
        1 => egui::Color32::from_rgb(210, 110, 210),
        _ => egui::Color32::from_rgb(225, 205, 100),
    }
}

/// Draw a translucent plane square for a move gizmo.
fn draw_plane_handle(
    painter: &egui::Painter,
    center: egui::Pos2,
    normal_axis: usize,
    highlighted: bool,
) {
    let color = plane_color(normal_axis, highlighted);
    let size = if highlighted { 13.0 } else { 11.0 };
    let rect = egui::Rect::from_center_size(center, egui::vec2(size, size));
    let [red, green, blue, _] = color.to_array();
    painter.rect_filled(
        rect,
        1.0,
        egui::Color32::from_rgba_unmultiplied(red, green, blue, if highlighted { 200 } else { 90 }),
    );
    painter.rect_stroke(
        rect,
        1.0,
        egui::Stroke::new(1.4, color),
        egui::StrokeKind::Inside,
    );
}

/// Draw the centre square used by screen-space move and uniform scale.
fn draw_center_handle(painter: &egui::Painter, center: egui::Pos2, highlighted: bool) {
    let color = if highlighted {
        gizmo_highlight_color()
    } else {
        egui::Color32::from_gray(235)
    };
    let rect = egui::Rect::from_center_size(center, egui::vec2(12.0, 12.0));
    let [red, green, blue, _] = color.to_array();
    painter.rect_filled(
        rect,
        1.0,
        egui::Color32::from_rgba_unmultiplied(red, green, blue, 70),
    );
    painter.rect_stroke(
        rect,
        1.0,
        egui::Stroke::new(1.4, color),
        egui::StrokeKind::Inside,
    );
}

/// Fill the arrow head that marks the tip of a Move handle.
fn draw_arrow_head(
    painter: &egui::Painter,
    origin: egui::Pos2,
    tip: egui::Pos2,
    color: egui::Color32,
) {
    let direction = tip - origin;
    let length = direction.length();
    if length <= 1.0e-3 {
        return;
    }
    let forward = direction / length;
    let side = egui::vec2(-forward.y, forward.x);
    let base = tip - forward * 14.0;
    painter.add(egui::Shape::convex_polygon(
        vec![tip, base + side * 5.5, base - side * 5.5],
        color,
        egui::Stroke::NONE,
    ));
}

/// Projection of the pointer onto a screen-space axis, where `0.0` is the
/// origin and `1.0` is the axis tip.
fn screen_parameter(pointer: egui::Pos2, origin: egui::Pos2, axis_screen: egui::Vec2) -> f32 {
    let length_squared = axis_screen.length_sq();
    if length_squared <= 1.0e-6 {
        return 0.0;
    }
    let offset = pointer - origin;
    (offset.x * axis_screen.x + offset.y * axis_screen.y) / length_squared
}

/// Shortest distance from `point` to the segment `a`-`b`.
fn distance_to_segment(point: egui::Pos2, a: egui::Pos2, b: egui::Pos2) -> f32 {
    let ab = b - a;
    let length_squared = ab.length_sq();
    if length_squared <= 1.0e-6 {
        return (point - a).length();
    }
    let t = ((point - a).dot(ab) / length_squared).clamp(0.0, 1.0);
    (point - (a + ab * t)).length()
}

fn set_dock_tab_focus(dock_state: &mut DockState<Tab>, tab: Tab) {
    if let Some(path) = dock_state.find_tab(&tab) {
        let node_path = path.node_path();
        let _ = dock_state.set_active_tab(path);
        dock_state.set_focused_node_and_surface(node_path);
    } else {
        dock_state.main_surface_mut().push_to_focused_leaf(tab);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn game_aspect_fit_centers_letterbox_and_pillarbox_rects() {
        let available =
            egui::Rect::from_min_size(egui::pos2(10.0, 20.0), egui::vec2(1600.0, 900.0));
        assert_eq!(
            compute_aspect_fitted_rect(available, GameAspectRatio::FreeAspect),
            available
        );

        let square_panel =
            egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(500.0, 500.0));
        let landscape = compute_aspect_fitted_rect(square_panel, GameAspectRatio::Aspect16x9);
        assert!((landscape.width() / landscape.height() - 16.0 / 9.0).abs() < 1.0e-5);
        assert!((landscape.center() - square_panel.center()).length() < 1.0e-5);
        assert!((landscape.width() - 500.0).abs() < 1.0e-5);

        let portrait =
            compute_aspect_fitted_rect(square_panel, GameAspectRatio::MobilePortrait9x16);
        assert!((portrait.width() / portrait.height() - 9.0 / 16.0).abs() < 1.0e-5);
        assert!((portrait.center() - square_panel.center()).length() < 1.0e-5);
        assert!((portrait.height() - 500.0).abs() < 1.0e-5);

        let full_hd = compute_aspect_fitted_rect(available, GameAspectRatio::FullHd16x9);
        assert!((full_hd.width() / full_hd.height() - 16.0 / 9.0).abs() < 1.0e-5);
    }

    #[test]
    fn game_tab_is_in_the_center_leaf_and_focus_routing_is_stable() {
        let mut dock_state = crate::dock::default_layout(None);
        assert!(dock_state.find_tab(&Tab::Game).is_some());

        set_dock_tab_focus(&mut dock_state, Tab::Game);
        assert!(matches!(
            dock_state.find_active_focused().map(|(_, tab)| tab.clone()),
            Some(Tab::Game)
        ));

        set_dock_tab_focus(&mut dock_state, Tab::SceneViewport);
        assert!(matches!(
            dock_state.find_active_focused().map(|(_, tab)| tab.clone()),
            Some(Tab::SceneViewport)
        ));
    }

    #[test]
    fn play_mode_focuses_game_and_stop_returns_to_scene_camera() {
        let mut app = EditorApp::new();
        let editor_camera = app.scene.camera.clone();

        app.start_play();
        assert_eq!(app.play_state, PlayState::Playing);
        assert!(matches!(
            app.dock_state
                .as_mut()
                .and_then(|state| state.find_active_focused())
                .map(|(_, tab)| tab.clone()),
            Some(Tab::Game)
        ));
        assert_eq!(app.viewport_camera().position, editor_camera.position);
        let active_camera = app.scene.active_camera_entity().expect("main camera");
        assert!(app.scene.camera_is_main(active_camera));
        assert!(app.game_input_active());
        app.focus_tab(Tab::SceneViewport);
        assert!(!app.game_input_active());
        app.focus_tab(Tab::Game);

        app.stop_play();
        assert_eq!(app.play_state, PlayState::Stopped);
        assert!(matches!(
            app.dock_state
                .as_mut()
                .and_then(|state| state.find_active_focused())
                .map(|(_, tab)| tab.clone()),
            Some(Tab::SceneViewport)
        ));
        assert_eq!(app.viewport_camera().position, editor_camera.position);
    }

    #[test]
    fn console_error_locator_extracts_script_path_and_line() {
        assert_eq!(
            EditorApp::parse_lua_console_location(
                "[Lua Error] Entity #1 (assets/scripts/player.lua):12: attempt to call a nil value"
            ),
            Some(("assets/scripts/player.lua".to_owned(), 12))
        );
        assert_eq!(
            EditorApp::parse_lua_console_location(
                "[Lua Error] assets/scripts/player.lua:7: runtime error"
            ),
            Some(("assets/scripts/player.lua".to_owned(), 7))
        );
    }

    #[test]
    fn plane_handles_map_to_their_world_axes() {
        assert_eq!(plane_axes(0), (Vec3::Y, Vec3::Z));
        assert_eq!(plane_axes(1), (Vec3::X, Vec3::Z));
        assert_eq!(plane_axes(2), (Vec3::X, Vec3::Y));
        assert_eq!(plane_axis_indices(0), (1, 2));
        assert_eq!(plane_axis_indices(1), (0, 2));
        assert_eq!(plane_axis_indices(2), (0, 1));

        let handle = plane_handle_point(Vec3::ZERO, 2, 2.0);
        assert!((handle - (Vec3::X + Vec3::Y) * 2.0 * GIZMO_PLANE_OFFSET).length() < 1.0e-6);
    }

    #[test]
    fn gizmo_handles_keep_planes_and_axes_distinct() {
        assert_eq!(GizmoHandle::Axis(1).axis(), Some(1));
        assert_eq!(GizmoHandle::Plane(1).axis(), None);
        assert_eq!(GizmoHandle::Screen.axis(), None);
        assert_ne!(GizmoHandle::Axis(2), GizmoHandle::Plane(2));
        assert_ne!(GizmoHandle::Plane(0), GizmoHandle::Plane(1));
    }
}

/// Wrap an angle in radians to `[-PI, PI]`.
fn wrap_angle(angle: f32) -> f32 {
    let mut value = angle;
    while value > std::f32::consts::PI {
        value -= std::f32::consts::TAU;
    }
    while value < -std::f32::consts::PI {
        value += std::f32::consts::TAU;
    }
    value
}

/// Orthonormal basis spanning the plane perpendicular to `axis`.
fn perpendicular_basis(axis: Vec3) -> (Vec3, Vec3) {
    let helper = if axis.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
    let u = axis.cross(helper).normalize_or_zero();
    let v = axis.cross(u).normalize_or_zero();
    (u, v)
}

/// Screen-space samples of the rotation ring around `axis`.
fn ring_points(
    view_proj: &Mat4,
    rect: egui::Rect,
    origin: Vec3,
    axis: Vec3,
    radius: f32,
) -> Vec<egui::Pos2> {
    let (u, v) = perpendicular_basis(axis);
    let mut points = Vec::with_capacity(GIZMO_RING_SEGMENTS + 1);
    for index in 0..=GIZMO_RING_SEGMENTS {
        let angle = index as f32 / GIZMO_RING_SEGMENTS as f32 * std::f32::consts::TAU;
        let world = origin + (u * angle.cos() + v * angle.sin()) * radius;
        if let Some(point) = project_point(view_proj, rect, world) {
            points.push(point);
        }
    }
    points
}

fn toolbar_button(
    ui: &mut egui::Ui,
    label: &str,
    active: bool,
    accent: egui::Color32,
) -> egui::Response {
    let text_color = if active {
        egui::Color32::WHITE
    } else {
        egui::Color32::from_gray(205)
    };
    let fill = if active {
        accent
    } else {
        egui::Color32::from_rgb(38, 42, 50)
    };

    ui.add_sized(
        [92.0, 28.0],
        egui::Button::new(egui::RichText::new(label).strong().color(text_color)).fill(fill),
    )
}
