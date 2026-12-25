//! Unity-style uGUI data, layout and interaction.

use glam::{Mat4, Vec2, Vec4};
use serde::{Deserialize, Serialize};

use crate::picking::Ray;
use crate::scene::{EntityId, Scene, Transform, WorldTransform};

/// A rectangle in UI coordinates. The origin is the top-left corner and `y`
/// grows downward, consistently for layout, rendering and hit-testing.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct UiRect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl UiRect {
    pub fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x,
            y,
            width: width.max(0.0),
            height: height.max(0.0),
        }
    }

    pub fn right(self) -> f32 {
        self.x + self.width
    }

    pub fn bottom(self) -> f32 {
        self.y + self.height
    }

    pub fn center(self) -> Vec2 {
        Vec2::new(self.x + self.width * 0.5, self.y + self.height * 0.5)
    }

    pub fn contains(self, point: Vec2) -> bool {
        point.x >= self.x
            && point.y >= self.y
            && point.x <= self.right()
            && point.y <= self.bottom()
    }

    pub fn inset(self, padding: UiPadding) -> Self {
        Self {
            x: self.x + padding.left,
            y: self.y + padding.top,
            width: (self.width - padding.left - padding.right).max(0.0),
            height: (self.height - padding.top - padding.bottom).max(0.0),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CanvasRenderMode {
    #[default]
    ScreenSpaceOverlay,
    ScreenSpaceCamera,
    WorldSpace,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CanvasScaleMode {
    ConstantPixelSize,
    #[default]
    ScaleWithScreenSize,
    ConstantPhysicalSize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiCanvas {
    pub render_mode: CanvasRenderMode,
    pub sorting_order: i32,
    pub pixel_perfect: bool,
    pub scale_mode: CanvasScaleMode,
    pub reference_resolution: Vec2,
    pub match_width_or_height: f32,
    pub scale_factor: f32,
    pub enabled: bool,
}

impl Default for UiCanvas {
    fn default() -> Self {
        Self {
            render_mode: CanvasRenderMode::ScreenSpaceOverlay,
            sorting_order: 0,
            pixel_perfect: true,
            scale_mode: CanvasScaleMode::ScaleWithScreenSize,
            reference_resolution: Vec2::new(1280.0, 720.0),
            match_width_or_height: 0.5,
            scale_factor: 1.0,
            enabled: true,
        }
    }
}

impl UiCanvas {
    pub fn compute_scale_factor(&self, viewport_size: Vec2) -> f32 {
        match self.scale_mode {
            CanvasScaleMode::ConstantPixelSize | CanvasScaleMode::ConstantPhysicalSize => {
                self.scale_factor.max(0.1)
            }
            CanvasScaleMode::ScaleWithScreenSize => {
                let log_w = (viewport_size.x / self.reference_resolution.x.max(1.0))
                    .max(0.01)
                    .log2();
                let log_h = (viewport_size.y / self.reference_resolution.y.max(1.0))
                    .max(0.01)
                    .log2();
                let match_factor = self.match_width_or_height.clamp(0.0, 1.0);
                2.0_f32.powf(log_w + (log_h - log_w) * match_factor)
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AnchorPreset {
    TopLeft,
    TopCenter,
    TopRight,
    MiddleLeft,
    MiddleCenter,
    MiddleRight,
    BottomLeft,
    BottomCenter,
    BottomRight,
    StretchTop,
    StretchMiddle,
    StretchBottom,
    StretchLeft,
    StretchCenter,
    StretchRight,
    StretchAll,
}

impl AnchorPreset {
    pub fn anchors(self) -> (Vec2, Vec2, Vec2) {
        match self {
            Self::TopLeft => (
                Vec2::new(0.0, 0.0),
                Vec2::new(0.0, 0.0),
                Vec2::new(0.0, 0.0),
            ),
            Self::TopCenter => (
                Vec2::new(0.5, 0.0),
                Vec2::new(0.5, 0.0),
                Vec2::new(0.5, 0.0),
            ),
            Self::TopRight => (
                Vec2::new(1.0, 0.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(1.0, 0.0),
            ),
            Self::MiddleLeft => (
                Vec2::new(0.0, 0.5),
                Vec2::new(0.0, 0.5),
                Vec2::new(0.0, 0.5),
            ),
            Self::MiddleCenter => (Vec2::splat(0.5), Vec2::splat(0.5), Vec2::splat(0.5)),
            Self::MiddleRight => (
                Vec2::new(1.0, 0.5),
                Vec2::new(1.0, 0.5),
                Vec2::new(1.0, 0.5),
            ),
            Self::BottomLeft => (
                Vec2::new(0.0, 1.0),
                Vec2::new(0.0, 1.0),
                Vec2::new(0.0, 1.0),
            ),
            Self::BottomCenter => (
                Vec2::new(0.5, 1.0),
                Vec2::new(0.5, 1.0),
                Vec2::new(0.5, 1.0),
            ),
            Self::BottomRight => (
                Vec2::new(1.0, 1.0),
                Vec2::new(1.0, 1.0),
                Vec2::new(1.0, 1.0),
            ),
            Self::StretchTop => (
                Vec2::new(0.0, 0.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(0.5, 0.0),
            ),
            Self::StretchMiddle => (
                Vec2::new(0.0, 0.5),
                Vec2::new(1.0, 0.5),
                Vec2::new(0.5, 0.5),
            ),
            Self::StretchBottom => (
                Vec2::new(0.0, 1.0),
                Vec2::new(1.0, 1.0),
                Vec2::new(0.5, 1.0),
            ),
            Self::StretchLeft => (
                Vec2::new(0.0, 0.0),
                Vec2::new(0.0, 1.0),
                Vec2::new(0.0, 0.5),
            ),
            Self::StretchCenter => (
                Vec2::new(0.5, 0.0),
                Vec2::new(0.5, 1.0),
                Vec2::new(0.5, 0.5),
            ),
            Self::StretchRight => (
                Vec2::new(1.0, 0.0),
                Vec2::new(1.0, 1.0),
                Vec2::new(1.0, 0.5),
            ),
            Self::StretchAll => (
                Vec2::new(0.0, 0.0),
                Vec2::new(1.0, 1.0),
                Vec2::new(0.5, 0.5),
            ),
        }
    }

    pub fn is_stretch(self) -> bool {
        matches!(
            self,
            Self::StretchTop
                | Self::StretchMiddle
                | Self::StretchBottom
                | Self::StretchLeft
                | Self::StretchCenter
                | Self::StretchRight
                | Self::StretchAll
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RectTransform {
    pub anchor_min: Vec2,
    pub anchor_max: Vec2,
    pub pivot: Vec2,
    pub anchored_position: Vec2,
    pub size_delta: Vec2,
    pub rotation_deg: f32,
    pub scale: Vec2,
    pub visible: bool,
}

impl Default for RectTransform {
    fn default() -> Self {
        Self {
            anchor_min: Vec2::splat(0.5),
            anchor_max: Vec2::splat(0.5),
            pivot: Vec2::splat(0.5),
            anchored_position: Vec2::ZERO,
            size_delta: Vec2::new(160.0, 40.0),
            rotation_deg: 0.0,
            scale: Vec2::ONE,
            visible: true,
        }
    }
}

impl RectTransform {
    pub fn apply_preset(&mut self, preset: AnchorPreset, reset_position: bool) {
        let (anchor_min, anchor_max, pivot) = preset.anchors();
        self.anchor_min = anchor_min;
        self.anchor_max = anchor_max;
        self.pivot = pivot;
        if reset_position {
            self.anchored_position = Vec2::ZERO;
        }
        if preset.is_stretch() {
            self.size_delta = Vec2::ZERO;
        }
    }

    pub fn resolve_rect(&self, parent_rect: UiRect) -> UiRect {
        let anchor_left = parent_rect.x + parent_rect.width * self.anchor_min.x;
        let anchor_right = parent_rect.x + parent_rect.width * self.anchor_max.x;
        let anchor_top = parent_rect.y + parent_rect.height * self.anchor_min.y;
        let anchor_bottom = parent_rect.y + parent_rect.height * self.anchor_max.y;
        let width = (anchor_right - anchor_left) + self.size_delta.x;
        let height = (anchor_bottom - anchor_top) + self.size_delta.y;
        let ref_x = anchor_left + (anchor_right - anchor_left) * self.pivot.x;
        let ref_y = anchor_top + (anchor_bottom - anchor_top) * self.pivot.y;
        UiRect::new(
            ref_x + self.anchored_position.x - width * self.pivot.x,
            ref_y + self.anchored_position.y - height * self.pivot.y,
            width,
            height,
        )
    }

    /// Resize while pinning the opposite edge/corner.
    ///
    /// Deltas are in top-left UI coordinates: `+X` right, `+Y` down. This uses
    /// the standard Unity rect-tool rule so dragging the right edge leaves the
    /// left edge fixed for every pivot, and dragging the top-left corner pins
    /// the bottom-right corner.
    pub fn resize_from_edges(
        &mut self,
        delta_left: f32,
        delta_right: f32,
        delta_top: f32,
        delta_bottom: f32,
    ) {
        let mut dw = delta_right - delta_left;
        let mut dh = delta_bottom - delta_top;
        if self.size_delta.x + dw < 4.0 {
            dw = 4.0 - self.size_delta.x;
        }
        if self.size_delta.y + dh < 4.0 {
            dh = 4.0 - self.size_delta.y;
        }
        self.size_delta.x += dw;
        self.size_delta.y += dh;
        self.anchored_position.x += delta_left * (1.0 - self.pivot.x) + delta_right * self.pivot.x;
        self.anchored_position.y += delta_top * (1.0 - self.pivot.y) + delta_bottom * self.pivot.y;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiPadding {
    pub left: f32,
    pub right: f32,
    pub top: f32,
    pub bottom: f32,
}

impl Default for UiPadding {
    fn default() -> Self {
        Self {
            left: 8.0,
            right: 8.0,
            top: 8.0,
            bottom: 8.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum TextAlignment {
    UpperLeft,
    UpperCenter,
    UpperRight,
    MiddleLeft,
    #[default]
    MiddleCenter,
    MiddleRight,
    LowerLeft,
    LowerCenter,
    LowerRight,
}

impl TextAlignment {
    pub fn horizontal(self) -> u8 {
        match self {
            Self::UpperLeft | Self::MiddleLeft | Self::LowerLeft => 0,
            Self::UpperCenter | Self::MiddleCenter | Self::LowerCenter => 1,
            Self::UpperRight | Self::MiddleRight | Self::LowerRight => 2,
        }
    }

    pub fn vertical(self) -> u8 {
        match self {
            Self::UpperLeft | Self::UpperCenter | Self::UpperRight => 0,
            Self::MiddleLeft | Self::MiddleCenter | Self::MiddleRight => 1,
            Self::LowerLeft | Self::LowerCenter | Self::LowerRight => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GridAxis {
    Horizontal,
    Vertical,
}

impl Default for GridAxis {
    fn default() -> Self {
        Self::Horizontal
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GridConstraint {
    Flexible,
    FixedColumnCount(u32),
    FixedRowCount(u32),
}

impl Default for GridConstraint {
    fn default() -> Self {
        Self::Flexible
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LayoutGroupKind {
    Horizontal {
        spacing: f32,
        child_control_width: bool,
        child_control_height: bool,
        child_force_expand_width: bool,
        child_force_expand_height: bool,
    },
    Vertical {
        spacing: f32,
        child_control_width: bool,
        child_control_height: bool,
        child_force_expand_width: bool,
        child_force_expand_height: bool,
    },
    Grid {
        cell_size: Vec2,
        spacing: Vec2,
        constraint: GridConstraint,
        start_axis: GridAxis,
    },
}

impl Default for LayoutGroupKind {
    fn default() -> Self {
        Self::Horizontal {
            spacing: 8.0,
            child_control_width: true,
            child_control_height: true,
            child_force_expand_width: false,
            child_force_expand_height: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiLayoutGroup {
    pub kind: LayoutGroupKind,
    pub padding: UiPadding,
    pub child_alignment: TextAlignment,
    pub enabled: bool,
}

impl Default for UiLayoutGroup {
    fn default() -> Self {
        Self {
            kind: LayoutGroupKind::default(),
            padding: UiPadding::default(),
            child_alignment: TextAlignment::UpperLeft,
            enabled: true,
        }
    }
}

impl UiLayoutGroup {
    pub fn horizontal() -> Self {
        Self::default()
    }

    pub fn vertical() -> Self {
        Self {
            kind: LayoutGroupKind::Vertical {
                spacing: 8.0,
                child_control_width: true,
                child_control_height: true,
                child_force_expand_width: false,
                child_force_expand_height: false,
            },
            ..Self::default()
        }
    }

    pub fn grid() -> Self {
        Self {
            kind: LayoutGroupKind::Grid {
                cell_size: Vec2::new(120.0, 80.0),
                spacing: Vec2::splat(8.0),
                constraint: GridConstraint::Flexible,
                start_axis: GridAxis::Horizontal,
            },
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiLayoutElement {
    pub ignore_layout: bool,
    pub min_width: f32,
    pub min_height: f32,
    pub preferred_width: f32,
    pub preferred_height: f32,
    pub flexible_width: f32,
    pub flexible_height: f32,
}

impl Default for UiLayoutElement {
    fn default() -> Self {
        Self {
            ignore_layout: false,
            min_width: 0.0,
            min_height: 0.0,
            preferred_width: -1.0,
            preferred_height: -1.0,
            flexible_width: 0.0,
            flexible_height: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum UiFillMethod {
    Horizontal,
    Vertical,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum UiImageType {
    Simple,
    Sliced {
        border: f32,
    },
    Tiled {
        tiles_per_100px: f32,
    },
    Filled {
        fill_method: UiFillMethod,
        fill_amount: f32,
    },
}

impl Default for UiImageType {
    fn default() -> Self {
        Self::Simple
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiImage {
    pub texture_path: Option<String>,
    pub color: [f32; 4],
    pub image_type: UiImageType,
    pub preserve_aspect: bool,
    pub raycast_target: bool,
    pub border_color: [f32; 4],
    pub border_thickness: f32,
}

impl Default for UiImage {
    fn default() -> Self {
        Self {
            texture_path: None,
            color: [1.0, 1.0, 1.0, 1.0],
            image_type: UiImageType::Simple,
            preserve_aspect: false,
            raycast_target: true,
            border_color: [0.0; 4],
            border_thickness: 0.0,
        }
    }
}

/// Semantic alias for a panel visual. A Panel is simply a [`UiImage`] using
/// [`UiImage::panel`] defaults.
pub type UiPanel = UiImage;

impl UiImage {
    pub fn panel() -> Self {
        Self {
            color: [0.12, 0.15, 0.20, 0.85],
            border_color: [0.30, 0.36, 0.46, 0.9],
            border_thickness: 1.5,
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiText {
    pub text: String,
    pub font_size: f32,
    pub color: [f32; 4],
    pub alignment: TextAlignment,
    pub bold: bool,
    pub wrap: bool,
    pub drop_shadow: bool,
    pub raycast_target: bool,
}

impl Default for UiText {
    fn default() -> Self {
        Self {
            text: "New Text".to_owned(),
            font_size: 20.0,
            color: [0.95, 0.96, 0.98, 1.0],
            alignment: TextAlignment::MiddleCenter,
            bold: false,
            wrap: true,
            drop_shadow: true,
            raycast_target: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiColorTransitions {
    pub normal_color: [f32; 4],
    pub highlighted_color: [f32; 4],
    pub pressed_color: [f32; 4],
    pub disabled_color: [f32; 4],
}

impl Default for UiColorTransitions {
    fn default() -> Self {
        Self {
            normal_color: [0.22, 0.28, 0.38, 1.0],
            highlighted_color: [0.30, 0.38, 0.52, 1.0],
            pressed_color: [0.16, 0.52, 0.85, 1.0],
            disabled_color: [0.20, 0.20, 0.22, 0.5],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiButton {
    pub interactable: bool,
    pub colors: UiColorTransitions,
    pub on_click_action: String,
}

impl Default for UiButton {
    fn default() -> Self {
        Self {
            interactable: true,
            colors: UiColorTransitions::default(),
            on_click_action: String::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SliderDirection {
    #[default]
    LeftToRight,
    RightToLeft,
    BottomToTop,
    TopToBottom,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiSlider {
    pub interactable: bool,
    pub min_value: f32,
    pub max_value: f32,
    pub value: f32,
    pub whole_numbers: bool,
    pub direction: SliderDirection,
    pub background_color: [f32; 4],
    pub fill_color: [f32; 4],
    pub handle_color: [f32; 4],
}

impl Default for UiSlider {
    fn default() -> Self {
        Self {
            interactable: true,
            min_value: 0.0,
            max_value: 1.0,
            value: 0.5,
            whole_numbers: false,
            direction: SliderDirection::LeftToRight,
            background_color: [0.14, 0.16, 0.20, 0.95],
            fill_color: [0.20, 0.62, 0.95, 1.0],
            handle_color: [0.95, 0.97, 1.0, 1.0],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiToggle {
    pub interactable: bool,
    pub is_on: bool,
    pub label: String,
    pub box_color: [f32; 4],
    pub checkmark_color: [f32; 4],
    pub text_color: [f32; 4],
    pub font_size: f32,
}

impl Default for UiToggle {
    fn default() -> Self {
        Self {
            interactable: true,
            is_on: true,
            label: "Toggle Option".to_owned(),
            box_color: [0.16, 0.19, 0.25, 1.0],
            checkmark_color: [0.22, 0.85, 0.45, 1.0],
            text_color: [0.94, 0.96, 0.98, 1.0],
            font_size: 18.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum UiInteractionState {
    #[default]
    Normal,
    Highlighted,
    Pressed,
    Disabled,
}

impl UiInteractionState {
    pub fn label(self) -> &'static str {
        match self {
            Self::Normal => "Normal",
            Self::Highlighted => "Highlighted",
            Self::Pressed => "Pressed",
            Self::Disabled => "Disabled",
        }
    }
}

/// One fully resolved UI element in viewport pixel space.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedUiElement {
    pub entity_id: EntityId,
    pub parent: Option<EntityId>,
    pub name: String,
    pub rect: UiRect,
    /// Rect before the canvas scale is applied to viewport pixels.
    pub virtual_rect: UiRect,
    pub canvas_id: EntityId,
    pub canvas_order: i32,
    pub depth: u32,
    pub is_canvas: bool,
    pub visible: bool,
    pub rotation_deg: f32,
    pub scale: Vec2,
    pub image: Option<UiImage>,
    pub text: Option<UiText>,
    pub button: Option<UiButton>,
    pub slider: Option<UiSlider>,
    pub toggle: Option<UiToggle>,
    pub interaction: UiInteractionState,
}

impl ResolvedUiElement {
    pub fn is_interactive(&self) -> bool {
        self.visible && (self.button.is_some() || self.slider.is_some() || self.toggle.is_some())
    }

    pub fn contains(&self, point: Vec2) -> bool {
        self.visible && self.rect.contains(point)
    }
}

/// One UI event emitted by the interaction state machine.
#[derive(Debug, Clone, PartialEq)]
pub enum UiEvent {
    ButtonClicked {
        entity_id: EntityId,
        name: String,
        action: String,
    },
    SliderChanged {
        entity_id: EntityId,
        name: String,
        value: f32,
    },
    ToggleChanged {
        entity_id: EntityId,
        name: String,
        is_on: bool,
    },
}

#[derive(Debug, Clone)]
struct LayoutChild {
    id: EntityId,
    rect: RectTransform,
    element: UiLayoutElement,
}

impl Scene {
    /// World transform that maps canvas UI coordinates `(ux, uy, 0)` into the
    /// scene.
    ///
    /// Screen-space canvases in the Scene View are giant 1 UI pixel = 1 world
    /// unit boards. World-space canvases use their entity transform and are
    /// centered on the canvas rect.
    pub fn canvas_world_matrix(&self, canvas_entity_id: EntityId) -> Mat4 {
        let Some(canvas) = self.component::<UiCanvas>(canvas_entity_id) else {
            return Mat4::IDENTITY;
        };
        let width = canvas.reference_resolution.x.max(1.0);
        let height = canvas.reference_resolution.y.max(1.0);
        match canvas.render_mode {
            CanvasRenderMode::WorldSpace => {
                let world = self
                    .find_by_id(canvas_entity_id)
                    .and_then(|entity| {
                        self.world()
                            .get::<&WorldTransform>(entity)
                            .ok()
                            .map(|world| world.0)
                            .or_else(|| {
                                self.world()
                                    .get::<&Transform>(entity)
                                    .ok()
                                    .map(|transform| transform.local_matrix())
                            })
                    })
                    .unwrap_or(Mat4::IDENTITY);
                world
                    * Mat4::from_cols(
                        Vec4::new(1.0, 0.0, 0.0, 0.0),
                        Vec4::new(0.0, -1.0, 0.0, 0.0),
                        Vec4::new(0.0, 0.0, 1.0, 0.0),
                        Vec4::new(-width * 0.5, height * 0.5, 0.0, 1.0),
                    )
            }
            CanvasRenderMode::ScreenSpaceOverlay | CanvasRenderMode::ScreenSpaceCamera => {
                Mat4::from_cols(
                    Vec4::new(1.0, 0.0, 0.0, 0.0),
                    Vec4::new(0.0, -1.0, 0.0, 0.0),
                    Vec4::new(0.0, 0.0, 1.0, 0.0),
                    Vec4::new(0.0, height, 0.0, 1.0),
                )
            }
        }
    }

    pub fn ui_canvas_of(&self, entity: EntityId) -> Option<EntityId> {
        let mut current = Some(entity);
        while let Some(id) = current {
            if self.find_by_id(id).is_some() && self.component::<UiCanvas>(id).is_some() {
                return Some(id);
            }
            current = self.parent_of(id);
        }
        None
    }

    /// Intersect a world ray with one canvas plane and return local UI pixels.
    pub fn canvas_ui_point(&self, canvas_entity_id: EntityId, ray: Ray) -> Option<Vec2> {
        self.component::<UiCanvas>(canvas_entity_id)?;
        let matrix = self.canvas_world_matrix(canvas_entity_id);
        let inverse = matrix.inverse();
        let origin = inverse.transform_point3(ray.origin);
        let direction = inverse.transform_vector3(ray.direction);
        if direction.z.abs() < 1.0e-8 {
            return None;
        }
        let t = -origin.z / direction.z;
        if t < 0.0 {
            return None;
        }
        let local = origin + direction * t;
        // The inverse of `canvas_world_matrix` already returns UI pixels for
        // both screen-space and world-space canvases.
        Some(Vec2::new(local.x, local.y))
    }

    /// Pick the topmost UI element under a 3D ray in the Scene View or a
    /// world-space canvas. Returns `(entity_id, local_ui_position)`.
    pub fn raycast_canvas_ui(
        &self,
        ray: Ray,
        edit_mode_scene_view: bool,
    ) -> Option<(EntityId, Vec2)> {
        let mut canvases: Vec<(EntityId, UiCanvas)> = self
            .world()
            .query::<(&EntityId, &UiCanvas)>()
            .iter()
            .filter(|(id, canvas)| canvas.enabled && self.is_entity_active(**id))
            .map(|(id, canvas)| (*id, (*canvas).clone()))
            .collect();
        canvases.sort_by_key(|(id, canvas)| (canvas.sorting_order, *id));

        let mut best: Option<(f32, i32, usize, EntityId, Vec2)> = None;
        for (canvas_id, canvas) in canvases {
            if !edit_mode_scene_view && canvas.render_mode != CanvasRenderMode::WorldSpace {
                continue;
            }
            let matrix = self.canvas_world_matrix(canvas_id);
            let inverse = matrix.inverse();
            let local_origin = inverse.transform_point3(ray.origin);
            let local_direction = inverse.transform_vector3(ray.direction);
            if local_direction.z.abs() < 1.0e-8 {
                continue;
            }
            let t = -local_origin.z / local_direction.z;
            if t < 0.0 {
                continue;
            }
            let local = local_origin + local_direction * t;
            let width = canvas.reference_resolution.x.max(1.0);
            let height = canvas.reference_resolution.y.max(1.0);
            let (ux, uy) = (local.x, local.y);
            if !(0.0..=width).contains(&ux) || !(0.0..=height).contains(&uy) {
                continue;
            }
            let elements = self.resolve_ui_layout(canvas.reference_resolution);
            for (order, element) in elements.iter().enumerate() {
                if element.is_canvas
                    || element.canvas_id != canvas_id
                    || !element.visible
                    || !element.virtual_rect.contains(Vec2::new(ux, uy))
                {
                    continue;
                }
                let candidate = (
                    t,
                    canvas.sorting_order,
                    order,
                    element.entity_id,
                    Vec2::new(ux, uy),
                );
                let replace = best
                    .map(|current| {
                        candidate.0 < current.0 - 1.0e-5
                            || ((candidate.0 - current.0).abs() <= 1.0e-5
                                && (candidate.1, candidate.2) > (current.1, current.2))
                    })
                    .unwrap_or(true);
                if replace {
                    best = Some(candidate);
                }
            }
        }
        best.map(|(_, _, _, id, ui)| (id, ui))
    }

    /// Resolve every active canvas into a flat, painter-ordered list of
    /// viewport-pixel UI elements.
    pub fn resolve_ui_layout(&self, viewport_size: Vec2) -> Vec<ResolvedUiElement> {
        let viewport_size = Vec2::new(viewport_size.x.max(1.0), viewport_size.y.max(1.0));
        let mut canvases: Vec<(EntityId, UiCanvas)> = self
            .world()
            .query::<(&EntityId, &UiCanvas)>()
            .iter()
            .filter(|(id, canvas)| canvas.enabled && self.is_entity_active(**id))
            .map(|(id, canvas)| (*id, (*canvas).clone()))
            .collect();
        canvases.sort_by_key(|(id, canvas)| (canvas.sorting_order, *id));

        let mut resolved = Vec::new();
        for (canvas_id, canvas) in canvases {
            let scale = canvas.compute_scale_factor(viewport_size).max(0.01);
            let virtual_size = viewport_size / scale;
            let canvas_rect = UiRect::new(0.0, 0.0, virtual_size.x, virtual_size.y);
            let canvas_name = self
                .name_of(canvas_id)
                .unwrap_or_else(|| "Canvas".to_owned());
            resolved.push(ResolvedUiElement {
                entity_id: canvas_id,
                parent: None,
                name: canvas_name,
                rect: UiRect::new(0.0, 0.0, viewport_size.x, viewport_size.y),
                virtual_rect: canvas_rect,
                canvas_id,
                canvas_order: canvas.sorting_order,
                depth: 0,
                is_canvas: true,
                visible: true,
                rotation_deg: 0.0,
                scale: Vec2::ONE,
                image: None,
                text: None,
                button: None,
                slider: None,
                toggle: None,
                interaction: UiInteractionState::Normal,
            });
            self.resolve_ui_children(
                canvas_id,
                canvas_rect,
                canvas_id,
                canvas.sorting_order,
                scale,
                1,
                &mut resolved,
            );
        }
        resolved.retain(|element| self.is_entity_active(element.entity_id));
        resolved
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_ui_children(
        &self,
        parent_id: EntityId,
        parent_rect: UiRect,
        canvas_id: EntityId,
        canvas_order: i32,
        scale: f32,
        depth: u32,
        resolved: &mut Vec<ResolvedUiElement>,
    ) {
        let children = self.children_of(parent_id);
        if children.is_empty() {
            return;
        }
        let layout_group = self
            .component::<UiLayoutGroup>(parent_id)
            .filter(|group| group.enabled);
        let rects = if let Some(group) = layout_group.as_ref() {
            self.layout_children(parent_rect, &children, group)
        } else {
            children
                .iter()
                .filter_map(|id| {
                    self.component::<RectTransform>(*id)
                        .map(|rect| (*id, rect.resolve_rect(parent_rect)))
                })
                .collect()
        };

        for child in children {
            let Some(rect_transform) = self.component::<RectTransform>(child) else {
                continue;
            };
            let child_rect = rects
                .get(&child)
                .copied()
                .unwrap_or_else(|| rect_transform.resolve_rect(parent_rect));
            if !rect_transform.visible {
                continue;
            }
            let interaction = self
                .component::<UiInteractionState>(child)
                .unwrap_or_default();
            let image = self.component::<UiImage>(child);
            let text = self.component::<UiText>(child);
            let button = self.component::<UiButton>(child);
            let slider = self.component::<UiSlider>(child);
            let toggle = self.component::<UiToggle>(child);
            resolved.push(ResolvedUiElement {
                entity_id: child,
                parent: Some(parent_id),
                name: self
                    .name_of(child)
                    .unwrap_or_else(|| format!("Entity {child}")),
                rect: UiRect::new(
                    child_rect.x * scale,
                    child_rect.y * scale,
                    child_rect.width * scale,
                    child_rect.height * scale,
                ),
                virtual_rect: child_rect,
                canvas_id,
                canvas_order,
                depth,
                is_canvas: false,
                visible: true,
                rotation_deg: rect_transform.rotation_deg,
                scale: rect_transform.scale,
                image,
                text,
                button,
                slider,
                toggle,
                interaction,
            });
            self.resolve_ui_children(
                child,
                child_rect,
                canvas_id,
                canvas_order,
                scale,
                depth + 1,
                resolved,
            );
        }
    }

    fn layout_children(
        &self,
        parent_rect: UiRect,
        children: &[EntityId],
        group: &UiLayoutGroup,
    ) -> std::collections::HashMap<EntityId, UiRect> {
        let mut entries = Vec::new();
        for id in children {
            let Some(rect) = self.component::<RectTransform>(*id) else {
                continue;
            };
            let element = self.component::<UiLayoutElement>(*id).unwrap_or_default();
            entries.push(LayoutChild {
                id: *id,
                rect,
                element,
            });
        }
        let content = parent_rect.inset(group.padding);
        let mut out = std::collections::HashMap::new();
        match &group.kind {
            LayoutGroupKind::Horizontal {
                spacing,
                child_control_width,
                child_control_height,
                child_force_expand_width,
                child_force_expand_height,
            } => {
                let active: Vec<&LayoutChild> = entries
                    .iter()
                    .filter(|child| !child.element.ignore_layout)
                    .collect();
                if active.is_empty() {
                    return out;
                }
                let count = active.len();
                let total_spacing = spacing.max(0.0) * count.saturating_sub(1) as f32;
                let preferred_width = |child: &LayoutChild| {
                    if child.element.preferred_width >= 0.0 {
                        child.element.preferred_width.max(child.element.min_width)
                    } else if *child_control_width {
                        child
                            .rect
                            .size_delta
                            .x
                            .max(0.0)
                            .max(child.element.min_width)
                    } else {
                        child
                            .rect
                            .size_delta
                            .x
                            .max(0.0)
                            .max(child.element.min_width)
                    }
                };
                let mut widths: Vec<f32> =
                    active.iter().map(|child| preferred_width(child)).collect();
                let base_total: f32 = widths.iter().sum::<f32>() + total_spacing;
                let extra = (content.width - base_total).max(0.0);
                let flexible: Vec<f32> = active
                    .iter()
                    .map(|child| {
                        if *child_force_expand_width {
                            child.element.flexible_width.max(1.0)
                        } else {
                            child.element.flexible_width.max(0.0)
                        }
                    })
                    .collect();
                let flex_total: f32 = flexible.iter().sum();
                if extra > 0.0 && flex_total > 0.0 {
                    for (index, width) in widths.iter_mut().enumerate() {
                        *width += extra * flexible[index] / flex_total;
                    }
                } else if *child_force_expand_width {
                    for width in &mut widths {
                        *width += extra / count as f32;
                    }
                }
                let used: f32 = widths.iter().sum::<f32>() + total_spacing;
                let start_x = content.x
                    + match group.child_alignment.horizontal() {
                        0 => 0.0,
                        1 => (content.width - used).max(0.0) * 0.5,
                        _ => (content.width - used).max(0.0),
                    };
                let mut cursor = start_x;
                for (index, child) in active.iter().enumerate() {
                    let width = widths[index];
                    let height = if *child_control_height {
                        let preferred = if child.element.preferred_height >= 0.0 {
                            child.element.preferred_height
                        } else {
                            child.rect.size_delta.y
                        };
                        if *child_force_expand_height {
                            content.height
                        } else {
                            preferred.max(child.element.min_height).min(content.height)
                        }
                    } else {
                        child.rect.size_delta.y.max(child.element.min_height)
                    };
                    let y = content.y
                        + match group.child_alignment.vertical() {
                            0 => 0.0,
                            1 => (content.height - height).max(0.0) * 0.5,
                            _ => (content.height - height).max(0.0),
                        };
                    out.insert(child.id, UiRect::new(cursor, y, width, height));
                    cursor += width + spacing.max(0.0);
                }
            }
            LayoutGroupKind::Vertical {
                spacing,
                child_control_width,
                child_control_height,
                child_force_expand_width,
                child_force_expand_height,
            } => {
                let active: Vec<&LayoutChild> = entries
                    .iter()
                    .filter(|child| !child.element.ignore_layout)
                    .collect();
                if active.is_empty() {
                    return out;
                }
                let count = active.len();
                let total_spacing = spacing.max(0.0) * count.saturating_sub(1) as f32;
                let preferred_height = |child: &LayoutChild| {
                    if child.element.preferred_height >= 0.0 {
                        child.element.preferred_height.max(child.element.min_height)
                    } else if *child_control_height {
                        child
                            .rect
                            .size_delta
                            .y
                            .max(0.0)
                            .max(child.element.min_height)
                    } else {
                        child
                            .rect
                            .size_delta
                            .y
                            .max(0.0)
                            .max(child.element.min_height)
                    }
                };
                let mut heights: Vec<f32> =
                    active.iter().map(|child| preferred_height(child)).collect();
                let base_total: f32 = heights.iter().sum::<f32>() + total_spacing;
                let extra = (content.height - base_total).max(0.0);
                let flexible: Vec<f32> = active
                    .iter()
                    .map(|child| {
                        if *child_force_expand_height {
                            child.element.flexible_height.max(1.0)
                        } else {
                            child.element.flexible_height.max(0.0)
                        }
                    })
                    .collect();
                let flex_total: f32 = flexible.iter().sum();
                if extra > 0.0 && flex_total > 0.0 {
                    for (index, height) in heights.iter_mut().enumerate() {
                        *height += extra * flexible[index] / flex_total;
                    }
                } else if *child_force_expand_height {
                    for height in &mut heights {
                        *height += extra / count as f32;
                    }
                }
                let used: f32 = heights.iter().sum::<f32>() + total_spacing;
                let start_y = content.y
                    + match group.child_alignment.vertical() {
                        0 => 0.0,
                        1 => (content.height - used).max(0.0) * 0.5,
                        _ => (content.height - used).max(0.0),
                    };
                let mut cursor = start_y;
                for (index, child) in active.iter().enumerate() {
                    let height = heights[index];
                    let width = if *child_control_width {
                        let preferred = if child.element.preferred_width >= 0.0 {
                            child.element.preferred_width
                        } else {
                            child.rect.size_delta.x
                        };
                        if *child_force_expand_width {
                            content.width
                        } else {
                            preferred.max(child.element.min_width).min(content.width)
                        }
                    } else {
                        child.rect.size_delta.x.max(child.element.min_width)
                    };
                    let x = content.x
                        + match group.child_alignment.horizontal() {
                            0 => 0.0,
                            1 => (content.width - width).max(0.0) * 0.5,
                            _ => (content.width - width).max(0.0),
                        };
                    out.insert(child.id, UiRect::new(x, cursor, width, height));
                    cursor += height + spacing.max(0.0);
                }
            }
            LayoutGroupKind::Grid {
                cell_size,
                spacing,
                constraint,
                start_axis,
            } => {
                let active: Vec<&LayoutChild> = entries
                    .iter()
                    .filter(|child| !child.element.ignore_layout)
                    .collect();
                if active.is_empty() {
                    return out;
                }
                let cell_width = cell_size.x.max(1.0);
                let cell_height = cell_size.y.max(1.0);
                let spacing_x = spacing.x.max(0.0);
                let spacing_y = spacing.y.max(0.0);
                let (columns, rows) = match constraint {
                    GridConstraint::FixedColumnCount(columns) => {
                        let columns = (*columns).max(1) as usize;
                        (columns, active.len().div_ceil(columns))
                    }
                    GridConstraint::FixedRowCount(rows) => {
                        let rows = (*rows).max(1) as usize;
                        (active.len().div_ceil(rows), rows)
                    }
                    GridConstraint::Flexible => {
                        let columns = (((content.width + spacing_x) / (cell_width + spacing_x))
                            .floor() as usize)
                            .max(1);
                        (columns, active.len().div_ceil(columns))
                    }
                };
                let grid_width =
                    columns as f32 * cell_width + columns.saturating_sub(1) as f32 * spacing_x;
                let grid_height =
                    rows as f32 * cell_height + rows.saturating_sub(1) as f32 * spacing_y;
                let start_x = content.x
                    + match group.child_alignment.horizontal() {
                        0 => 0.0,
                        1 => (content.width - grid_width).max(0.0) * 0.5,
                        _ => (content.width - grid_width).max(0.0),
                    };
                let start_y = content.y
                    + match group.child_alignment.vertical() {
                        0 => 0.0,
                        1 => (content.height - grid_height).max(0.0) * 0.5,
                        _ => (content.height - grid_height).max(0.0),
                    };
                for (index, child) in active.iter().enumerate() {
                    let (column, row) = match start_axis {
                        GridAxis::Horizontal => (index % columns, index / columns),
                        GridAxis::Vertical => (index / rows.max(1), index % rows.max(1)),
                    };
                    out.insert(
                        child.id,
                        UiRect::new(
                            start_x + column as f32 * (cell_width + spacing_x),
                            start_y + row as f32 * (cell_height + spacing_y),
                            cell_width,
                            cell_height,
                        ),
                    );
                }
            }
        }
        out
    }

    fn component<T: hecs::Component + Clone>(&self, id: EntityId) -> Option<T> {
        let entity = self.find_by_id(id)?;
        self.world()
            .get::<&T>(entity)
            .ok()
            .map(|value| (*value).clone())
    }

    /// Hit-test interactive UI and update hover/pressed state. Mouse position
    /// is in viewport pixel coordinates with the top-left origin.
    pub fn step_ui_interaction(
        &mut self,
        viewport_size: Vec2,
        mouse_pos_in_viewport: Option<Vec2>,
        mouse_down: bool,
        mouse_just_pressed: bool,
        mouse_just_released: bool,
    ) -> Vec<UiEvent> {
        let elements = self.resolve_ui_layout(viewport_size);
        let hovered = mouse_pos_in_viewport.and_then(|mouse| {
            elements
                .iter()
                .rev()
                .find(|element| element.is_interactive() && element.contains(mouse))
                .map(|element| element.entity_id)
        });

        if mouse_just_pressed {
            self.ui_pressed_entity = hovered;
        }

        let mut events = Vec::new();
        let pressed = self.ui_pressed_entity;
        for element in &elements {
            if !element.is_interactive() {
                continue;
            }
            let entity = element.entity_id;
            let is_hovered = hovered == Some(entity);
            let is_pressed = pressed == Some(entity) && mouse_down;
            let interactable = match (&element.button, &element.slider, &element.toggle) {
                (Some(button), _, _) => button.interactable,
                (_, Some(slider), _) => slider.interactable,
                (_, _, Some(toggle)) => toggle.interactable,
                _ => false,
            };
            let state = if !interactable {
                UiInteractionState::Disabled
            } else if is_pressed {
                UiInteractionState::Pressed
            } else if is_hovered {
                UiInteractionState::Highlighted
            } else {
                UiInteractionState::Normal
            };
            self.insert_component(entity, state);

            if let Some(slider) = element.slider.as_ref() {
                if slider.interactable
                    && ((mouse_just_pressed && is_hovered) || (is_pressed && mouse_down))
                {
                    if let Some(mouse) = mouse_pos_in_viewport {
                        let value = self.slider_value_at(element, slider, mouse);
                        if let Some(mut slider) = self.component::<UiSlider>(entity) {
                            slider.value = value;
                            self.insert_component(entity, slider);
                            events.push(UiEvent::SliderChanged {
                                entity_id: entity,
                                name: element.name.clone(),
                                value,
                            });
                        }
                    }
                }
            }

            if let (Some(button), Some(mouse), true) = (
                element.button.as_ref(),
                mouse_pos_in_viewport,
                mouse_just_released,
            ) {
                if button.interactable && pressed == Some(entity) && is_hovered {
                    events.push(UiEvent::ButtonClicked {
                        entity_id: entity,
                        name: element.name.clone(),
                        action: button.on_click_action.clone(),
                    });
                }
                let _ = mouse;
            }

            if let (Some(toggle), true) = (element.toggle.as_ref(), mouse_just_released) {
                if toggle.interactable && pressed == Some(entity) && is_hovered {
                    if let Some(mut toggle) = self.component::<UiToggle>(entity) {
                        toggle.is_on = !toggle.is_on;
                        let is_on = toggle.is_on;
                        self.insert_component(entity, toggle);
                        events.push(UiEvent::ToggleChanged {
                            entity_id: entity,
                            name: element.name.clone(),
                            is_on,
                        });
                    }
                }
            }
        }

        if mouse_just_released || !mouse_down {
            self.ui_pressed_entity = None;
        }
        events
    }

    fn slider_value_at(&self, element: &ResolvedUiElement, slider: &UiSlider, mouse: Vec2) -> f32 {
        let rect = element.rect;
        let ratio = match slider.direction {
            SliderDirection::LeftToRight => {
                ((mouse.x - rect.x) / rect.width.max(1.0)).clamp(0.0, 1.0)
            }
            SliderDirection::RightToLeft => {
                1.0 - ((mouse.x - rect.x) / rect.width.max(1.0)).clamp(0.0, 1.0)
            }
            SliderDirection::BottomToTop => {
                1.0 - ((mouse.y - rect.y) / rect.height.max(1.0)).clamp(0.0, 1.0)
            }
            SliderDirection::TopToBottom => {
                ((mouse.y - rect.y) / rect.height.max(1.0)).clamp(0.0, 1.0)
            }
        };
        let min = slider.min_value.min(slider.max_value);
        let max = slider.min_value.max(slider.max_value);
        let value = min + ratio * (max - min);
        if slider.whole_numbers {
            value.round()
        } else {
            value
        }
    }

    /// Front-to-back hit test used by editor selection.
    pub fn hit_test_ui(&self, viewport_size: Vec2, point: Vec2) -> Option<ResolvedUiElement> {
        self.resolve_ui_layout(viewport_size)
            .into_iter()
            .rev()
            .find(|element| !element.is_canvas && element.contains(point))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Scene, Transform};
    use glam::Vec3;

    fn canvas_scene() -> (Scene, EntityId) {
        let mut scene = Scene::empty();
        let canvas = scene.create_entity("Canvas", Transform::default());
        scene.insert_component(
            canvas,
            UiCanvas {
                scale_mode: CanvasScaleMode::ConstantPixelSize,
                scale_factor: 1.0,
                ..UiCanvas::default()
            },
        );
        (scene, canvas)
    }

    fn ui_child(scene: &mut Scene, parent: EntityId, name: &str, rect: RectTransform) -> EntityId {
        let id = scene.create_entity(name, Transform::default());
        scene.insert_component(id, rect);
        assert!(scene.set_parent(id, Some(parent)));
        id
    }

    fn by_id(elements: &[ResolvedUiElement], id: EntityId) -> &ResolvedUiElement {
        elements
            .iter()
            .find(|element| element.entity_id == id)
            .expect("resolved element")
    }

    #[test]
    fn anchor_presets_resolve_exact_rects() {
        let mut rect = RectTransform::default();
        rect.apply_preset(AnchorPreset::TopLeft, true);
        let top_left = rect.resolve_rect(UiRect::new(0.0, 0.0, 1280.0, 720.0));
        assert_eq!(top_left, UiRect::new(0.0, 0.0, 160.0, 40.0));

        rect.apply_preset(AnchorPreset::MiddleCenter, true);
        let middle = rect.resolve_rect(UiRect::new(0.0, 0.0, 1920.0, 1080.0));
        assert_eq!(middle, UiRect::new(880.0, 520.0, 160.0, 40.0));

        rect.apply_preset(AnchorPreset::BottomRight, true);
        let bottom_right = rect.resolve_rect(UiRect::new(0.0, 0.0, 1280.0, 720.0));
        assert_eq!(bottom_right, UiRect::new(1120.0, 680.0, 160.0, 40.0));

        rect.apply_preset(AnchorPreset::StretchAll, true);
        let stretch = rect.resolve_rect(UiRect::new(0.0, 0.0, 1920.0, 1080.0));
        assert_eq!(stretch, UiRect::new(0.0, 0.0, 1920.0, 1080.0));
    }

    #[test]
    fn canvas_scaler_handles_reference_and_constant_modes() {
        let mut canvas = UiCanvas::default();
        assert!((canvas.compute_scale_factor(Vec2::new(1280.0, 720.0)) - 1.0).abs() < 1.0e-5);
        assert!((canvas.compute_scale_factor(Vec2::new(1920.0, 1080.0)) - 1.5).abs() < 1.0e-5);
        canvas.scale_mode = CanvasScaleMode::ConstantPixelSize;
        canvas.scale_factor = 2.0;
        assert!((canvas.compute_scale_factor(Vec2::new(800.0, 600.0)) - 2.0).abs() < 1.0e-5);
    }

    #[test]
    fn horizontal_layout_offsets_children_by_padding_and_spacing() {
        let (mut scene, canvas) = canvas_scene();
        let panel = ui_child(
            &mut scene,
            canvas,
            "Panel",
            RectTransform {
                anchor_min: Vec2::ZERO,
                anchor_max: Vec2::ZERO,
                pivot: Vec2::ZERO,
                anchored_position: Vec2::ZERO,
                size_delta: Vec2::new(400.0, 200.0),
                ..RectTransform::default()
            },
        );
        scene.insert_component(
            panel,
            UiLayoutGroup {
                kind: LayoutGroupKind::Horizontal {
                    spacing: 10.0,
                    child_control_width: true,
                    child_control_height: true,
                    child_force_expand_width: false,
                    child_force_expand_height: false,
                },
                padding: UiPadding {
                    left: 8.0,
                    right: 8.0,
                    top: 8.0,
                    bottom: 8.0,
                },
                child_alignment: TextAlignment::UpperLeft,
                enabled: true,
            },
        );
        let children: Vec<EntityId> = (0..3)
            .map(|index| {
                let id = ui_child(
                    &mut scene,
                    panel,
                    &format!("Child {index}"),
                    RectTransform {
                        size_delta: Vec2::new(100.0, 30.0),
                        ..RectTransform::default()
                    },
                );
                scene.insert_component(
                    id,
                    UiLayoutElement {
                        preferred_width: 100.0,
                        preferred_height: 30.0,
                        ..UiLayoutElement::default()
                    },
                );
                id
            })
            .collect();
        let elements = scene.resolve_ui_layout(Vec2::new(800.0, 600.0));
        let rects: Vec<UiRect> = children
            .iter()
            .map(|id| by_id(&elements, *id).virtual_rect)
            .collect();
        assert_eq!(rects[0], UiRect::new(8.0, 8.0, 100.0, 30.0));
        assert_eq!(rects[1], UiRect::new(118.0, 8.0, 100.0, 30.0));
        assert_eq!(rects[2], UiRect::new(228.0, 8.0, 100.0, 30.0));
    }

    #[test]
    fn vertical_layout_stacks_children_top_to_bottom() {
        let (mut scene, canvas) = canvas_scene();
        let panel = ui_child(
            &mut scene,
            canvas,
            "Panel",
            RectTransform {
                anchor_min: Vec2::ZERO,
                anchor_max: Vec2::ZERO,
                pivot: Vec2::ZERO,
                size_delta: Vec2::new(300.0, 300.0),
                ..RectTransform::default()
            },
        );
        scene.insert_component(
            panel,
            UiLayoutGroup {
                kind: LayoutGroupKind::Vertical {
                    spacing: 6.0,
                    child_control_width: true,
                    child_control_height: true,
                    child_force_expand_width: false,
                    child_force_expand_height: false,
                },
                padding: UiPadding {
                    left: 4.0,
                    right: 4.0,
                    top: 4.0,
                    bottom: 4.0,
                },
                child_alignment: TextAlignment::UpperLeft,
                enabled: true,
            },
        );
        let children: Vec<EntityId> = (0..3)
            .map(|index| {
                let id = ui_child(
                    &mut scene,
                    panel,
                    &format!("Child {index}"),
                    RectTransform {
                        size_delta: Vec2::new(100.0, 40.0),
                        ..RectTransform::default()
                    },
                );
                scene.insert_component(
                    id,
                    UiLayoutElement {
                        preferred_width: 100.0,
                        preferred_height: 40.0,
                        ..UiLayoutElement::default()
                    },
                );
                id
            })
            .collect();
        let elements = scene.resolve_ui_layout(Vec2::new(800.0, 600.0));
        let rects: Vec<UiRect> = children
            .iter()
            .map(|id| by_id(&elements, *id).virtual_rect)
            .collect();
        assert_eq!(rects[0], UiRect::new(4.0, 4.0, 100.0, 40.0));
        assert_eq!(rects[1], UiRect::new(4.0, 50.0, 100.0, 40.0));
        assert_eq!(rects[2], UiRect::new(4.0, 96.0, 100.0, 40.0));
    }

    #[test]
    fn grid_layout_places_children_in_rows_and_columns() {
        let (mut scene, canvas) = canvas_scene();
        let panel = ui_child(
            &mut scene,
            canvas,
            "Panel",
            RectTransform {
                anchor_min: Vec2::ZERO,
                anchor_max: Vec2::ZERO,
                pivot: Vec2::ZERO,
                size_delta: Vec2::new(300.0, 300.0),
                ..RectTransform::default()
            },
        );
        scene.insert_component(
            panel,
            UiLayoutGroup {
                kind: LayoutGroupKind::Grid {
                    cell_size: Vec2::new(100.0, 50.0),
                    spacing: Vec2::new(5.0, 5.0),
                    constraint: GridConstraint::FixedColumnCount(2),
                    start_axis: GridAxis::Horizontal,
                },
                padding: UiPadding {
                    left: 8.0,
                    right: 8.0,
                    top: 8.0,
                    bottom: 8.0,
                },
                child_alignment: TextAlignment::UpperLeft,
                enabled: true,
            },
        );
        let children: Vec<EntityId> = (0..4)
            .map(|index| {
                ui_child(
                    &mut scene,
                    panel,
                    &format!("Child {index}"),
                    RectTransform::default(),
                )
            })
            .collect();
        let elements = scene.resolve_ui_layout(Vec2::new(800.0, 600.0));
        let rects: Vec<UiRect> = children
            .iter()
            .map(|id| by_id(&elements, *id).virtual_rect)
            .collect();
        assert_eq!(rects[0], UiRect::new(8.0, 8.0, 100.0, 50.0));
        assert_eq!(rects[1], UiRect::new(113.0, 8.0, 100.0, 50.0));
        assert_eq!(rects[2], UiRect::new(8.0, 63.0, 100.0, 50.0));
        assert_eq!(rects[3], UiRect::new(113.0, 63.0, 100.0, 50.0));
    }

    #[test]
    fn ignored_layout_child_stays_outside_group_flow() {
        let (mut scene, canvas) = canvas_scene();
        let panel = ui_child(
            &mut scene,
            canvas,
            "Panel",
            RectTransform {
                anchor_min: Vec2::ZERO,
                anchor_max: Vec2::ZERO,
                pivot: Vec2::ZERO,
                size_delta: Vec2::new(300.0, 200.0),
                ..RectTransform::default()
            },
        );
        scene.insert_component(
            panel,
            UiLayoutGroup {
                kind: LayoutGroupKind::Horizontal {
                    spacing: 10.0,
                    child_control_width: true,
                    child_control_height: true,
                    child_force_expand_width: false,
                    child_force_expand_height: false,
                },
                padding: UiPadding::default(),
                child_alignment: TextAlignment::UpperLeft,
                enabled: true,
            },
        );
        let ignored = ui_child(
            &mut scene,
            panel,
            "Ignored",
            RectTransform {
                size_delta: Vec2::new(100.0, 30.0),
                ..RectTransform::default()
            },
        );
        scene.insert_component(
            ignored,
            UiLayoutElement {
                ignore_layout: true,
                ..UiLayoutElement::default()
            },
        );
        let child = ui_child(
            &mut scene,
            panel,
            "Child",
            RectTransform {
                size_delta: Vec2::new(100.0, 30.0),
                ..RectTransform::default()
            },
        );
        scene.insert_component(
            child,
            UiLayoutElement {
                preferred_width: 100.0,
                preferred_height: 30.0,
                ..UiLayoutElement::default()
            },
        );
        let elements = scene.resolve_ui_layout(Vec2::new(800.0, 600.0));
        let ignored_rect = by_id(&elements, ignored).virtual_rect;
        let child_rect = by_id(&elements, child).virtual_rect;
        // The ignored child keeps its natural centered rect, not the flow slot.
        assert_ne!(ignored_rect.x, child_rect.x);
        assert_eq!(child_rect.x, 8.0);
    }

    fn interactive_scene() -> (Scene, EntityId, EntityId, EntityId) {
        let (mut scene, canvas) = canvas_scene();
        let button = ui_child(
            &mut scene,
            canvas,
            "Button",
            RectTransform {
                anchor_min: Vec2::ZERO,
                anchor_max: Vec2::ZERO,
                pivot: Vec2::ZERO,
                anchored_position: Vec2::new(20.0, 20.0),
                size_delta: Vec2::new(100.0, 40.0),
                ..RectTransform::default()
            },
        );
        scene.insert_component(button, UiButton::default());
        let toggle = ui_child(
            &mut scene,
            canvas,
            "Toggle",
            RectTransform {
                anchor_min: Vec2::ZERO,
                anchor_max: Vec2::ZERO,
                pivot: Vec2::ZERO,
                anchored_position: Vec2::new(20.0, 80.0),
                size_delta: Vec2::new(100.0, 30.0),
                ..RectTransform::default()
            },
        );
        scene.insert_component(toggle, UiToggle::default());
        let slider = ui_child(
            &mut scene,
            canvas,
            "Slider",
            RectTransform {
                anchor_min: Vec2::ZERO,
                anchor_max: Vec2::ZERO,
                pivot: Vec2::ZERO,
                anchored_position: Vec2::new(20.0, 130.0),
                size_delta: Vec2::new(100.0, 20.0),
                ..RectTransform::default()
            },
        );
        scene.insert_component(slider, UiSlider::default());
        (scene, button, toggle, slider)
    }

    #[test]
    fn ui_button_toggle_and_slider_emit_events() {
        let (mut scene, button, toggle, slider) = interactive_scene();
        let viewport = Vec2::new(800.0, 600.0);
        let _ = scene.step_ui_interaction(viewport, Some(Vec2::new(70.0, 40.0)), true, true, false);
        let events =
            scene.step_ui_interaction(viewport, Some(Vec2::new(70.0, 40.0)), false, false, true);
        assert!(matches!(
            events.as_slice(),
            [UiEvent::ButtonClicked { entity_id, .. }] if *entity_id == button
        ));

        let _ = scene.step_ui_interaction(viewport, Some(Vec2::new(70.0, 95.0)), true, true, false);
        let events =
            scene.step_ui_interaction(viewport, Some(Vec2::new(70.0, 95.0)), false, false, true);
        assert!(matches!(
            events.as_slice(),
            [UiEvent::ToggleChanged { entity_id, is_on: false, .. }] if *entity_id == toggle
        ));

        let _ =
            scene.step_ui_interaction(viewport, Some(Vec2::new(95.0, 140.0)), true, true, false);
        let slider = scene.component::<UiSlider>(slider).expect("slider remains");
        assert!(
            (slider.value - 0.75).abs() < 1.0e-5,
            "value was {}",
            slider.value
        );
    }

    #[test]
    fn canvas_world_matrix_maps_screen_and_world_space_canvases() {
        let (mut scene, canvas) = canvas_scene();
        let matrix = scene.canvas_world_matrix(canvas);
        assert_eq!(
            matrix.transform_point3(Vec3::ZERO),
            Vec3::new(0.0, 720.0, 0.0)
        );
        assert_eq!(
            matrix.transform_point3(Vec3::new(1280.0, 720.0, 0.0)),
            Vec3::new(1280.0, 0.0, 0.0)
        );

        let entity = scene.find_by_id(canvas).expect("canvas entity");
        let mut world_canvas = UiCanvas::default();
        world_canvas.render_mode = CanvasRenderMode::WorldSpace;
        world_canvas.reference_resolution = Vec2::new(1280.0, 720.0);
        scene.insert_component(canvas, world_canvas);
        scene.insert_component(
            canvas,
            Transform {
                position: Vec3::new(2.0, 2.0, 0.0),
                rotation_euler_deg: Vec3::ZERO,
                scale: Vec3::splat(0.01),
            },
        );
        scene.update_world_transforms();
        let matrix = scene.canvas_world_matrix(canvas);
        let center = matrix.transform_point3(Vec3::new(640.0, 360.0, 0.0));
        assert!((center - Vec3::new(2.0, 2.0, 0.0)).length() < 1.0e-5);
        let top_left = matrix.transform_point3(Vec3::ZERO);
        assert!((top_left - Vec3::new(-4.4, 5.6, 0.0)).length() < 1.0e-5);
        let _ = entity;
    }

    #[test]
    fn resize_from_edges_pins_the_right_edge() {
        for pivot in [0.0, 0.5, 1.0] {
            let mut rect = RectTransform {
                anchor_min: Vec2::ZERO,
                anchor_max: Vec2::ZERO,
                pivot: Vec2::splat(pivot),
                anchored_position: Vec2::ZERO,
                size_delta: Vec2::new(100.0, 50.0),
                ..RectTransform::default()
            };
            let parent = UiRect::new(0.0, 0.0, 1000.0, 1000.0);
            let before = rect.resolve_rect(parent);
            rect.resize_from_edges(0.0, 20.0, 0.0, 0.0);
            let after = rect.resolve_rect(parent);
            assert!((after.x - before.x).abs() < 1.0e-5, "pivot {pivot}");
            assert!((after.width - (before.width + 20.0)).abs() < 1.0e-5);
            assert!((after.right() - (before.right() + 20.0)).abs() < 1.0e-5);
        }
    }

    #[test]
    fn resize_from_edges_shifts_anchored_position_for_top_left() {
        let mut rect = RectTransform {
            anchor_min: Vec2::ZERO,
            anchor_max: Vec2::ZERO,
            pivot: Vec2::splat(0.5),
            anchored_position: Vec2::ZERO,
            size_delta: Vec2::new(100.0, 50.0),
            ..RectTransform::default()
        };
        rect.resize_from_edges(-10.0, 0.0, -10.0, 0.0);
        assert_eq!(rect.size_delta, Vec2::new(110.0, 60.0));
        assert_eq!(rect.anchored_position, Vec2::new(-5.0, -5.0));
    }

    #[test]
    fn raycast_canvas_ui_hits_screen_and_world_canvases() {
        let (mut scene, canvas) = canvas_scene();
        let button = ui_child(
            &mut scene,
            canvas,
            "Button",
            RectTransform {
                anchor_min: Vec2::ZERO,
                anchor_max: Vec2::ZERO,
                pivot: Vec2::ZERO,
                anchored_position: Vec2::new(100.0, 100.0),
                size_delta: Vec2::new(200.0, 80.0),
                ..RectTransform::default()
            },
        );
        scene.insert_component(button, UiButton::default());
        let ray = Ray::new(Vec3::new(150.0, 600.0, 10.0), Vec3::NEG_Z);
        let (hit, ui) = scene
            .raycast_canvas_ui(ray, true)
            .expect("screen canvas hit");
        assert_eq!(hit, button);
        assert!((ui - Vec2::new(150.0, 120.0)).length() < 1.0e-4);

        scene.insert_component(
            canvas,
            UiCanvas {
                render_mode: CanvasRenderMode::WorldSpace,
                scale_mode: CanvasScaleMode::ConstantPixelSize,
                scale_factor: 1.0,
                ..UiCanvas::default()
            },
        );
        scene.insert_component(
            canvas,
            Transform {
                position: Vec3::new(5.0, 3.0, 2.0),
                rotation_euler_deg: Vec3::ZERO,
                scale: Vec3::splat(0.01),
            },
        );
        scene.update_world_transforms();
        let matrix = scene.canvas_world_matrix(canvas);
        let world = matrix.transform_point3(Vec3::new(150.0, 120.0, 0.0));
        let ray = Ray::new(world + Vec3::new(0.0, 0.0, 10.0), Vec3::NEG_Z);
        let (hit, ui) = scene
            .raycast_canvas_ui(ray, true)
            .expect("world canvas hit");
        assert_eq!(hit, button);
        assert!((ui - Vec2::new(150.0, 120.0)).length() < 1.0e-4);
    }

    #[test]
    fn ui_scene_round_trips_through_ron() {
        let (mut scene, canvas) = canvas_scene();
        let panel = ui_child(&mut scene, canvas, "Panel", RectTransform::default());
        scene.insert_component(panel, UiImage::panel());
        scene.insert_component(panel, UiLayoutGroup::vertical());
        let text = ui_child(&mut scene, panel, "Text", RectTransform::default());
        scene.insert_component(text, UiText::default());
        let grid = ui_child(&mut scene, canvas, "Grid", RectTransform::default());
        scene.insert_component(grid, UiLayoutGroup::grid());
        let button = ui_child(&mut scene, canvas, "Button", RectTransform::default());
        scene.insert_component(button, UiButton::default());
        let slider = ui_child(&mut scene, canvas, "Slider", RectTransform::default());
        scene.insert_component(slider, UiSlider::default());
        let toggle = ui_child(&mut scene, canvas, "Toggle", RectTransform::default());
        scene.insert_component(toggle, UiToggle::default());
        let image = ui_child(&mut scene, canvas, "Image", RectTransform::default());
        scene.insert_component(image, UiImage::default());
        scene.update_world_transforms();

        let ron = scene.to_ron_pretty().expect("serialize UI scene");
        let loaded = Scene::from_ron_str(&ron).expect("load UI scene");
        let loaded_canvas = loaded.find_by_name("Canvas").expect("canvas entity");
        let canvas_entity = loaded.find_by_id(loaded_canvas).expect("canvas");
        assert!(loaded.world().get::<&UiCanvas>(canvas_entity).is_ok());
        let panel_id = loaded.find_by_name("Panel").expect("panel");
        let panel_entity = loaded.find_by_id(panel_id).expect("panel entity");
        assert!(loaded.world().get::<&UiImage>(panel_entity).is_ok());
        assert!(loaded.world().get::<&UiLayoutGroup>(panel_entity).is_ok());
        for name in ["Text", "Grid", "Button", "Slider", "Toggle", "Image"] {
            assert!(loaded.find_by_name(name).is_some(), "missing {name}");
        }
    }
}
