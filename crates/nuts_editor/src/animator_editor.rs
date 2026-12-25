//! Unity-style Animator dock tab: controller parameters, layers, a visual
//! state-machine graph and a focused inspector for states/transitions.
//!
//! The tab edits a serializable [`AnimatorControllerAsset`] and saves it back
//! to its `.nutanim` path. Runtime playback is handled by `nuts_core::animator`
//! and the Lua `Animator` API; this module is authoring-only.

use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MotionKind {
    Clip,
    BlendTree1D,
}

#[derive(Debug, Clone)]
enum CanvasAction {
    SelectState(String),
    SelectTransition(usize),
    MoveState(String, egui::Vec2),
    CreateState([f32; 2]),
    CreateTransition { from: Option<String>, to: String },
    Pan(egui::Vec2),
    Zoom(f32),
    ClearSelection,
}

/// Authoring state for the Animator tab.
pub(crate) struct AnimatorEditorState {
    pub path: Option<String>,
    pub controller: Option<AnimatorControllerAsset>,
    pub selected_layer: usize,
    pub selected_state: Option<String>,
    pub selected_transition: Option<usize>,
    pub selected_param: Option<usize>,
    pub pan: egui::Vec2,
    pub zoom: f32,
    /// `Some(from)` means the next state click creates a transition from
    /// `from` (`None` is the Any State node) to the clicked state.
    pub linking_from: Option<Option<String>>,
    pub drag_state: Option<String>,
    pub status: String,
}

impl Default for AnimatorEditorState {
    fn default() -> Self {
        Self {
            path: None,
            controller: None,
            selected_layer: 0,
            selected_state: None,
            selected_transition: None,
            selected_param: None,
            pan: egui::vec2(16.0, 16.0),
            zoom: 1.0,
            linking_from: None,
            drag_state: None,
            status: String::new(),
        }
    }
}

impl EditorApp {
    /// Open and focus a `.nutanim` asset in the Animator tab.
    pub(crate) fn open_animator_asset(&mut self, path: &str) {
        match AnimatorControllerAsset::load_from_file(Path::new(path)) {
            Ok(controller) => {
                let first_state = controller
                    .layers
                    .first()
                    .map(|layer| layer.default_state.clone());
                self.animator_editor.path = Some(path.to_owned());
                self.animator_editor.controller = Some(controller);
                self.animator_editor.selected_layer = 0;
                self.animator_editor.selected_state = first_state;
                self.animator_editor.selected_transition = None;
                self.animator_editor.selected_param = None;
                self.animator_editor.pan = egui::vec2(16.0, 16.0);
                self.animator_editor.zoom = 1.0;
                self.animator_editor.status = format!("Opened {path}");
                self.focus_tab(Tab::Animator);
            }
            Err(error) => {
                self.logs
                    .error(format!("[Animator] Could not open {path}: {error}"));
            }
        }
    }

    /// Create a starter controller in the current assets folder and open it.
    pub(crate) fn create_and_open_animator(&mut self) {
        let folder = self.assets_folder.clone();
        let root = PathBuf::from(".");
        match create_animator_asset(&root, &folder) {
            Ok(entry) => {
                self.asset_catalog = AssetCatalog::scan(&root);
                self.open_animator_asset(&entry.relative_path);
            }
            Err(error) => {
                self.logs
                    .error(format!("[Animator] Could not create controller: {error}"));
            }
        }
    }

    pub(crate) fn animator_editor_ui(&mut self, ui: &mut egui::Ui) {
        if ui.rect_contains_pointer(ui.max_rect()) && ui.input(|input| input.pointer.any_pressed())
        {
            ui.ctx().memory_mut(|memory| memory.stop_text_input());
            self.focused_panel = EditorPanel::Viewport;
        }

        let mut state = std::mem::take(&mut self.animator_editor);
        let mut open_after: Option<String> = None;
        let mut create_new = false;

        ui.horizontal(|ui| {
            ui.strong("Animator");
            let title = state
                .path
                .as_deref()
                .and_then(|path| Path::new(path).file_name())
                .and_then(|name| name.to_str())
                .unwrap_or("No controller");
            ui.label(egui::RichText::new(title).weak().small());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Save").clicked() {
                    if let Some(path) = state.path.clone() {
                        if let Some(controller) = state.controller.as_mut() {
                            controller.ensure_valid();
                            match controller.save_to_file(Path::new(&path)) {
                                Ok(()) => {
                                    invalidate_animator_cache(&path);
                                    state.status = format!("Saved {path}");
                                }
                                Err(error) => state.status = format!("Save failed: {error}"),
                            }
                        }
                    }
                }
                if ui.button("Reload").clicked() {
                    if let Some(path) = state.path.clone() {
                        open_after = Some(path);
                    }
                }
                if ui.button("New").clicked() {
                    create_new = true;
                }
            });
        });
        if !state.status.is_empty() {
            ui.label(egui::RichText::new(&state.status).weak().small());
        }
        ui.separator();

        if state.controller.is_none() {
            ui.add_space(40.0);
            ui.vertical_centered(|ui| {
                ui.label(
                    egui::RichText::new(
                        "Select a .nutanim asset in Assets, or create a starter controller.",
                    )
                    .weak(),
                );
                if ui.button("New Animator Controller").clicked() {
                    create_new = true;
                }
                if let Some(path) = state.path.clone() {
                    if ui.button(format!("Open {path}")).clicked() {
                        open_after = Some(path);
                    }
                }
            });
            self.animator_editor = state;
            if create_new {
                self.create_and_open_animator();
            } else if let Some(path) = open_after {
                self.open_animator_asset(&path);
            }
            return;
        }

        let height = ui.available_height();
        ui.horizontal_top(|ui| {
            ui.allocate_ui_with_layout(
                egui::vec2(222.0, height),
                egui::Layout::top_down(egui::Align::Min),
                |ui| animator_left_panel(&mut state, ui),
            );
            ui.separator();
            let canvas_width = (ui.available_width() - 270.0).max(220.0);
            ui.allocate_ui_with_layout(
                egui::vec2(canvas_width, height),
                egui::Layout::top_down(egui::Align::Min),
                |ui| animator_graph_canvas(&mut state, ui),
            );
            ui.separator();
            ui.allocate_ui_with_layout(
                egui::vec2(258.0, height),
                egui::Layout::top_down(egui::Align::Min),
                |ui| animator_right_panel(&mut state, ui),
            );
        });

        self.animator_editor = state;
        if create_new {
            self.create_and_open_animator();
        } else if let Some(path) = open_after {
            self.open_animator_asset(&path);
        }
    }

    /// Inspector card for an entity's Animator component.
    pub(crate) fn animator_component_ui(
        &mut self,
        ui: &mut egui::Ui,
        _id: EntityId,
        animator: &mut AnimatorComponent,
    ) -> (bool, bool) {
        let mut changed = false;
        let mut open_editor = false;
        let (reset, remove) = component_card(
            ui,
            "animator-component",
            "Animator",
            true,
            true,
            true,
            |ui| {
                inspector_row(ui, "Controller", |ui| {
                    if ui
                        .add_sized(
                            [ui.available_width(), 20.0],
                            egui::TextEdit::singleline(&mut animator.controller_path),
                        )
                        .changed()
                    {
                        changed = true;
                    }
                });
                inspector_row(ui, "Enabled", |ui| {
                    changed |= ui.checkbox(&mut animator.enabled, "").changed();
                });
                inspector_row(ui, "Speed", |ui| {
                    changed |= ui
                        .add(egui::DragValue::new(&mut animator.speed).range(0.0..=8.0))
                        .changed();
                });
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(
                            !animator.controller_path.trim().is_empty(),
                            egui::Button::new("Open Animator"),
                        )
                        .clicked()
                    {
                        open_editor = true;
                    }
                    if animator.controller_path.trim().is_empty() {
                        ui.weak("Assign a .nutanim controller.");
                    }
                });
            },
        );
        if reset {
            *animator = AnimatorComponent::default();
            changed = true;
        }
        if open_editor {
            let path = animator.controller_path.clone();
            if !path.trim().is_empty() {
                self.open_animator_asset(&path);
            }
        }
        (changed, remove)
    }
}

fn animator_left_panel(state: &mut AnimatorEditorState, ui: &mut egui::Ui) {
    egui::ScrollArea::vertical()
        .id_salt("animator-left-scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let Some(controller) = state.controller.as_mut() else {
                return;
            };
            if state.selected_layer >= controller.layers.len() {
                state.selected_layer = controller.layers.len().saturating_sub(1);
            }

            ui.horizontal(|ui| {
                ui.strong("Parameters");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("+").clicked() {
                        let mut index = 1;
                        let name = loop {
                            let candidate = if index == 1 {
                                "NewParam".to_owned()
                            } else {
                                format!("NewParam {index}")
                            };
                            if controller.parameter(&candidate).is_none() {
                                break candidate;
                            }
                            index += 1;
                        };
                        controller.parameters.push(nuts_core::AnimatorParameter {
                            name,
                            default_value: AnimatorParamValue::Float(0.0),
                        });
                        state.selected_param = Some(controller.parameters.len() - 1);
                    }
                });
            });
            let mut remove_param = None;
            for (index, parameter) in controller.parameters.iter().enumerate() {
                let selected = state.selected_param == Some(index);
                let label = format!("{}  {}", parameter.default_value.badge(), parameter.name);
                if ui.selectable_label(selected, label).clicked() {
                    state.selected_param = Some(index);
                    state.selected_transition = None;
                }
                if selected && ui.small_button("Remove").clicked() {
                    remove_param = Some(index);
                }
            }
            if let Some(index) = remove_param {
                controller.parameters.remove(index);
                state.selected_param = None;
            }

            let mut renamed_param: Option<(String, String)> = None;
            if let Some(index) = state.selected_param {
                if let Some(parameter) = controller.parameters.get_mut(index) {
                    ui.separator();
                    ui.strong("Parameter");
                    let old_name = parameter.name.clone();
                    inspector_row(ui, "Name", |ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut parameter.name)
                                .desired_width(ui.available_width()),
                        );
                    });
                    renamed_param = Some((old_name, parameter.name.clone()));
                    let mut kind = match parameter.default_value {
                        AnimatorParamValue::Float(_) => 0,
                        AnimatorParamValue::Int(_) => 1,
                        AnimatorParamValue::Bool(_) => 2,
                        AnimatorParamValue::Trigger(_) => 3,
                    };
                    inspector_row(ui, "Type", |ui| {
                        egui::ComboBox::from_id_salt("animator-param-type")
                            .selected_text(["Float", "Int", "Bool", "Trigger"][kind])
                            .show_ui(ui, |ui| {
                                for (value, label) in
                                    ["Float", "Int", "Bool", "Trigger"].iter().enumerate()
                                {
                                    ui.selectable_value(&mut kind, value, *label);
                                }
                            });
                    });
                    if kind
                        != match parameter.default_value {
                            AnimatorParamValue::Float(_) => 0,
                            AnimatorParamValue::Int(_) => 1,
                            AnimatorParamValue::Bool(_) => 2,
                            AnimatorParamValue::Trigger(_) => 3,
                        }
                    {
                        parameter.default_value = match kind {
                            0 => AnimatorParamValue::Float(0.0),
                            1 => AnimatorParamValue::Int(0),
                            2 => AnimatorParamValue::Bool(false),
                            _ => AnimatorParamValue::Trigger(false),
                        };
                    }
                    inspector_row(ui, "Default", |ui| match &mut parameter.default_value {
                        AnimatorParamValue::Float(value) => {
                            ui.add(egui::DragValue::new(value).speed(0.05));
                        }
                        AnimatorParamValue::Int(value) => {
                            ui.add(egui::DragValue::new(value).speed(0.2));
                        }
                        AnimatorParamValue::Bool(value) => {
                            ui.checkbox(value, "");
                        }
                        AnimatorParamValue::Trigger(value) => {
                            ui.checkbox(value, "");
                        }
                    });
                }
            }
            if let Some((old, new)) = renamed_param {
                if old != new {
                    for layer in &mut controller.layers {
                        for transition in &mut layer.transitions {
                            for condition in &mut transition.conditions {
                                if condition.param_name == old {
                                    condition.param_name = new.clone();
                                }
                            }
                        }
                        for node in &mut layer.states {
                            if let AnimatorMotion::BlendTree1D { param_name, .. } = &mut node.motion
                            {
                                if *param_name == old {
                                    *param_name = new.clone();
                                }
                            }
                        }
                    }
                }
            }

            ui.add_space(8.0);
            ui.separator();
            ui.horizontal(|ui| {
                ui.strong("Layers");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("+").clicked() {
                        let index = controller.layers.len() + 1;
                        let mut layer = AnimatorLayer::new(&format!("Layer {index}"), "Idle");
                        layer
                            .states
                            .push(AnimatorState::clip("Idle", "Idle", [330.0, 110.0]));
                        controller.layers.push(layer);
                        state.selected_layer = controller.layers.len() - 1;
                        state.selected_state = None;
                    }
                });
            });
            let mut remove_layer = None;
            for (index, layer) in controller.layers.iter().enumerate() {
                let selected = state.selected_layer == index;
                let label = if index == 0 {
                    format!("{} (Base)", layer.name)
                } else {
                    format!("{}  [{:.2}]", layer.name, layer.weight)
                };
                if ui.selectable_label(selected, label).clicked() {
                    state.selected_layer = index;
                    state.selected_state = None;
                    state.selected_transition = None;
                }
                if selected && index > 0 && ui.small_button("Remove").clicked() {
                    remove_layer = Some(index);
                }
            }
            if let Some(index) = remove_layer {
                controller.layers.remove(index);
                state.selected_layer = state.selected_layer.min(controller.layers.len() - 1);
                state.selected_state = None;
            }

            ui.add_space(8.0);
            ui.separator();
            ui.horizontal(|ui| {
                ui.strong("States");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("+ State").clicked() {
                        if let Some(layer) = controller.layers.get_mut(state.selected_layer) {
                            let mut index = 1;
                            let name = loop {
                                let candidate = if index == 1 {
                                    "New State".to_owned()
                                } else {
                                    format!("New State {index}")
                                };
                                if layer.find_state(&candidate).is_none() {
                                    break candidate;
                                }
                                index += 1;
                            };
                            let offset = layer.states.len() as f32 * 28.0;
                            layer.states.push(AnimatorState::clip(
                                &name,
                                "Idle",
                                [360.0 + offset, 190.0 + offset],
                            ));
                            state.selected_state = Some(name);
                            state.selected_transition = None;
                        }
                    }
                });
            });
            if let Some(layer) = controller.layers.get(state.selected_layer) {
                for (index, node) in layer.states.iter().enumerate() {
                    let selected = state.selected_state.as_deref() == Some(node.name.as_str());
                    if ui
                        .selectable_label(selected, format!("{}. {}", index + 1, node.name))
                        .clicked()
                    {
                        state.selected_state = Some(node.name.clone());
                        state.selected_transition = None;
                    }
                }
            }

            ui.add_space(8.0);
            ui.separator();
            if state.linking_from.is_some() {
                ui.colored_label(
                    egui::Color32::from_rgb(240, 190, 90),
                    "Click a state node to finish the transition.",
                );
                if ui.button("Cancel Link").clicked() {
                    state.linking_from = None;
                }
            } else {
                let can_link = state.selected_state.is_some();
                if ui
                    .add_enabled(can_link, egui::Button::new("Make Transition"))
                    .clicked()
                {
                    state.linking_from = Some(state.selected_state.clone());
                }
                if ui.button("Make Any State Transition").clicked() {
                    state.linking_from = Some(None);
                }
            }
        });
}

fn animator_graph_canvas(state: &mut AnimatorEditorState, ui: &mut egui::Ui) {
    let (response, painter) =
        ui.allocate_painter(ui.available_size(), egui::Sense::click_and_drag());
    let rect = response.rect;
    painter.rect_filled(
        rect,
        egui::CornerRadius::ZERO,
        egui::Color32::from_rgb(28, 30, 34),
    );
    let grid = egui::Color32::from_rgb(40, 43, 49);
    let step = 32.0 * state.zoom;
    let start_x = rect.left() + state.pan.x.rem_euclid(step);
    let start_y = rect.top() + state.pan.y.rem_euclid(step);
    let mut x = start_x;
    while x < rect.right() {
        painter.line_segment(
            [egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom())],
            egui::Stroke::new(1.0, grid),
        );
        x += step;
    }
    let mut y = start_y;
    while y < rect.bottom() {
        painter.line_segment(
            [egui::pos2(rect.left(), y), egui::pos2(rect.right(), y)],
            egui::Stroke::new(1.0, grid),
        );
        y += step;
    }

    let zoom = state.zoom;
    let pan = state.pan;
    let to_screen = |point: [f32; 2]| -> egui::Pos2 {
        egui::pos2(
            rect.left() + pan.x + point[0] * zoom,
            rect.top() + pan.y + point[1] * zoom,
        )
    };
    let to_world = |pos: egui::Pos2| -> [f32; 2] {
        [
            (pos.x - rect.left() - pan.x) / zoom,
            (pos.y - rect.top() - pan.y) / zoom,
        ]
    };

    let Some(controller) = state.controller.as_ref() else {
        return;
    };
    if controller.layers.is_empty() {
        return;
    }
    let layer_index = state.selected_layer.min(controller.layers.len() - 1);
    let layer = &controller.layers[layer_index];
    let node_size = egui::vec2(146.0 * zoom, 58.0 * zoom);

    let entry_rect = egui::Rect::from_min_size(
        to_screen(layer.entry_node_pos),
        egui::vec2(96.0, 38.0) * zoom,
    );
    let any_rect = egui::Rect::from_min_size(
        to_screen(layer.any_state_node_pos),
        egui::vec2(112.0, 38.0) * zoom,
    );
    let mut state_rects: Vec<(String, egui::Rect)> = Vec::new();
    for node in &layer.states {
        let min = to_screen(node.node_pos);
        state_rects.push((node.name.clone(), egui::Rect::from_min_size(min, node_size)));
    }

    let node_center = |name: &str| -> Option<egui::Pos2> {
        state_rects
            .iter()
            .find(|(state_name, _)| state_name.eq_ignore_ascii_case(name))
            .map(|(_, node_rect)| node_rect.center())
    };

    // Transitions first so nodes sit on top.
    let click_pos = if response.clicked() {
        response.interact_pointer_pos()
    } else {
        None
    };
    let mut clicked_transition = None;
    for (index, transition) in layer.transitions.iter().enumerate() {
        let from = match &transition.from_state {
            Some(name) => node_center(name),
            None => Some(any_rect.right_center()),
        };
        let Some(from) = from else {
            continue;
        };
        let Some(to) = node_center(&transition.to_state) else {
            continue;
        };
        let selected = state.selected_transition == Some(index);
        let color = if selected {
            egui::Color32::from_rgb(250, 205, 100)
        } else {
            egui::Color32::from_rgb(120, 150, 190)
        };
        let node_rect = state_rects
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(&transition.to_state))
            .map(|(_, rect)| *rect);
        let target_point = match node_rect {
            Some(node_rect) => egui::pos2(node_rect.left(), from.y),
            None => to,
        };
        let start = if transition.from_state.is_none() {
            from
        } else {
            egui::pos2(from.x + node_size.x * 0.5, from.y)
        };
        let end = target_point;
        painter.line_segment([start, end], egui::Stroke::new(2.0, color));
        if (end - start).length_sq() > 1.0e-4 {
            let direction = (end - start).normalized();
            let normal = egui::vec2(-direction.y, direction.x);
            let tip = end;
            let base = end - direction * 10.0;
            painter.add(egui::Shape::convex_polygon(
                vec![tip, base + normal * 5.0, base - normal * 5.0],
                color,
                egui::Stroke::NONE,
            ));
        }
        if let Some(pointer) = click_pos {
            let distance = distance_to_segment(pointer, start, end);
            if distance < 6.0 {
                clicked_transition = Some(index);
            }
        }
    }

    painter.rect_filled(
        entry_rect,
        egui::CornerRadius::same(6),
        egui::Color32::from_rgb(48, 68, 52),
    );
    painter.text(
        entry_rect.center(),
        egui::Align2::CENTER_CENTER,
        "Entry",
        egui::FontId::proportional((13.0 * zoom).clamp(10.0, 18.0)),
        egui::Color32::from_rgb(190, 230, 195),
    );
    painter.rect_filled(
        any_rect,
        egui::CornerRadius::same(6),
        egui::Color32::from_rgb(68, 54, 44),
    );
    painter.text(
        any_rect.center(),
        egui::Align2::CENTER_CENTER,
        "Any State",
        egui::FontId::proportional((13.0 * zoom).clamp(10.0, 18.0)),
        egui::Color32::from_rgb(238, 205, 160),
    );

    let linking = state.linking_from.is_some();
    for (name, node_rect) in &state_rects {
        let selected = state.selected_state.as_deref() == Some(name.as_str());
        let default = layer.default_state.eq_ignore_ascii_case(name);
        let fill = if selected {
            egui::Color32::from_rgb(58, 86, 122)
        } else if default {
            egui::Color32::from_rgb(45, 64, 58)
        } else {
            egui::Color32::from_rgb(48, 52, 62)
        };
        painter.rect_filled(*node_rect, egui::CornerRadius::same(7), fill);
        let border = if selected {
            egui::Color32::from_rgb(120, 180, 240)
        } else {
            egui::Color32::from_rgb(78, 84, 96)
        };
        painter.rect_stroke(
            *node_rect,
            egui::CornerRadius::same(7),
            egui::Stroke::new(1.5, border),
            egui::StrokeKind::Inside,
        );
        painter.text(
            node_rect.center(),
            egui::Align2::CENTER_CENTER,
            name,
            egui::FontId::proportional((13.0 * zoom).clamp(10.0, 18.0)),
            egui::Color32::from_rgb(226, 230, 238),
        );
        if default {
            painter.text(
                egui::pos2(node_rect.left() + 8.0, node_rect.top() + 7.0),
                egui::Align2::LEFT_TOP,
                "default",
                egui::FontId::proportional((9.0 * zoom).clamp(8.0, 12.0)),
                egui::Color32::from_rgb(160, 210, 170),
            );
        }
    }

    if linking {
        if let Some(pointer) = response.hover_pos() {
            painter.line_segment(
                [pointer, egui::pos2(pointer.x + 24.0, pointer.y - 24.0)],
                egui::Stroke::new(1.5, egui::Color32::from_rgb(240, 200, 100)),
            );
        }
    }

    let mut actions = Vec::new();
    if response.clicked() {
        if let Some(pointer) = response.interact_pointer_pos() {
            let hit_state = state_rects
                .iter()
                .find(|(_, node_rect)| node_rect.contains(pointer))
                .map(|(name, _)| name.clone());
            if let Some(name) = hit_state {
                if let Some(from) = state.linking_from.clone() {
                    actions.push(CanvasAction::CreateTransition { from, to: name });
                } else {
                    actions.push(CanvasAction::SelectState(name));
                }
            } else if let Some(index) = clicked_transition {
                actions.push(CanvasAction::SelectTransition(index));
            } else if any_rect.contains(pointer) {
                actions.push(CanvasAction::ClearSelection);
            } else if !entry_rect.contains(pointer) {
                actions.push(CanvasAction::ClearSelection);
            }
        }
    }
    if response.double_clicked() {
        if let Some(pointer) = response.interact_pointer_pos() {
            let inside_state = state_rects
                .iter()
                .any(|(_, node_rect)| node_rect.contains(pointer));
            if !inside_state && !any_rect.contains(pointer) && !entry_rect.contains(pointer) {
                actions.push(CanvasAction::CreateState(to_world(pointer)));
            }
        }
    }
    if response.drag_started() {
        if let Some(pointer) = response.interact_pointer_pos() {
            state.drag_state = state_rects
                .iter()
                .find(|(_, node_rect)| node_rect.contains(pointer))
                .map(|(name, _)| name.clone());
        }
    }
    if response.dragged() {
        let delta = ui.input(|input| input.pointer.delta());
        if let Some(name) = state.drag_state.clone() {
            actions.push(CanvasAction::MoveState(name, delta / zoom));
        } else {
            actions.push(CanvasAction::Pan(delta));
        }
    }
    if response.drag_stopped() {
        state.drag_state = None;
    }
    if response.hovered() {
        let scroll = ui.input(|input| input.smooth_scroll_delta.y);
        if scroll.abs() > 0.1 {
            actions.push(CanvasAction::Zoom(scroll * 0.0015));
        }
    }
    for action in actions {
        apply_canvas_action(state, action);
    }
}

fn distance_to_segment(point: egui::Pos2, start: egui::Pos2, end: egui::Pos2) -> f32 {
    let segment = end - start;
    let length_sq = segment.length_sq();
    if length_sq <= f32::EPSILON {
        return point.distance(start);
    }
    let t = ((point - start).dot(segment) / length_sq).clamp(0.0, 1.0);
    point.distance(start + segment * t)
}

fn apply_canvas_action(state: &mut AnimatorEditorState, action: CanvasAction) {
    match action {
        CanvasAction::SelectState(name) => {
            state.selected_state = Some(name);
            state.selected_transition = None;
            state.linking_from = None;
        }
        CanvasAction::SelectTransition(index) => {
            state.selected_transition = Some(index);
            state.selected_state = None;
            state.linking_from = None;
        }
        CanvasAction::MoveState(name, delta) => {
            if let Some(controller) = state.controller.as_mut() {
                if let Some(layer) = controller.layers.get_mut(state.selected_layer) {
                    if let Some(node) = layer.find_state_mut(&name) {
                        node.node_pos[0] += delta.x;
                        node.node_pos[1] += delta.y;
                    }
                }
            }
        }
        CanvasAction::CreateState(pos) => {
            if let Some(controller) = state.controller.as_mut() {
                if let Some(layer) = controller.layers.get_mut(state.selected_layer) {
                    let mut index = 1;
                    let name = loop {
                        let candidate = if index == 1 {
                            "New State".to_owned()
                        } else {
                            format!("New State {index}")
                        };
                        if layer.find_state(&candidate).is_none() {
                            break candidate;
                        }
                        index += 1;
                    };
                    layer
                        .states
                        .push(AnimatorState::clip(&name, "Idle", [pos[0], pos[1]]));
                    state.selected_state = Some(name);
                    state.selected_transition = None;
                    state.linking_from = None;
                }
            }
        }
        CanvasAction::CreateTransition { from, to } => {
            if let Some(controller) = state.controller.as_mut() {
                if let Some(layer) = controller.layers.get_mut(state.selected_layer) {
                    if layer.find_state(&to).is_some() {
                        layer.transitions.push(AnimatorTransition {
                            from_state: from,
                            to_state: to,
                            conditions: Vec::new(),
                            duration: 0.2,
                            has_exit_time: false,
                            exit_time: 0.85,
                            can_transition_to_self: false,
                        });
                        state.selected_transition = Some(layer.transitions.len() - 1);
                        state.selected_state = None;
                    }
                }
            }
            state.linking_from = None;
        }
        CanvasAction::Pan(delta) => {
            state.pan += delta;
        }
        CanvasAction::Zoom(amount) => {
            state.zoom = (state.zoom * (1.0 + amount)).clamp(0.4, 2.2);
        }
        CanvasAction::ClearSelection => {
            state.selected_state = None;
            state.selected_transition = None;
            state.linking_from = None;
        }
    }
}

fn animator_right_panel(state: &mut AnimatorEditorState, ui: &mut egui::Ui) {
    egui::ScrollArea::vertical()
        .id_salt("animator-right-scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let mut delete_state: Option<String> = None;
            let mut delete_transition: Option<usize> = None;
            let mut renamed_state: Option<(String, String)> = None;
            let layer_index = state.selected_layer;
            if let Some(controller) = state.controller.as_mut() {
                if layer_index >= controller.layers.len() {
                    return;
                }
                if let Some(transition_index) = state.selected_transition {
                    ui.strong("Transition");
                    if let Some(layer) = controller.layers.get_mut(layer_index) {
                        if let Some(transition) = layer.transitions.get_mut(transition_index) {
                            inspector_row(ui, "From", |ui| {
                                ui.label(
                                    transition
                                        .from_state
                                        .clone()
                                        .unwrap_or_else(|| "Any State".to_owned()),
                                );
                            });
                            inspector_row(ui, "To", |ui| {
                                egui::ComboBox::from_id_salt("animator-transition-to")
                                    .selected_text(transition.to_state.clone())
                                    .show_ui(ui, |ui| {
                                        let names =
                                            layer.states.iter().map(|s| s.name.clone()).collect::<Vec<_>>();
                                        for name in names {
                                            ui.selectable_value(
                                                &mut transition.to_state,
                                                name.clone(),
                                                name,
                                            );
                                        }
                                    });
                            });
                            inspector_row(ui, "Duration", |ui| {
                                ui.add(
                                    egui::DragValue::new(&mut transition.duration)
                                        .speed(0.01)
                                        .range(0.0..=5.0),
                                );
                            });
                            inspector_row(ui, "Exit Time", |ui| {
                                ui.checkbox(&mut transition.has_exit_time, "");
                                ui.add(
                                    egui::DragValue::new(&mut transition.exit_time)
                                        .speed(0.01)
                                        .range(0.0..=1.0),
                                );
                            });
                            inspector_row(ui, "To Self", |ui| {
                                ui.checkbox(&mut transition.can_transition_to_self, "");
                            });
                            ui.separator();
                            ui.horizontal(|ui| {
                                ui.strong("Conditions");
                                if ui.small_button("+").clicked() {
                                    let param = controller
                                        .parameters
                                        .first()
                                        .map(|parameter| parameter.name.clone())
                                        .unwrap_or_default();
                                    transition.conditions.push(AnimatorCondition {
                                        param_name: param,
                                        op: ConditionOp::IfTrue,
                                        threshold: 0.0,
                                    });
                                }
                            });
                            let mut remove_condition = None;
                            for (index, condition) in transition.conditions.iter_mut().enumerate() {
                                ui.horizontal(|ui| {
                                    egui::ComboBox::from_id_salt((
                                        "animator-condition-param",
                                        index,
                                    ))
                                    .selected_text(if condition.param_name.is_empty() {
                                        "Parameter".to_owned()
                                    } else {
                                        condition.param_name.clone()
                                    })
                                    .show_ui(ui, |ui| {
                                        for parameter in &controller.parameters {
                                            ui.selectable_value(
                                                &mut condition.param_name,
                                                parameter.name.clone(),
                                                parameter.name.clone(),
                                            );
                                        }
                                    });
                                    egui::ComboBox::from_id_salt(("animator-condition-op", index))
                                        .selected_text(condition.op.label())
                                        .width(92.0)
                                        .show_ui(ui, |ui| {
                                            for op in ConditionOp::ALL {
                                                ui.selectable_value(
                                                    &mut condition.op,
                                                    op,
                                                    op.label(),
                                                );
                                            }
                                        });
                                });
                                if matches!(
                                    condition.op,
                                    ConditionOp::Greater
                                        | ConditionOp::Less
                                        | ConditionOp::Equals
                                        | ConditionOp::NotEquals
                                ) {
                                    ui.add(
                                        egui::DragValue::new(&mut condition.threshold)
                                            .speed(0.05),
                                    );
                                }
                                if ui.small_button("Remove Condition").clicked() {
                                    remove_condition = Some(index);
                                }
                            }
                            if let Some(index) = remove_condition {
                                transition.conditions.remove(index);
                            }
                            ui.add_space(8.0);
                            if ui.button("Delete Transition").clicked() {
                                delete_transition = Some(transition_index);
                            }
                        }
                    }
                } else if let Some(name) = state.selected_state.clone() {
                    let state_name = name.clone();
                    let mut motion_change: Option<MotionKind> = None;
                    let mut add_event = false;
                    let mut remove_event = None;
                    if let Some(layer) = controller.layers.get_mut(layer_index) {
                        if let Some(node) = layer.find_state_mut(&state_name) {
                            ui.strong("State");
                            inspector_row(ui, "Name", |ui| {
                                ui.add(
                                    egui::TextEdit::singleline(&mut node.name)
                                        .desired_width(ui.available_width()),
                                );
                            });
                            state.selected_state = Some(node.name.clone());
                            renamed_state = Some((state_name.clone(), node.name.clone()));
                            let kind = match node.motion {
                                AnimatorMotion::Clip { .. } => MotionKind::Clip,
                                AnimatorMotion::BlendTree1D { .. } => MotionKind::BlendTree1D,
                            };
                            inspector_row(ui, "Motion", |ui| {
                                egui::ComboBox::from_id_salt("animator-motion-kind")
                                    .selected_text(kind.label())
                                    .show_ui(ui, |ui| {
                                        if ui
                                            .selectable_label(
                                                kind == MotionKind::Clip,
                                                "Clip",
                                            )
                                            .clicked()
                                        {
                                            motion_change = Some(MotionKind::Clip);
                                        }
                                        if ui
                                            .selectable_label(
                                                kind == MotionKind::BlendTree1D,
                                                "1D Blend Tree",
                                            )
                                            .clicked()
                                        {
                                            motion_change = Some(MotionKind::BlendTree1D);
                                        }
                                    });
                            });
                            match &mut node.motion {
                                AnimatorMotion::Clip {
                                    clip_name,
                                    speed,
                                    looping,
                                } => {
                                    inspector_row(ui, "Clip", |ui| {
                                        ui.add(
                                            egui::TextEdit::singleline(clip_name)
                                                .desired_width(ui.available_width()),
                                        );
                                    });
                                    inspector_row(ui, "Speed", |ui| {
                                        ui.add(
                                            egui::DragValue::new(speed)
                                                .speed(0.02)
                                                .range(-4.0..=8.0),
                                        );
                                    });
                                    inspector_row(ui, "Loop", |ui| {
                                        ui.checkbox(looping, "");
                                    });
                                }
                                AnimatorMotion::BlendTree1D {
                                    param_name,
                                    entries,
                                    looping,
                                } => {
                                    inspector_row(ui, "Param", |ui| {
                                        ui.add(
                                            egui::TextEdit::singleline(param_name)
                                                .desired_width(ui.available_width()),
                                        );
                                    });
                                    inspector_row(ui, "Loop", |ui| {
                                        ui.checkbox(looping, "");
                                    });
                                    for (index, entry) in entries.iter_mut().enumerate() {
                                        ui.horizontal(|ui| {
                                            ui.label(format!("{index}"));
                                            ui.add(
                                                egui::DragValue::new(&mut entry.threshold)
                                                    .speed(0.05),
                                            );
                                            ui.add(
                                                egui::TextEdit::singleline(&mut entry.clip_name)
                                                    .desired_width(88.0),
                                            );
                                        });
                                    }
                                    if ui.button("Add Blend Entry").clicked() {
                                        entries.push(Blend1DEntry {
                                            threshold: entries.len() as f32,
                                            clip_name: "Idle".to_owned(),
                                            speed: 1.0,
                                        });
                                    }
                                }
                            }
                            if let Some(kind) = motion_change {
                                if kind != match node.motion {
                                    AnimatorMotion::Clip { .. } => MotionKind::Clip,
                                    AnimatorMotion::BlendTree1D { .. } => MotionKind::BlendTree1D,
                                } {
                                    node.motion = match kind {
                                        MotionKind::Clip => AnimatorMotion::Clip {
                                            clip_name: "Idle".to_owned(),
                                            speed: 1.0,
                                            looping: true,
                                        },
                                        MotionKind::BlendTree1D => AnimatorMotion::BlendTree1D {
                                            param_name: controller
                                                .parameters
                                                .first()
                                                .map(|p| p.name.clone())
                                                .unwrap_or_else(|| "speed".to_owned()),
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
                                    };
                                }
                            }
                            ui.separator();
                            ui.horizontal(|ui| {
                                ui.strong("Events");
                                if ui.small_button("+").clicked() {
                                    add_event = true;
                                }
                            });
                            for (index, event) in node.events.iter_mut().enumerate() {
                                ui.horizontal(|ui| {
                                    ui.add(
                                        egui::DragValue::new(&mut event.normalized_time)
                                            .speed(0.01)
                                            .range(0.0..=1.0),
                                    );
                                    ui.add(
                                        egui::TextEdit::singleline(&mut event.event_name)
                                            .desired_width(120.0),
                                    );
                                    if ui.small_button("x").clicked() {
                                        remove_event = Some(index);
                                    }
                                });
                            }
                            if add_event {
                                node.events.push(nuts_core::AnimationEventMarker {
                                    normalized_time: 0.5,
                                    event_name: "event".to_owned(),
                                });
                            }
                            if let Some(index) = remove_event {
                                node.events.remove(index);
                            }
                            ui.add_space(8.0);
                            if ui.button("Delete State").clicked() {
                                delete_state = Some(node.name.clone());
                            }
                        }
                    }
                } else if let Some(layer) = controller.layers.get_mut(layer_index) {
                    ui.strong("Layer");
                    inspector_row(ui, "Name", |ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut layer.name)
                                .desired_width(ui.available_width()),
                        );
                    });
                    inspector_row(ui, "Weight", |ui| {
                        ui.add(
                            egui::Slider::new(&mut layer.weight, 0.0..=1.0)
                                .show_value(true),
                        );
                    });
                    inspector_row(ui, "Mask Bone", |ui| {
                        let mut mask = layer.mask_root_bone.clone().unwrap_or_default();
                        if ui
                            .add(
                                egui::TextEdit::singleline(&mut mask)
                                    .hint_text("Optional root bone")
                                    .desired_width(ui.available_width()),
                            )
                            .changed()
                        {
                            layer.mask_root_bone = if mask.trim().is_empty() {
                                None
                            } else {
                                Some(mask)
                            };
                        }
                    });
                    inspector_row(ui, "Default", |ui| {
                        egui::ComboBox::from_id_salt("animator-default-state")
                            .selected_text(layer.default_state.clone())
                            .show_ui(ui, |ui| {
                                let names =
                                    layer.states.iter().map(|s| s.name.clone()).collect::<Vec<_>>();
                                for name in names {
                                    ui.selectable_value(
                                        &mut layer.default_state,
                                        name.clone(),
                                        name,
                                    );
                                }
                            });
                    });
                    ui.add_space(8.0);
                    ui.label(
                        egui::RichText::new(
                            "Layer 0 is the base pose. Higher layers blend over it only on masked bones.",
                        )
                        .weak()
                        .small(),
                    );
                }
            }
            if let Some((old, new)) = renamed_state {
                if old != new {
                    if let Some(controller) = state.controller.as_mut() {
                        if let Some(layer) = controller.layers.get_mut(layer_index) {
                            if layer.default_state == old {
                                layer.default_state = new.clone();
                            }
                            for transition in &mut layer.transitions {
                                if transition.from_state.as_deref() == Some(old.as_str()) {
                                    transition.from_state = Some(new.clone());
                                }
                                if transition.to_state == old {
                                    transition.to_state = new.clone();
                                }
                            }
                        }
                    }
                }
            }
            if let Some(index) = delete_transition {
                if let Some(controller) = state.controller.as_mut() {
                    if let Some(layer) = controller.layers.get_mut(layer_index) {
                        if index < layer.transitions.len() {
                            layer.transitions.remove(index);
                        }
                    }
                }
                state.selected_transition = None;
            }
            if let Some(name) = delete_state {
                if let Some(controller) = state.controller.as_mut() {
                    if let Some(layer) = controller.layers.get_mut(layer_index) {
                        layer.states.retain(|node| node.name != name);
                        layer.transitions.retain(|transition| {
                            transition.from_state.as_deref() != Some(name.as_str())
                                && transition.to_state != name
                        });
                        if layer.default_state == name {
                            layer.default_state = layer
                                .states
                                .first()
                                .map(|node| node.name.clone())
                                .unwrap_or_else(|| "Idle".to_owned());
                        }
                    }
                }
                state.selected_state = None;
                state.selected_transition = None;
            }
        });
}

impl MotionKind {
    fn label(self) -> &'static str {
        match self {
            Self::Clip => "Clip",
            Self::BlendTree1D => "1D Blend Tree",
        }
    }
}
