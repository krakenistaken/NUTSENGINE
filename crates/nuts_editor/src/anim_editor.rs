//! Isolated Animation Editor dock tab: character preview, bone picking,
//! pose gizmos and a scrubbable dope-sheet timeline.

use super::*;
use nuts_core::{Bone, Skeleton};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AnimGizmoMode {
    Select,
    Move,
    Rotate,
    Scale,
}

impl AnimGizmoMode {
    const ALL: [Self; 4] = [Self::Select, Self::Move, Self::Rotate, Self::Scale];

    fn label(self) -> &'static str {
        match self {
            Self::Select => "Select (Q)",
            Self::Move => "Move Bone (W)",
            Self::Rotate => "Rotate Bone (E)",
            Self::Scale => "Scale Bone (R)",
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct AnimGizmoDrag {
    bone: usize,
    mode: AnimGizmoMode,
    axis: usize,
    origin_screen: egui::Pos2,
    axis_screen: egui::Vec2,
    start_value: f32,
    start_transform: Transform,
}

#[derive(Debug, Clone, Copy)]
struct AnimKeyDrag;

#[derive(Clone, PartialEq)]
struct AnimHistorySnapshot {
    animations: Vec<AnimationClip>,
    working_pose: Vec<Transform>,
    clip_index: usize,
    current_time: f32,
    selected_bone: Option<usize>,
    selected_key: Option<(usize, usize)>,
}

struct AnimHistory {
    states: Vec<AnimHistorySnapshot>,
    cursor: usize,
    limit: usize,
    last_record: Option<Instant>,
    last_coalesce: bool,
}

impl Default for AnimHistory {
    fn default() -> Self {
        Self {
            states: Vec::new(),
            cursor: 0,
            limit: 100,
            last_record: None,
            last_coalesce: false,
        }
    }
}

impl AnimHistory {
    fn reset(&mut self, snapshot: AnimHistorySnapshot) {
        self.states.clear();
        self.states.push(snapshot);
        self.cursor = 0;
        self.last_record = None;
        self.last_coalesce = false;
    }

    fn can_undo(&self) -> bool {
        self.cursor > 0
    }

    fn can_redo(&self) -> bool {
        self.cursor + 1 < self.states.len()
    }

    fn record(&mut self, snapshot: AnimHistorySnapshot, coalesce: bool) {
        if self.states.is_empty() {
            self.reset(snapshot);
            return;
        }
        if self.states[self.cursor] == snapshot {
            return;
        }
        let now = Instant::now();
        let coalesce_requested = coalesce;
        let coalesce = coalesce
            && self.last_coalesce
            && self.cursor > 0
            && self.cursor + 1 == self.states.len()
            && self.last_record.is_some_and(|last| {
                now.duration_since(last) < std::time::Duration::from_millis(400)
            });
        if coalesce {
            self.states[self.cursor] = snapshot;
            self.last_record = Some(now);
            return;
        }
        if self.can_redo() {
            self.states.truncate(self.cursor + 1);
        }
        self.states.push(snapshot);
        self.cursor = self.states.len() - 1;
        while self.states.len() > self.limit {
            self.states.remove(0);
            self.cursor -= 1;
        }
        self.last_record = Some(now);
        self.last_coalesce = coalesce_requested;
    }

    fn undo(&mut self) -> Option<AnimHistorySnapshot> {
        if !self.can_undo() {
            return None;
        }
        self.cursor -= 1;
        self.last_record = None;
        self.last_coalesce = false;
        Some(self.states[self.cursor].clone())
    }

    fn redo(&mut self) -> Option<AnimHistorySnapshot> {
        if !self.can_redo() {
            return None;
        }
        self.cursor += 1;
        self.last_record = None;
        self.last_coalesce = false;
        Some(self.states[self.cursor].clone())
    }

    fn undo_steps(&self) -> usize {
        self.cursor
    }

    fn redo_steps(&self) -> usize {
        self.states.len().saturating_sub(self.cursor + 1)
    }
}

pub(crate) struct AnimEditorState {
    pub(crate) visible: bool,
    pub(crate) character_path: Option<String>,
    pub(crate) character: Option<Arc<CharacterAsset>>,
    pub(crate) clip_index: usize,
    pub(crate) working_pose: Vec<Transform>,
    pub(crate) current_time: f32,
    pub(crate) playing: bool,
    pub(crate) looping: bool,
    pub(crate) selected_bone: Option<usize>,
    pub(crate) selected_key: Option<(usize, usize)>,
    pub(crate) gizmo_mode: AnimGizmoMode,
    pub(crate) show_mesh: bool,
    pub(crate) show_rig: bool,
    pub(crate) auto_key: bool,
    pub(crate) viewport_rect: Option<egui::Rect>,
    pub(crate) pixels: [u32; 2],
    pub(crate) needs_frame: bool,
    last_tick: Option<Instant>,
    last_selection: Option<(Option<EntityId>, Option<String>)>,
    gizmo_drag: Option<AnimGizmoDrag>,
    key_drag: Option<AnimKeyDrag>,
    history: AnimHistory,
}

impl Default for AnimEditorState {
    fn default() -> Self {
        Self {
            visible: false,
            character_path: None,
            character: None,
            clip_index: 0,
            working_pose: Vec::new(),
            current_time: 0.0,
            playing: false,
            looping: true,
            selected_bone: None,
            selected_key: None,
            gizmo_mode: AnimGizmoMode::Move,
            show_mesh: true,
            show_rig: true,
            auto_key: false,
            viewport_rect: None,
            pixels: [640, 480],
            needs_frame: false,
            last_tick: None,
            last_selection: None,
            gizmo_drag: None,
            key_drag: None,
            history: AnimHistory::default(),
        }
    }
}

impl AnimEditorState {
    pub(crate) fn begin_frame(&mut self) {
        self.visible = false;
    }

    fn clip(&self) -> Option<&AnimationClip> {
        self.character
            .as_ref()
            .and_then(|asset| asset.animations.get(self.clip_index))
    }

    fn resample(&mut self) {
        let time = self.current_time;
        let clip_index = self.clip_index;
        if let Some(asset) = self.character.as_ref() {
            self.working_pose = asset
                .animations
                .get(clip_index)
                .map(|clip| clip.sample_pose(&asset.skeleton, time))
                .unwrap_or_else(|| asset.skeleton.bind_pose_local_transforms());
        }
    }

    fn load_character(&mut self, path: &str) -> Result<(), String> {
        let asset = load_character_cached(Path::new("."), path)
            .map_err(|error| format!("Could not load {path}: {error}"))?;
        self.character_path = Some(path.to_owned());
        self.actor_reset(asset);
        Ok(())
    }

    pub(crate) fn reload_open_character(&mut self) {
        let Some(path) = self.character_path.clone() else {
            return;
        };
        match load_character_cached(Path::new("."), &path) {
            Ok(asset) => self.actor_reset(asset),
            Err(_) => {
                self.character = None;
                self.character_path = None;
                self.last_selection = None;
                self.history = AnimHistory::default();
            }
        }
    }

    fn actor_reset(&mut self, asset: Arc<CharacterAsset>) {
        self.clip_index = 0;
        self.current_time = 0.0;
        self.playing = false;
        self.selected_bone = (!asset.skeleton.bones.is_empty()).then_some(0);
        self.selected_key = None;
        self.gizmo_drag = None;
        self.key_drag = None;
        self.working_pose = asset
            .animations
            .get(self.clip_index)
            .map(|clip| clip.sample_pose(&asset.skeleton, 0.0))
            .unwrap_or_else(|| asset.skeleton.bind_pose_local_transforms());
        self.character = Some(asset);
        self.needs_frame = true;
        self.reset_history();
    }

    fn snapshot(&self) -> Option<AnimHistorySnapshot> {
        let asset = self.character.as_ref()?;
        Some(AnimHistorySnapshot {
            animations: asset.animations.clone(),
            working_pose: self.working_pose.clone(),
            clip_index: self.clip_index,
            current_time: self.current_time,
            selected_bone: self.selected_bone,
            selected_key: self.selected_key,
        })
    }

    fn reset_history(&mut self) {
        if let Some(snapshot) = self.snapshot() {
            self.history.reset(snapshot);
        } else {
            self.history = AnimHistory::default();
        }
    }

    pub(crate) fn record_history(&mut self, coalesce: bool) {
        if let Some(snapshot) = self.snapshot() {
            self.history.record(snapshot, coalesce);
        }
    }

    pub(crate) fn can_undo(&self) -> bool {
        self.history.can_undo()
    }

    pub(crate) fn can_redo(&self) -> bool {
        self.history.can_redo()
    }

    pub(crate) fn undo_steps(&self) -> usize {
        self.history.undo_steps()
    }

    pub(crate) fn redo_steps(&self) -> usize {
        self.history.redo_steps()
    }

    pub(crate) fn undo(&mut self) -> bool {
        let Some(snapshot) = self.history.undo() else {
            return false;
        };
        self.restore_snapshot(snapshot);
        true
    }

    pub(crate) fn redo(&mut self) -> bool {
        let Some(snapshot) = self.history.redo() else {
            return false;
        };
        self.restore_snapshot(snapshot);
        true
    }

    fn restore_snapshot(&mut self, snapshot: AnimHistorySnapshot) {
        if let Some(asset) = self.character.as_mut() {
            Arc::make_mut(asset).animations = snapshot.animations;
        }
        self.working_pose = snapshot.working_pose;
        self.clip_index = snapshot.clip_index;
        self.current_time = snapshot.current_time;
        self.selected_bone = snapshot.selected_bone;
        self.selected_key = snapshot.selected_key;
        self.playing = false;
        self.last_tick = None;
        self.needs_frame = true;
    }
}

fn track_has_key(clip: &AnimationClip, bone_index: usize, time: f32) -> bool {
    clip.tracks
        .iter()
        .find(|track| track.bone_index == bone_index)
        .is_some_and(|track| {
            track
                .keys
                .iter()
                .any(|key| (key.time - time).abs() <= 0.008)
        })
}

fn track_key_times(clip: &AnimationClip, bone_index: usize) -> Vec<f32> {
    clip.tracks
        .iter()
        .find(|track| track.bone_index == bone_index)
        .map(|track| track.keys.iter().map(|key| key.time).collect())
        .unwrap_or_default()
}

/// Draw the hierarchy used by the Animation Editor bone sidebar.
fn common_bone_prefix(bones: &[Bone]) -> String {
    let Some(first) = bones.first() else {
        return String::new();
    };
    let mut end = first.name.len();
    for bone in bones.iter().skip(1) {
        end = end.min(common_prefix_len(&first.name, &bone.name));
    }
    let prefix = &first.name[..end];
    prefix
        .rfind('_')
        .map(|index| prefix[..=index].to_owned())
        .unwrap_or_default()
}

fn common_prefix_len(left: &str, right: &str) -> usize {
    left.chars()
        .zip(right.chars())
        .take_while(|(left, right)| left == right)
        .map(|(character, _)| character.len_utf8())
        .sum()
}

fn draw_bone_tree(
    ui: &mut egui::Ui,
    bones: &[Bone],
    children: &[Vec<usize>],
    index: usize,
    selected: &mut Option<usize>,
    visited: &mut HashSet<usize>,
    depth: usize,
) {
    if !visited.insert(index) {
        return;
    }
    let Some(bone) = bones.get(index) else {
        return;
    };
    ui.horizontal(|ui| {
        ui.add_space(depth as f32 * 9.0);
        if ui
            .selectable_label(*selected == Some(index), bone.name.clone())
            .clicked()
        {
            *selected = Some(index);
        }
    });
    for child in &children[index] {
        draw_bone_tree(ui, bones, children, *child, selected, visited, depth + 1);
    }
}

impl EditorApp {
    pub(crate) fn animation_editor_ui(&mut self, ui: &mut egui::Ui) {
        self.anim_editor.visible = true;
        if ui.rect_contains_pointer(ui.max_rect()) && ui.input(|input| input.pointer.any_pressed())
        {
            ui.ctx().memory_mut(|memory| memory.stop_text_input());
            self.focused_panel = EditorPanel::Viewport;
        }
        self.sync_animation_editor_selection();
        if self.anim_editor.needs_frame {
            self.frame_animation_editor();
        }
        self.advance_animation_editor();
        self.anim_editor_toolbar(ui);
        if self.anim_editor.character.is_none() {
            ui.add_space(30.0);
            ui.centered_and_justified(|ui| {
                ui.label(
                    egui::RichText::new(
                        "Select a .nutchar character, or click Open in Animation Editor.",
                    )
                    .weak(),
                );
            });
            return;
        }

        let available = ui.available_size();
        let sidebar_width = 210.0;
        let viewport_height = (available.y * 0.61).clamp(120.0, (available.y - 150.0).max(120.0));
        egui::Panel::top("anim-editor-upper")
            .resizable(false)
            .exact_size(viewport_height)
            .frame(egui::Frame::NONE)
            .show(ui, |ui| {
                ui.horizontal_top(|ui| {
                    ui.allocate_ui_with_layout(
                        egui::vec2(sidebar_width, viewport_height),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            egui::Frame::NONE
                                .fill(egui::Color32::from_rgb(24, 26, 30))
                                .inner_margin(8.0)
                                .show(ui, |ui| self.anim_editor_sidebar(ui));
                        },
                    );
                    ui.separator();
                    let viewport_width = ui.available_width().max(180.0);
                    ui.allocate_ui_with_layout(
                        egui::vec2(viewport_width, viewport_height),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| self.anim_editor_viewport(ui),
                    );
                });
            });
        ui.separator();
        self.anim_editor_timeline(ui);
    }
    fn sync_animation_editor_selection(&mut self) {
        let selection = (
            self.selected_entity,
            if self.inspector_asset_focus {
                self.assets_selected.clone()
            } else {
                None
            },
        );
        if self.anim_editor.last_selection.as_ref() == Some(&selection) {
            return;
        }
        self.anim_editor.last_selection = Some(selection.clone());

        let scene_character = self.selected_entity.and_then(|id| {
            let entity = self.scene.find_by_id(id)?;
            self.scene
                .world()
                .get::<&CharacterComponent>(entity)
                .ok()
                .map(|component| component.character_path.clone())
        });
        let asset_character = selection
            .1
            .filter(|path| path.to_ascii_lowercase().ends_with(".nutchar"));
        let Some(path) = scene_character.or(asset_character) else {
            return;
        };
        if self.anim_editor.character_path.as_deref() == Some(path.as_str()) {
            return;
        }
        match self.anim_editor.load_character(&path) {
            Ok(()) => self.logs.info(format!("[AnimEditor] Editing {path}")),
            Err(error) => self.logs.error(format!("[AnimEditor] {error}")),
        }
    }

    pub(crate) fn open_animation_editor_for_character(&mut self, path: &str) {
        match self.anim_editor.load_character(path) {
            Ok(()) => {
                self.logs.info(format!("[AnimEditor] Editing {path}"));
                let selection = (self.selected_entity, self.assets_selected.clone());
                self.anim_editor.last_selection = Some(selection);
                self.focus_tab(Tab::AnimationEditor);
            }
            Err(error) => self.logs.error(format!("[AnimEditor] {error}")),
        }
    }

    fn frame_animation_editor(&mut self) {
        let Some(asset) = self.anim_editor.character.as_ref() else {
            self.anim_editor.needs_frame = false;
            return;
        };
        let center = (asset.mesh.aabb_min + asset.mesh.aabb_max) * 0.5;
        let radius = ((asset.mesh.aabb_max - asset.mesh.aabb_min).length() * 0.5).max(0.25);
        let fov = DEFAULT_FOV_Y.max(0.05);
        self.anim_camera.target = center;
        self.anim_camera.distance = (radius / (fov * 0.5).tan() * 1.35)
            .clamp(self.anim_camera.min_distance, self.anim_camera.max_distance);
        self.anim_editor.needs_frame = false;
    }

    fn advance_animation_editor(&mut self) {
        if !self.anim_editor.playing {
            self.anim_editor.last_tick = None;
            return;
        }
        let Some(clip) = self.anim_editor.clip() else {
            self.anim_editor.playing = false;
            return;
        };
        let duration = clip.duration.max(0.1);
        let looping = self.anim_editor.looping || clip.looping;
        let now = Instant::now();
        let dt = self
            .anim_editor
            .last_tick
            .map(|last| now.duration_since(last).as_secs_f32().clamp(0.0, 0.1))
            .unwrap_or(1.0 / 60.0);
        self.anim_editor.last_tick = Some(now);
        self.anim_editor.current_time += dt;
        if self.anim_editor.current_time >= duration {
            if looping {
                self.anim_editor.current_time %= duration;
            } else {
                self.anim_editor.current_time = duration;
                self.anim_editor.playing = false;
            }
        }
        self.anim_editor.resample();
    }

    fn anim_editor_toolbar(&mut self, ui: &mut egui::Ui) {
        let characters = self
            .asset_catalog
            .all_characters()
            .iter()
            .map(|entry| (entry.relative_path.clone(), entry.name.clone()))
            .collect::<Vec<_>>();
        let mut chosen_character: Option<String> = None;
        let current_character = self
            .anim_editor
            .character_path
            .clone()
            .unwrap_or_else(|| "Select Character".to_owned());
        ui.horizontal(|ui| {
            ui.strong("Animation Editor");
            ui.separator();
            egui::ComboBox::from_id_salt("anim-editor-character")
                .selected_text(
                    Path::new(&current_character)
                        .file_name()
                        .and_then(|name| name.to_str())
                        .unwrap_or(&current_character),
                )
                .show_ui(ui, |ui| {
                    for (path, name) in &characters {
                        if ui
                            .selectable_label(current_character == *path, name)
                            .clicked()
                        {
                            chosen_character = Some(path.clone());
                        }
                    }
                });
            ui.separator();
            let clip_names = self
                .anim_editor
                .character
                .as_ref()
                .map(|asset| {
                    asset
                        .animations
                        .iter()
                        .map(|clip| clip.name.clone())
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            let mut clip_choice = self.anim_editor.clip_index;
            egui::ComboBox::from_id_salt("anim-editor-clip")
                .selected_text(
                    clip_names
                        .get(clip_choice)
                        .cloned()
                        .unwrap_or_else(|| "No Clip".to_owned()),
                )
                .show_ui(ui, |ui| {
                    for (index, name) in clip_names.iter().enumerate() {
                        ui.selectable_value(&mut clip_choice, index, name);
                    }
                });
            if clip_choice != self.anim_editor.clip_index {
                self.anim_editor.clip_index = clip_choice;
                self.anim_editor.current_time = 0.0;
                self.anim_editor.selected_key = None;
                self.anim_editor.resample();
            }
            let mut clip_name_changed = false;
            if let Some(asset) = self.anim_editor.character.as_mut().map(Arc::make_mut) {
                if let Some(clip) = asset.animations.get_mut(self.anim_editor.clip_index) {
                    ui.label("Name");
                    clip_name_changed |= ui.text_edit_singleline(&mut clip.name).changed();
                }
            }
            if clip_name_changed {
                self.anim_save_character();
                self.anim_editor.record_history(true);
            }
            let mut action = None;
            if ui.button("+ New").clicked() {
                action = Some(0);
            }
            if ui.button("Duplicate").clicked() {
                action = Some(1);
            }
            if ui.button("Delete").clicked() {
                action = Some(2);
            }
            if let Some(action) = action {
                match action {
                    0 => self.anim_new_clip(),
                    1 => self.anim_duplicate_clip(),
                    _ => self.anim_delete_clip(),
                }
            }
            ui.separator();
            let can_undo = self.anim_editor.can_undo();
            if ui
                .add_enabled(can_undo, egui::Button::new("Undo").shortcut_text("Ctrl+Z"))
                .clicked()
            {
                self.anim_undo();
            }
            let can_redo = self.anim_editor.can_redo();
            if ui
                .add_enabled(
                    can_redo,
                    egui::Button::new("Redo").shortcut_text("Ctrl+Shift+Z"),
                )
                .clicked()
            {
                self.anim_redo();
            }
            ui.separator();
            for mode in AnimGizmoMode::ALL {
                ui.selectable_value(&mut self.anim_editor.gizmo_mode, mode, mode.label());
            }
        });
        if let Some(path) = chosen_character {
            self.open_animation_editor_for_character(&path);
        }
    }

    fn anim_editor_sidebar(&mut self, ui: &mut egui::Ui) {
        ui.checkbox(&mut self.anim_editor.show_mesh, "Mesh");
        let rig_label = if self.anim_editor.show_rig {
            "Rig [on]"
        } else {
            "Rig"
        };
        if ui
            .selectable_label(self.anim_editor.show_rig, rig_label)
            .clicked()
        {
            self.anim_editor.show_rig = !self.anim_editor.show_rig;
            self.anim_editor.gizmo_drag = None;
        }
        ui.checkbox(&mut self.anim_editor.auto_key, "Auto-Key");
        if ui.button("Reset Pose").clicked() {
            self.anim_reset_bone_bind();
        }
        ui.add_space(6.0);
        ui.label(egui::RichText::new("Bone Hierarchy").strong());
        let bones = self
            .anim_editor
            .character
            .as_ref()
            .map(|asset| asset.skeleton.bones.clone())
            .unwrap_or_default();
        let mut children = vec![Vec::new(); bones.len()];
        let mut roots = Vec::new();
        for (index, bone) in bones.iter().enumerate() {
            if let Some(parent) = bone.parent_index.filter(|parent| *parent < bones.len()) {
                children[parent].push(index);
            } else {
                roots.push(index);
            }
        }
        let mut selected = self.anim_editor.selected_bone;
        let mut visited = HashSet::new();
        egui::ScrollArea::vertical()
            .id_salt("anim-editor-bones")
            .max_height(230.0)
            .show(ui, |ui| {
                for root in roots {
                    draw_bone_tree(ui, &bones, &children, root, &mut selected, &mut visited, 0);
                }
            });
        if selected != self.anim_editor.selected_bone {
            self.anim_editor.selected_bone = selected;
            self.anim_editor.selected_key = None;
        }
        ui.separator();
        let Some(index) = self.anim_editor.selected_bone else {
            ui.weak("Click a bone in the tree or viewport.");
            return;
        };
        let Some(mut transform) = self.anim_editor.working_pose.get(index).copied() else {
            return;
        };
        if ui.button("Key Bone (K)").clicked() {
            self.anim_key_bones(Some(index));
        }
        let mut position_changed = false;
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Position").strong());
            position_changed |= ui
                .add(egui::DragValue::new(&mut transform.position.x).speed(0.01))
                .changed();
            position_changed |= ui
                .add(egui::DragValue::new(&mut transform.position.y).speed(0.01))
                .changed();
            position_changed |= ui
                .add(egui::DragValue::new(&mut transform.position.z).speed(0.01))
                .changed();
        });
        let mut rotation_changed = false;
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Rot (deg)").strong());
            rotation_changed |= ui
                .add(egui::DragValue::new(&mut transform.rotation_euler_deg.x).speed(0.25))
                .changed();
            rotation_changed |= ui
                .add(egui::DragValue::new(&mut transform.rotation_euler_deg.y).speed(0.25))
                .changed();
            rotation_changed |= ui
                .add(egui::DragValue::new(&mut transform.rotation_euler_deg.z).speed(0.25))
                .changed();
        });
        let mut scale_changed = false;
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Scale").strong());
            scale_changed |= ui
                .add(egui::DragValue::new(&mut transform.scale.x).speed(0.01))
                .changed();
            scale_changed |= ui
                .add(egui::DragValue::new(&mut transform.scale.y).speed(0.01))
                .changed();
            scale_changed |= ui
                .add(egui::DragValue::new(&mut transform.scale.z).speed(0.01))
                .changed();
        });
        if position_changed || rotation_changed || scale_changed {
            if let Some(slot) = self.anim_editor.working_pose.get_mut(index) {
                *slot = transform;
            }
            if self.anim_editor.auto_key {
                self.anim_key_bones(Some(index));
            }
            self.anim_editor.record_history(true);
        }
        if let Some(bone) = bones.get(index) {
            ui.small(bone.name.clone());
        }

        let prefix = common_bone_prefix(&bones);
        egui::CollapsingHeader::new("All Bone Transforms")
            .id_salt("anim-editor-all-bone-transforms")
            .default_open(false)
            .show(ui, |ui| {
                ui.small("Position, rotation (degrees) and scale for every imported bone.");
                let mut changes = Vec::new();
                egui::ScrollArea::both()
                    .id_salt("anim-editor-all-bone-transforms-scroll")
                    .max_height(220.0)
                    .show(ui, |ui| {
                        egui::Grid::new("anim-editor-all-bone-transforms-grid")
                            .num_columns(4)
                            .spacing([4.0, 3.0])
                            .show(ui, |ui| {
                                ui.label(egui::RichText::new("Bone").strong());
                                ui.label(egui::RichText::new("Position x/y/z").strong());
                                ui.label(egui::RichText::new("Rotation x/y/z").strong());
                                ui.label(egui::RichText::new("Scale x/y/z").strong());
                                ui.end_row();
                                for (bone_index, bone) in bones.iter().enumerate() {
                                    let Some(mut transform) =
                                        self.anim_editor.working_pose.get(bone_index).copied()
                                    else {
                                        continue;
                                    };
                                    let display = bone
                                        .name
                                        .strip_prefix(&prefix)
                                        .unwrap_or(&bone.name)
                                        .to_owned();
                                    ui.label(egui::RichText::new(display).small())
                                        .on_hover_text(&bone.name);
                                    let mut changed = false;
                                    for axis in 0..3 {
                                        changed |= ui
                                            .add_sized(
                                                [44.0, 18.0],
                                                egui::DragValue::new(&mut transform.position[axis])
                                                    .speed(0.01)
                                                    .max_decimals(2),
                                            )
                                            .changed();
                                    }
                                    for axis in 0..3 {
                                        changed |= ui
                                            .add_sized(
                                                [44.0, 18.0],
                                                egui::DragValue::new(
                                                    &mut transform.rotation_euler_deg[axis],
                                                )
                                                .speed(0.25)
                                                .max_decimals(2),
                                            )
                                            .changed();
                                    }
                                    for axis in 0..3 {
                                        changed |= ui
                                            .add_sized(
                                                [44.0, 18.0],
                                                egui::DragValue::new(&mut transform.scale[axis])
                                                    .speed(0.01)
                                                    .max_decimals(3),
                                            )
                                            .changed();
                                    }
                                    ui.end_row();
                                    if changed {
                                        changes.push((bone_index, transform));
                                    }
                                }
                            });
                    });
                if !changes.is_empty() {
                    for (bone_index, transform) in changes {
                        if let Some(slot) = self.anim_editor.working_pose.get_mut(bone_index) {
                            *slot = transform;
                        }
                        if self.anim_editor.auto_key {
                            self.anim_key_bones(Some(bone_index));
                        }
                    }
                    self.anim_editor.record_history(true);
                }
            });
    }

    fn anim_editor_viewport(&mut self, ui: &mut egui::Ui) {
        let available = ui.available_size();
        if available.x < 8.0 || available.y < 8.0 {
            return;
        }
        let (rect, response) = ui.allocate_exact_size(available, egui::Sense::click_and_drag());
        self.anim_editor.viewport_rect = Some(rect);
        let pixels_per_point = ui.ctx().pixels_per_point();
        let desired_width = (rect.width() * pixels_per_point).round().max(1.0) as u32;
        let desired_height = (rect.height() * pixels_per_point).round().max(1.0) as u32;
        let texture = if let (Some(gpu), Some(offscreen)) =
            (self.gpu.as_mut(), self.anim_offscreen.as_mut())
        {
            if desired_width != offscreen.width() || desired_height != offscreen.height() {
                offscreen.resize(
                    &gpu.device,
                    &mut gpu.egui_renderer,
                    desired_width,
                    desired_height,
                );
            }
            self.anim_editor.pixels = [offscreen.width(), offscreen.height()];
            Some((
                offscreen.texture_id(),
                offscreen.width(),
                offscreen.height(),
            ))
        } else {
            None
        };
        let Some((texture_id, width, height)) = texture else {
            ui.centered_and_justified(|ui| ui.label("GPU unavailable"));
            return;
        };
        ui.painter().image(
            texture_id,
            rect,
            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            egui::Color32::WHITE,
        );
        ui.painter().rect_stroke(
            rect,
            egui::CornerRadius::ZERO,
            egui::Stroke::new(1.0, egui::Color32::from_rgb(70, 75, 86)),
            egui::StrokeKind::Inside,
        );
        self.anim_editor_camera_navigation(ui, &response);
        self.anim_editor_viewport_overlay(ui, rect, &response, width, height);
    }

    fn anim_editor_camera_navigation(&mut self, ui: &mut egui::Ui, response: &egui::Response) {
        let (secondary_down, middle_down, shift) = ui.input(|input| {
            (
                input.pointer.button_down(egui::PointerButton::Secondary),
                input.pointer.button_down(egui::PointerButton::Middle),
                input.modifiers.shift,
            )
        });
        if response.dragged_by(egui::PointerButton::Secondary)
            || response.dragged_by(egui::PointerButton::Middle)
        {
            let delta = response.drag_delta();
            if (!secondary_down && middle_down) || (secondary_down && shift) {
                let mut camera = Camera::default();
                self.anim_camera.apply(&mut camera);
                let distance = (camera.target - camera.position).length().max(0.2);
                let (_, right, up) = camera.basis();
                let world_per_point = match camera.projection {
                    ProjectionMode::Perspective { fov_y, .. } => {
                        2.0 * distance * (fov_y * 0.5).tan() / response.rect.height().max(1.0)
                    }
                    ProjectionMode::Orthographic { size, .. } => {
                        size / response.rect.height().max(1.0)
                    }
                };
                let pan = -right * delta.x * world_per_point + up * delta.y * world_per_point;
                self.anim_camera.target += pan;
            } else {
                self.anim_camera.orbit(delta.x, delta.y);
            }
        }
        if response.hovered() {
            let scroll = ui.ctx().input(|input| input.smooth_scroll_delta.y);
            if scroll.abs() > f32::EPSILON {
                const POINTS_PER_SCROLL_LINE: f32 = 40.0;
                self.anim_camera.zoom(scroll / POINTS_PER_SCROLL_LINE);
            }
            if !ui.ctx().egui_wants_keyboard_input()
                && ui.input(|input| input.key_pressed(egui::Key::F))
            {
                self.frame_animation_editor();
            }
        }
        if response.clicked() {
            ui.ctx().memory_mut(|memory| memory.stop_text_input());
        }
    }

    fn anim_editor_viewport_overlay(
        &mut self,
        ui: &mut egui::Ui,
        rect: egui::Rect,
        response: &egui::Response,
        width: u32,
        height: u32,
    ) {
        let Some(asset) = self.anim_editor.character.as_ref() else {
            return;
        };
        let pose = self.anim_editor.working_pose.clone();
        let skeleton = asset.skeleton.clone();
        let bones = skeleton.bones.clone();
        let Some(clip) = asset.animations.get(self.anim_editor.clip_index).cloned() else {
            return;
        };
        let mut camera = Camera::default();
        self.anim_camera.apply(&mut camera);
        let aspect = width as f32 / height.max(1) as f32;
        let view_proj = camera.view_proj(aspect);
        let global = skeleton.compute_global_bone_matrices(&pose);
        let painter = ui.painter().with_clip_rect(rect);
        let mut selected = self.anim_editor.selected_bone;

        if self.anim_editor.show_rig {
            for (index, bone) in bones.iter().enumerate() {
                let Some(matrix) = global.get(index) else {
                    continue;
                };
                let joint = matrix.w_axis.truncate();
                let Some(point) = project_point(&view_proj, rect, joint) else {
                    continue;
                };
                if track_has_key(&clip, index, self.anim_editor.current_time) {
                    painter.circle_stroke(
                        point,
                        7.0,
                        egui::Stroke::new(2.0, egui::Color32::from_rgb(90, 225, 130)),
                    );
                }
                if selected == Some(index) {
                    painter.circle_stroke(
                        point,
                        10.0,
                        egui::Stroke::new(2.0, egui::Color32::from_rgb(255, 225, 60)),
                    );
                }
                let _ = bone;
            }
        }

        if !self.anim_editor.show_rig {
            return;
        }

        let mut drag = self.anim_editor.gizmo_drag;
        if let Some(index) = selected {
            if let Some(origin) = global.get(index).map(|matrix| matrix.w_axis.truncate()) {
                let radius = animation_gizmo_scale(&camera, origin);
                let tips = [
                    project_point(&view_proj, rect, origin + Vec3::X * radius),
                    project_point(&view_proj, rect, origin + Vec3::Y * radius),
                    project_point(&view_proj, rect, origin + Vec3::Z * radius),
                ];
                let origin_screen = project_point(&view_proj, rect, origin);
                let hover = if let Some(drag) = drag {
                    Some(drag.axis)
                } else {
                    origin_screen.and_then(|origin_screen| {
                        hit_animation_gizmo(
                            ui.ctx().pointer_hover_pos(),
                            origin_screen,
                            &tips,
                            self.anim_editor.gizmo_mode,
                            &view_proj,
                            rect,
                            origin,
                            radius,
                        )
                    })
                };
                draw_animation_gizmo(
                    &painter,
                    &view_proj,
                    rect,
                    origin,
                    radius,
                    self.anim_editor.gizmo_mode,
                    &tips,
                    hover,
                );

                let primary_down = ui.input(|input| input.pointer.primary_down());
                let primary_pressed =
                    ui.input(|input| input.pointer.button_pressed(egui::PointerButton::Primary));
                if let Some(drag_state) = drag {
                    if primary_down {
                        if let Some(pointer) = ui.ctx().pointer_interact_pos() {
                            apply_animation_gizmo_drag(
                                &mut self.anim_editor.working_pose,
                                drag_state,
                                pointer,
                            );
                        }
                    } else {
                        if self.anim_editor.auto_key {
                            self.anim_key_bones(Some(index));
                        }
                        self.anim_editor.record_history(true);
                        drag = None;
                    }
                } else if primary_pressed && response.contains_pointer() {
                    if let (Some(pointer), Some(origin_screen)) =
                        (ui.ctx().pointer_interact_pos(), origin_screen)
                    {
                        if let Some(axis) = hit_animation_gizmo(
                            Some(pointer),
                            origin_screen,
                            &tips,
                            self.anim_editor.gizmo_mode,
                            &view_proj,
                            rect,
                            origin,
                            radius,
                        ) {
                            let axis_screen = tips
                                .get(axis)
                                .and_then(|point| *point)
                                .map(|tip| tip - origin_screen)
                                .unwrap_or_default();
                            drag = Some(AnimGizmoDrag {
                                bone: index,
                                mode: self.anim_editor.gizmo_mode,
                                axis,
                                origin_screen,
                                axis_screen,
                                start_value: if matches!(
                                    self.anim_editor.gizmo_mode,
                                    AnimGizmoMode::Rotate
                                ) {
                                    let offset = pointer - origin_screen;
                                    offset.y.atan2(offset.x)
                                } else {
                                    screen_parameter(pointer, origin_screen, axis_screen)
                                },
                                start_transform: self.anim_editor.working_pose[index],
                            });
                        } else if let Some(ray) =
                            animation_pointer_ray(&camera, rect, pointer, aspect)
                        {
                            let hit = skeleton.pick_bone(
                                &self.anim_editor.working_pose,
                                Mat4::IDENTITY,
                                ray,
                            );
                            let hit = hit.map(|(index, _)| index).or_else(|| {
                                nearest_bone_to_pointer(
                                    &skeleton, &global, &view_proj, rect, pointer,
                                )
                            });
                            if let Some(index) = hit {
                                selected = Some(index);
                                self.anim_editor.selected_key = None;
                            }
                        }
                    }
                }
            }
        }

        self.anim_editor.gizmo_drag = drag;
        if selected != self.anim_editor.selected_bone {
            self.anim_editor.selected_bone = selected;
        }
    }
}

impl EditorApp {
    fn anim_editor_timeline(&mut self, ui: &mut egui::Ui) {
        let Some(asset) = self.anim_editor.character.as_ref() else {
            return;
        };
        let bones = asset.skeleton.bones.clone();
        let Some(clip) = asset.animations.get(self.anim_editor.clip_index).cloned() else {
            ui.weak("This character has no animation clip. Add one to start keying.");
            return;
        };
        let duration = clip.duration.max(0.1);
        let mut duration_edit = duration;
        let mut fps_edit = clip.fps.max(1.0);
        ui.horizontal_wrapped(|ui| {
            if ui.button("|< 0.0s").clicked() {
                self.anim_editor.current_time = 0.0;
                self.anim_editor.playing = false;
                self.anim_editor.resample();
            }
            if ui
                .button(if self.anim_editor.playing {
                    "Pause"
                } else {
                    "Play"
                })
                .clicked()
            {
                self.anim_editor.playing = !self.anim_editor.playing;
                self.anim_editor.last_tick = None;
            }
            if ui.button("Stop").clicked() {
                self.anim_editor.playing = false;
                self.anim_editor.current_time = 0.0;
                self.anim_editor.resample();
            }
            ui.checkbox(&mut self.anim_editor.looping, "Loop");
            ui.separator();
            ui.monospace(format!(
                "Time: {:.2}s / {:.2}s",
                self.anim_editor.current_time, duration
            ));
            ui.label("Duration");
            let duration_changed = ui
                .add(
                    egui::DragValue::new(&mut duration_edit)
                        .speed(0.01)
                        .range(0.1..=3600.0),
                )
                .changed();
            ui.label("FPS");
            let fps_changed = ui
                .add(
                    egui::DragValue::new(&mut fps_edit)
                        .speed(0.5)
                        .range(1.0..=240.0),
                )
                .changed();
            if duration_changed || fps_changed {
                if let Some(asset) = self.anim_editor.character.as_mut().map(Arc::make_mut) {
                    if let Some(clip) = asset.animations.get_mut(self.anim_editor.clip_index) {
                        clip.duration = duration_edit.max(0.1);
                        clip.fps = fps_edit.max(1.0);
                    }
                }
                self.anim_editor.current_time = self
                    .anim_editor
                    .current_time
                    .clamp(0.0, duration_edit.max(0.1));
                self.anim_editor.resample();
                self.anim_save_character();
                self.anim_editor.record_history(true);
            }
            ui.separator();
            if ui.button("Add / Update Keyframe (K)").clicked() {
                self.anim_key_bones(self.anim_editor.selected_bone);
            }
            if ui
                .add_enabled(
                    self.anim_editor.selected_key.is_some(),
                    egui::Button::new("Delete Selected Key (Del / Backspace)"),
                )
                .clicked()
            {
                self.anim_delete_selected_key();
            }
        });

        if !ui.ctx().egui_wants_keyboard_input() {
            let (key, delete, space) = ui.input(|input| {
                (
                    input.key_pressed(egui::Key::K),
                    input.key_pressed(egui::Key::Delete) || input.key_pressed(egui::Key::Backspace),
                    input.key_pressed(egui::Key::Space),
                )
            });
            if key {
                self.anim_key_bones(self.anim_editor.selected_bone);
            }
            if delete {
                self.anim_delete_selected_key();
            }
            if space {
                self.anim_editor.playing = !self.anim_editor.playing;
                self.anim_editor.last_tick = None;
            }
            let mut requested_mode = None;
            ui.input(|input| {
                if input.key_pressed(egui::Key::Q) {
                    requested_mode = Some(AnimGizmoMode::Select);
                } else if input.key_pressed(egui::Key::W) {
                    requested_mode = Some(AnimGizmoMode::Move);
                } else if input.key_pressed(egui::Key::E) {
                    requested_mode = Some(AnimGizmoMode::Rotate);
                } else if input.key_pressed(egui::Key::R) {
                    requested_mode = Some(AnimGizmoMode::Scale);
                }
            });
            if let Some(mode) = requested_mode {
                self.anim_editor.gizmo_mode = mode;
            }
        }

        let bone_count = bones.len();
        let ruler_height = 24.0;
        let row_height = 19.0;
        let timeline_height = (ruler_height + bone_count as f32 * row_height + 8.0)
            .min(ui.available_height().max(110.0));
        let (rect, response) = ui.allocate_exact_size(
            egui::vec2(ui.available_width().max(320.0), timeline_height),
            egui::Sense::click_and_drag(),
        );
        let label_width = 156.0f32.min(rect.width() * 0.3);
        let track_left = rect.left() + label_width;
        let track_right = rect.right() - 8.0;
        let track_width = (track_right - track_left).max(1.0);
        let painter = ui.painter().with_clip_rect(rect);
        painter.rect_filled(
            rect,
            egui::CornerRadius::ZERO,
            egui::Color32::from_rgb(22, 24, 30),
        );
        painter.rect_filled(
            egui::Rect::from_min_max(
                rect.min,
                egui::pos2(rect.right(), rect.top() + ruler_height),
            ),
            egui::CornerRadius::ZERO,
            egui::Color32::from_rgb(32, 35, 43),
        );
        for tick in 0..=10 {
            let fraction = tick as f32 / 10.0;
            let x = track_left + fraction * track_width;
            let time = fraction * duration;
            painter.line_segment(
                [
                    egui::pos2(x, rect.top() + 4.0),
                    egui::pos2(x, rect.bottom() - 2.0),
                ],
                egui::Stroke::new(1.0, egui::Color32::from_rgb(48, 52, 62)),
            );
            painter.text(
                egui::pos2(x + 3.0, rect.top() + 4.0),
                egui::Align2::LEFT_TOP,
                format!("{time:.1}s"),
                egui::FontId::monospace(10.0),
                egui::Color32::from_gray(165),
            );
        }

        for (index, bone) in bones.iter().enumerate() {
            let row_top = rect.top() + ruler_height + index as f32 * row_height;
            let row_rect = egui::Rect::from_min_max(
                egui::pos2(rect.left(), row_top),
                egui::pos2(rect.right(), row_top + row_height),
            );
            if index == self.anim_editor.selected_bone.unwrap_or(usize::MAX) {
                painter.rect_filled(
                    row_rect,
                    egui::CornerRadius::ZERO,
                    egui::Color32::from_rgb(39, 44, 52),
                );
            } else if index % 2 == 1 {
                painter.rect_filled(
                    row_rect,
                    egui::CornerRadius::ZERO,
                    egui::Color32::from_rgb(26, 29, 35),
                );
            }
            painter.text(
                egui::pos2(rect.left() + 6.0, row_top + row_height * 0.5),
                egui::Align2::LEFT_CENTER,
                bone.name.clone(),
                egui::FontId::proportional(11.0),
                if index == self.anim_editor.selected_bone.unwrap_or(usize::MAX) {
                    egui::Color32::from_rgb(255, 218, 80)
                } else {
                    egui::Color32::from_gray(190)
                },
            );
            let key_times = track_key_times(&clip, index);
            for (key_index, key_time) in key_times.iter().enumerate() {
                let fraction = (*key_time / duration).clamp(0.0, 1.0);
                let center = egui::pos2(
                    track_left + fraction * track_width,
                    row_top + row_height * 0.5,
                );
                let selected_key = self.anim_editor.selected_key == Some((index, key_index));
                let color = if selected_key {
                    egui::Color32::from_rgb(255, 220, 70)
                } else {
                    egui::Color32::from_rgb(120, 210, 255)
                };
                let radius = if selected_key { 6.0 } else { 4.5 };
                painter.add(egui::Shape::convex_polygon(
                    vec![
                        egui::pos2(center.x, center.y - radius),
                        egui::pos2(center.x + radius, center.y),
                        egui::pos2(center.x, center.y + radius),
                        egui::pos2(center.x - radius, center.y),
                    ],
                    color,
                    egui::Stroke::NONE,
                ));
            }
        }
        let playhead_x =
            track_left + (self.anim_editor.current_time / duration).clamp(0.0, 1.0) * track_width;
        painter.line_segment(
            [
                egui::pos2(playhead_x, rect.top()),
                egui::pos2(playhead_x, rect.bottom()),
            ],
            egui::Stroke::new(2.0, egui::Color32::from_rgb(230, 70, 75)),
        );

        let pointer = response.interact_pointer_pos();
        let row_at = |y: f32| -> Option<usize> {
            if y < rect.top() + ruler_height {
                return None;
            }
            let index = ((y - rect.top() - ruler_height) / row_height) as usize;
            (index < bone_count).then_some(index)
        };
        let time_at =
            |x: f32| -> f32 { ((x - track_left) / track_width).clamp(0.0, 1.0) * duration };
        let marker_at = |pointer: egui::Pos2| -> Option<(usize, usize, f32)> {
            let Some(row) = row_at(pointer.y) else {
                return None;
            };
            let key_times = track_key_times(&clip, row);
            key_times
                .iter()
                .enumerate()
                .find(|(_, key_time)| {
                    let fraction = (**key_time / duration).clamp(0.0, 1.0);
                    let x = track_left + fraction * track_width;
                    (pointer.x - x).abs() <= 7.0
                })
                .map(|(key_index, key_time)| (row, key_index, *key_time))
        };

        if response.clicked_by(egui::PointerButton::Primary) {
            if let Some(pointer) = pointer {
                if pointer.x < track_left {
                    self.anim_editor.selected_bone = row_at(pointer.y);
                    self.anim_editor.selected_key = None;
                } else if let Some((bone_index, key_index, key_time)) = marker_at(pointer) {
                    self.anim_editor.selected_bone = Some(bone_index);
                    self.anim_editor.selected_key = Some((bone_index, key_index));
                    self.anim_editor.current_time = key_time;
                    self.anim_editor.playing = false;
                    self.anim_editor.key_drag = Some(AnimKeyDrag);
                    self.anim_editor.resample();
                } else {
                    self.anim_editor.selected_key = None;
                    self.anim_editor.current_time = time_at(pointer.x);
                    self.anim_editor.playing = false;
                    self.anim_editor.resample();
                }
            }
        }
        if response.drag_started_by(egui::PointerButton::Primary) {
            if let Some(pointer) = pointer {
                if let Some((bone_index, key_index, key_time)) = marker_at(pointer) {
                    self.anim_editor.selected_bone = Some(bone_index);
                    self.anim_editor.selected_key = Some((bone_index, key_index));
                    self.anim_editor.current_time = key_time;
                    self.anim_editor.playing = false;
                    self.anim_editor.key_drag = Some(AnimKeyDrag);
                    self.anim_editor.resample();
                } else if pointer.y >= rect.top() + ruler_height {
                    self.anim_editor.current_time = time_at(pointer.x);
                    self.anim_editor.playing = false;
                    self.anim_editor.resample();
                }
            }
        }
        if response.dragged_by(egui::PointerButton::Primary) {
            if let Some(pointer) = pointer {
                if let Some(key_drag) = self.anim_editor.key_drag {
                    if let Some((bone_index, _key_index)) = self.anim_editor.selected_key {
                        let time = time_at(pointer.x);
                        if let Some(asset) = self.anim_editor.character.as_mut().map(Arc::make_mut)
                        {
                            if let Some(clip) =
                                asset.animations.get_mut(self.anim_editor.clip_index)
                            {
                                if let Some(track) = clip
                                    .tracks
                                    .iter_mut()
                                    .find(|track| track.bone_index == bone_index)
                                {
                                    if let Some(key) = track.keys.get_mut(_key_index) {
                                        key.time = time;
                                    }
                                    track
                                        .keys
                                        .sort_by(|left, right| left.time.total_cmp(&right.time));
                                    let new_index = track
                                        .keys
                                        .iter()
                                        .position(|key| (key.time - time).abs() < 1.0e-4)
                                        .unwrap_or(_key_index);
                                    self.anim_editor.selected_key = Some((bone_index, new_index));
                                }
                            }
                        }
                        self.anim_editor.current_time = time;
                        self.anim_editor.resample();
                        let _ = key_drag;
                    }
                } else {
                    self.anim_editor.current_time = time_at(pointer.x);
                    self.anim_editor.playing = false;
                    self.anim_editor.resample();
                }
            }
        }
        if response.drag_stopped_by(egui::PointerButton::Primary) {
            if self.anim_editor.key_drag.take().is_some() {
                self.anim_save_character();
                self.anim_editor.record_history(false);
            }
        }
        if !ui.input(|input| input.pointer.primary_down()) {
            self.anim_editor.key_drag = None;
        }
    }

    fn anim_save_character(&mut self) {
        let Some(path) = self.anim_editor.character_path.clone() else {
            return;
        };
        let Some(asset) = self.anim_editor.character.as_ref() else {
            return;
        };
        match asset.save_to_file(Path::new(&path)) {
            Ok(()) => {
                self.logs.info(format!("[AnimEditor] Saved {path}"));
                invalidate_character_cache(&path);
                self.asset_thumbnails.invalidate_character(&path);
            }
            Err(error) => self
                .logs
                .error(format!("[AnimEditor] Could not save {path}: {error}")),
        }
    }

    pub(crate) fn anim_undo(&mut self) {
        if !self.anim_editor.undo() {
            self.logs.info("[AnimEditor] Nothing to undo");
            return;
        }
        self.anim_save_character();
        self.logs.info(format!(
            "[AnimEditor] Undo ({} undo / {} redo step(s) available)",
            self.anim_editor.undo_steps(),
            self.anim_editor.redo_steps()
        ));
    }

    pub(crate) fn anim_redo(&mut self) {
        if !self.anim_editor.redo() {
            self.logs.info("[AnimEditor] Nothing to redo");
            return;
        }
        self.anim_save_character();
        self.logs.info(format!(
            "[AnimEditor] Redo ({} undo / {} redo step(s) available)",
            self.anim_editor.undo_steps(),
            self.anim_editor.redo_steps()
        ));
    }

    fn anim_key_bones(&mut self, selected: Option<usize>) {
        let time = self.anim_editor.current_time.max(0.0);
        let mut keyed = Vec::new();
        {
            let Some(asset) = self.anim_editor.character.as_mut().map(Arc::make_mut) else {
                return;
            };
            let Some(clip) = asset.animations.get_mut(self.anim_editor.clip_index) else {
                return;
            };
            let bone_indices = selected
                .map(|index| vec![index])
                .unwrap_or_else(|| (0..asset.skeleton.bones.len()).collect());
            for index in bone_indices {
                let Some(bone) = asset.skeleton.bones.get(index) else {
                    continue;
                };
                let Some(transform) = self.anim_editor.working_pose.get(index).copied() else {
                    continue;
                };
                clip.insert_or_update_key(index, &bone.name, time, transform);
                keyed.push(bone.name.clone());
            }
        }
        if keyed.is_empty() {
            return;
        }
        self.anim_editor.record_history(true);
        self.anim_save_character();
        if let Some(index) = selected {
            if let Some(asset) = self.anim_editor.character.as_ref() {
                if let Some(clip) = asset.animations.get(self.anim_editor.clip_index) {
                    let key_index = clip
                        .tracks
                        .iter()
                        .find(|track| track.bone_index == index)
                        .and_then(|track| {
                            track
                                .keys
                                .iter()
                                .position(|key| (key.time - time).abs() < 1.0e-4)
                        });
                    self.anim_editor.selected_key = key_index.map(|key| (index, key));
                }
            }
        }
        for name in keyed {
            self.logs.info(format!(
                "[AnimEditor] Keyframed bone '{name}' at t = {time:.3}s"
            ));
        }
    }

    fn anim_delete_selected_key(&mut self) {
        let Some((bone_index, key_index)) = self.anim_editor.selected_key else {
            return;
        };
        let Some(asset) = self.anim_editor.character.as_mut().map(Arc::make_mut) else {
            return;
        };
        let bone_name = asset
            .skeleton
            .bones
            .get(bone_index)
            .map(|bone| bone.name.clone())
            .unwrap_or_default();
        let removed = asset
            .animations
            .get_mut(self.anim_editor.clip_index)
            .is_some_and(|clip| clip.delete_key(bone_index, key_index));
        if removed {
            self.anim_editor.selected_key = None;
            self.anim_editor.resample();
            self.anim_editor.record_history(false);
            self.anim_save_character();
            self.logs.info(format!(
                "[AnimEditor] Deleted keyframe on bone '{bone_name}'"
            ));
        }
    }

    fn anim_new_clip(&mut self) {
        let Some(asset) = self.anim_editor.character.as_mut().map(Arc::make_mut) else {
            return;
        };
        let name = format!("New Animation {}", asset.animations.len() + 1);
        let mut clip = AnimationClip {
            name,
            ..AnimationClip::default()
        };
        for (index, bone) in asset.skeleton.bones.iter().enumerate() {
            clip.insert_or_update_key(index, &bone.name, 0.0, bone.local_bind_transform);
        }
        asset.animations.push(clip);
        self.anim_editor.clip_index = asset.animations.len() - 1;
        self.anim_editor.current_time = 0.0;
        self.anim_editor.selected_key = None;
        self.anim_editor.resample();
        self.anim_editor.record_history(false);
        self.anim_save_character();
    }

    fn anim_duplicate_clip(&mut self) {
        let Some(asset) = self.anim_editor.character.as_mut().map(Arc::make_mut) else {
            return;
        };
        let Some(mut clip) = asset.animations.get(self.anim_editor.clip_index).cloned() else {
            return;
        };
        clip.name = format!("{} Copy", clip.name);
        asset.animations.push(clip);
        self.anim_editor.clip_index = asset.animations.len() - 1;
        self.anim_editor.selected_key = None;
        self.anim_editor.resample();
        self.anim_editor.record_history(false);
        self.anim_save_character();
    }

    fn anim_delete_clip(&mut self) {
        let Some(asset) = self.anim_editor.character.as_mut().map(Arc::make_mut) else {
            return;
        };
        if asset.animations.is_empty() {
            return;
        }
        let index = self.anim_editor.clip_index.min(asset.animations.len() - 1);
        asset.animations.remove(index);
        self.anim_editor.clip_index = self
            .anim_editor
            .clip_index
            .min(asset.animations.len().saturating_sub(1));
        self.anim_editor.selected_key = None;
        self.anim_editor.current_time = 0.0;
        self.anim_editor.resample();
        self.anim_editor.record_history(false);
        self.anim_save_character();
    }

    fn anim_reset_bone_bind(&mut self) {
        let Some(asset) = self.anim_editor.character.as_ref() else {
            return;
        };
        if let Some(index) = self.anim_editor.selected_bone {
            if let (Some(bone), Some(slot)) = (
                asset.skeleton.bones.get(index),
                self.anim_editor.working_pose.get_mut(index),
            ) {
                *slot = bone.local_bind_transform;
            }
        } else {
            self.anim_editor.working_pose = asset.skeleton.bind_pose_local_transforms();
        }
        self.anim_editor.selected_key = None;
        self.anim_editor.record_history(false);
    }

    pub(crate) fn render_animation_editor(&mut self) {
        if !self.anim_editor.visible {
            return;
        }
        let Some(asset) = self.anim_editor.character.as_ref() else {
            return;
        };
        let character_asset = asset.clone();
        let pose = self.anim_editor.working_pose.clone();
        let show_mesh = self.anim_editor.show_mesh;
        let selected = self.anim_editor.selected_bone;
        let show_rig = self.anim_editor.show_rig;
        let material = asset
            .material_path
            .as_deref()
            .and_then(|path| MaterialAsset::load_from_file(Path::new(path)).ok())
            .unwrap_or_default();
        let skeleton = asset.skeleton.clone();
        let skin_matrices = Arc::new(skeleton.compute_skinning_matrices(&pose));
        let global = skeleton.compute_global_bone_matrices(&pose);
        let mut bone_lines = Vec::new();
        if show_rig {
            for (index, bone) in skeleton.bones.iter().enumerate() {
                let Some(parent) = bone.parent_index else {
                    continue;
                };
                if let (Some(parent_matrix), Some(matrix)) = (global.get(parent), global.get(index))
                {
                    bone_lines.push(BoneGizmoLine {
                        start: parent_matrix.w_axis.truncate(),
                        end: matrix.w_axis.truncate(),
                        selected: selected == Some(index),
                    });
                }
            }
        }
        let Some(anim_offscreen) = self.anim_offscreen.as_ref() else {
            return;
        };
        let mut camera = Camera::default();
        self.anim_camera.apply(&mut camera);
        let aspect = anim_offscreen.aspect();
        let view_proj = camera.view_proj(aspect);
        let viewport_size = Vec2::new(
            anim_offscreen.width() as f32,
            anim_offscreen.height() as f32,
        );
        let items = if show_mesh {
            let mut item =
                RenderItem::from_material(Mat4::IDENTITY, PrimitiveKind::Cube, &material);
            item.character_asset = Some(character_asset);
            item.character_id = Some(0);
            item.character_path = self.anim_editor.character_path.clone();
            item.skin_matrices = Some(skin_matrices);
            vec![item]
        } else {
            Vec::new()
        };
        let lights = self.scene.collect_active_lights_for_camera(
            camera.position,
            Some(&nuts_core::Frustum::from_view_proj(view_proj)),
        );
        let Some(renderer) = self.anim_scene_renderer.as_mut() else {
            return;
        };
        renderer.set_environment_settings(self.scene.environment);
        renderer.set_post_process(self.scene.active_post_process(camera.position));
        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };
        gpu.render_scene_offscreen(
            renderer,
            anim_offscreen,
            view_proj,
            CameraBasis::from_camera(&camera),
            camera.position,
            &items,
            &lights,
            &bone_lines,
            viewport_size,
        );
    }
}

fn animation_gizmo_scale(camera: &Camera, origin: Vec3) -> f32 {
    let distance = (origin - camera.position).length().max(0.4);
    distance * 0.18
}

fn animation_pointer_ray(
    camera: &Camera,
    rect: egui::Rect,
    pointer: egui::Pos2,
    aspect: f32,
) -> Option<Ray> {
    if !rect.contains(pointer) {
        return None;
    }
    let uv = Vec2::new(
        ((pointer.x - rect.min.x) / rect.width().max(1.0)).clamp(0.0, 1.0),
        ((pointer.y - rect.min.y) / rect.height().max(1.0)).clamp(0.0, 1.0),
    );
    Some(camera.viewport_ray(uv, aspect))
}

fn nearest_bone_to_pointer(
    skeleton: &Skeleton,
    global: &[Mat4],
    view_proj: &Mat4,
    rect: egui::Rect,
    pointer: egui::Pos2,
) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (index, matrix) in global.iter().enumerate() {
        if skeleton.bones.get(index).is_none() {
            continue;
        }
        let Some(point) = project_point(view_proj, rect, matrix.w_axis.truncate()) else {
            continue;
        };
        let distance = (point - pointer).length();
        if distance <= 14.0 && best.map(|(_, best)| distance < best).unwrap_or(true) {
            best = Some((index, distance));
        }
    }
    best.map(|(index, _)| index)
}

#[allow(clippy::too_many_arguments)]
fn hit_animation_gizmo(
    pointer: Option<egui::Pos2>,
    origin_screen: egui::Pos2,
    tips: &[Option<egui::Pos2>; 3],
    mode: AnimGizmoMode,
    view_proj: &Mat4,
    rect: egui::Rect,
    origin: Vec3,
    radius: f32,
) -> Option<usize> {
    let pointer = pointer?;
    if mode == AnimGizmoMode::Select {
        return None;
    }
    match mode {
        AnimGizmoMode::Move | AnimGizmoMode::Scale => {
            let mut best = None;
            for (axis, tip) in tips.iter().enumerate() {
                let Some(tip) = *tip else {
                    continue;
                };
                let distance = distance_to_segment(pointer, origin_screen, tip);
                if distance <= 10.0 && best.map(|(_, best)| distance < best).unwrap_or(true) {
                    best = Some((axis, distance));
                }
            }
            best.map(|(axis, _)| axis)
        }
        AnimGizmoMode::Rotate => {
            let mut best = None;
            for axis in 0..3 {
                let direction = match axis {
                    0 => Vec3::X,
                    1 => Vec3::Y,
                    _ => Vec3::Z,
                };
                let points = ring_points(view_proj, rect, origin, direction, radius);
                for window in points.windows(2) {
                    let distance = distance_to_segment(pointer, window[0], window[1]);
                    if distance <= 8.0 && best.map(|(_, best)| distance < best).unwrap_or(true) {
                        best = Some((axis, distance));
                    }
                }
            }
            best.map(|(axis, _)| axis)
        }
        AnimGizmoMode::Select => None,
    }
    .or_else(|| {
        if matches!(mode, AnimGizmoMode::Move | AnimGizmoMode::Scale)
            && (pointer - origin_screen).length() <= 9.0
        {
            Some(3)
        } else {
            None
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn draw_animation_gizmo(
    painter: &egui::Painter,
    view_proj: &Mat4,
    rect: egui::Rect,
    origin: Vec3,
    radius: f32,
    mode: AnimGizmoMode,
    tips: &[Option<egui::Pos2>; 3],
    hover: Option<usize>,
) {
    let Some(origin_screen) = project_point(view_proj, rect, origin) else {
        return;
    };
    match mode {
        AnimGizmoMode::Select => {}
        AnimGizmoMode::Move | AnimGizmoMode::Scale => {
            for (axis, tip) in tips.iter().enumerate() {
                let Some(tip) = *tip else {
                    continue;
                };
                let color = axis_color(axis, hover == Some(axis));
                painter.line_segment([origin_screen, tip], egui::Stroke::new(2.0, color));
                if mode == AnimGizmoMode::Move {
                    painter.circle_filled(tip, 4.0, color);
                } else {
                    painter.rect_filled(
                        egui::Rect::from_center_size(tip, egui::vec2(10.0, 10.0)),
                        egui::CornerRadius::ZERO,
                        color,
                    );
                }
            }
        }
        AnimGizmoMode::Rotate => {
            for axis in 0..3 {
                let direction = match axis {
                    0 => Vec3::X,
                    1 => Vec3::Y,
                    _ => Vec3::Z,
                };
                let color = axis_color(axis, hover == Some(axis));
                let points = ring_points(view_proj, rect, origin, direction, radius);
                for window in points.windows(2) {
                    painter.line_segment([window[0], window[1]], egui::Stroke::new(2.0, color));
                }
            }
        }
    }
    let _ = radius;
}

fn apply_animation_gizmo_drag(pose: &mut [Transform], drag: AnimGizmoDrag, pointer: egui::Pos2) {
    let Some(transform) = pose.get_mut(drag.bone) else {
        return;
    };
    let offset = pointer - drag.origin_screen;
    match drag.mode {
        AnimGizmoMode::Move => {
            let value = screen_parameter(pointer, drag.origin_screen, drag.axis_screen);
            let delta = (value - drag.start_value) * animation_gizmo_world_per_point(drag);
            if drag.axis < 3 {
                transform.position[drag.axis] = drag.start_transform.position[drag.axis] + delta;
            }
        }
        AnimGizmoMode::Scale => {
            let value = screen_parameter(pointer, drag.origin_screen, drag.axis_screen);
            let factor = (1.0 + value - drag.start_value).clamp(0.01, 100.0);
            if drag.axis < 3 {
                transform.scale[drag.axis] = drag.start_transform.scale[drag.axis] * factor;
            } else {
                transform.scale = drag.start_transform.scale * factor;
            }
        }
        AnimGizmoMode::Rotate => {
            let angle = wrap_angle(offset.y.atan2(offset.x) - drag.start_value);
            if drag.axis < 3 {
                transform.rotation_euler_deg[drag.axis] =
                    drag.start_transform.rotation_euler_deg[drag.axis] + angle.to_degrees();
            }
        }
        AnimGizmoMode::Select => {}
    }
}

fn animation_gizmo_world_per_point(drag: AnimGizmoDrag) -> f32 {
    // A stable world-space scale for axis dragging. The axis screen direction
    // already encodes perspective foreshortening; this converts screen drag
    // points into a useful local translation.
    drag.axis_screen.length().max(12.0) * 0.012
}

fn wrap_angle(angle: f32) -> f32 {
    (angle + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot(time: f32) -> AnimHistorySnapshot {
        AnimHistorySnapshot {
            animations: Vec::new(),
            working_pose: Vec::new(),
            clip_index: 0,
            current_time: time,
            selected_bone: None,
            selected_key: None,
        }
    }

    #[test]
    fn animation_history_undoes_and_redoes_steps() {
        let mut history = AnimHistory::default();
        history.reset(snapshot(0.0));
        history.record(snapshot(1.0), false);
        history.record(snapshot(2.0), false);
        assert_eq!(history.undo_steps(), 2);

        assert_eq!(history.undo().expect("undo").current_time, 1.0);
        assert_eq!(history.undo().expect("undo").current_time, 0.0);
        assert!(!history.can_undo());
        assert_eq!(history.redo().expect("redo").current_time, 1.0);
        assert_eq!(history.redo().expect("redo").current_time, 2.0);
        assert!(!history.can_redo());
    }

    #[test]
    fn animation_history_coalesces_continuous_edits() {
        let mut history = AnimHistory::default();
        history.reset(snapshot(0.0));
        history.record(snapshot(1.0), true);
        history.record(snapshot(2.0), true);
        history.record(snapshot(3.0), true);
        assert_eq!(history.undo_steps(), 1);
        assert_eq!(history.undo().expect("undo").current_time, 0.0);
    }
}
