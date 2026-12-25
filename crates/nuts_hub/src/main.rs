//! NutHub: Unity Hub-style project manager and launcher for NUTSSTUDIO.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use egui::{Color32, RichText};
use nuts_core::{
    create_blank_project, default_parent_dir, registry_path, relative_time, sanitize_project_name,
    unix_now, upgrade_project_binaries, NutHubProject, NutHubRegistry, HUB_PROJECT_FILE,
};
use nuts_renderer::{FrameStatus, GpuContext};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

/// Window title required by the Hub design.
const WINDOW_TITLE: &str = "NutHub — NUTSSTUDIO Project Manager";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .filter_module("egui_wgpu::renderer", log::LevelFilter::Error)
        .init();
    log::info!("Starting NutHub");

    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = HubApp::new();
    event_loop.run_app(&mut app)?;
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HubTab {
    Projects,
    Installs,
}

/// Values captured when the user presses Create, so a background engine build
/// can finish and then provision the project without losing the form.
#[derive(Debug, Clone)]
struct PendingCreate {
    name: String,
    location: String,
    starter_template: bool,
    launch_after: bool,
}

struct HubApp {
    window: Option<Arc<Window>>,
    gpu: Option<GpuContext>,
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,

    engine_root: PathBuf,
    registry_path: PathBuf,
    registry: NutHubRegistry,

    tab: HubTab,
    search: String,
    status: String,
    status_error: bool,

    create_open: bool,
    create_name: String,
    create_location: String,
    create_starter_template: bool,
    create_launch_after: bool,
    pending_create: Option<PendingCreate>,
    pending_remove: Option<NutHubProject>,

    rebuild_child: Option<Child>,
    rebuild_message: Option<String>,

    minimized: bool,
    occluded: bool,
    exit_requested: bool,
}

impl HubApp {
    fn new() -> Self {
        let engine_root = detect_engine_root();
        let registry_path = registry_path(&engine_root);
        let registry = NutHubRegistry::load_or_default(&registry_path);

        let mut create_location = registry.default_parent_dir.clone();
        if create_location.trim().is_empty() {
            create_location = default_parent_dir();
        }

        let egui_ctx = egui::Context::default();
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = Color32::from_rgb(23, 25, 31);
        visuals.window_fill = Color32::from_rgb(30, 33, 40);
        visuals.extreme_bg_color = Color32::from_rgb(17, 19, 24);
        visuals.selection.bg_fill = Color32::from_rgb(46, 84, 124);
        visuals.hyperlink_color = Color32::from_rgb(112, 190, 245);
        egui_ctx.set_visuals(visuals);

        Self {
            window: None,
            gpu: None,
            egui_ctx,
            egui_state: None,
            engine_root,
            registry_path,
            registry,
            tab: HubTab::Projects,
            search: String::new(),
            status: "Ready".to_owned(),
            status_error: false,
            create_open: false,
            create_name: String::new(),
            create_location,
            create_starter_template: false,
            create_launch_after: true,
            pending_create: None,
            pending_remove: None,
            rebuild_child: None,
            rebuild_message: None,
            minimized: false,
            occluded: false,
            exit_requested: false,
        }
    }

    fn initialize(&mut self, event_loop: &ActiveEventLoop) -> bool {
        let attributes = Window::default_attributes()
            .with_title(WINDOW_TITLE)
            .with_inner_size(LogicalSize::new(1100.0, 680.0))
            .with_resizable(true);
        let window = match event_loop.create_window(attributes) {
            Ok(window) => Arc::new(window),
            Err(error) => {
                eprintln!("Failed to create the NutHub window: {error}");
                return false;
            }
        };

        let gpu = match GpuContext::new(window.clone()) {
            Ok(gpu) => gpu,
            Err(error) => {
                eprintln!("Failed to initialize the GPU: {error}");
                return false;
            }
        };
        let egui_state = egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            window.as_ref(),
            Some(window.scale_factor() as f32),
            None,
            Some(gpu.device.limits().max_texture_dimension_2d as usize),
        );

        self.window = Some(window.clone());
        self.gpu = Some(gpu);
        self.egui_state = Some(egui_state);
        window.request_redraw();
        true
    }

    fn redraw(&mut self) {
        if self.minimized || self.occluded || self.exit_requested {
            return;
        }
        let Some(window) = self.window.clone() else {
            return;
        };
        self.poll_rebuild();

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

        let Some(gpu) = self.gpu.as_mut() else {
            textures_delta.clear();
            return;
        };
        let status = gpu.render_egui_frame(
            &paint_jobs,
            &mut textures_delta,
            full_output.pixels_per_point,
        );
        match status {
            FrameStatus::Reconfigured => log::info!("Swapchain reconfigured"),
            FrameStatus::ValidationError => log::warn!("Frame skipped: validation error"),
            FrameStatus::Presented | FrameStatus::Skipped => {}
        }

        window.request_redraw();
    }

    fn ui(&mut self, ui: &mut egui::Ui) {
        egui::Panel::top("hub-header").show(ui, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("NutHub")
                        .heading()
                        .strong()
                        .color(Color32::from_rgb(150, 210, 245)),
                );
                ui.separator();
                ui.label(
                    RichText::new("NUTSSTUDIO Project Manager")
                        .weak()
                        .size(13.0),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        RichText::new(format!("Engine v{}", nuts_core::VERSION))
                            .weak()
                            .small(),
                    );
                });
            });
            ui.add_space(2.0);
        });

        egui::Panel::bottom("hub-status").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new(&self.status).color(if self.status_error {
                    Color32::from_rgb(245, 125, 125)
                } else {
                    Color32::from_rgb(125, 205, 150)
                }));
            });
        });

        egui::Panel::left("hub-sidebar")
            .exact_size(196.0)
            .resizable(false)
            .show(ui, |ui| {
                ui.add_space(14.0);
                ui.label(RichText::new("PROJECT BROWSER").weak().small());
                ui.add_space(8.0);
                for (tab, label) in [
                    (HubTab::Projects, "Projects"),
                    (HubTab::Installs, "Installs / Engine Binary"),
                ] {
                    if ui
                        .add_sized(
                            [180.0, 30.0],
                            egui::Button::new(label).selected(self.tab == tab),
                        )
                        .clicked()
                    {
                        self.tab = tab;
                    }
                }

                ui.with_layout(egui::Layout::bottom_up(egui::Align::LEFT), |ui| {
                    ui.add_space(8.0);
                    ui.label(
                        RichText::new(self.registry_path.display().to_string())
                            .weak()
                            .small(),
                    );
                    ui.label(RichText::new("Registry file").weak().small());
                    ui.separator();
                    ui.label(
                        RichText::new(format!(
                            "{} registered project(s)",
                            self.registry.projects.len()
                        ))
                        .weak()
                        .small(),
                    );
                });
            });

        egui::CentralPanel::default().show(ui, |ui| match self.tab {
            HubTab::Projects => self.projects_ui(ui),
            HubTab::Installs => self.installs_ui(ui),
        });

        let ctx = ui.ctx().clone();
        self.create_project_window(&ctx);
        self.remove_project_window(&ctx);
    }

    fn projects_ui(&mut self, ui: &mut egui::Ui) {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.search)
                    .hint_text("Search projects...")
                    .desired_width(250.0),
            );
            if !self.search.is_empty() && ui.small_button("x").clicked() {
                self.search.clear();
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add(egui::Button::new(RichText::new("+ New Project").strong()))
                    .clicked()
                {
                    self.open_create_dialog();
                }
                if ui.button("Add Existing Project...").clicked() {
                    self.add_existing_project();
                }
            });
        });
        ui.separator();

        let filter = self.search.trim().to_ascii_lowercase();
        let projects: Vec<NutHubProject> = self
            .registry
            .sorted_projects()
            .into_iter()
            .filter(|project| {
                filter.is_empty()
                    || project.name.to_ascii_lowercase().contains(&filter)
                    || project.project_path.to_ascii_lowercase().contains(&filter)
            })
            .cloned()
            .collect();

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if projects.is_empty() {
                    ui.add_space(28.0);
                    ui.vertical_centered(|ui| {
                        ui.label(
                            RichText::new(if filter.is_empty() {
                                "No projects yet"
                            } else {
                                "No projects match the search"
                            })
                            .heading()
                            .weak(),
                        );
                        ui.label(
                            RichText::new(
                                "Create a blank project with its own frozen editor, or add an \
                                 existing project folder.",
                            )
                            .weak(),
                        );
                    });
                    return;
                }

                for project in &projects {
                    self.project_card(ui, project);
                }
            });
    }

    fn project_card(&mut self, ui: &mut egui::Ui, project: &NutHubProject) {
        let editor_path = project.editor_binary_path();
        let editor_exists = editor_path.is_file();
        let editor_version =
            fs::read_to_string(project.project_dir().join("bin/engine_version.txt"))
                .ok()
                .and_then(|text| text.lines().next().map(|line| line.trim().to_owned()))
                .unwrap_or_else(|| format!("NUTSSTUDIO {}", project.engine_version));
        let editor_size = fs::metadata(&editor_path)
            .map(|metadata| metadata.len())
            .unwrap_or(0);

        let mut open = false;
        let mut open_folder = false;
        let mut update = false;
        let mut remove = false;

        egui::Frame::group(ui.style())
            .fill(Color32::from_rgb(31, 34, 41))
            .corner_radius(7.0)
            .inner_margin(12.0)
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(&project.name)
                            .heading()
                            .color(Color32::from_rgb(215, 232, 245)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!(
                                "last opened {}",
                                relative_time(project.last_opened_unix_secs)
                            ))
                            .weak()
                            .small(),
                        );
                    });
                });
                ui.label(
                    RichText::new(&project.project_path)
                        .monospace()
                        .weak()
                        .small(),
                );
                ui.add_space(3.0);

                if editor_exists {
                    ui.label(
                        RichText::new(format!(
                            "{} — Frozen copy ({:.1} MB)",
                            project.editor_binary_rel_path,
                            editor_size as f64 / (1024.0 * 1024.0)
                        ))
                        .color(Color32::from_rgb(150, 205, 175))
                        .small(),
                    );
                    ui.label(RichText::new(editor_version).weak().small());
                } else {
                    ui.label(
                        RichText::new("Bundled editor is missing — use Update Engine Copy")
                            .color(Color32::from_rgb(240, 150, 100))
                            .small(),
                    );
                }
                ui.add_space(7.0);
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .add_enabled(editor_exists, egui::Button::new("Open in Editor"))
                        .clicked()
                    {
                        open = true;
                    }
                    if ui.button("Open Folder").clicked() {
                        open_folder = true;
                    }
                    if ui.button("Update Engine Copy").clicked() {
                        update = true;
                    }
                    if ui.button("Remove from List").clicked() {
                        remove = true;
                    }
                });
            });
        ui.add_space(6.0);

        if open {
            self.open_project(project);
        }
        if open_folder {
            self.open_project_folder(project);
        }
        if update {
            self.update_project_engine(project);
        }
        if remove {
            self.pending_remove = Some(project.clone());
        }
    }

    fn installs_ui(&mut self, ui: &mut egui::Ui) {
        ui.add_space(4.0);
        ui.heading("Installs / Engine Binary");
        ui.label(
            RichText::new(
                "New projects and Update Engine Copy use these latest compiled binaries.",
            )
            .weak(),
        );
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Engine root").weak());
            ui.monospace(self.engine_root.display().to_string());
        });
        ui.separator();

        for (label, executable) in [("Editor", "nuts_editor"), ("Player", "nuts_player")] {
            ui.add_space(4.0);
            ui.label(RichText::new(label).strong());
            match newest_binary(&self.engine_root, executable) {
                Some(path) => {
                    let (modified, size) = binary_details(&path);
                    let profile = path
                        .parent()
                        .and_then(|parent| parent.file_name())
                        .and_then(|name| name.to_str())
                        .unwrap_or("target");
                    ui.monospace(path.display().to_string());
                    ui.label(
                        RichText::new(format!(
                            "{profile} | {:.1} MB | modified {}",
                            size as f64 / (1024.0 * 1024.0),
                            modified
                                .map(|time| relative_time(unix_secs(time)))
                                .unwrap_or_else(|| "unknown".to_owned())
                        ))
                        .weak()
                        .small(),
                    );
                }
                None => {
                    ui.label(
                        RichText::new("Not built yet — rebuild the engine binaries below.")
                            .color(Color32::from_rgb(240, 150, 100)),
                    );
                }
            }
            ui.separator();
        }

        ui.add_space(6.0);
        if let Some(message) = &self.rebuild_message {
            ui.label(
                RichText::new(message)
                    .color(Color32::from_rgb(235, 195, 100))
                    .small(),
            );
        }
        if self.rebuild_child.is_some() {
            ui.add_enabled(false, egui::Button::new("Rebuilding engine binaries..."));
        } else if ui
            .button("Rebuild Latest Engine Binaries (cargo build)")
            .clicked()
        {
            self.start_rebuild("Building nuts_editor and nuts_player...");
        }

        ui.add_space(10.0);
        ui.label(
            RichText::new(
                "Each created project receives a physical copy in <project>/bin. Rebuilding \
                 the engine does not modify existing projects; use Update Engine Copy on a \
                 project card to refresh it explicitly.",
            )
            .weak()
            .small(),
        );
    }

    fn open_create_dialog(&mut self) {
        self.create_open = true;
        if self.create_name.trim().is_empty() {
            self.create_name = "MyFirstNutsGame".to_owned();
        }
        if self.create_location.trim().is_empty() {
            self.create_location = default_parent_dir();
        }
    }

    fn create_project_window(&mut self, ctx: &egui::Context) {
        if !self.create_open {
            return;
        }
        let mut open = self.create_open;
        let mut browse = false;
        let mut create = false;
        let mut cancel = false;

        egui::Window::new("Create New Project")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(590.0)
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .show(ctx, |ui| {
                ui.add_space(2.0);
                ui.label(RichText::new("Project Name").strong());
                ui.add(
                    egui::TextEdit::singleline(&mut self.create_name)
                        .hint_text("MyFirstNutsGame")
                        .desired_width(420.0),
                );

                ui.add_space(8.0);
                ui.label(RichText::new("Location (Parent Folder)").strong());
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.create_location)
                            .hint_text("C:\\Users\\you\\Desktop")
                            .desired_width(380.0),
                    );
                    if ui.button("Browse...").clicked() {
                        browse = true;
                    }
                });
                ui.label(
                    RichText::new("Type a path directly or use Browse...")
                        .weak()
                        .small(),
                );

                ui.add_space(10.0);
                ui.separator();
                ui.label(RichText::new("Template").strong());
                ui.radio_value(
                    &mut self.create_starter_template,
                    false,
                    "3D / 2D Blank Project (Empty Scene, No Defaults)",
                );
                ui.radio_value(
                    &mut self.create_starter_template,
                    true,
                    "Starter Sample Project (Hero Cube, Models, Particles & Demo Scripts)",
                );

                ui.add_space(10.0);
                let location = self.create_location.trim();
                let name = self.create_name.trim();
                let preview = if location.is_empty() {
                    PathBuf::from("[choose a location]").join(name)
                } else {
                    PathBuf::from(location).join(name)
                };
                ui.label(RichText::new("Target path").strong());
                ui.monospace(preview.display().to_string());
                ui.label(
                    RichText::new(
                        "A frozen copy of nuts_editor and nuts_player will be placed inside \
                         <target>/bin.",
                    )
                    .weak()
                    .small(),
                );
                ui.checkbox(
                    &mut self.create_launch_after,
                    "Launch Editor after creation",
                );
                ui.add_space(8.0);

                ui.horizontal(|ui| {
                    if ui
                        .button(RichText::new("Create Project").strong())
                        .clicked()
                    {
                        create = true;
                    }
                    if ui.button("Cancel").clicked() {
                        cancel = true;
                    }
                });
            });

        self.create_open = open && !cancel;
        if browse {
            if let Some(folder) = rfd::FileDialog::new()
                .set_title("Choose a project location")
                .set_directory(&self.create_location)
                .pick_folder()
            {
                self.create_location = folder.to_string_lossy().into_owned();
            }
        }
        if cancel {
            self.create_open = false;
        }
        if create {
            self.begin_create();
        }
    }

    fn remove_project_window(&mut self, ctx: &egui::Context) {
        let Some(project) = self.pending_remove.clone() else {
            return;
        };
        let mut delete_files = false;
        let mut keep_files = false;
        let mut cancel = false;

        egui::Window::new("Remove Project")
            .collapsible(false)
            .resizable(false)
            .default_width(480.0)
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .show(ctx, |ui| {
                ui.label(RichText::new(format!("Remove '{}' from NutHub?", project.name)).strong());
                ui.label(
                    RichText::new(&project.project_path)
                        .monospace()
                        .weak()
                        .small(),
                );
                ui.add_space(10.0);
                ui.label("Do you want to delete the project files from disk?");
                ui.label(
                    RichText::new("Deleting is permanent and removes the entire project folder.")
                        .color(Color32::from_rgb(245, 140, 140))
                        .small(),
                );
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if ui
                        .add(
                            egui::Button::new(RichText::new("Delete Files").color(Color32::WHITE))
                                .fill(Color32::from_rgb(150, 55, 55)),
                        )
                        .clicked()
                    {
                        delete_files = true;
                    }
                    if ui.button("Keep Files").clicked() {
                        keep_files = true;
                    }
                    if ui.button("Cancel").clicked() {
                        cancel = true;
                    }
                });
            });

        if cancel {
            self.pending_remove = None;
            return;
        }
        if keep_files {
            self.registry.remove(&project.project_path);
            self.save_registry();
            self.pending_remove = None;
            self.set_status(
                format!(
                    "Removed '{}' from the list. Files were kept on disk.",
                    project.name
                ),
                false,
            );
            return;
        }
        if delete_files {
            match delete_project_directory(Path::new(&project.project_path), &self.engine_root) {
                Ok(()) => {
                    self.registry.remove(&project.project_path);
                    self.save_registry();
                    self.pending_remove = None;
                    self.set_status(
                        format!(
                            "Deleted '{}' from disk and removed it from NutHub.",
                            project.name
                        ),
                        false,
                    );
                }
                Err(error) => {
                    self.pending_remove = None;
                    self.set_status(
                        format!(
                            "Could not delete the project files: {error}. Close the \
                             project's editor and try again."
                        ),
                        true,
                    );
                }
            }
        }
    }

    fn begin_create(&mut self) {
        let name = self.create_name.trim().to_owned();
        if name.is_empty() {
            self.set_status("Enter a project name first.", true);
            return;
        }
        if let Err(error) = sanitize_project_name(&name) {
            self.set_status(format!("Invalid project name: {error}"), true);
            return;
        }
        let location = self.create_location.trim().to_owned();
        if location.is_empty() {
            self.set_status("Choose a parent folder first.", true);
            return;
        }
        if !Path::new(&location).is_dir() {
            self.set_status(
                format!("The parent folder does not exist: {location}"),
                true,
            );
            return;
        }

        let pending = PendingCreate {
            name,
            location,
            starter_template: self.create_starter_template,
            launch_after: self.create_launch_after,
        };
        if self.engine_binaries().is_some() {
            self.finish_create(pending);
        } else {
            self.pending_create = Some(pending);
            self.start_rebuild("Building engine binaries before creating the project...");
        }
    }

    fn engine_binaries(&self) -> Option<(PathBuf, PathBuf)> {
        Some((
            newest_binary(&self.engine_root, "nuts_editor")?,
            newest_binary(&self.engine_root, "nuts_player")?,
        ))
    }

    fn finish_create(&mut self, pending: PendingCreate) {
        let Some((editor, player)) = self.engine_binaries() else {
            self.pending_create = None;
            self.set_status(
                "Engine binaries are still missing. Rebuild them in Installs and try again.",
                true,
            );
            return;
        };

        let parent = PathBuf::from(&pending.location);
        match create_blank_project(
            &parent,
            &pending.name,
            &self.engine_root,
            Some(&editor),
            Some(&player),
        ) {
            Ok(mut project) => {
                if pending.starter_template {
                    self.copy_starter_assets(&project);
                }
                project.last_opened_unix_secs = unix_now();
                let project_file = project.project_dir().join(HUB_PROJECT_FILE);
                if let Err(error) = project.save_to_file(&project_file) {
                    log::warn!("Could not save {}: {error}", project_file.display());
                }

                self.create_open = false;
                self.create_name.clear();
                self.registry.default_parent_dir = pending.location.clone();
                self.registry.register(project.clone());
                self.save_registry();
                self.set_status(
                    format!(
                        "Created '{}' at {}. A frozen editor was copied into bin/.",
                        project.name, project.project_path
                    ),
                    false,
                );
                if pending.launch_after {
                    self.open_project(&project);
                }
            }
            Err(error) => self.set_status(format!("Could not create the project: {error}"), true),
        }
    }

    fn copy_starter_assets(&mut self, project: &NutHubProject) {
        let source = self.engine_root.join("assets");
        let destination = project.project_dir().join("assets");
        for folder in [
            "models",
            "scripts",
            "particles",
            "textures",
            "materials",
            "editor_tools",
        ] {
            if let Err(error) = copy_directory(&source.join(folder), &destination.join(folder)) {
                log::warn!("Could not copy sample assets/{folder}: {error}");
            }
        }
        let demo_scene = source.join("scenes/default.nutscene");
        if demo_scene.is_file() {
            if let Err(error) = fs::copy(&demo_scene, destination.join("scenes/main.nutscene")) {
                log::warn!("Could not copy the sample scene: {error}");
            }
        }
    }

    fn add_existing_project(&mut self) {
        let Some(folder) = rfd::FileDialog::new()
            .set_title("Add Existing Project")
            .pick_folder()
        else {
            return;
        };
        match NutHubProject::load_from_dir(&folder) {
            Ok(mut project) => {
                project.last_opened_unix_secs = unix_now();
                if project.project_path.trim().is_empty() {
                    project.project_path = folder.to_string_lossy().into_owned();
                }
                if let Err(error) = project.save_to_file(&folder.join(HUB_PROJECT_FILE)) {
                    log::warn!("Could not write project metadata: {error}");
                }
                self.registry.register(project.clone());
                self.save_registry();
                self.set_status(format!("Added '{}' to NutHub.", project.name), false);
            }
            Err(error) => self.set_status(
                format!(
                    "The selected folder is not a project (missing {HUB_PROJECT_FILE} or \
                     game.nutproj): {error}"
                ),
                true,
            ),
        }
    }

    fn open_project(&mut self, project: &NutHubProject) {
        let executable = project.editor_binary_path();
        if !executable.is_file() {
            self.set_status(
                format!(
                    "The bundled editor is missing at {}. Use Update Engine Copy first.",
                    executable.display()
                ),
                true,
            );
            return;
        }

        let mut opened = project.clone();
        opened.last_opened_unix_secs = unix_now();
        self.registry.register(opened.clone());
        self.save_registry();

        match Command::new(&executable)
            .arg("--project")
            .arg(project.project_dir())
            .current_dir(project.project_dir())
            .spawn()
        {
            Ok(_) => self.set_status(
                format!("Launching '{}' with its frozen editor...", project.name),
                false,
            ),
            Err(error) => self.set_status(
                format!("Could not launch {}: {error}", executable.display()),
                true,
            ),
        }
    }

    fn open_project_folder(&mut self, project: &NutHubProject) {
        let folder = project.project_dir();
        let result = if cfg!(target_os = "windows") {
            Command::new("explorer").arg(&folder).spawn()
        } else if cfg!(target_os = "macos") {
            Command::new("open").arg(&folder).spawn()
        } else {
            Command::new("xdg-open").arg(&folder).spawn()
        };
        match result {
            Ok(_) => self.set_status(format!("Opened {}", folder.display()), false),
            Err(error) => self.set_status(format!("Could not open the folder: {error}"), true),
        }
    }

    fn update_project_engine(&mut self, project: &NutHubProject) {
        let Some((editor, player)) = self.engine_binaries() else {
            self.set_status(
                "No complete engine build found. Rebuild the engine binaries in Installs first.",
                true,
            );
            return;
        };
        match upgrade_project_binaries(&project.project_dir(), &editor, &player) {
            Ok(()) => {
                let updated = NutHubProject::load_from_dir(&project.project_dir())
                    .unwrap_or_else(|_| project.clone());
                self.registry.register(updated);
                self.save_registry();
                self.set_status(
                    format!("Updated the frozen engine copy for '{}'.", project.name),
                    false,
                );
            }
            Err(error) => self.set_status(format!("Update failed: {error}"), true),
        }
    }

    fn start_rebuild(&mut self, message: &str) {
        if self.rebuild_child.is_some() {
            return;
        }
        let cargo = cargo_program();
        match Command::new(&cargo)
            .args(["build", "-p", "nuts_editor", "-p", "nuts_player"])
            .current_dir(&self.engine_root)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(child) => {
                self.rebuild_child = Some(child);
                self.rebuild_message = Some(message.to_owned());
                self.set_status(message, false);
            }
            Err(error) => self.set_status(
                format!(
                    "Could not run cargo at '{}': {error}. Build manually with \
                     `cargo build -p nuts_editor -p nuts_player`.",
                    cargo.display()
                ),
                true,
            ),
        }
    }

    fn poll_rebuild(&mut self) {
        let Some(child) = self.rebuild_child.as_mut() else {
            return;
        };
        match child.try_wait() {
            Ok(Some(status)) => {
                self.rebuild_child = None;
                self.rebuild_message = None;
                if status.success() {
                    self.set_status("Engine binaries rebuilt successfully.", false);
                    if let Some(pending) = self.pending_create.take() {
                        self.finish_create(pending);
                    }
                } else {
                    self.pending_create = None;
                    self.set_status(
                        "cargo build failed. Run it manually to see the compiler output.",
                        true,
                    );
                }
            }
            Ok(None) => {}
            Err(error) => {
                self.rebuild_child = None;
                self.rebuild_message = None;
                self.pending_create = None;
                self.set_status(format!("Could not check the build process: {error}"), true);
            }
        }
    }

    fn save_registry(&mut self) {
        if let Err(error) = self.registry.save_to_file(&self.registry_path) {
            self.set_status(format!("Could not save the registry: {error}"), true);
        }
    }

    fn set_status(&mut self, message: impl Into<String>, error: bool) {
        self.status = message.into();
        self.status_error = error;
    }
}

impl ApplicationHandler for HubApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        if !self.initialize(event_loop) {
            event_loop.exit();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(window) = self.window.clone() else {
            event_loop.exit();
            return;
        };
        if window.id() != window_id {
            return;
        }

        if let Some(egui_state) = self.egui_state.as_mut() {
            let response = egui_state.on_window_event(&window, &event);
            if response.repaint {
                window.request_redraw();
            }
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                self.minimized = size.width == 0 || size.height == 0;
                if !self.minimized {
                    if let Some(gpu) = self.gpu.as_mut() {
                        gpu.resize(size.width, size.height);
                    }
                    window.request_redraw();
                }
            }
            WindowEvent::Occluded(occluded) => {
                self.occluded = occluded;
                if !occluded {
                    window.request_redraw();
                }
            }
            WindowEvent::ScaleFactorChanged { .. } => {
                window.request_redraw();
            }
            WindowEvent::RedrawRequested => self.redraw(),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if self.minimized || self.occluded || self.exit_requested {
            return;
        }
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}

fn detect_engine_root() -> PathBuf {
    if let Some(root) = std::env::var_os("NUTSSTUDIO_ROOT") {
        let path = PathBuf::from(root);
        if path.is_dir() {
            return path;
        }
    }

    let current = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    if current.join("Cargo.toml").is_file() || current.join("game.nutproj").is_file() {
        return current;
    }

    if let Ok(executable) = std::env::current_exe() {
        for ancestor in executable.ancestors().skip(1) {
            if ancestor.join("Cargo.toml").is_file() || ancestor.join("game.nutproj").is_file() {
                return ancestor.to_path_buf();
            }
        }
    }
    current
}

fn newest_binary(engine_root: &Path, executable: &str) -> Option<PathBuf> {
    let file_name = format!("{executable}{}", std::env::consts::EXE_SUFFIX);
    ["target/release", "target/debug"]
        .iter()
        .map(|profile| engine_root.join(profile).join(&file_name))
        .filter(|path| path.is_file())
        .max_by_key(|path| binary_details(path).0)
}

fn binary_details(path: &Path) -> (Option<SystemTime>, u64) {
    match fs::metadata(path) {
        Ok(metadata) => (metadata.modified().ok(), metadata.len()),
        Err(_) => (None, 0),
    }
}

fn unix_secs(time: SystemTime) -> u64 {
    time.duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

fn cargo_program() -> PathBuf {
    if let Some(cargo) = std::env::var_os("CARGO") {
        return PathBuf::from(cargo);
    }
    if let Some(profile) = std::env::var_os("USERPROFILE") {
        let candidate = PathBuf::from(profile)
            .join(".cargo")
            .join("bin")
            .join(format!("cargo{}", std::env::consts::EXE_SUFFIX));
        if candidate.is_file() {
            return candidate;
        }
    }
    PathBuf::from("cargo")
}

/// Delete a project folder after verifying it is a project and not the engine.
fn delete_project_directory(project_dir: &Path, engine_root: &Path) -> Result<(), String> {
    let directory = project_dir
        .canonicalize()
        .map_err(|error| format!("cannot resolve {}: {error}", project_dir.display()))?;
    let engine = engine_root
        .canonicalize()
        .unwrap_or_else(|_| engine_root.to_path_buf());
    if !directory.is_dir() {
        return Err("the project folder does not exist".to_owned());
    }
    if directory == engine || engine.starts_with(&directory) {
        return Err("refusing to delete the engine root or its parent folder".to_owned());
    }
    if !directory.join(HUB_PROJECT_FILE).is_file() && !directory.join("game.nutproj").is_file() {
        return Err("refusing to delete a folder without project metadata".to_owned());
    }
    fs::remove_dir_all(&directory).map_err(|error| error.to_string())
}

fn copy_directory(source: &Path, destination: &Path) -> std::io::Result<()> {
    if !source.is_dir() {
        return Ok(());
    }
    fs::create_dir_all(destination)?;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let path = entry.path();
        let target = destination.join(entry.file_name());
        if path.is_dir() {
            copy_directory(&path, &target)?;
        } else {
            fs::copy(&path, &target)?;
        }
    }
    Ok(())
}
