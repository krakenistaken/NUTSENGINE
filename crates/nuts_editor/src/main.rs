mod app;
mod dock;
mod file_dialog;
mod fps;
mod logs;
mod thumbnails;
mod tools;

use std::path::PathBuf;

use winit::event_loop::{ControlFlow, EventLoop};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .filter_module("egui_wgpu::renderer", log::LevelFilter::Error)
        .init();
    log::info!(
        "Starting {} v{}",
        nuts_core::ENGINE_NAME,
        nuts_core::VERSION
    );

    if let Some(project_dir) = resolve_project_dir() {
        match std::env::set_current_dir(&project_dir) {
            Ok(()) => log::info!("Project directory: {}", project_dir.display()),
            Err(error) => log::warn!(
                "Could not switch to project directory {}: {error}",
                project_dir.display()
            ),
        }
    }

    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = app::EditorApp::new();
    event_loop.run_app(&mut app)?;

    log::info!("NUTSSTUDIO editor shut down cleanly");
    Ok(())
}

/// Resolve the project directory from `--project <dir>` or the executable path.
///
/// A `nuts_editor` binary copied by NutHub lives in `<project>/bin/`; detecting
/// that layout lets a user double-click the frozen editor and open the right
/// project without passing any arguments.
fn resolve_project_dir() -> Option<PathBuf> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let mut explicit: Option<PathBuf> = None;
    let mut index = 0;
    while index < arguments.len() {
        let argument = &arguments[index];
        if argument == "--project" || argument == "-p" {
            if let Some(value) = arguments.get(index + 1) {
                explicit = Some(PathBuf::from(value));
                index += 2;
                continue;
            }
            log::warn!("{argument} needs a directory path");
        } else if let Some(value) = argument.strip_prefix("--project=") {
            explicit = Some(PathBuf::from(value));
        } else if !argument.starts_with('-') && explicit.is_none() {
            // Also accept a bare project directory as the first positional argument.
            let candidate = PathBuf::from(argument);
            if candidate.is_dir() {
                explicit = Some(candidate);
            }
        }
        index += 1;
    }

    if let Some(path) = explicit {
        if path.is_dir() {
            return Some(path);
        }
        log::warn!("Project directory does not exist: {}", path.display());
        return None;
    }

    let executable = std::env::current_exe().ok()?;
    let bin_dir = executable.parent()?;
    if bin_dir.file_name().and_then(|name| name.to_str()) != Some("bin") {
        return None;
    }
    let project_dir = bin_dir.parent()?;
    let has_project = project_dir.join(nuts_core::HUB_PROJECT_FILE).is_file()
        || project_dir.join(nuts_core::GAME_MANIFEST_FILE).is_file();
    has_project.then(|| project_dir.to_path_buf())
}
