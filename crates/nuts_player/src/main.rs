//! Standalone NUTSSTUDIO game runner.
//!
//! With no arguments the player opens the game window described by
//! `game.nutproj` (next to the executable or in the working directory) and runs
//! the scene without any editor UI. `--headless` runs the same deterministic
//! simulation loop without a window, which keeps CLI and bundle verification
//! scriptable.

#![forbid(unsafe_code)]

mod game;

use std::path::{Path, PathBuf};

use glam::{Vec2, Vec3};
use nuts_core::{
    CameraComponent, Collider, GameManifest, InputState, LuaScript, MeshRenderer, RigidBody, Scene,
    WorldTransform, GAME_MANIFEST_FILE,
};
use nuts_scripting::{ScriptLog, ScriptLogLevel, ScriptRuntime};

/// Fixed step used by the headless loop and exposed to scripts.
pub(crate) const FIXED_DELTA: f32 = 1.0 / 60.0;

/// Frames simulated by `--headless` when `--frames` is absent.
const DEFAULT_HEADLESS_FRAMES: usize = 60;

/// Command-line usage text.
const USAGE: &str = "Usage: nuts_player [--headless] [--frames <N>]";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CliOptions {
    headless: bool,
    frames: usize,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .filter_module("egui_wgpu::renderer", log::LevelFilter::Error)
        .init();

    let options = match parse_args(std::env::args().skip(1)) {
        Ok(options) => options,
        Err(message) => {
            eprintln!("nuts_player: {message}");
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    };

    let project = ProjectContext::discover();
    project.log_summary();

    if options.headless {
        project.run_headless(options.frames)?;
    } else {
        game::run(project)?;
    }

    log::info!("NUTSSTUDIO player shut down cleanly");
    Ok(())
}

/// Parse `--headless` and `--frames <N>` without pulling in a CLI crate.
fn parse_args(args: impl Iterator<Item = String>) -> Result<CliOptions, String> {
    let mut options = CliOptions {
        headless: false,
        frames: DEFAULT_HEADLESS_FRAMES,
    };
    let mut args = args.peekable();

    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--headless" => options.headless = true,
            "--frames" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--frames requires a frame count".to_owned())?;
                options.frames = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid frame count: {value}"))?;
            }
            "--help" | "-h" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            other if other.starts_with("--frames=") => {
                let value = &other["--frames=".len()..];
                options.frames = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid frame count: {value}"))?;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    Ok(options)
}

/// Project root, manifest and (when present) the manifest path.
pub(crate) struct ProjectContext {
    pub(crate) root: PathBuf,
    pub(crate) manifest: GameManifest,
    pub(crate) manifest_path: Option<PathBuf>,
}

impl ProjectContext {
    /// Find `game.nutproj` in the working directory or next to the executable.
    ///
    /// Exported bundles keep the manifest beside `assets/`, so when a
    /// double-clicked player finds it next to the executable the working
    /// directory is switched there and every relative asset path resolves.
    fn discover() -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|error| {
            log::warn!("Could not read the working directory: {error}");
            PathBuf::from(".")
        });

        let mut root = cwd.clone();
        let mut manifest_path = cwd.join(GAME_MANIFEST_FILE);
        if !manifest_path.is_file() {
            if let Some(exe_dir) = std::env::current_exe()
                .ok()
                .and_then(|exe| exe.parent().map(Path::to_path_buf))
            {
                let candidate = exe_dir.join(GAME_MANIFEST_FILE);
                if candidate.is_file() {
                    root = exe_dir;
                    manifest_path = candidate;
                }
            }
        }

        let manifest = if manifest_path.is_file() {
            match GameManifest::load_from_file(&manifest_path) {
                Ok(manifest) => {
                    log::info!("Loaded game manifest: {}", manifest_path.display());
                    manifest
                }
                Err(error) => {
                    log::warn!(
                        "Could not read {}: {error}. Using the default manifest.",
                        manifest_path.display()
                    );
                    GameManifest::default()
                }
            }
        } else {
            log::warn!(
                "No {GAME_MANIFEST_FILE} in {} or next to the executable; using the default manifest",
                cwd.display()
            );
            GameManifest::default()
        };

        if root != cwd {
            match std::env::set_current_dir(&root) {
                Ok(()) => log::info!("Working directory: {}", root.display()),
                Err(error) => log::warn!(
                    "Could not switch the working directory to {}: {error}",
                    root.display()
                ),
            }
        }

        Self {
            root,
            manifest,
            manifest_path: manifest_path.is_file().then_some(manifest_path),
        }
    }

    fn scene_path(&self) -> PathBuf {
        resolve_path(&self.root, &self.manifest.startup_scene)
    }

    fn log_summary(&self) {
        let (width, height) = self.manifest.window_size();
        log::info!(
            "{} v{} ({})",
            self.manifest.product_name,
            self.manifest.version,
            self.manifest.company_name
        );
        log::info!(
            "Target: {} | startup scene: {} | window: {width}x{height} | vsync: {}",
            self.manifest.target_platform.label(),
            self.manifest.startup_scene,
            self.manifest.vsync
        );
        if let Some(path) = &self.manifest_path {
            log::info!("Manifest: {}", path.display());
        }
    }

    /// Run the deterministic simulation without creating a window or GPU device.
    fn run_headless(&self, frames: usize) -> Result<(), String> {
        let mut scene_path = self.scene_path();
        let mut scene = load_scene(&scene_path)?;
        scene.update_world_transforms();
        scene.start_character_animations();

        log::info!("Scene entities: {}", scene.entity_count());
        print_entities(&scene, "start");

        let mut runtime = ScriptRuntime::new();
        runtime.set_scene_name(scene_name(&scene_path));
        runtime.set_viewport_size(1280.0, 720.0);
        let input = InputState::new();
        print_logs(runtime.start(&mut scene, &input));

        let mut contact_events = 0usize;
        for frame in 0..frames {
            if frame == 0 {
                log::info!("Simulating {frames} frame(s) at dt = 1/60 s...");
            }
            let sim_dt = runtime.scaled_delta(FIXED_DELTA);
            let mut logs = runtime.fixed_update(&mut scene, &input, sim_dt);
            let gravity = scene.environment.gravity_vec3();
            let events = if sim_dt > 0.0 {
                scene.step_physics(sim_dt, gravity)
            } else {
                Vec::new()
            };
            contact_events += events.len();
            logs.extend(runtime.dispatch_collisions(&mut scene, &input, &events));
            let _ui_layout = scene.resolve_ui_layout(Vec2::new(1280.0, 720.0));
            let ui_events =
                scene.step_ui_interaction(Vec2::new(1280.0, 720.0), None, false, false, false);
            logs.extend(runtime.dispatch_ui_events(&mut scene, &input, &ui_events));
            logs.extend(runtime.update(&mut scene, &input, FIXED_DELTA));
            let animation_events = scene.step_animators(sim_dt);
            scene.step_characters(sim_dt);
            scene.step_particles(sim_dt, None);
            scene.update_world_transforms();
            logs.extend(runtime.dispatch_animation_events(&mut scene, &animation_events));
            logs.extend(runtime.late_update(&mut scene, &input, sim_dt));
            if let Some(request) = runtime.take_scene_request() {
                let path = match request {
                    nuts_scripting::SceneRequest::Load(path) => {
                        let path = Path::new(&path);
                        if path.is_absolute() {
                            path.to_path_buf()
                        } else {
                            self.root.join(path)
                        }
                    }
                    nuts_scripting::SceneRequest::Reload => scene_path.clone(),
                };
                match load_scene(&path) {
                    Ok(mut next_scene) => {
                        next_scene.update_world_transforms();
                        next_scene.start_character_animations();
                        let mut next_runtime = ScriptRuntime::new();
                        next_runtime.set_scene_name(scene_name(&path));
                        next_runtime.set_viewport_size(1280.0, 720.0);
                        logs.extend(next_runtime.start(&mut next_scene, &input));
                        scene = next_scene;
                        scene_path = path;
                        runtime = next_runtime;
                    }
                    Err(error) => log::error!("Runtime scene load failed: {error}"),
                }
            }
            print_logs(logs);
        }

        scene.update_world_transforms();
        log::info!(
            "Headless simulation complete: {frames} frame(s), {contact_events} contact event(s), Lua time {:.3}s",
            runtime.elapsed_time()
        );
        print_entities(&scene, "end");
        Ok(())
    }
}

/// Load a `.nutscene` file, reporting the path on failure.
pub(crate) fn load_scene(path: &Path) -> Result<Scene, String> {
    match Scene::load_from_file(path) {
        Ok(scene) => {
            log::info!("Loaded scene: {}", path.display());
            Ok(scene)
        }
        Err(error) => {
            log::error!("Failed to load {}: {error}", path.display());
            Err(format!("failed to load the startup scene: {error}"))
        }
    }
}

fn scene_name(path: &Path) -> String {
    path.file_stem()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .unwrap_or("Untitled Scene")
        .to_owned()
}

/// Resolve a manifest path against the project root.
fn resolve_path(root: &Path, path: &str) -> PathBuf {
    let candidate = Path::new(path);
    if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        root.join(candidate)
    }
}

/// Print every entity's name, world position and attached components.
fn print_entities(scene: &Scene, label: &str) {
    for id in scene.entity_ids() {
        let Some(entity) = scene.find_by_id(id) else {
            continue;
        };
        let name = scene.name_of(id).unwrap_or_else(|| format!("Entity {id}"));
        let position = scene
            .world()
            .get::<&WorldTransform>(entity)
            .map(|world| world.0.w_axis.truncate())
            .unwrap_or(Vec3::ZERO);
        let mesh = scene
            .world()
            .get::<&MeshRenderer>(entity)
            .ok()
            .map(|mesh| mesh.primitive.label())
            .unwrap_or("no mesh");
        let body = scene
            .world()
            .get::<&RigidBody>(entity)
            .ok()
            .map(|body| body.body_type.label())
            .unwrap_or("no body");
        let collider = scene
            .world()
            .get::<&Collider>(entity)
            .ok()
            .map(|collider| collider.shape.label())
            .unwrap_or("no collider");
        let camera = if scene.world().get::<&CameraComponent>(entity).is_ok() {
            " camera"
        } else {
            ""
        };
        let script = scene
            .world()
            .get::<&LuaScript>(entity)
            .ok()
            .map(|script| script.script_path.clone())
            .unwrap_or_else(|| "no script".to_owned());

        log::info!(
            "  [{label}] #{id} {name:<22} pos=({:.3}, {:.3}, {:.3}) mesh={mesh} body={body} collider={collider}{camera} script={script}",
            position.x,
            position.y,
            position.z
        );
    }
}

/// Forward Lua logs to the Rust logger.
pub(crate) fn print_logs(logs: Vec<ScriptLog>) {
    for entry in logs {
        match entry.level {
            ScriptLogLevel::Info => log::info!("{}", entry.message),
            ScriptLogLevel::Warn => log::warn!("{}", entry.message),
            ScriptLogLevel::Error => log::error!("{}", entry.message),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(values: &[&str]) -> impl Iterator<Item = String> + use<> {
        values
            .iter()
            .map(|value| (*value).to_owned())
            .collect::<Vec<_>>()
            .into_iter()
    }

    #[test]
    fn cli_defaults_to_windowed_sixty_frames() {
        let options = parse_args(args(&[])).expect("default arguments");
        assert!(!options.headless);
        assert_eq!(options.frames, DEFAULT_HEADLESS_FRAMES);
    }

    #[test]
    fn cli_parses_headless_and_frame_counts() {
        let options = parse_args(args(&["--headless", "--frames", "12"])).expect("valid arguments");
        assert!(options.headless);
        assert_eq!(options.frames, 12);

        let options = parse_args(args(&["--headless", "--frames=7"])).expect("inline frames");
        assert_eq!(options.frames, 7);
    }

    #[test]
    fn cli_rejects_unknown_flags_and_bad_counts() {
        assert!(parse_args(args(&["--nope"])).is_err());
        assert!(parse_args(args(&["--frames"])).is_err());
        assert!(parse_args(args(&["--frames", "soon"])).is_err());
    }

    #[test]
    fn manifest_paths_resolve_against_the_project_root() {
        let root = Path::new("C:/Games/Nuts");
        assert_eq!(
            resolve_path(root, "assets/scenes/default.nutscene"),
            PathBuf::from("C:/Games/Nuts/assets/scenes/default.nutscene")
        );
        assert_eq!(
            resolve_path(root, "C:/Elsewhere/level.nutscene"),
            PathBuf::from("C:/Elsewhere/level.nutscene")
        );
    }
}
