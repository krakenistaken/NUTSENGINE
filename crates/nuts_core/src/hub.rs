//! NutHub project provisioning and the persistent project registry.
//!
//! A NutHub project is a self-contained folder with its own frozen copies of
//! `nuts_editor` and `nuts_player`, a clean `assets/` tree and project metadata
//! in `project.nuthub.ron`. Future engine builds never modify an existing
//! project unless [`upgrade_project_binaries`] is called explicitly.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::material::MaterialError;
use crate::project::GameManifest;
use crate::scene::{Scene, SceneError};
use crate::VERSION;

/// Registry file written by NutHub in the engine root.
pub const HUB_REGISTRY_FILE: &str = "nuthub_registry.ron";
/// Per-project metadata file.
pub const HUB_PROJECT_FILE: &str = "project.nuthub.ron";
/// Startup scene used by blank projects.
pub const HUB_STARTUP_SCENE: &str = "assets/scenes/main.nutscene";

fn default_engine_version() -> String {
    format!("{VERSION}-phase9")
}

fn default_editor_rel_path() -> String {
    format!("bin/nuts_editor{}", std::env::consts::EXE_SUFFIX)
}

fn default_player_rel_path() -> String {
    format!("bin/nuts_player{}", std::env::consts::EXE_SUFFIX)
}

fn default_startup_scene() -> String {
    HUB_STARTUP_SCENE.to_owned()
}

/// One project registered with NutHub.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NutHubProject {
    #[serde(default)]
    pub name: String,
    /// Absolute (or project-relative) path to the project directory.
    #[serde(default)]
    pub project_path: String,
    #[serde(default = "default_engine_version")]
    pub engine_version: String,
    #[serde(default = "default_editor_rel_path")]
    pub editor_binary_rel_path: String,
    #[serde(default = "default_player_rel_path")]
    pub player_binary_rel_path: String,
    #[serde(default = "default_startup_scene")]
    pub startup_scene: String,
    #[serde(default)]
    pub created_unix_secs: u64,
    #[serde(default)]
    pub last_opened_unix_secs: u64,
}

impl Default for NutHubProject {
    fn default() -> Self {
        Self {
            name: String::new(),
            project_path: String::new(),
            engine_version: default_engine_version(),
            editor_binary_rel_path: default_editor_rel_path(),
            player_binary_rel_path: default_player_rel_path(),
            startup_scene: default_startup_scene(),
            created_unix_secs: 0,
            last_opened_unix_secs: 0,
        }
    }
}

impl NutHubProject {
    pub fn project_dir(&self) -> PathBuf {
        PathBuf::from(&self.project_path)
    }

    pub fn editor_binary_path(&self) -> PathBuf {
        self.project_dir().join(&self.editor_binary_rel_path)
    }

    pub fn player_binary_path(&self) -> PathBuf {
        self.project_dir().join(&self.player_binary_rel_path)
    }

    pub fn startup_scene_path(&self) -> PathBuf {
        self.project_dir().join(&self.startup_scene)
    }

    pub fn save_to_file(&self, path: &Path) -> Result<(), HubError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut text = ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())?;
        text.push('\n');
        fs::write(path, text)?;
        Ok(())
    }

    pub fn load_from_file(path: &Path) -> Result<Self, HubError> {
        let text = fs::read_to_string(path)?;
        Ok(ron::from_str(&text)?)
    }

    /// Load `project.nuthub.ron`, or adopt a folder through `game.nutproj`.
    pub fn load_from_dir(project_dir: &Path) -> Result<Self, HubError> {
        let metadata = project_dir.join(HUB_PROJECT_FILE);
        if metadata.is_file() {
            let mut project = Self::load_from_file(&metadata)?;
            if project.project_path.trim().is_empty() {
                project.project_path = project_dir.to_string_lossy().into_owned();
            }
            return Ok(project);
        }

        let manifest_path = project_dir.join(crate::project::GAME_MANIFEST_FILE);
        if manifest_path.is_file() {
            let manifest = GameManifest::load_from_file(&manifest_path)
                .map_err(|error| HubError::Manifest(error.to_string()))?;
            let now = unix_now();
            return Ok(Self {
                name: manifest.product_name,
                project_path: project_dir.to_string_lossy().into_owned(),
                engine_version: default_engine_version(),
                editor_binary_rel_path: default_editor_rel_path(),
                player_binary_rel_path: default_player_rel_path(),
                startup_scene: manifest.startup_scene,
                created_unix_secs: now,
                last_opened_unix_secs: now,
            });
        }

        Err(HubError::NotAProject(project_dir.to_path_buf()))
    }
}

/// Persistent list of NutHub projects plus the last folder used for creation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NutHubRegistry {
    #[serde(default)]
    pub projects: Vec<NutHubProject>,
    #[serde(default = "default_parent_dir")]
    pub default_parent_dir: String,
}

impl Default for NutHubRegistry {
    fn default() -> Self {
        Self {
            projects: Vec::new(),
            default_parent_dir: default_parent_dir(),
        }
    }
}

impl NutHubRegistry {
    /// Load a registry, falling back to an empty one when the file is missing.
    pub fn load_or_default(path: &Path) -> Self {
        match fs::read_to_string(path) {
            Ok(text) => ron::from_str(&text).unwrap_or_default(),
            Err(_) => Self::default(),
        }
    }

    pub fn save_to_file(&self, path: &Path) -> Result<(), HubError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut text = ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())?;
        text.push('\n');
        fs::write(path, text)?;
        Ok(())
    }

    /// Insert or replace a project, matching by normalized project path.
    pub fn register(&mut self, project: NutHubProject) {
        let path = normalize_path_string(&project.project_path);
        if let Some(existing) = self
            .projects
            .iter_mut()
            .find(|candidate| normalize_path_string(&candidate.project_path) == path)
        {
            *existing = project;
        } else {
            self.projects.push(project);
        }
    }

    pub fn remove(&mut self, project_path: &str) -> bool {
        let path = normalize_path_string(project_path);
        let previous = self.projects.len();
        self.projects
            .retain(|project| normalize_path_string(&project.project_path) != path);
        self.projects.len() != previous
    }

    /// Projects sorted by most recently opened first.
    pub fn sorted_projects(&self) -> Vec<&NutHubProject> {
        let mut projects: Vec<&NutHubProject> = self.projects.iter().collect();
        projects.sort_by(|left, right| {
            right
                .last_opened_unix_secs
                .cmp(&left.last_opened_unix_secs)
                .then_with(|| left.name.to_lowercase().cmp(&right.name.to_lowercase()))
        });
        projects
    }
}

/// Path of the shared registry file for an engine root.
pub fn registry_path(engine_root: &Path) -> PathBuf {
    engine_root.join(HUB_REGISTRY_FILE)
}

/// Current Unix timestamp in seconds.
pub fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

/// User's Desktop when detectable, otherwise their home/current directory.
pub fn default_parent_dir() -> String {
    let home = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from);
    if let Some(home) = home {
        let desktop = home.join("Desktop");
        if desktop.is_dir() {
            return desktop.to_string_lossy().into_owned();
        }
        return home.to_string_lossy().into_owned();
    }
    std::env::current_dir()
        .map(|path| path.to_string_lossy().into_owned())
        .unwrap_or_else(|_| ".".to_owned())
}

/// Human readable relative time used by the NutHub project cards.
pub fn relative_time(unix_secs: u64) -> String {
    if unix_secs == 0 {
        return "never".to_owned();
    }
    let now = unix_now();
    if now <= unix_secs {
        return "just now".to_owned();
    }
    let seconds = now - unix_secs;
    if seconds < 60 {
        return "just now".to_owned();
    }
    let minutes = seconds / 60;
    if minutes < 60 {
        return format!("{minutes}m ago");
    }
    let hours = minutes / 60;
    if hours < 24 {
        return format!("{hours}h ago");
    }
    let days = hours / 24;
    if days < 30 {
        return format!("{days}d ago");
    }
    format!("{}d ago", days)
}

/// Errors produced while provisioning or updating a NutHub project.
#[derive(Debug, Error)]
pub enum HubError {
    #[error("project I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("failed to serialize project data: {0}")]
    Serialize(#[from] ron::Error),
    #[error("failed to parse project data: {0}")]
    Deserialize(#[from] ron::error::SpannedError),
    #[error("failed to write the blank scene: {0}")]
    Scene(#[from] SceneError),
    #[error("invalid project name: {0}")]
    InvalidName(String),
    #[error("the project folder already exists: {0}")]
    ProjectExists(PathBuf),
    #[error("engine binary is missing: {0}")]
    MissingBinary(PathBuf),
    #[error("the folder is not a NUTSSTUDIO project: {0}")]
    NotAProject(PathBuf),
    #[error("project manifest error: {0}")]
    Manifest(String),
    #[error("material error: {0}")]
    Material(#[from] MaterialError),
}

/// Sanitize a project name while keeping it readable.
pub fn sanitize_project_name(name: &str) -> Result<String, HubError> {
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed == "." || trimmed == ".." {
        return Err(HubError::InvalidName(name.to_owned()));
    }
    let cleaned: String = trimmed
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
    let cleaned = cleaned.trim().trim_end_matches('.').trim();
    if cleaned.is_empty() || cleaned == "." || cleaned == ".." {
        return Err(HubError::InvalidName(name.to_owned()));
    }
    Ok(cleaned.to_owned())
}

/// Create a self-contained blank project.
///
/// New projects start with an empty scene and only the folders required by the
/// engine (`bin` and `assets/scenes`). The optional binaries are copied into
/// `<project>/bin/` and frozen there. `engine_source_root` is retained for API
/// compatibility; no starter textures or materials are copied.
pub fn create_blank_project(
    parent_dir: &Path,
    project_name: &str,
    _engine_source_root: &Path,
    editor_bin_src: Option<&Path>,
    player_bin_src: Option<&Path>,
) -> Result<NutHubProject, HubError> {
    let name = sanitize_project_name(project_name)?;
    fs::create_dir_all(parent_dir)?;
    let project_dir = parent_dir.join(&name);
    if project_dir.exists() {
        return Err(HubError::ProjectExists(project_dir));
    }

    fs::create_dir_all(project_dir.join("bin"))?;

    let scene_path = project_dir.join(HUB_STARTUP_SCENE);
    Scene::blank_scene().save_to_file(&scene_path)?;

    let mut manifest = GameManifest::default();
    manifest.product_name = name.clone();
    manifest.startup_scene = HUB_STARTUP_SCENE.to_owned();
    manifest.version = VERSION.to_owned();
    manifest
        .save_to_file(&project_dir.join(crate::project::GAME_MANIFEST_FILE))
        .map_err(|error| HubError::Manifest(error.to_string()))?;

    let editor_rel = default_editor_rel_path();
    let player_rel = default_player_rel_path();
    if let Some(source) = editor_bin_src {
        copy_engine_binary(source, &project_dir.join(&editor_rel))?;
    }
    if let Some(source) = player_bin_src {
        copy_engine_binary(source, &project_dir.join(&player_rel))?;
    }

    let engine_version = default_engine_version();
    let timestamp = unix_now();
    write_engine_version_file(&project_dir, &engine_version, timestamp)?;

    let project = NutHubProject {
        name,
        project_path: project_dir.to_string_lossy().into_owned(),
        engine_version,
        editor_binary_rel_path: editor_rel,
        player_binary_rel_path: player_rel,
        startup_scene: HUB_STARTUP_SCENE.to_owned(),
        created_unix_secs: timestamp,
        last_opened_unix_secs: timestamp,
    };
    project.save_to_file(&project_dir.join(HUB_PROJECT_FILE))?;
    Ok(project)
}

/// Explicitly replace a project's frozen engine binaries with newer builds.
pub fn upgrade_project_binaries(
    project_dir: &Path,
    editor_bin_src: &Path,
    player_bin_src: &Path,
) -> Result<(), HubError> {
    let mut project = NutHubProject::load_from_dir(project_dir).unwrap_or_else(|_| NutHubProject {
        project_path: project_dir.to_string_lossy().into_owned(),
        ..NutHubProject::default()
    });
    copy_engine_binary(
        editor_bin_src,
        &project_dir.join(&project.editor_binary_rel_path),
    )?;
    copy_engine_binary(
        player_bin_src,
        &project_dir.join(&project.player_binary_rel_path),
    )?;

    project.engine_version = default_engine_version();
    write_engine_version_file(project_dir, &project.engine_version, unix_now())?;
    project.save_to_file(&project_dir.join(HUB_PROJECT_FILE))?;
    Ok(())
}

fn copy_engine_binary(source: &Path, destination: &Path) -> Result<(), HubError> {
    if !source.is_file() {
        return Err(HubError::MissingBinary(source.to_path_buf()));
    }
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::copy(source, destination)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let permissions = fs::Permissions::from_mode(0o755);
        fs::set_permissions(destination, permissions)?;
    }
    Ok(())
}

fn write_engine_version_file(
    project_dir: &Path,
    engine_version: &str,
    copied_unix_secs: u64,
) -> Result<(), HubError> {
    let bin = project_dir.join("bin");
    fs::create_dir_all(&bin)?;
    fs::write(
        bin.join("engine_version.txt"),
        format!("NUTSSTUDIO {engine_version}\ncopied_unix_secs={copied_unix_secs}\n"),
    )?;
    Ok(())
}

fn normalize_path_string(path: &str) -> String {
    path.replace('\\', "/")
        .trim_end_matches('/')
        .to_ascii_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "nuts_hub_{label}_{}_{}",
            std::process::id(),
            unique
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        path
    }

    #[test]
    fn blank_project_is_self_contained_and_freezes_binaries() {
        let root = temp_dir("blank_project");
        let engine = temp_dir("engine_source");
        fs::create_dir_all(engine.join("assets/textures")).expect("textures dir");
        fs::write(engine.join("assets/textures/checker.png"), b"checker").expect("checker");
        fs::write(engine.join("assets/textures/checker_normal.png"), b"normal")
            .expect("checker normal");
        fs::write(engine.join("assets/textures/particle_soft.png"), b"soft").expect("soft");
        let editor = root.join("source_editor.exe");
        let player = root.join("source_player.exe");
        fs::write(&editor, b"editor-v1").expect("write editor");
        fs::write(&player, b"player-v1").expect("write player");

        let parent = root.join("Projects");
        let project = create_blank_project(
            &parent,
            "My First Game",
            &engine,
            Some(&editor),
            Some(&player),
        )
        .expect("create blank project");

        assert_eq!(project.name, "My First Game");
        assert_eq!(project.startup_scene, HUB_STARTUP_SCENE);
        let project_dir = parent.join("My First Game");
        assert_eq!(PathBuf::from(&project.project_path), project_dir);

        for relative in [
            "assets/scenes/main.nutscene",
            "game.nutproj",
            "project.nuthub.ron",
            "bin/engine_version.txt",
        ] {
            assert!(
                project_dir.join(relative).is_file(),
                "{relative} must exist"
            );
        }
        for relative in [
            "assets/scripts",
            "assets/models",
            "assets/textures",
            "assets/particles",
            "assets/materials",
            "assets/editor_tools",
        ] {
            assert!(
                !project_dir.join(relative).exists(),
                "{relative} must not be created automatically"
            );
        }

        let scene = Scene::load_from_file(project_dir.join(HUB_STARTUP_SCENE)).expect("scene");
        assert_eq!(scene.entity_count(), 1);
        assert!(scene.main_camera_id().is_some());
        assert!(scene.find_by_name("Hero Cube").is_none());
        let manifest =
            GameManifest::load_from_file(&project_dir.join("game.nutproj")).expect("manifest");
        assert_eq!(manifest.product_name, "My First Game");
        assert_eq!(manifest.startup_scene, HUB_STARTUP_SCENE);

        let editor_dest = project_dir.join(&project.editor_binary_rel_path);
        let player_dest = project_dir.join(&project.player_binary_rel_path);
        assert_eq!(fs::read(&editor_dest).unwrap(), b"editor-v1");
        assert_eq!(fs::read(&player_dest).unwrap(), b"player-v1");

        // Frozen binaries must survive engine rebuilds.
        fs::write(&editor, b"editor-v2").expect("update source editor");
        fs::write(&player, b"player-v2").expect("update source player");
        assert_eq!(fs::read(&editor_dest).unwrap(), b"editor-v1");
        assert_eq!(fs::read(&player_dest).unwrap(), b"player-v1");

        upgrade_project_binaries(&project_dir, &editor, &player).expect("upgrade");
        assert_eq!(fs::read(&editor_dest).unwrap(), b"editor-v2");
        assert_eq!(fs::read(&player_dest).unwrap(), b"player-v2");

        let reloaded = NutHubProject::load_from_dir(&project_dir).expect("reload project");
        assert_eq!(reloaded.name, "My First Game");
        assert_eq!(reloaded.startup_scene, HUB_STARTUP_SCENE);

        fs::remove_dir_all(root).ok();
        fs::remove_dir_all(engine).ok();
    }

    #[test]
    fn registry_round_trips_and_deduplicates_projects() {
        let root = temp_dir("registry");
        let registry_file = registry_path(&root);
        let mut registry = NutHubRegistry::default();
        let project = NutHubProject {
            name: "Demo".to_owned(),
            project_path: root.join("Demo").to_string_lossy().into_owned(),
            last_opened_unix_secs: 42,
            ..NutHubProject::default()
        };
        registry.register(project.clone());
        registry.register(project.clone());
        assert_eq!(registry.projects.len(), 1);
        registry.default_parent_dir = root.to_string_lossy().into_owned();
        registry
            .save_to_file(&registry_file)
            .expect("save registry");

        let loaded = NutHubRegistry::load_or_default(&registry_file);
        assert_eq!(loaded.projects.len(), 1);
        assert_eq!(loaded.projects[0].name, "Demo");
        assert_eq!(loaded.default_parent_dir, root.to_string_lossy());

        assert!(loaded.sorted_projects()[0].last_opened_unix_secs == 42);
        assert!(registry.remove(&project.project_path));
        assert!(registry.projects.is_empty());

        fs::remove_dir_all(root).ok();
    }

    #[test]
    fn existing_game_manifest_is_adopted_as_a_project() {
        let dir = temp_dir("adopt");
        let mut manifest = GameManifest::default();
        manifest.product_name = "Adopted".to_owned();
        manifest.startup_scene = HUB_STARTUP_SCENE.to_owned();
        manifest
            .save_to_file(&dir.join("game.nutproj"))
            .expect("save manifest");

        let project = NutHubProject::load_from_dir(&dir).expect("adopt project");
        assert_eq!(project.name, "Adopted");
        assert_eq!(project.startup_scene, HUB_STARTUP_SCENE);
        assert_eq!(project.project_path, dir.to_string_lossy().to_string());

        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn invalid_names_are_rejected() {
        for name in ["", "  ", ".", ".."] {
            assert!(sanitize_project_name(name).is_err());
        }
        assert_eq!(sanitize_project_name("My Game").unwrap(), "My Game");
        assert_eq!(sanitize_project_name("Bad/Name").unwrap(), "Bad_Name");
        assert_eq!(sanitize_project_name("Bad:Name").unwrap(), "Bad_Name");
        assert_eq!(sanitize_project_name("Name...").unwrap(), "Name");
    }
}
