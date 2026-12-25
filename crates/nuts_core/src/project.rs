//! Standalone game manifests (`game.nutproj`) and the build exporter.
//!
//! A [`GameManifest`] describes how an exported game should launch (title,
//! window size, startup scene), while [`export_game_bundle`] packs the assets,
//! the manifest and an optional player executable into a self-contained folder
//! that `nuts_player` can run from anywhere.

use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::scene::DEFAULT_SCENE_PATH;

/// File name used for the standalone game manifest.
pub const GAME_MANIFEST_FILE: &str = "game.nutproj";

/// Asset folders copied into exported bundles (recursively).
///
/// The exporter walks `assets/` and copies every recognized asset; the
/// `assets/editor_tools` folder is always skipped.
pub const BUNDLE_ASSET_EXTENSIONS: [&str; 16] = [
    "nutscene",
    "nutfx",
    "nutprefab",
    "nutmat",
    "nutchar",
    "lua",
    "png",
    "jpg",
    "jpeg",
    "bmp",
    "obj",
    "fbx",
    "gltf",
    "glb",
    "nutmesh",
    "bin",
];

/// Folder holding editor-only Lua tools that are never packed.
pub const EDITOR_TOOLS_DIRECTORY: &str = "assets/editor_tools";

/// Operating system an exported bundle targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum BuildTarget {
    /// Windows x86_64, shipping a `.exe` player.
    #[default]
    WindowsX64,
    /// Linux x86_64, shipping an extension-less player binary.
    LinuxX64,
    /// A universal macOS player binary.
    MacOsUniversal,
    /// A WebGPU/WebAssembly bundle.
    WebWasm,
}

impl BuildTarget {
    /// Every target, in Build Settings order.
    pub const ALL: [Self; 4] = [
        Self::WindowsX64,
        Self::LinuxX64,
        Self::MacOsUniversal,
        Self::WebWasm,
    ];

    /// Human-readable label used by the editor and build reports.
    pub fn label(self) -> &'static str {
        match self {
            Self::WindowsX64 => "Windows x86_64",
            Self::LinuxX64 => "Linux x86_64",
            Self::MacOsUniversal => "macOS Universal",
            Self::WebWasm => "WebAssembly (WebGPU)",
        }
    }

    /// Folder-name suffix used by default export directories.
    pub fn export_suffix(self) -> &'static str {
        match self {
            Self::WindowsX64 => "WindowsX64",
            Self::LinuxX64 => "LinuxX64",
            Self::MacOsUniversal => "MacOsUniversal",
            Self::WebWasm => "WebWasm",
        }
    }

    /// File name of the player executable inside the bundle.
    pub fn player_binary_name(self) -> &'static str {
        match self {
            Self::WindowsX64 => "nuts_player.exe",
            Self::LinuxX64 | Self::MacOsUniversal => "nuts_player",
            Self::WebWasm => "nuts_player.wasm",
        }
    }

    /// Extension used by the product-named player alias.
    pub fn executable_extension(self) -> &'static str {
        match self {
            Self::WindowsX64 => ".exe",
            Self::LinuxX64 | Self::MacOsUniversal => "",
            Self::WebWasm => ".wasm",
        }
    }
}

/// Serialized `game.nutproj` document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GameManifest {
    /// Marketing name shown in the window title and export directory.
    #[serde(default = "default_product_name")]
    pub product_name: String,
    /// Studio name recorded in the build report.
    #[serde(default = "default_company_name")]
    pub company_name: String,
    /// Semantic game version shown in the window title.
    #[serde(default = "default_version")]
    pub version: String,
    /// Scene loaded when the exported player starts.
    #[serde(default = "default_startup_scene")]
    pub startup_scene: String,
    /// Initial window width in physical pixels.
    #[serde(default = "default_window_width")]
    pub window_width: u32,
    /// Initial window height in physical pixels.
    #[serde(default = "default_window_height")]
    pub window_height: u32,
    /// Whether the standalone player requests vertical sync.
    #[serde(default = "default_true")]
    pub vsync: bool,
    /// Platform this project is exported for.
    #[serde(default)]
    pub target_platform: BuildTarget,
}

fn default_product_name() -> String {
    "Nuts Adventure".to_owned()
}

fn default_company_name() -> String {
    "NUTSSTUDIO".to_owned()
}

fn default_version() -> String {
    "0.1.0".to_owned()
}

fn default_startup_scene() -> String {
    DEFAULT_SCENE_PATH.to_owned()
}

fn default_window_width() -> u32 {
    1280
}

fn default_window_height() -> u32 {
    720
}

fn default_true() -> bool {
    true
}

impl Default for GameManifest {
    fn default() -> Self {
        Self {
            product_name: default_product_name(),
            company_name: default_company_name(),
            version: default_version(),
            startup_scene: default_startup_scene(),
            window_width: default_window_width(),
            window_height: default_window_height(),
            vsync: default_true(),
            target_platform: BuildTarget::default(),
        }
    }
}

impl GameManifest {
    /// Create the built-in manifest.
    pub fn new() -> Self {
        Self::default()
    }

    /// Write this manifest as pretty RON.
    pub fn save_to_file(&self, path: &Path) -> Result<(), BuildError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut ron = ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())?;
        ron.push('\n');
        fs::write(path, ron)?;
        Ok(())
    }

    /// Read a manifest previously written by [`Self::save_to_file`].
    ///
    /// Missing fields fall back to the defaults, so hand-edited or older
    /// manifests keep loading.
    pub fn load_from_file(path: &Path) -> Result<Self, BuildError> {
        let text = fs::read_to_string(path)?;
        Ok(ron::from_str(&text)?)
    }

    /// Product name with filesystem-hostile characters removed.
    ///
    /// `"Nuts Adventure"` becomes `"NutsAdventure"`, which is used for the
    /// product-named executable and the default export folder.
    pub fn sanitized_product_name(&self) -> String {
        sanitize_product_name(&self.product_name)
    }

    /// Default export folder: `target/export/<Product>_<Target>`.
    pub fn default_export_dir(&self) -> PathBuf {
        PathBuf::from("target").join("export").join(format!(
            "{}_{}",
            self.sanitized_product_name(),
            self.target_platform.export_suffix()
        ))
    }

    /// Window size, clamped away from zero.
    pub fn window_size(&self) -> (u32, u32) {
        (self.window_width.max(1), self.window_height.max(1))
    }
}

/// Sanitize a product name for use in a file or folder name.
pub fn sanitize_product_name(name: &str) -> String {
    let mut sanitized: String = name
        .chars()
        .filter(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.')
        })
        .collect();
    while sanitized.ends_with('.') {
        sanitized.pop();
    }
    if sanitized.is_empty() {
        "Game".to_owned()
    } else {
        sanitized
    }
}

/// One asset copied into an exported bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackedAsset {
    /// Bundle-relative path using forward slashes.
    pub path: String,
    /// File size in bytes after copying.
    pub bytes: u64,
}

/// Result of one [`export_game_bundle`] run.
///
/// `total_files` and `total_bytes` count every file written into the bundle
/// except `build_report.ron` itself, which is the report describing them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BuildReport {
    pub product_name: String,
    pub company_name: String,
    pub version: String,
    pub target_platform: BuildTarget,
    pub startup_scene: String,
    /// Bundle directory as provided by the caller.
    pub output_dir: String,
    /// Bundle-relative name of the copied player executable, when present.
    pub player_binary: Option<String>,
    /// Packed scene, script and texture files, sorted by path.
    pub assets: Vec<PackedAsset>,
    pub total_files: usize,
    pub total_bytes: u64,
}

impl BuildReport {
    /// Number of packed asset files (scenes, scripts and textures).
    pub fn asset_count(&self) -> usize {
        self.assets.len()
    }

    /// Absolute or caller-relative path to the bundled player, if any.
    pub fn player_path(&self) -> Option<PathBuf> {
        self.player_binary
            .as_ref()
            .map(|name| PathBuf::from(&self.output_dir).join(name))
    }

    /// One-line console summary used by the editor.
    pub fn summary(&self) -> String {
        format!(
            "{} v{} | {} | {} assets | {} files | {} bytes",
            self.product_name,
            self.version,
            self.target_platform.label(),
            self.assets.len(),
            self.total_files,
            self.total_bytes
        )
    }
}

/// Errors produced by manifest IO and bundle exports.
#[derive(Debug, Error)]
pub enum BuildError {
    #[error("build I/O failed: {0}")]
    Io(#[from] io::Error),
    #[error("failed to serialize the game manifest: {0}")]
    Serialize(#[from] ron::Error),
    #[error("failed to parse the game manifest: {0}")]
    Deserialize(#[from] ron::error::SpannedError),
    #[error("the bundle output path is not a directory: {0}")]
    OutputNotDirectory(PathBuf),
    #[error("refusing to export a bundle over the project folder: {0}")]
    UnsafeOutput(PathBuf),
}

/// Pack `project_root` into a self-contained game bundle at `output_dir`.
///
/// The bundle always gets a `game.nutproj`, a `BUILD_INFO.txt` and a
/// `build_report.ron`. Scene, script and texture folders are copied with their
/// directory structure preserved; `assets/editor_tools` is never copied.
///
/// When `player_binary_src` points at an existing file it is copied as
/// `<target player name>` plus `<ProductName><target extension>` (for example
/// `nuts_player.exe` and `NutsAdventure.exe` for a Windows x86_64 build).
pub fn export_game_bundle(
    project_root: &Path,
    output_dir: &Path,
    manifest: &GameManifest,
    player_binary_src: Option<&Path>,
) -> Result<BuildReport, BuildError> {
    // Re-exporting replaces an existing bundle, so never let the output folder
    // be the project itself (or one of its ancestors).
    if let Ok(resolved_output) = output_dir.canonicalize() {
        let resolved_project = project_root
            .canonicalize()
            .unwrap_or_else(|_| project_root.to_path_buf());
        if resolved_output == resolved_project || resolved_project.starts_with(&resolved_output) {
            return Err(BuildError::UnsafeOutput(output_dir.to_path_buf()));
        }
    }

    prepare_output_dir(output_dir)?;

    // The manifest is written first so a partially copied bundle is still
    // self-describing.
    let manifest_path = output_dir.join(GAME_MANIFEST_FILE);
    manifest.save_to_file(&manifest_path)?;

    let mut assets = Vec::new();
    for (relative_path, source) in collect_asset_files(project_root)? {
        let destination = output_dir.join(&relative_path);
        if let Some(parent) = destination.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::copy(&source, &destination)?;
        assets.push(PackedAsset {
            path: relative_path,
            bytes: fs::metadata(&destination)?.len(),
        });
    }

    // `BUILD_INFO.txt` is written before totals are computed so the report can
    // count it; only `build_report.ron` itself stays outside the totals.
    let mut extra_files = vec![manifest_path];
    let mut player_binary = None;
    if let Some(source) = player_binary_src.filter(|path| path.is_file()) {
        let primary_name = manifest.target_platform.player_binary_name().to_owned();
        let primary = output_dir.join(&primary_name);
        fs::copy(source, &primary)?;
        extra_files.push(primary);
        player_binary = Some(primary_name);

        let alias_name = format!(
            "{}{}",
            manifest.sanitized_product_name(),
            manifest.target_platform.executable_extension()
        );
        if Some(alias_name.as_str()) != player_binary.as_deref() {
            let alias = output_dir.join(&alias_name);
            fs::copy(source, &alias)?;
            extra_files.push(alias);
        }
    }

    let info_path = output_dir.join("BUILD_INFO.txt");
    fs::write(
        &info_path,
        build_info_text(manifest, &assets, player_binary.as_deref()),
    )?;
    extra_files.push(info_path);

    let total_bytes = assets.iter().map(|asset| asset.bytes).sum::<u64>()
        + extra_files
            .iter()
            .filter_map(|path| fs::metadata(path).ok())
            .map(|metadata| metadata.len())
            .sum::<u64>();
    let total_files = assets.len() + extra_files.len();

    let report = BuildReport {
        product_name: manifest.product_name.clone(),
        company_name: manifest.company_name.clone(),
        version: manifest.version.clone(),
        target_platform: manifest.target_platform,
        startup_scene: manifest.startup_scene.clone(),
        output_dir: output_dir.to_string_lossy().into_owned(),
        player_binary,
        assets,
        total_files,
        total_bytes,
    };

    let mut report_ron = ron::ser::to_string_pretty(&report, ron::ser::PrettyConfig::default())?;
    report_ron.push('\n');
    fs::write(output_dir.join("build_report.ron"), report_ron)?;

    Ok(report)
}

/// Create the output folder, replacing a previous bundle when one is found.
fn prepare_output_dir(output_dir: &Path) -> Result<(), BuildError> {
    if output_dir.exists() {
        if !output_dir.is_dir() {
            return Err(BuildError::OutputNotDirectory(output_dir.to_path_buf()));
        }
        // Re-exporting replaces the old bundle wholesale so deleted assets and
        // editor-only files can never linger in a new build.
        if output_dir.join(GAME_MANIFEST_FILE).is_file() {
            fs::remove_dir_all(output_dir)?;
        }
    }
    fs::create_dir_all(output_dir)?;
    Ok(())
}

/// Collect every scene, script, texture and model below `<project>/assets`.
fn collect_asset_files(project_root: &Path) -> Result<Vec<(String, PathBuf)>, BuildError> {
    let mut files = Vec::new();
    collect_files(project_root, &project_root.join("assets"), &mut files)?;
    files.sort_by(|left, right| left.0.cmp(&right.0));
    Ok(files)
}

fn collect_files(
    project_root: &Path,
    directory: &Path,
    files: &mut Vec<(String, PathBuf)>,
) -> Result<(), BuildError> {
    let entries = match fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };

    for entry in entries {
        let path = entry?.path();
        if path.is_dir() {
            if is_editor_tools_path(&path) {
                continue;
            }
            collect_files(project_root, &path, files)?;
            continue;
        }

        if is_bundle_asset(&path) {
            let relative = path.strip_prefix(project_root).unwrap_or(&path);
            files.push((bundle_relative_path(relative), path));
        }
    }

    Ok(())
}

/// True for extensions copied into game bundles.
fn is_bundle_asset(path: &Path) -> bool {
    path.extension()
        .and_then(|value| value.to_str())
        .map(|value| {
            let value = value.to_ascii_lowercase();
            BUNDLE_ASSET_EXTENSIONS.contains(&value.as_str())
        })
        .unwrap_or(false)
}

/// True when any path component is the editor-only `editor_tools` folder.
fn is_editor_tools_path(path: &Path) -> bool {
    path.components().any(|component| match component {
        Component::Normal(name) => name.eq_ignore_ascii_case("editor_tools"),
        _ => false,
    })
}

/// Bundle-relative path with forward slashes and no leading prefix.
fn bundle_relative_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

/// Human-readable manifest of the packed bundle.
fn build_info_text(
    manifest: &GameManifest,
    assets: &[PackedAsset],
    player_binary: Option<&str>,
) -> String {
    let (width, height) = manifest.window_size();
    let mut text = String::new();
    text.push_str("NUTSSTUDIO standalone bundle\n");
    text.push_str("============================\n");
    text.push_str(&format!("Product:       {}\n", manifest.product_name));
    text.push_str(&format!("Company:       {}\n", manifest.company_name));
    text.push_str(&format!("Version:       {}\n", manifest.version));
    text.push_str(&format!(
        "Target:        {}\n",
        manifest.target_platform.label()
    ));
    text.push_str(&format!("Startup scene: {}\n", manifest.startup_scene));
    text.push_str(&format!(
        "Window:        {width} x {height} (vsync {})\n",
        if manifest.vsync { "on" } else { "off" }
    ));
    text.push_str(&format!(
        "Player binary: {}\n",
        player_binary.unwrap_or("not included")
    ));
    text.push_str(&format!("Packed assets ({}):\n", assets.len()));
    for asset in assets {
        text.push_str(&format!("  {} ({} bytes)\n", asset.path, asset.bytes));
    }
    text.push_str("\nEditor tools (assets/editor_tools) are never packed.\n");
    text.push_str("See build_report.ron for the exact bundle totals.\n");
    text
}

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        let directory = std::env::temp_dir().join(format!(
            "nuts_core_project_{}_{}_{}",
            std::process::id(),
            unique,
            name
        ));
        fs::create_dir_all(&directory).expect("create temp directory");
        directory
    }

    fn write_file(path: &Path, contents: &[u8]) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent directory");
        }
        fs::write(path, contents).expect("write file");
    }

    #[test]
    fn game_manifest_defaults_match_the_product_spec() {
        let manifest = GameManifest::default();
        assert_eq!(manifest.product_name, "Nuts Adventure");
        assert_eq!(manifest.company_name, "NUTSSTUDIO");
        assert_eq!(manifest.version, "0.1.0");
        assert_eq!(manifest.startup_scene, DEFAULT_SCENE_PATH);
        assert_eq!((manifest.window_width, manifest.window_height), (1280, 720));
        assert!(manifest.vsync);
        assert_eq!(manifest.target_platform, BuildTarget::WindowsX64);
        assert_eq!(
            manifest.default_export_dir(),
            PathBuf::from("target/export/NutsAdventure_WindowsX64")
        );
    }

    #[test]
    fn game_manifest_round_trips_through_ron() {
        let directory = temp_dir("manifest");
        let path = directory.join(GAME_MANIFEST_FILE);
        let manifest = GameManifest {
            product_name: "Space Nuts".to_owned(),
            company_name: "Nut Corp".to_owned(),
            version: "1.4.2".to_owned(),
            startup_scene: "assets/scenes/space.nutscene".to_owned(),
            window_width: 1920,
            window_height: 1080,
            vsync: false,
            target_platform: BuildTarget::LinuxX64,
        };

        manifest.save_to_file(&path).expect("save manifest");
        let text = fs::read_to_string(&path).expect("read manifest");
        assert!(text.contains("product_name"));
        assert!(text.contains("LinuxX64"));

        let loaded = GameManifest::load_from_file(&path).expect("load manifest");
        assert_eq!(loaded, manifest);
        assert_eq!(
            loaded.default_export_dir(),
            PathBuf::from("target/export/SpaceNuts_LinuxX64")
        );

        fs::remove_dir_all(directory).ok();
    }

    #[test]
    fn partial_game_manifests_fall_back_to_defaults() {
        let directory = temp_dir("partial_manifest");
        let path = directory.join(GAME_MANIFEST_FILE);
        fs::write(&path, "(product_name: \"Custom\", window_width: 800)").expect("write manifest");

        let manifest = GameManifest::load_from_file(&path).expect("load partial manifest");
        assert_eq!(manifest.product_name, "Custom");
        assert_eq!(manifest.window_width, 800);
        assert_eq!(manifest.company_name, "NUTSSTUDIO");
        assert_eq!(manifest.window_height, 720);
        assert!(manifest.vsync);
        assert_eq!(manifest.target_platform, BuildTarget::WindowsX64);

        fs::remove_dir_all(directory).ok();
    }

    #[test]
    fn product_names_are_sanitized_for_files() {
        assert_eq!(sanitize_product_name("Nuts Adventure"), "NutsAdventure");
        assert_eq!(sanitize_product_name("Nuts: Adventure?!"), "NutsAdventure");
        assert_eq!(sanitize_product_name("  "), "Game");
        assert_eq!(sanitize_product_name("My_Game.v2"), "My_Game.v2");
    }

    #[test]
    fn export_game_bundle_copies_assets_and_skips_editor_tools() {
        let project = temp_dir("export_project");
        write_file(
            &project.join("assets/scenes/default.nutscene"),
            b"(entities: [])",
        );
        write_file(
            &project.join("assets/scenes/level2.nutscene"),
            b"(entities: [])",
        );
        write_file(
            &project.join("assets/scripts/game.lua"),
            b"function on_update() end\n",
        );
        write_file(&project.join("assets/textures/checker.png"), b"png-bytes");
        write_file(&project.join("assets/models/ship.obj"), b"v 0 0 0\n");
        write_file(&project.join("assets/models/crate.gltf"), b"{}");
        write_file(&project.join("assets/models/crate.bin"), b"bin-bytes");
        write_file(&project.join("assets/models/terrain.nutmesh"), b"v 0 0 0\n");
        write_file(
            &project.join("assets/materials/gold.nutmat"),
            b"(name: \"Gold\")",
        );
        write_file(
            &project.join("assets/textures/nested/deep.jpg"),
            b"jpeg-bytes",
        );
        write_file(
            &project.join("assets/editor_tools/tool.lua"),
            b"function on_gui() end\n",
        );
        write_file(
            &project.join("assets/editor_tools/nested/secret.lua"),
            b"--",
        );
        write_file(&project.join("assets/scenes/notes.txt"), b"ignored");

        let output = temp_dir("export_output").join("bundle");
        let manifest = GameManifest::default();
        let report = export_game_bundle(&project, &output, &manifest, None).expect("export bundle");

        assert!(output.join(GAME_MANIFEST_FILE).is_file());
        assert!(output.join("BUILD_INFO.txt").is_file());
        assert!(output.join("build_report.ron").is_file());
        assert!(output.join("assets/scenes/default.nutscene").is_file());
        assert!(output.join("assets/scenes/level2.nutscene").is_file());
        assert!(output.join("assets/scripts/game.lua").is_file());
        assert!(output.join("assets/textures/checker.png").is_file());
        assert!(output.join("assets/models/ship.obj").is_file());
        assert!(output.join("assets/models/crate.gltf").is_file());
        assert!(output.join("assets/models/crate.bin").is_file());
        assert!(output.join("assets/models/terrain.nutmesh").is_file());
        assert!(output.join("assets/materials/gold.nutmat").is_file());
        assert!(output.join("assets/textures/nested/deep.jpg").is_file());

        assert!(!output.join("assets/editor_tools").exists());
        assert!(!output.join("assets/editor_tools/tool.lua").exists());
        assert!(!output
            .join("assets/editor_tools/nested/secret.lua")
            .exists());
        assert!(!output.join("assets/scenes/notes.txt").exists());

        assert_eq!(report.target_platform, BuildTarget::WindowsX64);
        assert_eq!(report.player_binary, None);
        assert_eq!(report.asset_count(), 10);
        assert!(report
            .assets
            .iter()
            .all(|asset| !asset.path.contains("editor_tools")));
        assert_eq!(
            report
                .assets
                .iter()
                .map(|asset| asset.path.as_str())
                .collect::<Vec<_>>(),
            vec![
                "assets/materials/gold.nutmat",
                "assets/models/crate.bin",
                "assets/models/crate.gltf",
                "assets/models/ship.obj",
                "assets/models/terrain.nutmesh",
                "assets/scenes/default.nutscene",
                "assets/scenes/level2.nutscene",
                "assets/scripts/game.lua",
                "assets/textures/checker.png",
                "assets/textures/nested/deep.jpg",
            ]
        );
        // Assets + game.nutproj + BUILD_INFO.txt (the report itself is excluded).
        assert_eq!(report.total_files, 12);
        assert!(report.total_bytes >= 60);
        assert!(report.summary().contains("Nuts Adventure v0.1.0"));

        let saved_report =
            fs::read_to_string(output.join("build_report.ron")).expect("read build report");
        let parsed: BuildReport = ron::from_str(&saved_report).expect("parse build report");
        assert_eq!(parsed.total_files, report.total_files);
        assert_eq!(parsed.total_bytes, report.total_bytes);
        assert_eq!(parsed.assets, report.assets);

        // Re-exporting replaces the bundle: stale files must not survive.
        write_file(&output.join("assets/editor_tools/stale.lua"), b"--");
        export_game_bundle(&project, &output, &manifest, None).expect("re-export bundle");
        assert!(!output.join("assets/editor_tools").exists());

        fs::remove_dir_all(&project).ok();
        fs::remove_dir_all(output.parent().expect("bundle parent")).ok();
    }

    #[test]
    fn export_refuses_to_overwrite_the_project_folder() {
        let project = temp_dir("unsafe_project");
        write_file(&project.join("game.nutproj"), b"(product_name: \"Custom\")");
        let manifest = GameManifest::default();

        let error = export_game_bundle(&project, &project, &manifest, None)
            .expect_err("exporting over the project must fail");
        assert!(matches!(error, BuildError::UnsafeOutput(_)));
        assert!(project.join("game.nutproj").is_file());

        fs::remove_dir_all(project).ok();
    }

    #[test]
    fn export_game_bundle_copies_and_aliases_the_player_binary() {
        let project = temp_dir("player_project");
        write_file(
            &project.join("assets/scenes/default.nutscene"),
            b"(entities: [])",
        );

        let source_dir = temp_dir("player_source");
        let player = source_dir.join("nuts_player.exe");
        fs::write(&player, b"fake-player-binary").expect("write player");

        let output = temp_dir("player_output").join("bundle");
        let manifest = GameManifest {
            product_name: "Nuts Adventure".to_owned(),
            target_platform: BuildTarget::WindowsX64,
            ..GameManifest::default()
        };
        let report = export_game_bundle(&project, &output, &manifest, Some(&player))
            .expect("export bundle with player");

        assert_eq!(report.player_binary.as_deref(), Some("nuts_player.exe"));
        assert!(output.join("nuts_player.exe").is_file());
        assert!(output.join("NutsAdventure.exe").is_file());
        assert_eq!(
            fs::read(output.join("NutsAdventure.exe")).expect("read alias"),
            fs::read(&player).expect("read source")
        );
        assert_eq!(
            report.player_path().as_deref(),
            Some(output.join("nuts_player.exe").as_path())
        );

        let info = fs::read_to_string(output.join("BUILD_INFO.txt")).expect("read build info");
        assert!(info.contains("Nuts Adventure"));
        assert!(info.contains("nuts_player.exe"));
        assert!(info.contains("editor_tools"));

        // A Linux bundle keeps extension-less player names.
        let linux_manifest = GameManifest {
            target_platform: BuildTarget::LinuxX64,
            ..manifest.clone()
        };
        let linux_output = temp_dir("linux_output").join("bundle");
        let linux_report =
            export_game_bundle(&project, &linux_output, &linux_manifest, Some(&player))
                .expect("export linux bundle");
        assert_eq!(linux_report.player_binary.as_deref(), Some("nuts_player"));
        assert!(linux_output.join("nuts_player").is_file());
        assert!(linux_output.join("NutsAdventure").is_file());
        assert!(!linux_output.join("nuts_player.exe").exists());

        fs::remove_dir_all(&project).ok();
        fs::remove_dir_all(&source_dir).ok();
        fs::remove_dir_all(output.parent().expect("bundle parent")).ok();
        fs::remove_dir_all(linux_output.parent().expect("bundle parent")).ok();
    }
}
