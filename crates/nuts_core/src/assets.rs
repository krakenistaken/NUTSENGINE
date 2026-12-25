//! Project asset discovery: freeform folders, recursive cataloguing and
//! external-file importing.
//!
//! [`AssetCatalog::scan`] walks the whole `assets/` tree, recording folders and
//! every recognized file. Users can create arbitrary folders with
//! [`create_folder`] and copy external files into any of them with
//! [`import_file_to_folder`], which is what the editor's Assets browser and
//! OS drag-and-drop use.

use std::fs;
use std::path::{Component, Path, PathBuf};

use thiserror::Error;

use crate::mesh::{MeshAsset, MeshError};
use crate::scene::Scene;

/// Root folder every asset lives under.
pub const ASSETS_ROOT: &str = "assets";

/// Broad category of a project asset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AssetKind {
    /// A directory below `assets/`.
    Folder,
    /// Wavefront `.obj` or static `.fbx` mesh.
    Model3D,
    /// Skinned `.nutchar` character.
    Character,
    /// `.png`, `.jpg`, `.jpeg` or `.bmp` image.
    Texture2D,
    /// `.nutscene` scene document.
    Scene,
    /// `.nutfx` particle effect configuration.
    ParticleEffect,
    /// `.nutprefab` reusable entity subtree.
    Prefab,
    /// `.nutmat` PBR material.
    Material,
    /// `.nutanim` animation state-machine controller.
    Animator,
    /// Gameplay Lua script.
    Script,
    /// Any other file the browser can still show and import.
    Other,
}

impl AssetKind {
    /// Human-readable name used by the Assets tab.
    pub fn label(self) -> &'static str {
        match self {
            Self::Folder => "Folder",
            Self::Model3D => "3D Model",
            Self::Character => "Character",
            Self::Texture2D => "2D Texture",
            Self::Scene => "Scene",
            Self::ParticleEffect => "Particle Effect",
            Self::Prefab => "Prefab",
            Self::Material => "Material",
            Self::Animator => "Animator",
            Self::Script => "Script",
            Self::Other => "File",
        }
    }

    /// Short badge shown on asset tiles.
    pub fn badge(self) -> &'static str {
        match self {
            Self::Folder => "DIR",
            Self::Model3D => "3D",
            Self::Character => "CHR",
            Self::Texture2D => "2D",
            Self::Scene => "SCN",
            Self::ParticleEffect => "FX",
            Self::Prefab => "PFB",
            Self::Material => "MAT",
            Self::Animator => "ANM",
            Self::Script => "LUA",
            Self::Other => "FILE",
        }
    }

    /// True for anything that can be dragged onto a scene or the Inspector.
    pub fn is_assignable(self) -> bool {
        matches!(
            self,
            Self::Model3D
                | Self::Character
                | Self::Texture2D
                | Self::ParticleEffect
                | Self::Prefab
                | Self::Material
                | Self::Animator
        )
    }
}

/// One folder or file discovered under `assets/`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssetEntry {
    /// Normalized path relative to the project root, using forward slashes.
    pub relative_path: String,
    /// Display name (file name, or folder name for directories).
    pub name: String,
    /// Parent folder relative to the project root, e.g. `assets/models`.
    pub parent_folder: String,
    pub kind: AssetKind,
    /// File size in bytes; `0` for folders.
    pub size_bytes: u64,
}

/// Snapshot of every folder and recognized asset in a project.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AssetCatalog {
    entries: Vec<AssetEntry>,
}

impl AssetCatalog {
    /// Recursively scan `<project_root>/assets`.
    pub fn scan(project_root: &Path) -> Self {
        let mut entries = Vec::new();
        let assets_root = project_root.join(ASSETS_ROOT);
        if assets_root.is_dir() {
            collect_entries(project_root, &assets_root, &mut entries);
        }
        entries.sort_by(|left, right| left.relative_path.cmp(&right.relative_path));
        Self { entries }
    }

    /// Every discovered folder and file, sorted by relative path.
    pub fn entries(&self) -> &[AssetEntry] {
        &self.entries
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Find one entry by its project-relative path.
    pub fn find(&self, relative_path: &str) -> Option<&AssetEntry> {
        self.entries
            .iter()
            .find(|entry| entry.relative_path == relative_path)
    }

    /// Entries of one kind, in path order.
    pub fn filtered(&self, kind: AssetKind) -> Vec<&AssetEntry> {
        self.entries
            .iter()
            .filter(|entry| entry.kind == kind)
            .collect()
    }

    /// Direct children of `folder_rel_path`: subfolders first, then files.
    ///
    /// This is the Unity-style folder view. An empty path refers to `assets`.
    pub fn entries_in_folder(&self, folder_rel_path: &str) -> Vec<&AssetEntry> {
        let folder = normalize_folder(folder_rel_path);
        let mut children: Vec<&AssetEntry> = self
            .entries
            .iter()
            .filter(|entry| entry.parent_folder == folder)
            .collect();
        children.sort_by(|left, right| {
            let left_folder = left.kind == AssetKind::Folder;
            let right_folder = right.kind == AssetKind::Folder;
            right_folder
                .cmp(&left_folder)
                .then_with(|| {
                    left.name
                        .to_ascii_lowercase()
                        .cmp(&right.name.to_ascii_lowercase())
                })
                .then_with(|| left.name.cmp(&right.name))
        });
        children
    }

    /// Every folder, starting with the `assets` root, sorted by path.
    pub fn all_folders(&self) -> Vec<String> {
        let mut folders = vec![ASSETS_ROOT.to_owned()];
        folders.extend(
            self.entries
                .iter()
                .filter(|entry| entry.kind == AssetKind::Folder)
                .map(|entry| entry.relative_path.clone()),
        );
        folders.sort();
        folders.dedup();
        folders
    }

    /// Every `.obj` anywhere under `assets/`.
    pub fn all_models_3d(&self) -> Vec<&AssetEntry> {
        self.filtered(AssetKind::Model3D)
    }

    /// Every `.nutchar` anywhere under `assets/`.
    pub fn all_characters(&self) -> Vec<&AssetEntry> {
        self.filtered(AssetKind::Character)
    }

    /// Every `.png`/`.jpg`/`.jpeg`/`.bmp` anywhere under `assets/`.
    pub fn all_textures_2d(&self) -> Vec<&AssetEntry> {
        self.filtered(AssetKind::Texture2D)
    }

    /// Every `.nutscene` anywhere under `assets/`.
    pub fn scenes(&self) -> Vec<&AssetEntry> {
        self.filtered(AssetKind::Scene)
    }

    /// Every `.nutfx` particle effect anywhere under `assets/`.
    pub fn all_particle_effects(&self) -> Vec<&AssetEntry> {
        self.filtered(AssetKind::ParticleEffect)
    }

    /// Every `.nutprefab` anywhere under `assets/`.
    pub fn all_prefabs(&self) -> Vec<&AssetEntry> {
        self.filtered(AssetKind::Prefab)
    }

    /// Every `.nutmat` PBR material anywhere under `assets/`.
    pub fn all_materials(&self) -> Vec<&AssetEntry> {
        self.filtered(AssetKind::Material)
    }

    /// Every `.nutanim` animation controller anywhere under `assets/`.
    pub fn all_animators(&self) -> Vec<&AssetEntry> {
        self.filtered(AssetKind::Animator)
    }

    /// Every `.lua` anywhere under `assets/`.
    pub fn scripts(&self) -> Vec<&AssetEntry> {
        self.filtered(AssetKind::Script)
    }

    /// Alias kept for callers that predate `all_models_3d`.
    pub fn models_3d(&self) -> Vec<&AssetEntry> {
        self.all_models_3d()
    }

    /// Alias kept for callers that predate `all_textures_2d`.
    pub fn textures_2d(&self) -> Vec<&AssetEntry> {
        self.all_textures_2d()
    }
}

/// Errors produced while creating folders or importing external files.
#[derive(Debug, Error)]
pub enum ImportError {
    #[error("asset I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("unsupported asset type: {0}")]
    Unsupported(PathBuf),
    #[error("the source path is not a file: {0}")]
    NotAFile(PathBuf),
    #[error("invalid folder name: {0}")]
    InvalidFolderName(String),
    #[error("the folder already exists: {0}")]
    FolderExists(String),
    #[error("a file or folder with that name already exists: {0}")]
    DestinationExists(PathBuf),
    #[error("target folder must be inside assets/: {0}")]
    OutsideAssets(String),
    #[error("invalid 3D model: {0}")]
    Mesh(#[from] MeshError),
    #[error("FBX import failed: {0}")]
    Fbx(#[from] crate::fbx::FbxError),
    #[error("invalid image: {0}")]
    Image(#[from] image::ImageError),
}

/// Create `new_folder_name` inside `parent_rel_folder` (under `assets/`).
///
/// The name is sanitized for the filesystem; the returned path is relative to
/// the project root, e.g. `assets/MyProps`.
pub fn create_folder(
    project_root: &Path,
    parent_rel_folder: &str,
    new_folder_name: &str,
) -> Result<String, ImportError> {
    let parent = normalize_folder(parent_rel_folder);
    validate_folder_path(&parent)?;
    let name = sanitize_folder_name(new_folder_name)?;

    let relative = format!("{parent}/{name}");
    let destination = project_root.join(&relative);
    if destination.exists() {
        return Err(ImportError::FolderExists(relative));
    }
    fs::create_dir_all(&destination)?;
    Ok(relative)
}

/// Default stem used by [`create_scene_asset`].
const NEW_SCENE_STEM: &str = "New Scene";
/// Default stem used by [`create_script_asset`].
const NEW_SCRIPT_STEM: &str = "New Script";
/// Default stem used by [`create_animator_asset`].
const NEW_ANIMATOR_STEM: &str = "New Animator";

/// Starter contents of a script created from the Assets browser.
const NEW_SCRIPT_TEMPLATE: &str = "\
-- New Script
--
-- on_start(id) runs once when Play Mode starts.
-- on_update(id, dt) runs every simulated frame.

function on_start(id)
end

function on_update(id, dt)
end
";

/// Resolve an existing folder under `assets/`, creating it when missing.
fn creation_folder(project_root: &Path, folder_rel_path: &str) -> Result<PathBuf, ImportError> {
    let folder = normalize_folder(folder_rel_path);
    validate_folder_path(&folder)?;
    let absolute = project_root.join(&folder);
    fs::create_dir_all(&absolute)?;
    Ok(absolute)
}

/// First free `<stem>.<extension>` / `<stem> N.<extension>` in `folder`.
fn unique_asset_path(folder: &Path, stem: &str, extension: &str) -> Result<PathBuf, ImportError> {
    for index in 1..1000 {
        let name = if index == 1 {
            format!("{stem}.{extension}")
        } else {
            format!("{stem} {index}.{extension}")
        };
        let candidate = folder.join(name);
        if !candidate.exists() {
            return Ok(candidate);
        }
    }
    Err(ImportError::DestinationExists(folder.to_path_buf()))
}

/// Create an empty `.nutscene` asset in `folder_rel_path`.
///
/// The new scene contains only a Main Camera so it opens and plays cleanly.
/// Names are automatic (`New Scene.nutscene`, then `New Scene 2.nutscene`, ...)
/// and the editor immediately lets the user rename the tile.
pub fn create_scene_asset(
    project_root: &Path,
    folder_rel_path: &str,
) -> Result<AssetEntry, ImportError> {
    let folder = creation_folder(project_root, folder_rel_path)?;
    let path = unique_asset_path(&folder, NEW_SCENE_STEM, "nutscene")?;

    let mut scene = Scene::empty();
    scene.add_main_camera();
    scene.add_default_directional_light();
    scene.update_world_transforms();
    scene
        .save_to_file(&path)
        .map_err(|error| ImportError::Io(std::io::Error::other(error.to_string())))?;
    entry_for_path(project_root, &path)
}

/// Create a starter `.lua` script asset in `folder_rel_path`.
///
/// Names are automatic (`New Script.lua`, then `New Script 2.lua`, ...).
pub fn create_script_asset(
    project_root: &Path,
    folder_rel_path: &str,
) -> Result<AssetEntry, ImportError> {
    let folder = creation_folder(project_root, folder_rel_path)?;
    let path = unique_asset_path(&folder, NEW_SCRIPT_STEM, "lua")?;
    fs::write(&path, NEW_SCRIPT_TEMPLATE)?;
    entry_for_path(project_root, &path)
}

/// Create a starter `.nutanim` animation controller in `folder_rel_path`.
///
/// The asset contains a Base Layer with an `Idle` state and a `speed` float
/// parameter, so it plays something immediately when assigned to a character.
pub fn create_animator_asset(
    project_root: &Path,
    folder_rel_path: &str,
) -> Result<AssetEntry, ImportError> {
    let folder = creation_folder(project_root, folder_rel_path)?;
    let path = unique_asset_path(&folder, NEW_ANIMATOR_STEM, "nutanim")?;
    let name = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or(NEW_ANIMATOR_STEM);
    let controller = crate::animator::AnimatorControllerAsset::default_starter(name);
    controller
        .save_to_file(&path)
        .map_err(|error| ImportError::Io(std::io::Error::other(error.to_string())))?;
    entry_for_path(project_root, &path)
}

/// Copy an external file into `target_rel_folder` under `assets/`.
///
/// `.obj` models and images are validated before copying, so broken assets
/// never make it into the project. Unsupported extensions are copied as
/// [`AssetKind::Other`], which lets the browser own any file the user drops in.
pub fn import_file_to_folder(
    src_path: &Path,
    project_root: &Path,
    target_rel_folder: &str,
) -> Result<AssetEntry, ImportError> {
    if !src_path.is_file() {
        return Err(ImportError::NotAFile(src_path.to_path_buf()));
    }

    let folder = normalize_folder(target_rel_folder);
    validate_folder_path(&folder)?;

    let Some(file_name) = src_path.file_name().and_then(|name| name.to_str()) else {
        return Err(ImportError::Unsupported(src_path.to_path_buf()));
    };
    let file_name = sanitize_file_name(file_name);
    if file_name.is_empty() {
        return Err(ImportError::Unsupported(src_path.to_path_buf()));
    }

    if src_path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("fbx"))
    {
        return match crate::fbx::import_fbx_into_project(src_path, project_root, &folder)? {
            crate::fbx::FbxImportOutcome::StaticModel { model_entry, .. } => Ok(model_entry),
            crate::fbx::FbxImportOutcome::RiggedCharacter { nutchar_entry, .. } => {
                Ok(nutchar_entry)
            }
        };
    }

    let kind = kind_for_name(&file_name);
    match kind {
        AssetKind::Model3D => {
            MeshAsset::load_from_file(src_path)?;
        }
        AssetKind::Texture2D => {
            image::open(src_path)?;
        }
        AssetKind::Character
        | AssetKind::Folder
        | AssetKind::Scene
        | AssetKind::ParticleEffect
        | AssetKind::Prefab
        | AssetKind::Material
        | AssetKind::Animator
        | AssetKind::Script
        | AssetKind::Other => {}
    }

    let destination_dir = project_root.join(&folder);
    fs::create_dir_all(&destination_dir)?;
    let destination = destination_dir.join(&file_name);
    if !same_file(src_path, &destination) {
        fs::copy(src_path, &destination)?;
    }

    Ok(AssetEntry {
        relative_path: format!("{folder}/{file_name}"),
        name: file_name,
        parent_folder: folder,
        kind,
        size_bytes: fs::metadata(&destination)
            .map(|metadata| metadata.len())
            .unwrap_or(0),
    })
}

/// Import an external file into the conventional folder for its type.
///
/// Kept for callers that predate freeform folders; the editor imports into the
/// currently browsed folder with [`import_file_to_folder`] instead.
pub fn import_external_asset(
    src_path: &Path,
    project_root: &Path,
) -> Result<AssetEntry, ImportError> {
    let extension = src_path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let folder = match extension.as_str() {
        "obj" | "fbx" => "assets/models",
        "png" | "jpg" | "jpeg" | "bmp" => "assets/textures",
        "nutscene" => "assets/scenes",
        "nutfx" => "assets/particles",
        "nutmat" => "assets/materials",
        "nutprefab" => "assets/prefabs",
        "lua" => "assets/scripts",
        _ => return Err(ImportError::Unsupported(src_path.to_path_buf())),
    };
    import_file_to_folder(src_path, project_root, folder)
}

/// Move a file or folder into another folder under `assets/`.
///
/// Dragging an asset onto the folder tree uses this. Moving an item into its
/// current folder is a no-op that returns the existing entry. Folders cannot be
/// moved inside themselves, and collisions are reported instead of overwriting.
pub fn move_asset_to_folder(
    project_root: &Path,
    source_relative: &str,
    target_rel_folder: &str,
) -> Result<AssetEntry, ImportError> {
    let source_relative = source_relative
        .trim()
        .trim_matches(['/', '\\'])
        .replace('\\', "/");
    if !(source_relative == ASSETS_ROOT || source_relative.starts_with("assets/")) {
        return Err(ImportError::OutsideAssets(source_relative));
    }
    let source_path = project_root.join(&source_relative);
    if !source_path.exists() {
        return Err(ImportError::NotAFile(source_path));
    }

    let target = normalize_folder(target_rel_folder);
    validate_folder_path(&target)?;

    let Some(name) = source_path.file_name().and_then(|name| name.to_str()) else {
        return Err(ImportError::Unsupported(source_path));
    };
    let name = sanitize_file_name(name);
    if name.is_empty() {
        return Err(ImportError::Unsupported(source_path));
    }

    // Already in the requested folder: nothing to do.
    if let Ok(existing) = entry_for_path(project_root, &source_path) {
        if existing.parent_folder == target {
            return Ok(existing);
        }
    }

    // Never move a folder inside itself or one of its descendants.
    if source_path.is_dir()
        && (target == source_relative || target.starts_with(&format!("{source_relative}/")))
    {
        return Err(ImportError::InvalidFolderName(target));
    }

    let destination_dir = project_root.join(&target);
    fs::create_dir_all(&destination_dir)?;
    let destination = destination_dir.join(&name);
    if destination.exists() {
        return Err(ImportError::DestinationExists(destination));
    }

    if fs::rename(&source_path, &destination).is_err() {
        // Different volume (or a cross-device export folder): copy then delete.
        copy_tree(&source_path, &destination)?;
        if source_path.is_dir() {
            fs::remove_dir_all(&source_path)?;
        } else {
            fs::remove_file(&source_path)?;
        }
    }

    entry_for_path(project_root, &destination)
}

/// Build the catalog entry for one path on disk.
pub(crate) fn entry_for_path(project_root: &Path, path: &Path) -> Result<AssetEntry, ImportError> {
    let relative = path.strip_prefix(project_root).unwrap_or(path);
    let relative_path = normalize_path(relative);
    let parent_folder = relative
        .parent()
        .map(normalize_path)
        .unwrap_or_else(String::new);
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default()
        .to_owned();
    let is_directory = path.is_dir();
    let kind = if is_directory {
        AssetKind::Folder
    } else {
        kind_for_name(&name)
    };
    let size_bytes = if is_directory {
        0
    } else {
        fs::metadata(path)
            .map(|metadata| metadata.len())
            .unwrap_or(0)
    };
    Ok(AssetEntry {
        relative_path,
        name,
        parent_folder,
        kind,
        size_bytes,
    })
}

/// Recursively copy `source` to `destination` (used across volumes).
fn copy_tree(source: &Path, destination: &Path) -> Result<(), ImportError> {
    if source.is_dir() {
        fs::create_dir_all(destination)?;
        for entry in fs::read_dir(source)? {
            let entry = entry?;
            copy_tree(&entry.path(), &destination.join(entry.file_name()))?;
        }
    } else {
        fs::copy(source, destination)?;
    }
    Ok(())
}

/// Resolve a project-relative asset path, refusing anything outside `assets/`.
fn asset_source_path(project_root: &Path, relative_path: &str) -> Result<PathBuf, ImportError> {
    let relative = relative_path
        .trim()
        .trim_matches(['/', '\\'])
        .replace('\\', "/");
    let path = Path::new(&relative);
    let mut components = path.components();
    match components.next() {
        Some(Component::Normal(name)) if name == ASSETS_ROOT => {}
        _ => return Err(ImportError::OutsideAssets(relative)),
    }
    if components.any(|component| !matches!(component, Component::Normal(_))) {
        return Err(ImportError::OutsideAssets(relative));
    }
    let path = project_root.join(path);
    if !path.exists() {
        return Err(ImportError::NotAFile(path));
    }
    Ok(path)
}

/// Split `name` into a stem and its extension (including the dot).
fn split_extension(name: &str) -> (String, String) {
    match name.rfind('.') {
        Some(index) if index > 0 => (name[..index].to_owned(), name[index..].to_owned()),
        _ => (name.to_owned(), String::new()),
    }
}

/// Copy `source` to a fresh name inside `destination_dir`.
///
/// `base_suffix` is used for the first candidate (`" Copy"` for Duplicate,
/// `""` for paste) and numbered suffixes are added when the name is taken.
fn copy_with_suffix(
    source: &Path,
    destination_dir: &Path,
    base_suffix: &str,
) -> Result<PathBuf, ImportError> {
    let Some(file_name) = source.file_name().and_then(|name| name.to_str()) else {
        return Err(ImportError::Unsupported(source.to_path_buf()));
    };
    let (stem, extension) = split_extension(file_name);

    for index in 0..1000 {
        let name = match (index, base_suffix.is_empty()) {
            (0, _) => format!("{stem}{base_suffix}{extension}"),
            (1, true) => format!("{stem} 2{extension}"),
            (_, true) => format!("{stem} {}{extension}", index + 1),
            (_, false) => format!("{stem}{base_suffix} {}{extension}", index + 1),
        };
        let destination = destination_dir.join(name);
        if !destination.exists() {
            copy_tree(source, &destination)?;
            return Ok(destination);
        }
    }

    Err(ImportError::DestinationExists(
        destination_dir.to_path_buf(),
    ))
}

/// Rename a file or folder inside `assets/`.
///
/// A missing extension on the new name keeps the old one, so renaming
/// `spaceship.obj` to `fighter` produces `fighter.obj`.
pub fn rename_asset(
    project_root: &Path,
    source_relative: &str,
    new_name: &str,
) -> Result<AssetEntry, ImportError> {
    let source = asset_source_path(project_root, source_relative)?;
    let cleaned = sanitize_file_name(new_name.trim());
    if cleaned.is_empty() || cleaned == "." || cleaned == ".." {
        return Err(ImportError::InvalidFolderName(new_name.to_owned()));
    }

    let final_name = if source.is_file() {
        let (_, extension) = split_extension(
            source
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or_default(),
        );
        if !extension.is_empty() && Path::new(&cleaned).extension().is_none() {
            format!("{cleaned}{extension}")
        } else {
            cleaned
        }
    } else {
        cleaned
    };

    let destination = source.with_file_name(final_name);
    if destination != source && destination.exists() {
        return Err(ImportError::DestinationExists(destination));
    }
    if destination != source {
        if fs::rename(&source, &destination).is_err() {
            copy_tree(&source, &destination)?;
            if source.is_dir() {
                fs::remove_dir_all(&source)?;
            } else {
                fs::remove_file(&source)?;
            }
        }
    }
    entry_for_path(project_root, &destination)
}

/// Duplicate an asset next to itself as `"<name> Copy"`.
pub fn duplicate_asset(
    project_root: &Path,
    source_relative: &str,
) -> Result<AssetEntry, ImportError> {
    let source = asset_source_path(project_root, source_relative)?;
    let Some(parent) = source.parent() else {
        return Err(ImportError::Unsupported(source));
    };
    let destination = copy_with_suffix(&source, parent, " Copy")?;
    entry_for_path(project_root, &destination)
}

/// Copy an asset into another folder (Paste), reusing its name when free.
pub fn copy_asset_to_folder(
    project_root: &Path,
    source_relative: &str,
    target_rel_folder: &str,
) -> Result<AssetEntry, ImportError> {
    let source = asset_source_path(project_root, source_relative)?;
    let target = normalize_folder(target_rel_folder);
    validate_folder_path(&target)?;
    let destination_dir = project_root.join(&target);
    fs::create_dir_all(&destination_dir)?;
    let destination = copy_with_suffix(&source, &destination_dir, "")?;
    entry_for_path(project_root, &destination)
}

/// Delete a file or folder inside `assets/`.
pub fn delete_asset(project_root: &Path, source_relative: &str) -> Result<(), ImportError> {
    let source = asset_source_path(project_root, source_relative)?;
    if source.is_dir() {
        fs::remove_dir_all(&source)?;
    } else {
        fs::remove_file(&source)?;
    }
    Ok(())
}

/// Recursively collect folders and recognized files below `directory`.
fn collect_entries(project_root: &Path, directory: &Path, entries: &mut Vec<AssetEntry>) {
    let Ok(read_dir) = fs::read_dir(directory) else {
        return;
    };
    let mut paths: Vec<PathBuf> = read_dir.flatten().map(|entry| entry.path()).collect();
    paths.sort();

    for path in paths {
        let relative = path.strip_prefix(project_root).unwrap_or(&path);
        let relative_path = normalize_path(relative);
        let parent_folder = relative
            .parent()
            .map(normalize_path)
            .unwrap_or_else(String::new);
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default()
            .to_owned();

        if path.is_dir() {
            entries.push(AssetEntry {
                relative_path: relative_path.clone(),
                name,
                parent_folder,
                kind: AssetKind::Folder,
                size_bytes: 0,
            });
            collect_entries(project_root, &path, entries);
        } else {
            entries.push(AssetEntry {
                relative_path,
                name: name.clone(),
                parent_folder,
                kind: kind_for_name(&name),
                size_bytes: fs::metadata(&path)
                    .map(|metadata| metadata.len())
                    .unwrap_or(0),
            });
        }
    }
}

/// Classify a file by its extension.
fn kind_for_name(file_name: &str) -> AssetKind {
    let lower = file_name.to_ascii_lowercase();
    if lower.ends_with(".obj") || lower.ends_with(".fbx") {
        AssetKind::Model3D
    } else if lower.ends_with(".nutchar") {
        AssetKind::Character
    } else if lower.ends_with(".png")
        || lower.ends_with(".jpg")
        || lower.ends_with(".jpeg")
        || lower.ends_with(".bmp")
    {
        AssetKind::Texture2D
    } else if lower.ends_with(".nutscene") {
        AssetKind::Scene
    } else if lower.ends_with(".nutfx") {
        AssetKind::ParticleEffect
    } else if lower.ends_with(".nutprefab") {
        AssetKind::Prefab
    } else if lower.ends_with(".nutmat") {
        AssetKind::Material
    } else if lower.ends_with(".nutanim") {
        AssetKind::Animator
    } else if lower.ends_with(".lua") {
        AssetKind::Script
    } else {
        AssetKind::Other
    }
}

/// Normalize a folder path to `assets/...` with forward slashes.
fn normalize_folder(folder_rel_path: &str) -> String {
    let trimmed = folder_rel_path
        .trim()
        .trim_matches(['/', '\\'])
        .replace('\\', "/");
    if trimmed.is_empty() || trimmed == "." {
        ASSETS_ROOT.to_owned()
    } else if trimmed == ASSETS_ROOT || trimmed.starts_with("assets/") {
        trimmed
    } else {
        format!("{ASSETS_ROOT}/{trimmed}")
    }
}

/// Reject folder paths that escape `assets/` or contain traversal components.
fn validate_folder_path(folder: &str) -> Result<(), ImportError> {
    let relative = Path::new(folder);
    let mut components = relative.components();
    match components.next() {
        Some(Component::Normal(name)) if name == ASSETS_ROOT => {}
        _ => return Err(ImportError::OutsideAssets(folder.to_owned())),
    }
    if components.any(|component| !matches!(component, Component::Normal(_))) {
        return Err(ImportError::OutsideAssets(folder.to_owned()));
    }
    Ok(())
}

/// Sanitize a user-entered folder name for use on every supported platform.
fn sanitize_folder_name(name: &str) -> Result<String, ImportError> {
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed == "." || trimmed == ".." {
        return Err(ImportError::InvalidFolderName(name.to_owned()));
    }
    let sanitized: String = trimmed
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
    let sanitized = sanitized.trim().trim_end_matches('.').trim();
    if sanitized.is_empty() || sanitized == "." || sanitized == ".." {
        return Err(ImportError::InvalidFolderName(name.to_owned()));
    }
    Ok(sanitized.to_owned())
}

/// Keep imported file names but strip path separators.
fn sanitize_file_name(name: &str) -> String {
    name.trim()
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
        .collect()
}

/// Path with forward slashes, for stable storage and display.
fn normalize_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

/// True when both paths already point at the same file.
fn same_file(left: &Path, right: &Path) -> bool {
    match (left.canonicalize(), right.canonicalize()) {
        (Ok(left), Ok(right)) => left == right,
        _ => false,
    }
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
            "nuts_core_assets_{}_{}_{}",
            std::process::id(),
            unique,
            name
        ));
        fs::create_dir_all(&directory).expect("create temp directory");
        directory
    }

    #[test]
    fn catalog_discovers_the_project_assets_and_folders() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
        let catalog = AssetCatalog::scan(&root);

        let models: Vec<&str> = catalog
            .all_models_3d()
            .iter()
            .map(|entry| entry.relative_path.as_str())
            .collect();
        for name in [
            "assets/models/spaceship.obj",
            "assets/models/crystal_gem.obj",
            "assets/models/torus_ring.obj",
        ] {
            assert!(models.contains(&name), "missing model {name}");
        }

        let textures: Vec<&str> = catalog
            .all_textures_2d()
            .iter()
            .map(|entry| entry.relative_path.as_str())
            .collect();
        for name in [
            "assets/textures/checker.png",
            "assets/textures/crate_box.png",
            "assets/textures/badge_star.png",
        ] {
            assert!(textures.contains(&name), "missing texture {name}");
        }

        assert!(catalog
            .scenes()
            .iter()
            .any(|entry| entry.relative_path == "assets/scenes/default.nutscene"));
        assert!(catalog
            .scripts()
            .iter()
            .any(|entry| entry.relative_path == "assets/scripts/hero_controller.lua"));
        assert!(catalog
            .scripts()
            .iter()
            .any(|entry| entry.relative_path == "assets/editor_tools/physics_lab.lua"));

        let materials: Vec<&str> = catalog
            .all_materials()
            .iter()
            .map(|entry| entry.relative_path.as_str())
            .collect();
        for name in [
            "assets/materials/default_lit.nutmat",
            "assets/materials/checker_floor.nutmat",
            "assets/materials/wooden_crate.nutmat",
            "assets/materials/brushed_gold.nutmat",
            "assets/materials/neon_cyber.nutmat",
            "assets/materials/badge_sprite.nutmat",
        ] {
            assert!(materials.contains(&name), "missing material {name}");
        }
        assert_eq!(
            catalog
                .find("assets/materials/brushed_gold.nutmat")
                .map(|entry| entry.kind),
            Some(AssetKind::Material)
        );

        // Folders are first-class catalog entries.
        assert!(catalog
            .find("assets/models")
            .map(|entry| entry.kind == AssetKind::Folder)
            .unwrap_or(false));
        assert!(catalog.all_folders().contains(&"assets/models".to_owned()));
        assert_eq!(
            catalog.all_folders().first().map(String::as_str),
            Some("assets")
        );

        // `entries_in_folder` returns subfolders before files.
        let root_children = catalog.entries_in_folder("assets");
        let first_file = root_children
            .iter()
            .position(|entry| entry.kind != AssetKind::Folder);
        if let Some(first_file) = first_file {
            assert!(root_children[first_file..]
                .iter()
                .all(|entry| entry.kind != AssetKind::Folder));
        }
        assert!(
            root_children
                .iter()
                .any(|entry| entry.relative_path == "assets/models"
                    && entry.kind == AssetKind::Folder)
        );
        assert!(catalog
            .entries_in_folder("")
            .iter()
            .any(|entry| entry.relative_path == "assets/models"));
        assert!(catalog
            .entries_in_folder("assets/models")
            .iter()
            .any(|entry| entry.name == "spaceship.obj"));

        assert!(catalog
            .entries()
            .windows(2)
            .all(|pair| pair[0].relative_path <= pair[1].relative_path));
        assert!(catalog
            .entries()
            .iter()
            .all(|entry| !entry.relative_path.contains('\\')));
    }

    #[test]
    fn creates_custom_folders_and_imports_assets_into_them() {
        let project = temp_dir("custom_project");
        let external = temp_dir("custom_source");
        fs::write(
            external.join("spaceship.obj"),
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
        )
        .expect("write obj");
        image::RgbaImage::from_pixel(2, 2, image::Rgba([240, 80, 40, 255]))
            .save(external.join("swatch.png"))
            .expect("write png");

        let folder = create_folder(&project, "assets", "custom_pack").expect("create folder");
        assert_eq!(folder, "assets/custom_pack");
        assert!(project.join("assets/custom_pack").is_dir());

        let nested = create_folder(&project, &folder, "props").expect("create nested folder");
        assert_eq!(nested, "assets/custom_pack/props");

        let model = import_file_to_folder(&external.join("spaceship.obj"), &project, &folder)
            .expect("import obj into custom folder");
        assert_eq!(model.relative_path, "assets/custom_pack/spaceship.obj");
        assert_eq!(model.parent_folder, "assets/custom_pack");
        assert_eq!(model.name, "spaceship.obj");
        assert_eq!(model.kind, AssetKind::Model3D);
        assert!(project.join(&model.relative_path).is_file());

        let texture = import_file_to_folder(&external.join("swatch.png"), &project, &folder)
            .expect("import png into custom folder");
        assert_eq!(texture.relative_path, "assets/custom_pack/swatch.png");
        assert_eq!(texture.kind, AssetKind::Texture2D);

        let catalog = AssetCatalog::scan(&project);
        assert_eq!(
            catalog.find("assets/custom_pack").map(|entry| entry.kind),
            Some(AssetKind::Folder)
        );
        assert!(catalog
            .all_models_3d()
            .iter()
            .any(|entry| entry.relative_path == "assets/custom_pack/spaceship.obj"));
        assert!(catalog
            .all_textures_2d()
            .iter()
            .any(|entry| entry.relative_path == "assets/custom_pack/swatch.png"));
        assert!(catalog
            .entries_in_folder("assets/custom_pack")
            .iter()
            .any(|entry| entry.name == "props" && entry.kind == AssetKind::Folder));

        // Duplicate folder names and traversal are rejected.
        assert!(matches!(
            create_folder(&project, "assets", "custom_pack"),
            Err(ImportError::FolderExists(_))
        ));
        assert!(matches!(
            create_folder(&project, "assets", ".."),
            Err(ImportError::InvalidFolderName(_))
        ));
        assert!(matches!(
            import_file_to_folder(&external.join("spaceship.obj"), &project, "../outside"),
            Err(ImportError::OutsideAssets(_))
        ));

        // Broken models are rejected before they reach the project.
        fs::write(external.join("broken.obj"), "v 0 0 0\nf 1 2 3\n").expect("write broken obj");
        let error = import_file_to_folder(&external.join("broken.obj"), &project, &folder)
            .expect_err("broken obj must fail");
        assert!(matches!(error, ImportError::Mesh(_)));
        assert!(!project.join("assets/custom_pack/broken.obj").exists());

        fs::remove_dir_all(project).ok();
        fs::remove_dir_all(external).ok();
    }

    #[test]
    fn imports_external_obj_and_png_assets_with_default_folders() {
        let project = temp_dir("import_project");
        let external = temp_dir("import_source");
        fs::write(
            external.join("spaceship.obj"),
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
        )
        .expect("write obj");
        image::RgbaImage::from_pixel(2, 2, image::Rgba([240, 80, 40, 255]))
            .save(external.join("swatch.png"))
            .expect("write png");

        let model =
            import_external_asset(&external.join("spaceship.obj"), &project).expect("import obj");
        assert_eq!(model.kind, AssetKind::Model3D);
        assert_eq!(model.relative_path, "assets/models/spaceship.obj");
        assert_eq!(model.parent_folder, "assets/models");
        assert!(project.join(&model.relative_path).is_file());

        let texture =
            import_external_asset(&external.join("swatch.png"), &project).expect("import png");
        assert_eq!(texture.kind, AssetKind::Texture2D);
        assert_eq!(texture.relative_path, "assets/textures/swatch.png");
        assert!(texture.size_bytes > 0);

        let catalog = AssetCatalog::scan(&project);
        assert!(catalog.find("assets/models/spaceship.obj").is_some());
        assert!(catalog.find("assets/textures/swatch.png").is_some());
        assert_eq!(catalog.all_models_3d().len(), 1);
        assert_eq!(catalog.all_textures_2d().len(), 1);

        fs::remove_dir_all(project).ok();
        fs::remove_dir_all(external).ok();
    }

    #[test]
    fn moves_files_and_folders_between_asset_folders() {
        let project = temp_dir("move_project");
        let external = temp_dir("move_source");
        fs::write(
            external.join("spaceship.obj"),
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
        )
        .expect("write obj");

        create_folder(&project, "assets", "inbox").expect("create inbox");
        create_folder(&project, "assets", "props").expect("create props");
        let imported =
            import_file_to_folder(&external.join("spaceship.obj"), &project, "assets/inbox")
                .expect("import into inbox");
        assert_eq!(imported.parent_folder, "assets/inbox");

        // Same-folder moves are no-ops.
        let unchanged = move_asset_to_folder(&project, &imported.relative_path, "assets/inbox")
            .expect("no-op move");
        assert_eq!(unchanged.relative_path, "assets/inbox/spaceship.obj");

        let moved = move_asset_to_folder(&project, &imported.relative_path, "assets/props")
            .expect("move obj into props");
        assert_eq!(moved.relative_path, "assets/props/spaceship.obj");
        assert_eq!(moved.parent_folder, "assets/props");
        assert_eq!(moved.kind, AssetKind::Model3D);
        assert!(!project.join("assets/inbox/spaceship.obj").exists());
        assert!(project.join("assets/props/spaceship.obj").is_file());

        let catalog = AssetCatalog::scan(&project);
        assert!(catalog
            .all_models_3d()
            .iter()
            .any(|entry| entry.relative_path == "assets/props/spaceship.obj"));

        // Folders move as a unit but cannot be moved into themselves.
        create_folder(&project, "assets", "group").expect("create group");
        create_folder(&project, "assets/group", "child").expect("create child");
        assert!(matches!(
            move_asset_to_folder(&project, "assets/group", "assets/group/child"),
            Err(ImportError::InvalidFolderName(_))
        ));
        let moved_folder =
            move_asset_to_folder(&project, "assets/group", "assets/props").expect("move folder");
        assert_eq!(moved_folder.relative_path, "assets/props/group");
        assert!(project.join("assets/props/group/child").is_dir());
        assert!(!project.join("assets/group").exists());

        // Name collisions are rejected instead of overwriting.
        let second_source = temp_dir("move_source_two");
        fs::write(
            second_source.join("spaceship.obj"),
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
        )
        .expect("write duplicate obj");
        let duplicate = import_file_to_folder(
            &second_source.join("spaceship.obj"),
            &project,
            "assets/inbox",
        )
        .expect("import duplicate model");
        let error = move_asset_to_folder(&project, &duplicate.relative_path, "assets/props")
            .expect_err("collision must be rejected");
        assert!(matches!(error, ImportError::DestinationExists(_)));
        assert!(project.join("assets/inbox/spaceship.obj").is_file());

        fs::remove_dir_all(project).ok();
        fs::remove_dir_all(external).ok();
        fs::remove_dir_all(second_source).ok();
    }

    #[test]
    fn renames_duplicates_copies_and_deletes_assets() {
        let project = temp_dir("edit_project");
        let external = temp_dir("edit_source");
        fs::write(
            external.join("spaceship.obj"),
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
        )
        .expect("write obj");
        image::RgbaImage::from_pixel(2, 2, image::Rgba([10, 20, 30, 255]))
            .save(external.join("swatch.png"))
            .expect("write png");

        let model =
            import_file_to_folder(&external.join("spaceship.obj"), &project, "assets/models")
                .expect("import model");
        let texture =
            import_file_to_folder(&external.join("swatch.png"), &project, "assets/textures")
                .expect("import texture");

        // Rename preserves the extension when the new name omits it.
        let renamed =
            rename_asset(&project, &model.relative_path, "fighter").expect("rename model");
        assert_eq!(renamed.name, "fighter.obj");
        assert_eq!(renamed.relative_path, "assets/models/fighter.obj");
        assert!(!project.join("assets/models/spaceship.obj").exists());
        assert!(project.join("assets/models/fighter.obj").is_file());

        // Duplicate creates "<name> Copy" and handles collisions.
        let duplicate = duplicate_asset(&project, &renamed.relative_path).expect("duplicate");
        assert_eq!(duplicate.name, "fighter Copy.obj");
        let duplicate_again =
            duplicate_asset(&project, &renamed.relative_path).expect("duplicate again");
        assert_eq!(duplicate_again.name, "fighter Copy 2.obj");

        // Paste into another folder keeps the name when it is free.
        create_folder(&project, "assets", "pack").expect("create pack");
        let pasted = copy_asset_to_folder(&project, &texture.relative_path, "assets/pack")
            .expect("paste texture");
        assert_eq!(pasted.relative_path, "assets/pack/swatch.png");
        assert_eq!(pasted.kind, AssetKind::Texture2D);

        // A second paste into the same folder gets a numbered name.
        let pasted_again = copy_asset_to_folder(&project, &texture.relative_path, "assets/pack")
            .expect("paste again");
        assert_eq!(pasted_again.name, "swatch 2.png");

        // Renaming a folder works too.
        let renamed_folder = rename_asset(&project, "assets/pack", "props").expect("rename folder");
        assert_eq!(renamed_folder.relative_path, "assets/props");
        assert_eq!(renamed_folder.kind, AssetKind::Folder);
        assert!(project.join("assets/props/swatch.png").is_file());

        // Deleting files and folders.
        delete_asset(&project, "assets/props").expect("delete folder");
        assert!(!project.join("assets/props").exists());
        delete_asset(&project, &duplicate.relative_path).expect("delete file");
        assert!(!project.join("assets/models/fighter Copy.obj").exists());

        // Deleting outside assets is refused.
        assert!(matches!(
            delete_asset(&project, "assets/../game.nutproj"),
            Err(ImportError::OutsideAssets(_))
        ));

        let catalog = AssetCatalog::scan(&project);
        assert!(catalog
            .all_models_3d()
            .iter()
            .any(|entry| entry.name == "fighter.obj"));
        assert!(!catalog
            .all_models_3d()
            .iter()
            .any(|entry| entry.name == "fighter Copy.obj"));

        fs::remove_dir_all(project).ok();
        fs::remove_dir_all(external).ok();
    }

    #[test]
    fn creates_scene_and_script_assets_with_unique_names() {
        let project = temp_dir("create_assets");
        fs::create_dir_all(project.join("assets")).expect("create assets");

        // A new scene contains only the Main Camera and loads back cleanly.
        let scene = create_scene_asset(&project, "assets").expect("create scene");
        assert_eq!(scene.kind, AssetKind::Scene);
        assert_eq!(scene.name, "New Scene.nutscene");
        assert_eq!(scene.relative_path, "assets/New Scene.nutscene");
        let loaded = Scene::load_from_file(project.join(&scene.relative_path)).expect("load scene");
        assert_eq!(loaded.entity_count(), 2);
        assert!(loaded
            .entity_names()
            .iter()
            .any(|name| name == "Main Camera"));
        assert!(loaded
            .entity_names()
            .iter()
            .any(|name| name == "Directional Light"));

        // Creating in a missing folder creates the folder first.
        let script = create_script_asset(&project, "assets/scripts").expect("create script");
        assert_eq!(script.kind, AssetKind::Script);
        assert_eq!(script.name, "New Script.lua");
        let template =
            fs::read_to_string(project.join(&script.relative_path)).expect("read script");
        assert!(template.contains("function on_start"));
        assert!(template.contains("function on_update"));

        // Collisions get numbered names instead of overwriting.
        let second_scene = create_scene_asset(&project, "assets").expect("second scene");
        assert_eq!(second_scene.name, "New Scene 2.nutscene");
        let second_script = create_script_asset(&project, "assets/scripts").expect("second script");
        assert_eq!(second_script.name, "New Script 2.lua");

        // Traversal out of assets/ is refused.
        assert!(matches!(
            create_scene_asset(&project, "assets/../escape"),
            Err(ImportError::OutsideAssets(_))
        ));

        let catalog = AssetCatalog::scan(&project);
        assert_eq!(
            catalog.filtered(AssetKind::Scene).len(),
            2,
            "both scenes must be catalogued"
        );
        assert_eq!(catalog.filtered(AssetKind::Script).len(), 2);

        fs::remove_dir_all(project).ok();
    }
}
