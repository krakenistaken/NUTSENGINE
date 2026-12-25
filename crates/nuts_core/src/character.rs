//! Skinned character assets, skeletons, animation clips and linear blend skinning.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use glam::{EulerRot, Mat4, Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::mesh::{MeshAsset, MeshVertex};
use crate::picking::Ray;
use crate::scene::Transform;

fn default_animation_duration() -> f32 {
    1.0
}

fn default_animation_fps() -> f32 {
    30.0
}

fn default_animation_looping() -> bool {
    true
}

fn default_active_animation_index() -> usize {
    0
}

fn default_playback_speed() -> f32 {
    1.0
}

fn default_true() -> bool {
    true
}

/// Default crossfade duration used by `play_animation` when omitted.
pub const DEFAULT_ANIMATION_TRANSITION: f32 = 0.2;

fn default_loop_playback() -> bool {
    true
}

/// Maximum number of bones uploaded to the renderer's bone palette.
pub const MAX_BONES: usize = 128;

static CHARACTER_CACHE: OnceLock<Mutex<HashMap<String, Arc<CharacterAsset>>>> = OnceLock::new();
static CHARACTER_CACHE_FAILURES: OnceLock<Mutex<HashMap<String, String>>> = OnceLock::new();

fn normalize_cache_path(path: &Path) -> String {
    let mut key = path.to_string_lossy().replace('\\', "/");
    while key.starts_with("./") {
        key.drain(..2);
    }
    while key.contains("//") {
        key = key.replace("//", "/");
    }
    key
}

fn character_cache_key(project_root: &Path, rel_path: &str) -> String {
    let requested = Path::new(rel_path);
    let path = if requested.is_absolute() {
        requested.to_path_buf()
    } else {
        project_root.join(requested)
    };
    normalize_cache_path(&path)
}

/// Load a `.nutchar` once and share the parsed asset through an `Arc`.
///
/// Repeated calls for the same resolved path return the same allocation and do
/// not touch the filesystem. Call [`invalidate_character_cache`] after saving a
/// `.nutchar` file so the next load sees the new contents.
pub fn load_character_cached(
    project_root: &Path,
    rel_path: &str,
) -> Result<Arc<CharacterAsset>, CharacterError> {
    let key = character_cache_key(project_root, rel_path);
    let cache = CHARACTER_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut cache = cache
        .lock()
        .map_err(|error| CharacterError::Cache(error.to_string()))?;
    if let Some(asset) = cache.get(&key) {
        return Ok(asset.clone());
    }
    if let Some(failures) = CHARACTER_CACHE_FAILURES.get() {
        if let Ok(guard) = failures.lock() {
            if let Some(error) = guard.get(&key) {
                return Err(CharacterError::Cache(error.clone()));
            }
        }
    }
    let asset = match CharacterAsset::load_from_file(Path::new(&key)) {
        Ok(asset) => Arc::new(asset),
        Err(error) => {
            if let Some(failures) = CHARACTER_CACHE_FAILURES.get() {
                if let Ok(mut guard) = failures.lock() {
                    guard.insert(key, error.to_string());
                }
            }
            return Err(error);
        }
    };
    cache.insert(key, asset.clone());
    Ok(asset)
}

fn cache_needles(path: &Path) -> Vec<String> {
    let mut needles = vec![normalize_cache_path(path)];
    if path.is_relative() {
        if let Ok(cwd) = std::env::current_dir() {
            needles.push(normalize_cache_path(&cwd.join(path)));
        }
    } else if let Ok(cwd) = std::env::current_dir() {
        if let Ok(relative) = path.strip_prefix(&cwd) {
            needles.push(normalize_cache_path(relative));
        }
    }
    needles
}

fn key_matches_needles(key: &str, needles: &[String]) -> bool {
    needles
        .iter()
        .any(|needle| key == needle || key.ends_with(&format!("/{needle}")))
}

/// Drop one character from the process-wide cache.
///
/// Accepts absolute or project-relative paths; matching is normalized so editor
/// save code can invalidate with the same path it uses to load the asset.
pub fn invalidate_character_cache(path: impl AsRef<Path>) {
    let needles = cache_needles(path.as_ref());
    let Some(cache) = CHARACTER_CACHE.get() else {
        return;
    };
    let Ok(mut guard) = cache.lock() else {
        return;
    };
    guard.retain(|key, _| !key_matches_needles(key, &needles));
    drop(guard);
    if let Some(failures) = CHARACTER_CACHE_FAILURES.get() {
        if let Ok(mut failures) = failures.lock() {
            failures.retain(|key, _| !key_matches_needles(key, &needles));
        }
    }
}

/// Drop every parsed character from the process-wide cache.
///
/// Used after an asset import/rename/delete refresh. Runtime frame loops should
/// use [`invalidate_character_cache`] for a single saved asset instead.
pub fn clear_character_cache() {
    let Some(cache) = CHARACTER_CACHE.get() else {
        return;
    };
    if let Ok(mut guard) = cache.lock() {
        guard.clear();
    }
    if let Some(failures) = CHARACTER_CACHE_FAILURES.get() {
        if let Ok(mut failures) = failures.lock() {
            failures.clear();
        }
    }
}

/// One bone in a skeleton's rest pose.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bone {
    pub name: String,
    pub parent_index: Option<usize>,
    pub local_bind_transform: Transform,
    pub inverse_bind_matrix: Mat4,
}

/// Bone hierarchy in bind-pose order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Skeleton {
    #[serde(default)]
    pub bones: Vec<Bone>,
}

impl Skeleton {
    pub fn find_bone_index(&self, name: &str) -> Option<usize> {
        self.bones.iter().position(|bone| bone.name == name)
    }

    pub fn bind_pose_local_transforms(&self) -> Vec<Transform> {
        self.bones
            .iter()
            .map(|bone| bone.local_bind_transform)
            .collect()
    }

    /// Evaluate global bone matrices in parent-before-child order.
    pub fn compute_global_bone_matrices(&self, local_poses: &[Transform]) -> Vec<Mat4> {
        let mut result = vec![Mat4::IDENTITY; self.bones.len()];
        let mut resolved = vec![false; self.bones.len()];
        let mut visiting = vec![false; self.bones.len()];
        for index in 0..self.bones.len() {
            self.resolve_global(
                index,
                local_poses,
                &mut result,
                &mut resolved,
                &mut visiting,
            );
        }
        result
    }

    fn resolve_global(
        &self,
        index: usize,
        local_poses: &[Transform],
        result: &mut [Mat4],
        resolved: &mut [bool],
        visiting: &mut [bool],
    ) {
        if index >= self.bones.len() || resolved[index] {
            return;
        }
        if visiting[index] {
            // Corrupt cyclic hierarchy: stop at the cycle rather than looping.
            result[index] = local_poses
                .get(index)
                .copied()
                .unwrap_or_default()
                .local_matrix();
            resolved[index] = true;
            return;
        }
        visiting[index] = true;
        let local = local_poses
            .get(index)
            .copied()
            .unwrap_or_else(|| self.bones[index].local_bind_transform);
        let parent = self.bones[index]
            .parent_index
            .filter(|parent| *parent < self.bones.len() && *parent != index);
        result[index] = if let Some(parent) = parent {
            self.resolve_global(parent, local_poses, result, resolved, visiting);
            result[parent] * local.local_matrix()
        } else {
            local.local_matrix()
        };
        visiting[index] = false;
        resolved[index] = true;
    }

    pub fn compute_skinning_matrices(&self, local_poses: &[Transform]) -> Vec<Mat4> {
        let global = self.compute_global_bone_matrices(local_poses);
        global
            .into_iter()
            .enumerate()
            .take(MAX_BONES)
            .map(|(index, matrix)| {
                matrix
                    * self
                        .bones
                        .get(index)
                        .map(|bone| bone.inverse_bind_matrix)
                        .unwrap_or(Mat4::IDENTITY)
            })
            .collect()
    }

    /// Return the skeleton-space global transform for one bone.
    pub fn bone_world_transform(&self, local_poses: &[Transform], bone_index: usize) -> Mat4 {
        self.compute_global_bone_matrices(local_poses)
            .get(bone_index)
            .copied()
            .unwrap_or(Mat4::IDENTITY)
    }

    /// Pick the nearest bone joint or parent-child bone segment hit by `ray`.
    ///
    /// Joints use a small sphere and bone links use a capsule, both measured in
    /// world space after `character_world_matrix` is applied. The returned
    /// distance is along the normalized ray.
    pub fn pick_bone(
        &self,
        local_poses: &[Transform],
        character_world_matrix: Mat4,
        ray: Ray,
    ) -> Option<(usize, f32)> {
        let global = self.compute_global_bone_matrices(local_poses);
        let joints = global
            .iter()
            .map(|matrix| character_world_matrix.transform_point3(matrix.w_axis.truncate()))
            .collect::<Vec<_>>();
        let mut best: Option<(usize, f32)> = None;
        for (index, joint) in joints.iter().enumerate() {
            if let Some(distance) = ray_sphere(ray, *joint, 0.08) {
                if best.map(|(_, best)| distance < best).unwrap_or(true) {
                    best = Some((index, distance));
                }
            }
            if let Some(parent_index) = self.bones[index].parent_index {
                if let Some(parent_joint) = joints.get(parent_index) {
                    if let Some(distance) = ray_capsule(ray, *parent_joint, *joint, 0.05) {
                        if best.map(|(_, best)| distance < best).unwrap_or(true) {
                            best = Some((index, distance));
                        }
                    }
                }
            }
        }
        best
    }

    /// Recompute inverse bind matrices from the current local bind transforms.
    pub fn recompute_inverse_bind_matrices(&mut self) {
        let local = self.bind_pose_local_transforms();
        let global = self.compute_global_bone_matrices(&local);
        for (bone, matrix) in self.bones.iter_mut().zip(global) {
            bone.inverse_bind_matrix = matrix.inverse();
        }
    }
}

/// One skinned vertex with up to four bone influences.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SkinnedVertex {
    pub position: Vec3,
    pub normal: Vec3,
    pub tangent: Vec3,
    pub uv: Vec2,
    pub joint_indices: [u16; 4],
    pub joint_weights: [f32; 4],
}

/// CPU-side skinned mesh data shared by the importer, renderer and editor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct SkinnedMeshData {
    #[serde(default)]
    pub vertices: Vec<SkinnedVertex>,
    #[serde(default)]
    pub indices: Vec<u32>,
    #[serde(default)]
    pub aabb_min: Vec3,
    #[serde(default)]
    pub aabb_max: Vec3,
}

impl SkinnedMeshData {
    /// Apply linear blend skinning and return a normal [`MeshAsset`].
    pub fn deform_to_mesh_asset(&self, skinning_matrices: &[Mat4]) -> MeshAsset {
        let vertices = self
            .vertices
            .iter()
            .map(|vertex| {
                let mut weights = vertex.joint_weights;
                let total: f32 = weights.iter().copied().sum();
                if total.abs() <= f32::EPSILON {
                    weights = [1.0, 0.0, 0.0, 0.0];
                } else {
                    for weight in &mut weights {
                        *weight /= total;
                    }
                }
                let mut blended = Mat4::ZERO;
                for (slot, weight) in weights.iter().copied().enumerate() {
                    if weight <= 0.0 {
                        continue;
                    }
                    let index = vertex.joint_indices[slot] as usize;
                    let matrix = skinning_matrices
                        .get(index)
                        .copied()
                        .unwrap_or(Mat4::IDENTITY);
                    blended += matrix * weight;
                }
                let position = blended.transform_point3(vertex.position);
                let normal = blended
                    .transform_vector3(vertex.normal)
                    .normalize_or(vertex.normal);
                let tangent = blended
                    .transform_vector3(vertex.tangent)
                    .normalize_or(vertex.tangent);
                MeshVertex {
                    position,
                    normal,
                    tangent,
                    uv: vertex.uv,
                }
            })
            .collect::<Vec<_>>();
        let mut aabb_min = Vec3::splat(f32::INFINITY);
        let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
        for vertex in &vertices {
            aabb_min = aabb_min.min(vertex.position);
            aabb_max = aabb_max.max(vertex.position);
        }
        if vertices.is_empty() {
            aabb_min = Vec3::ZERO;
            aabb_max = Vec3::ZERO;
        }
        MeshAsset {
            vertices,
            indices: self.indices.clone(),
            aabb_min,
            aabb_max,
        }
    }
}

/// One transform key in a bone track.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransformKey {
    pub time: f32,
    pub local_transform: Transform,
}

/// Keyframes for one bone.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoneTrack {
    pub bone_index: usize,
    pub bone_name: String,
    pub keys: Vec<TransformKey>,
}

/// A named animation take.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimationClip {
    pub name: String,
    #[serde(default = "default_animation_duration")]
    pub duration: f32,
    #[serde(default = "default_animation_fps")]
    pub fps: f32,
    #[serde(default = "default_animation_looping")]
    pub looping: bool,
    #[serde(default)]
    pub tracks: Vec<BoneTrack>,
}

impl Default for AnimationClip {
    fn default() -> Self {
        Self {
            name: "New Animation".to_owned(),
            duration: 1.0,
            fps: 30.0,
            looping: true,
            tracks: Vec::new(),
        }
    }
}

impl AnimationClip {
    /// Sample all bone locals at `time`, starting from the skeleton bind pose.
    pub fn sample_pose(&self, skeleton: &Skeleton, time: f32) -> Vec<Transform> {
        let mut pose = skeleton.bind_pose_local_transforms();
        let time = time.max(0.0);
        for track in &self.tracks {
            if track.keys.is_empty() || track.bone_index >= pose.len() {
                continue;
            }
            let keys = &track.keys;
            let transform = if time <= keys[0].time {
                keys[0].local_transform
            } else if time >= keys[keys.len() - 1].time {
                keys[keys.len() - 1].local_transform
            } else {
                let upper = keys.partition_point(|key| key.time < time);
                let upper = upper.clamp(1, keys.len() - 1);
                let left = &keys[upper - 1];
                let right = &keys[upper];
                let span = (right.time - left.time).max(f32::EPSILON);
                let t = ((time - left.time) / span).clamp(0.0, 1.0);
                interpolate_transform(&left.local_transform, &right.local_transform, t)
            };
            pose[track.bone_index] = transform;
        }
        pose
    }

    pub fn insert_or_update_key(
        &mut self,
        bone_index: usize,
        bone_name: &str,
        time: f32,
        local_transform: Transform,
    ) {
        let time = time.max(0.0);
        let track = if let Some(track) = self
            .tracks
            .iter_mut()
            .find(|track| track.bone_index == bone_index)
        {
            track
        } else {
            self.tracks.push(BoneTrack {
                bone_index,
                bone_name: bone_name.to_owned(),
                keys: Vec::new(),
            });
            self.tracks.last_mut().expect("track was just inserted")
        };
        if track.bone_name.is_empty() {
            track.bone_name = bone_name.to_owned();
        }
        if let Some(key) = track
            .keys
            .iter_mut()
            .find(|key| (key.time - time).abs() <= 0.008)
        {
            key.time = time;
            key.local_transform = local_transform;
        } else {
            track.keys.push(TransformKey {
                time,
                local_transform,
            });
        }
        track
            .keys
            .sort_by(|left, right| left.time.total_cmp(&right.time));
        self.duration = self.duration.max(time).max(0.1);
    }

    pub fn delete_key(&mut self, bone_index: usize, key_index: usize) -> bool {
        let Some(track) = self
            .tracks
            .iter_mut()
            .find(|track| track.bone_index == bone_index)
        else {
            return false;
        };
        if key_index >= track.keys.len() {
            return false;
        }
        track.keys.remove(key_index);
        if track.keys.is_empty() {
            self.tracks.retain(|item| item.bone_index != bone_index);
        }
        true
    }
}

fn ray_sphere(ray: Ray, center: Vec3, radius: f32) -> Option<f32> {
    let offset = ray.origin - center;
    let a = ray.direction.length_squared();
    if a <= f32::EPSILON {
        return None;
    }
    let b = 2.0 * offset.dot(ray.direction);
    let c = offset.length_squared() - radius * radius;
    let discriminant = b * b - 4.0 * a * c;
    if discriminant < 0.0 {
        return None;
    }
    let root = discriminant.sqrt();
    let near = (-b - root) / (2.0 * a);
    let far = (-b + root) / (2.0 * a);
    if near >= 0.0 {
        Some(near)
    } else if far >= 0.0 {
        Some(far)
    } else {
        None
    }
}

fn ray_capsule(ray: Ray, start: Vec3, end: Vec3, radius: f32) -> Option<f32> {
    let segment = end - start;
    let a = segment.length_squared();
    if a <= f32::EPSILON {
        return None;
    }
    let c = ray.direction.length_squared();
    let b = segment.dot(ray.direction);
    let r = start - ray.origin;
    let d = segment.dot(r);
    let e = ray.direction.dot(r);
    let denominator = a * c - b * b;
    if denominator.abs() <= 1.0e-6 {
        return None;
    }
    let mut s = (b * e - c * d) / denominator;
    s = s.clamp(0.0, 1.0);
    let t = (b * s + e) / c;
    if t < 0.0 {
        return None;
    }
    let point = ray.at(t);
    let segment_point = start + segment * s;
    if point.distance_squared(segment_point) <= radius * radius {
        Some(t)
    } else {
        None
    }
}

fn interpolate_transform(left: &Transform, right: &Transform, t: f32) -> Transform {
    let left_rotation = Quat::from_euler(
        EulerRot::XYZ,
        left.rotation_euler_deg.x.to_radians(),
        left.rotation_euler_deg.y.to_radians(),
        left.rotation_euler_deg.z.to_radians(),
    );
    let right_rotation = Quat::from_euler(
        EulerRot::XYZ,
        right.rotation_euler_deg.x.to_radians(),
        right.rotation_euler_deg.y.to_radians(),
        right.rotation_euler_deg.z.to_radians(),
    );
    let rotation = left_rotation.slerp(right_rotation, t);
    let (x, y, z) = rotation.to_euler(EulerRot::XYZ);
    Transform {
        position: left.position.lerp(right.position, t),
        rotation_euler_deg: Vec3::new(x.to_degrees(), y.to_degrees(), z.to_degrees()),
        scale: left.scale.lerp(right.scale, t),
    }
}

/// Serializable `.nutchar` asset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CharacterAsset {
    pub name: String,
    #[serde(default)]
    pub source_fbx_path: Option<String>,
    #[serde(default)]
    pub material_path: Option<String>,
    #[serde(default)]
    pub skeleton: Skeleton,
    #[serde(default)]
    pub mesh: SkinnedMeshData,
    #[serde(default)]
    pub animations: Vec<AnimationClip>,
}

impl CharacterAsset {
    pub fn save_to_file(&self, path: &Path) -> Result<(), CharacterError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let text = ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
            .map_err(|error| CharacterError::Ron(error.to_string()))?;
        fs::write(path, text)?;
        Ok(())
    }

    pub fn load_from_file(path: &Path) -> Result<Self, CharacterError> {
        let text = fs::read_to_string(path)?;
        let mut character: Self =
            ron::from_str(&text).map_err(|error| CharacterError::Ron(error.to_string()))?;
        for animation in &mut character.animations {
            animation.duration = animation.duration.max(0.1);
            for track in &mut animation.tracks {
                track
                    .keys
                    .sort_by(|left, right| left.time.total_cmp(&right.time));
            }
        }
        Ok(character)
    }

    pub fn pose_for_component(&self, component: &CharacterComponent, time: f32) -> Vec<Transform> {
        self.animations
            .get(component.active_animation_index)
            .map(|clip| clip.sample_pose(&self.skeleton, time))
            .unwrap_or_else(|| self.skeleton.bind_pose_local_transforms())
    }

    /// Case-insensitive animation lookup by authored take name.
    pub fn find_animation_index(&self, name: &str) -> Option<usize> {
        let name = name.trim();
        self.animations
            .iter()
            .position(|clip| clip.name.eq_ignore_ascii_case(name))
    }

    /// Default fallback take used when gameplay begins. Prefer common idle
    /// names, then fall back to the first imported take.
    pub fn default_animation_index(&self) -> Option<usize> {
        const NAMES: [&str; 4] = ["idle", "default", "t-pose", "bind"];
        for name in NAMES {
            if let Some(index) = self.find_animation_index(name) {
                return Some(index);
            }
        }
        (!self.animations.is_empty()).then_some(0)
    }

    pub fn deformed_mesh(&self, local_pose: &[Transform]) -> MeshAsset {
        self.mesh
            .deform_to_mesh_asset(&self.skeleton.compute_skinning_matrices(local_pose))
    }
}

/// Runtime character component attached to a scene entity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CharacterComponent {
    pub character_path: String,
    #[serde(default)]
    pub material_override: Option<String>,
    #[serde(default = "default_active_animation_index")]
    pub active_animation_index: usize,
    /// Start the selected/default animation when gameplay begins.
    #[serde(default = "default_true")]
    pub autoplay_default: bool,
    /// Edit-mode playback toggle. Gameplay starts playback through
    /// [`crate::Scene::start_character_animations`], not through this flag.
    #[serde(default)]
    pub playing: bool,
    #[serde(default = "default_playback_speed")]
    pub playback_speed: f32,
    #[serde(default = "default_loop_playback")]
    pub loop_playback: bool,
    #[serde(skip)]
    pub current_time: f32,
    #[serde(skip)]
    pub current_local_pose: Vec<Transform>,
    #[serde(skip)]
    pub animation_initialized: bool,
    #[serde(skip)]
    pub fade_from_pose: Vec<Transform>,
    #[serde(skip)]
    pub fade_elapsed: f32,
    #[serde(skip)]
    pub fade_duration: f32,
    #[serde(skip)]
    pub resume_animation_index: Option<usize>,
    #[serde(skip)]
    pub resume_time: f32,
    #[serde(skip)]
    pub resume_loop: bool,
    #[serde(skip)]
    pub resume_transition: f32,
    #[serde(skip)]
    pub animation_finished: bool,
}

impl Default for CharacterComponent {
    fn default() -> Self {
        Self {
            character_path: String::new(),
            material_override: None,
            active_animation_index: 0,
            autoplay_default: true,
            playing: false,
            playback_speed: 1.0,
            loop_playback: true,
            current_time: 0.0,
            current_local_pose: Vec::new(),
            animation_initialized: false,
            fade_from_pose: Vec::new(),
            fade_elapsed: 0.0,
            fade_duration: 0.0,
            resume_animation_index: None,
            resume_time: 0.0,
            resume_loop: true,
            resume_transition: DEFAULT_ANIMATION_TRANSITION,
            animation_finished: false,
        }
    }
}

impl CharacterComponent {
    /// Start the selected/default take for gameplay. Called by the editor and
    /// player before scripts receive `on_start`.
    pub fn start_default_playback(&mut self, asset: &CharacterAsset) {
        self.animation_initialized = true;
        self.animation_finished = false;
        self.fade_from_pose.clear();
        self.fade_elapsed = 0.0;
        self.fade_duration = 0.0;
        self.resume_animation_index = None;
        let Some(index) = self.default_clip_index(asset) else {
            self.playing = false;
            self.current_time = 0.0;
            self.current_local_pose = asset.skeleton.bind_pose_local_transforms();
            return;
        };
        let clip = &asset.animations[index];
        self.active_animation_index = index;
        self.playing = true;
        self.loop_playback = true;
        self.current_time = 0.0;
        self.current_local_pose = clip.sample_pose(&asset.skeleton, 0.0);
    }

    fn default_clip_index(&self, asset: &CharacterAsset) -> Option<usize> {
        if asset.animations.is_empty() {
            return None;
        }
        if self.active_animation_index < asset.animations.len() {
            Some(self.active_animation_index)
        } else {
            asset.default_animation_index().or(Some(0))
        }
    }

    /// Play a named take with a smooth crossfade.
    pub fn play_animation_by_name(
        &mut self,
        asset: &CharacterAsset,
        name: &str,
        transition_time: f32,
        loop_override: Option<bool>,
    ) -> Option<usize> {
        let index = asset.find_animation_index(name)?;
        self.play_animation_by_index(asset, index, transition_time, loop_override)
    }

    /// Play a take by index with a smooth crossfade.
    ///
    /// A non-looping take remembers the current looping animation and resumes
    /// it automatically when the action ends. This makes walk -> attack ->
    /// walk work without extra state in the gameplay script.
    pub fn play_animation_by_index(
        &mut self,
        asset: &CharacterAsset,
        index: usize,
        transition_time: f32,
        loop_override: Option<bool>,
    ) -> Option<usize> {
        let clip = asset.animations.get(index)?;
        // Locomotion names loop by default; action names such as Attack play
        // once and return to the previous locomotion take. Unknown/custom
        // names keep the take's authored looping flag. The optional loop
        // argument lets scripts override every case.
        let loop_playback = loop_override.unwrap_or_else(|| {
            if animation_name_is_action(&clip.name) {
                false
            } else if animation_name_loops(&clip.name) {
                true
            } else {
                clip.looping
            }
        });
        let transition_time = transition_time.clamp(0.0, 10.0);
        if self.playing
            && self.active_animation_index == index
            && self.loop_playback == loop_playback
        {
            return Some(index);
        }

        let from_pose = self.current_pose(asset);
        let resume = if loop_playback {
            None
        } else if self.loop_playback && !asset.animations.is_empty() {
            Some((
                self.active_animation_index.min(asset.animations.len() - 1),
                self.current_time,
                true,
                transition_time,
            ))
        } else {
            self.resume_animation_index.map(|resume_index| {
                (
                    resume_index,
                    self.resume_time,
                    self.resume_loop,
                    self.resume_transition,
                )
            })
        };
        if let Some((resume_index, resume_time, resume_loop, resume_transition)) = resume {
            self.resume_animation_index = Some(resume_index);
            self.resume_time = resume_time;
            self.resume_loop = resume_loop;
            self.resume_transition = resume_transition;
        } else {
            self.resume_animation_index = None;
        }

        self.begin_animation(asset, index, 0.0, loop_playback, transition_time, from_pose);
        Some(index)
    }

    /// Stop playback and return to the bind pose.
    pub fn stop_animation(&mut self, asset: &CharacterAsset) {
        self.playing = false;
        self.animation_initialized = true;
        self.animation_finished = false;
        self.fade_from_pose.clear();
        self.fade_elapsed = 0.0;
        self.fade_duration = 0.0;
        self.resume_animation_index = None;
        self.current_time = 0.0;
        self.current_local_pose = asset.skeleton.bind_pose_local_transforms();
    }

    pub fn is_animation_finished(&self) -> bool {
        self.animation_finished
    }

    pub fn current_animation_name<'a>(&self, asset: &'a CharacterAsset) -> Option<&'a str> {
        asset
            .animations
            .get(self.active_animation_index)
            .map(|clip| clip.name.as_str())
    }

    fn current_pose(&self, asset: &CharacterAsset) -> Vec<Transform> {
        if self.current_local_pose.len() == asset.skeleton.bones.len() {
            self.current_local_pose.clone()
        } else {
            asset
                .animations
                .get(self.active_animation_index)
                .map(|clip| clip.sample_pose(&asset.skeleton, self.current_time))
                .unwrap_or_else(|| asset.skeleton.bind_pose_local_transforms())
        }
    }

    fn begin_animation(
        &mut self,
        asset: &CharacterAsset,
        index: usize,
        time: f32,
        loop_playback: bool,
        transition_time: f32,
        from_pose: Vec<Transform>,
    ) {
        let Some(clip) = asset.animations.get(index) else {
            return;
        };
        self.active_animation_index = index;
        self.current_time = time.max(0.0);
        self.loop_playback = loop_playback;
        self.playing = true;
        self.animation_initialized = true;
        self.animation_finished = false;
        self.fade_elapsed = 0.0;
        self.fade_duration = transition_time.max(0.0);
        let target_pose = clip.sample_pose(&asset.skeleton, self.current_time);
        if self.fade_duration > 0.0
            && from_pose.len() == asset.skeleton.bones.len()
            && from_pose.len() == target_pose.len()
        {
            self.fade_from_pose = from_pose;
            self.current_local_pose = self.fade_from_pose.clone();
        } else {
            self.fade_from_pose.clear();
            self.fade_duration = 0.0;
            self.current_local_pose = target_pose;
        }
    }

    /// Advance playback and cache the sampled/blended local pose.
    pub fn advance(&mut self, asset: &CharacterAsset, dt: f32) {
        if !self.playing {
            if self.current_local_pose.len() != asset.skeleton.bones.len() {
                self.current_local_pose = asset.skeleton.bind_pose_local_transforms();
            }
            return;
        }
        let Some(clip) = asset.animations.get(self.active_animation_index) else {
            self.playing = false;
            self.current_local_pose = asset.skeleton.bind_pose_local_transforms();
            return;
        };
        let dt = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
        self.animation_finished = false;
        self.current_time += dt * self.playback_speed.max(0.0);
        let duration = clip.duration.max(0.1);
        let mut finished = false;
        if self.loop_playback {
            self.current_time = self.current_time.rem_euclid(duration);
        } else if self.current_time >= duration {
            self.current_time = duration;
            finished = true;
        } else {
            self.current_time = self.current_time.max(0.0);
        }
        let target_pose = clip.sample_pose(&asset.skeleton, self.current_time);
        if self.fade_duration > 0.0 && self.fade_elapsed < self.fade_duration {
            self.fade_elapsed = (self.fade_elapsed + dt).min(self.fade_duration);
            let t = smoothstep01(self.fade_elapsed / self.fade_duration);
            self.current_local_pose = blend_pose(&self.fade_from_pose, &target_pose, t);
            if self.fade_elapsed >= self.fade_duration {
                self.fade_from_pose.clear();
                self.fade_duration = 0.0;
            }
        } else {
            self.fade_from_pose.clear();
            self.fade_duration = 0.0;
            self.current_local_pose = target_pose;
        }

        if finished {
            self.animation_finished = true;
            let resume = self.resume_animation_index.take().map(|index| {
                (
                    index,
                    self.resume_time,
                    self.resume_loop,
                    self.resume_transition,
                )
            });
            let from_pose = self.current_local_pose.clone();
            if let Some((index, time, loop_playback, transition)) = resume {
                self.begin_animation(asset, index, time, loop_playback, transition, from_pose);
                self.animation_finished = true;
            } else if let Some(default_index) = asset.default_animation_index() {
                self.begin_animation(
                    asset,
                    default_index,
                    0.0,
                    true,
                    DEFAULT_ANIMATION_TRANSITION,
                    from_pose,
                );
                self.animation_finished = true;
            } else {
                self.playing = false;
            }
        }
    }
}

fn animation_name_loops(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    [
        "idle", "walk", "run", "jog", "sprint", "strafe", "move", "swim", "fly", "crouch", "crawl",
        "sit", "dance", "loop",
    ]
    .iter()
    .any(|token| name.contains(token))
}

fn animation_name_is_action(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    [
        "attack", "hit", "shoot", "fire", "jump", "kick", "punch", "dash", "die", "death", "hurt",
        "reload", "cast", "skill", "emote",
    ]
    .iter()
    .any(|token| name.contains(token))
}

fn smoothstep01(value: f32) -> f32 {
    let value = value.clamp(0.0, 1.0);
    value * value * (3.0 - 2.0 * value)
}

fn blend_pose(from: &[Transform], to: &[Transform], t: f32) -> Vec<Transform> {
    let mut pose = to.to_vec();
    for (index, target) in pose.iter_mut().enumerate() {
        if let Some(source) = from.get(index) {
            *target = interpolate_transform(source, target, t.clamp(0.0, 1.0));
        }
    }
    pose
}

impl crate::scene::Scene {
    /// Enable gameplay animation and start every character's selected/default
    /// take. Called after the pre-play snapshot, before script callbacks run.
    /// Repeated calls are no-ops so runtime startup can safely ensure it.
    pub fn start_character_animations(&mut self) {
        if self.character_playback_enabled {
            return;
        }
        self.character_playback_enabled = true;
        let animator_entries = self
            .world()
            .query::<(&crate::scene::EntityId, &crate::animator::AnimatorComponent)>()
            .iter()
            .filter(|(_, animator)| animator.enabled)
            .map(|(id, animator)| (*id, animator.controller_path.clone()))
            .collect::<Vec<_>>();
        let animator_ids = animator_entries
            .iter()
            .map(|(id, _)| *id)
            .collect::<HashSet<_>>();
        for (id, controller_path) in animator_entries {
            if controller_path.trim().is_empty() {
                continue;
            }
            let Some(entity) = self.find_by_id(id) else {
                continue;
            };
            let Ok((controller, revision)) =
                crate::animator::load_animator_cached(Path::new("."), &controller_path)
            else {
                continue;
            };
            if let Ok(mut animator) = self
                .world_mut()
                .get::<&mut crate::animator::AnimatorComponent>(entity)
            {
                animator.sync_runtime(&controller, revision, false);
            }
        }
        let entries = self
            .world()
            .query::<(&crate::scene::EntityId, &CharacterComponent)>()
            .iter()
            .filter(|(id, _)| !animator_ids.contains(id))
            .map(|(id, component)| {
                (
                    *id,
                    component.character_path.clone(),
                    component.autoplay_default,
                    component.playing,
                )
            })
            .collect::<Vec<_>>();
        for (id, path, autoplay_default, was_playing) in entries {
            let Some(entity) = self.find_by_id(id) else {
                continue;
            };
            let Ok(asset) = load_character_cached(Path::new("."), &path) else {
                if let Ok(mut component) = self.world_mut().get::<&mut CharacterComponent>(entity) {
                    component.animation_initialized = true;
                }
                continue;
            };
            let Ok(mut component) = self.world_mut().get::<&mut CharacterComponent>(entity) else {
                continue;
            };
            if autoplay_default {
                component.start_default_playback(&asset);
            } else {
                component.animation_initialized = true;
                component.playing = was_playing;
                if !component.playing && component.current_local_pose.is_empty() {
                    component.current_local_pose = asset.skeleton.bind_pose_local_transforms();
                }
            }
        }
    }

    /// Disable gameplay animation playback without restoring scene data.
    pub fn stop_character_animations(&mut self) {
        self.character_playback_enabled = false;
        let entries = self
            .world()
            .query::<(&crate::scene::EntityId, &CharacterComponent)>()
            .iter()
            .map(|(id, component)| (*id, component.character_path.clone()))
            .collect::<Vec<_>>();
        for (id, path) in entries {
            let Some(entity) = self.find_by_id(id) else {
                continue;
            };
            let Ok(asset) = load_character_cached(Path::new("."), &path) else {
                continue;
            };
            if let Ok(mut component) = self.world_mut().get::<&mut CharacterComponent>(entity) {
                component.stop_animation(&asset);
            }
        }
    }

    /// Advance every character component's cached animation pose.
    pub fn step_characters(&mut self, dt: f32) {
        let playback_enabled = self.character_playback_enabled;
        let animator_ids = self
            .world()
            .query::<(&crate::scene::EntityId, &crate::animator::AnimatorComponent)>()
            .iter()
            .filter(|(_, animator)| animator.enabled)
            .map(|(id, _)| *id)
            .collect::<HashSet<_>>();
        let entries = self
            .world()
            .query::<(&crate::scene::EntityId, &CharacterComponent)>()
            .iter()
            .filter(|(id, _)| !animator_ids.contains(id))
            .map(|(id, component)| {
                (
                    *id,
                    component.character_path.clone(),
                    component.playing,
                    component.animation_initialized,
                    component.autoplay_default,
                    component.current_local_pose.len(),
                )
            })
            .collect::<Vec<_>>();
        for (id, path, playing, initialized, autoplay_default, pose_len) in entries {
            if !playback_enabled && !playing && pose_len > 0 {
                continue;
            }
            let Ok(asset) = load_character_cached(Path::new("."), &path) else {
                continue;
            };
            let Some(entity) = self.find_by_id(id) else {
                continue;
            };
            let Ok(mut component) = self.world_mut().get::<&mut CharacterComponent>(entity) else {
                continue;
            };
            if playback_enabled && !initialized {
                if autoplay_default {
                    component.start_default_playback(&asset);
                    continue;
                }
                component.animation_initialized = true;
            }
            component.advance(&asset, dt);
        }
    }
}

/// Errors for `.nutchar` persistence.
#[derive(Debug, Error)]
pub enum CharacterError {
    #[error("character I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid character RON: {0}")]
    Ron(String),
    #[error("character cache failed: {0}")]
    Cache(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    fn skeleton() -> Skeleton {
        let mut skeleton = Skeleton {
            bones: vec![
                Bone {
                    name: "Root".to_owned(),
                    parent_index: None,
                    local_bind_transform: Transform::default(),
                    inverse_bind_matrix: Mat4::IDENTITY,
                },
                Bone {
                    name: "Child".to_owned(),
                    parent_index: Some(0),
                    local_bind_transform: Transform::from_translation(Vec3::X),
                    inverse_bind_matrix: Mat4::IDENTITY,
                },
            ],
        };
        skeleton.recompute_inverse_bind_matrices();
        skeleton
    }

    fn gameplay_animation_asset() -> CharacterAsset {
        let skeleton = skeleton();
        let mut walk = AnimationClip {
            name: "Walk".to_owned(),
            duration: 1.0,
            looping: true,
            ..AnimationClip::default()
        };
        walk.insert_or_update_key(1, "Child", 0.0, Transform::from_translation(Vec3::X));
        walk.insert_or_update_key(
            1,
            "Child",
            1.0,
            Transform::from_translation(Vec3::new(3.0, 0.0, 0.0)),
        );
        let mut attack = AnimationClip {
            name: "Attack".to_owned(),
            duration: 0.5,
            looping: false,
            ..AnimationClip::default()
        };
        attack.insert_or_update_key(
            1,
            "Child",
            0.0,
            Transform::from_translation(Vec3::new(0.0, 0.0, 0.0)),
        );
        attack.insert_or_update_key(
            1,
            "Child",
            0.5,
            Transform::from_translation(Vec3::new(5.0, 0.0, 0.0)),
        );
        CharacterAsset {
            name: "Gameplay Test".to_owned(),
            source_fbx_path: None,
            material_path: None,
            skeleton,
            mesh: SkinnedMeshData::default(),
            animations: vec![walk, attack],
        }
    }

    #[test]
    fn character_playback_is_opt_in_in_edit_and_starts_default_for_gameplay() {
        let asset = gameplay_animation_asset();
        let mut component = CharacterComponent::default();
        assert!(!component.playing);
        assert!(component.current_local_pose.is_empty());
        component.start_default_playback(&asset);
        assert!(component.playing);
        assert_eq!(component.current_animation_name(&asset), Some("Walk"));
        assert_eq!(component.active_animation_index, 0);
    }

    #[test]
    fn scene_characters_stay_stopped_until_gameplay_starts() {
        let asset = gameplay_animation_asset();
        let path = std::env::temp_dir().join(format!(
            "nuts_scene_animation_{}_{}.nutchar",
            std::process::id(),
            crate::hub::unix_now()
        ));
        asset.save_to_file(&path).expect("save scene character");
        let mut scene = crate::Scene::empty();
        let entity = scene.create_entity("Hero", Transform::default());
        scene.insert_component(
            entity,
            CharacterComponent {
                character_path: path.to_string_lossy().into_owned(),
                ..CharacterComponent::default()
            },
        );

        // Edit/sandbox stepping keeps the bind pose and never auto-plays.
        scene.step_characters(0.5);
        let entity_ref = scene.find_by_id(entity).expect("hero exists");
        let component = scene
            .world()
            .get::<&CharacterComponent>(entity_ref)
            .map(|component| (*component).clone())
            .expect("character component");
        assert!(!component.playing);
        assert_eq!(component.current_time, 0.0);
        assert_eq!(
            component.current_local_pose,
            asset.skeleton.bind_pose_local_transforms()
        );

        // Gameplay startup selects the default take; the next tick advances it.
        scene.start_character_animations();
        let entity_ref = scene.find_by_id(entity).expect("hero exists");
        let component = scene
            .world()
            .get::<&CharacterComponent>(entity_ref)
            .map(|component| (*component).clone())
            .expect("character component");
        assert!(component.playing);
        assert_eq!(component.active_animation_index, 0);
        scene.step_characters(0.25);
        let entity_ref = scene.find_by_id(entity).expect("hero exists");
        let component = scene
            .world()
            .get::<&CharacterComponent>(entity_ref)
            .map(|component| (*component).clone())
            .expect("character component");
        assert!((component.current_time - 0.25).abs() < 1.0e-5);

        crate::character::invalidate_character_cache(&path);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn attack_crossfades_from_walk_and_returns_to_walk() {
        let asset = gameplay_animation_asset();
        let mut component = CharacterComponent::default();
        component.start_default_playback(&asset);
        component.advance(&asset, 0.25);
        assert_eq!(
            component
                .play_animation_by_name(&asset, "Attack", 0.2, None)
                .expect("attack exists"),
            1
        );
        assert!(!component.loop_playback);
        assert!((component.fade_duration - 0.2).abs() < 1.0e-6);
        assert_eq!(component.active_animation_index, 1);
        component.advance(&asset, 0.1);
        assert_eq!(component.active_animation_index, 1);
        assert!(component.current_local_pose[1].position.x > 0.0);

        // The non-looping attack finishes and automatically transitions back
        // to the walk take that was active when the attack started.
        component.advance(&asset, 0.5);
        assert_eq!(component.active_animation_index, 0);
        assert_eq!(component.current_animation_name(&asset), Some("Walk"));
        assert!(component.animation_finished);
        assert!((component.current_time - 0.25).abs() < 1.0e-5);

        component.advance(&asset, 0.2);
        assert!(!component.animation_finished);
        assert_eq!(component.active_animation_index, 0);
    }

    #[test]
    fn animation_interpolates_and_deforms_a_vertex() {
        let skeleton = skeleton();
        let mut clip = AnimationClip::default();
        clip.insert_or_update_key(1, "Child", 0.0, Transform::from_translation(Vec3::X));
        clip.insert_or_update_key(
            1,
            "Child",
            1.0,
            Transform::from_translation(Vec3::new(3.0, 0.0, 0.0)),
        );
        let pose = clip.sample_pose(&skeleton, 0.5);
        assert!((pose[1].position - Vec3::new(2.0, 0.0, 0.0)).length() < 1.0e-5);

        let mesh = SkinnedMeshData {
            vertices: vec![SkinnedVertex {
                position: Vec3::X,
                normal: Vec3::Y,
                tangent: Vec3::Y,
                uv: Vec2::ZERO,
                joint_indices: [1, 0, 0, 0],
                joint_weights: [1.0, 0.0, 0.0, 0.0],
            }],
            indices: vec![0],
            ..SkinnedMeshData::default()
        };
        let deformed = mesh.deform_to_mesh_asset(&skeleton.compute_skinning_matrices(&pose));
        // The child bone has moved to x=2, so the local bind vertex at x=1 is now x=2.
        assert!((deformed.vertices[0].position - Vec3::new(2.0, 0.0, 0.0)).length() < 1.0e-5);
    }

    #[test]
    fn cached_character_loads_return_the_same_arc() {
        let skeleton = skeleton();
        let character = CharacterAsset {
            name: "Cache Test".to_owned(),
            source_fbx_path: None,
            material_path: None,
            skeleton,
            mesh: SkinnedMeshData::default(),
            animations: Vec::new(),
        };
        let root = std::env::temp_dir().join(format!(
            "nuts_character_cache_{}_{}",
            std::process::id(),
            crate::hub::unix_now()
        ));
        std::fs::create_dir_all(&root).expect("create cache dir");
        let path = root.join("cache_test.nutchar");
        character.save_to_file(&path).expect("save cache character");
        let first = crate::character::load_character_cached(&root, "cache_test.nutchar")
            .expect("first cached load");
        std::fs::remove_file(&path).expect("remove source after caching");
        let second = crate::character::load_character_cached(&root, "cache_test.nutchar")
            .expect("second cached load");
        assert!(Arc::ptr_eq(&first, &second));
        character
            .save_to_file(&path)
            .expect("recreate cache character");
        crate::character::invalidate_character_cache(&path);
        let third = crate::character::load_character_cached(&root, "cache_test.nutchar")
            .expect("reload after invalidation");
        assert!(!Arc::ptr_eq(&first, &third));
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn sampling_one_thousand_poses_is_fast() {
        let skeleton = skeleton();
        let mut clip = AnimationClip::default();
        for index in 0..100 {
            let time = index as f32 * 0.01;
            clip.insert_or_update_key(
                1,
                "Child",
                time,
                Transform {
                    rotation_euler_deg: Vec3::new(0.0, index as f32 * 3.0, 0.0),
                    ..Transform::default()
                },
            );
        }
        let started = std::time::Instant::now();
        for index in 0..1000 {
            let _ = clip.sample_pose(&skeleton, index as f32 * 0.001);
        }
        let elapsed = started.elapsed();
        assert!(
            elapsed.as_millis() < 10,
            "1000 pose samples took {elapsed:?}"
        );
    }

    #[test]
    fn keying_a_rotated_bone_interpolates_with_slerp() {
        let skeleton = skeleton();
        let mut clip = AnimationClip::default();
        clip.insert_or_update_key(0, "Root", 0.0, Transform::default());
        clip.insert_or_update_key(
            0,
            "Root",
            0.5,
            Transform {
                rotation_euler_deg: Vec3::new(0.0, 90.0, 0.0),
                ..Transform::default()
            },
        );
        let pose = clip.sample_pose(&skeleton, 0.25);
        assert!((pose[0].rotation_euler_deg.y - 45.0).abs() < 1.0e-3);
        assert!(clip.delete_key(0, 1));
        let restored = clip.sample_pose(&skeleton, 0.25);
        assert!(restored[0].rotation_euler_deg.y.abs() < 1.0e-3);
    }

    #[test]
    fn bone_picking_hits_joints_and_segments() {
        let skeleton = skeleton();
        let pose = skeleton.bind_pose_local_transforms();
        let joint_ray = Ray::new(Vec3::new(1.0, 0.0, 3.0), Vec3::NEG_Z);
        let (bone, distance) = skeleton
            .pick_bone(&pose, Mat4::IDENTITY, joint_ray)
            .expect("the child joint must be picked");
        assert_eq!(bone, 1);
        assert!((2.8..=3.0).contains(&distance));
        let segment_ray = Ray::new(Vec3::new(0.5, 0.0, 3.0), Vec3::NEG_Z);
        let (bone, distance) = skeleton
            .pick_bone(&pose, Mat4::IDENTITY, segment_ray)
            .expect("the child bone segment must be picked");
        assert_eq!(bone, 1);
        assert!((2.8..=3.0).contains(&distance));
        let world = skeleton.bone_world_transform(&pose, 1);
        assert!((world.transform_point3(Vec3::ZERO) - Vec3::X).length() < 1.0e-5);
    }

    #[test]
    fn character_animation_edits_round_trip() {
        let skeleton = skeleton();
        let mut character = CharacterAsset {
            name: "Test".to_owned(),
            source_fbx_path: None,
            material_path: Some("assets/materials/test.nutmat".to_owned()),
            skeleton: skeleton.clone(),
            mesh: SkinnedMeshData::default(),
            animations: vec![AnimationClip {
                name: "Idle".to_owned(),
                ..AnimationClip::default()
            }],
        };
        character.animations[0].name = "Renamed Idle".to_owned();
        let mut empty = AnimationClip {
            name: "New Animation 2".to_owned(),
            ..AnimationClip::default()
        };
        for (index, bone) in skeleton.bones.iter().enumerate() {
            empty.insert_or_update_key(index, &bone.name, 0.0, bone.local_bind_transform);
        }
        character.animations.push(empty);
        let path = std::env::temp_dir().join(format!(
            "nuts_character_{}_{}.nutchar",
            std::process::id(),
            crate::hub::unix_now()
        ));
        character.save_to_file(&path).expect("save character");
        let loaded = CharacterAsset::load_from_file(&path).expect("load character");
        assert_eq!(loaded.animations[0].name, "Renamed Idle");
        assert_eq!(loaded.animations[1].name, "New Animation 2");
        assert_eq!(loaded.animations[1].tracks.len(), skeleton.bones.len());
        std::fs::remove_file(path).ok();
    }
}
