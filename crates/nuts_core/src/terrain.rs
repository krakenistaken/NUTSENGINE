//! UE5 `DynamicMesh` triangle-sculpting terrain with local dynamic remeshing,
//! a 3D spatial hash grid for O(1) brush/raycast queries, and vertex paint.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};

use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

use crate::{picking::Ray, PrimitiveKind};

/// Default starter terrain width/depth in metres.
pub const DEFAULT_TERRAIN_SIZE: f32 = 64.0;
/// Default starter terrain quad count along each axis.
pub const DEFAULT_TERRAIN_SUBDIVISIONS: u32 = 64;
/// Default target triangle edge length inside sculpted regions.
pub const DEFAULT_DETAIL_SIZE: f32 = 0.45;
/// Hard safety cap for dynamic remeshing.
pub const MAX_TERRAIN_TRIANGLES: usize = 250_000;
/// Cell size used by the triangle spatial hash grid.
pub const TERRAIN_GRID_CELL_SIZE: f32 = 2.0;

fn default_uv_scale() -> f32 {
    0.25
}
fn default_roughness() -> f32 {
    0.75
}
fn default_normal_strength() -> f32 {
    1.0
}
fn default_tint() -> [f32; 4] {
    [1.0; 4]
}
fn default_tool() -> SculptTool {
    SculptTool::SculptN
}
fn default_brush_radius() -> f32 {
    3.0
}
fn default_brush_strength() -> f32 {
    1.0
}
fn default_brush_hardness() -> f32 {
    0.55
}
fn default_base_edge_length() -> f32 {
    1.0
}
fn default_build_smoothing() -> f32 {
    0.2
}
fn default_target_height() -> f32 {
    2.0
}
fn default_stamp_height() -> f32 {
    4.0
}
fn default_foliage_density() -> f32 {
    0.65
}
fn default_detail_size() -> f32 {
    DEFAULT_DETAIL_SIZE
}
fn default_flat_decimate_angle_deg() -> f32 {
    2.0
}
fn default_max_flat_edge_multiplier() -> f32 {
    2.0
}
fn default_crease_detail_multiplier() -> f32 {
    0.45
}
fn default_merge_distance() -> f32 {
    0.45
}
fn default_max_triangles() -> usize {
    MAX_TERRAIN_TRIANGLES
}
fn default_terrain_size() -> f32 {
    DEFAULT_TERRAIN_SIZE
}
fn default_terrain_subdivisions() -> u32 {
    DEFAULT_TERRAIN_SUBDIVISIONS
}
fn default_true() -> bool {
    true
}
fn default_brushes() -> Vec<TerrainBrush> {
    TerrainBrush::presets()
}

fn default_layers() -> Vec<TerrainLayer> {
    let mut grass = TerrainLayer::new("Grass", "");
    grass.tint_color = [0.36, 0.55, 0.30, 1.0];
    grass.roughness = 0.92;
    let mut dirt = TerrainLayer::new("Dirt", "");
    dirt.tint_color = [0.43, 0.31, 0.20, 1.0];
    dirt.roughness = 0.88;
    let mut rock = TerrainLayer::new("Rock", "");
    rock.tint_color = [0.46, 0.47, 0.50, 1.0];
    rock.roughness = 0.72;
    vec![grass, dirt, rock]
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct TerrainLayer {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub texture_path: String,
    #[serde(default)]
    pub normal_map_path: Option<String>,
    #[serde(default = "default_tint")]
    pub tint_color: [f32; 4],
    #[serde(default = "default_roughness")]
    pub roughness: f32,
    #[serde(default)]
    pub metallic: f32,
    #[serde(default = "default_normal_strength")]
    pub normal_strength: f32,
    #[serde(default = "default_uv_scale")]
    pub uv_scale: f32,
}

impl Default for TerrainLayer {
    fn default() -> Self {
        Self {
            name: String::new(),
            texture_path: String::new(),
            normal_map_path: None,
            tint_color: [1.0; 4],
            roughness: 0.75,
            metallic: 0.0,
            normal_strength: 1.0,
            uv_scale: 0.25,
        }
    }
}

impl TerrainLayer {
    pub fn new(name: impl Into<String>, texture_path: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            texture_path: texture_path.into(),
            normal_map_path: None,
            tint_color: [1.0; 4],
            roughness: 0.75,
            metallic: 0.0,
            normal_strength: 1.0,
            uv_scale: 0.25,
        }
    }
    pub fn normalize(&mut self) {
        self.roughness = self.roughness.clamp(0.05, 1.0);
        self.metallic = self.metallic.clamp(0.0, 1.0);
        self.normal_strength = self.normal_strength.clamp(0.0, 3.0);
        self.uv_scale = self.uv_scale.clamp(0.001, 16.0);
        for value in &mut self.tint_color {
            *value = value.clamp(0.0, 1.0);
        }
    }
}

/// Shape or bitmap used to modulate a terrain sculpt brush footprint.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum TerrainBrushKind {
    #[default]
    SoftCircle,
    Clay,
    HardCircle,
    SoftSquare,
    Hexagon,
    Star,
    StarOutline,
    Noise,
    Clouds,
    Diagonal,
    Dots,
    Cracks,
    Grass,
    /// Bitmap mask loaded from a PNG. The mask bytes are stored in the brush,
    /// so sculpting still works if the source image moves.
    Texture,
}

/// World-axis lock for the sculpt brush footprint. `None` follows the local
/// surface normal at the start of each stroke.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TerrainBrushAxis {
    X,
    Y,
    Z,
}

impl TerrainBrushAxis {
    pub const ALL: [Self; 3] = [Self::X, Self::Y, Self::Z];

    pub fn label(self) -> &'static str {
        match self {
            Self::X => "X",
            Self::Y => "Y",
            Self::Z => "Z",
        }
    }

    pub fn vector(self) -> Vec3 {
        match self {
            Self::X => Vec3::X,
            Self::Y => Vec3::Y,
            Self::Z => Vec3::Z,
        }
    }

    /// Stable tangent and bitangent for a brush stamped perpendicular to this
    /// world axis.
    pub fn basis(self) -> (Vec3, Vec3) {
        match self {
            Self::X => (Vec3::Y, Vec3::Z),
            Self::Y => (Vec3::X, Vec3::NEG_Z),
            Self::Z => (Vec3::X, Vec3::Y),
        }
    }
}

impl TerrainBrushKind {
    pub const ALL: [Self; 13] = [
        Self::SoftCircle,
        Self::Clay,
        Self::HardCircle,
        Self::SoftSquare,
        Self::Hexagon,
        Self::Star,
        Self::StarOutline,
        Self::Noise,
        Self::Clouds,
        Self::Diagonal,
        Self::Dots,
        Self::Cracks,
        Self::Grass,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Clay => "Clay Build",
            Self::SoftCircle => "Soft Round",
            Self::HardCircle => "Hard Round",
            Self::SoftSquare => "Soft Square",
            Self::Hexagon => "Hexagon",
            Self::Star => "Star",
            Self::StarOutline => "Star Outline",
            Self::Noise => "Noise",
            Self::Clouds => "Clouds",
            Self::Diagonal => "Diagonal",
            Self::Dots => "Dots",
            Self::Cracks => "Cracks",
            Self::Grass => "Grass",
            Self::Texture => "PNG Mask",
        }
    }
}

/// One selectable terrain brush. Built-in presets are procedural; custom
/// brushes store an embedded grayscale mask sampled in the brush tangent plane.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct TerrainBrush {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub kind: TerrainBrushKind,
    #[serde(default)]
    pub texture_path: Option<String>,
    #[serde(default)]
    pub builtin: bool,
    #[serde(default)]
    pub mask_width: u32,
    #[serde(default)]
    pub mask_height: u32,
    /// Row-major grayscale mask bytes, `0..=255`.
    #[serde(default)]
    pub mask_data: Vec<u8>,
}

impl Default for TerrainBrush {
    fn default() -> Self {
        Self {
            name: "Brush".to_owned(),
            kind: TerrainBrushKind::SoftCircle,
            texture_path: None,
            builtin: false,
            mask_width: 0,
            mask_height: 0,
            mask_data: Vec::new(),
        }
    }
}

impl TerrainBrush {
    pub fn preset(kind: TerrainBrushKind) -> Self {
        Self {
            name: kind.label().to_owned(),
            kind,
            builtin: true,
            ..Self::default()
        }
    }

    pub fn presets() -> Vec<Self> {
        TerrainBrushKind::ALL
            .into_iter()
            .map(Self::preset)
            .collect()
    }

    pub fn new_custom(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ..Self::default()
        }
    }

    pub fn from_mask(name: impl Into<String>, width: u32, height: u32, mask_data: Vec<u8>) -> Self {
        Self {
            name: name.into(),
            kind: TerrainBrushKind::Texture,
            texture_path: None,
            builtin: false,
            mask_width: width,
            mask_height: height,
            mask_data,
        }
    }

    /// Load a brush mask from a PNG (or any image format supported by `image`).
    ///
    /// Transparent images use their alpha channel; fully opaque images use
    /// luminance. Masks are downscaled to at most 256 pixels on the long edge
    /// and embedded into the scene so they survive asset moves.
    pub fn from_image_file(
        name: impl Into<String>,
        texture_path: Option<String>,
        path: &std::path::Path,
    ) -> Result<Self, String> {
        let source = image::open(path).map_err(|error| error.to_string())?;
        let rgba = source.to_rgba8();
        let (width, height) = rgba.dimensions();
        if width == 0 || height == 0 {
            return Err("brush image has no pixels".to_owned());
        }
        let has_transparency = rgba.pixels().any(|pixel| pixel[3] < 250);
        let mut grayscale = Vec::with_capacity((width * height) as usize);
        for pixel in rgba.pixels() {
            let value = if has_transparency {
                pixel[3]
            } else {
                ((0.299 * pixel[0] as f32 + 0.587 * pixel[1] as f32 + 0.114 * pixel[2] as f32)
                    .round())
                .clamp(0.0, 255.0) as u8
            };
            grayscale.push(value);
        }
        let image = image::GrayImage::from_raw(width, height, grayscale)
            .ok_or_else(|| "brush image buffer is invalid".to_owned())?;
        let longest = width.max(height);
        let image = if longest > 256 {
            let scale = 256.0 / longest as f32;
            let target_width = ((width as f32 * scale).round() as u32).max(1);
            let target_height = ((height as f32 * scale).round() as u32).max(1);
            image::imageops::resize(
                &image,
                target_width,
                target_height,
                image::imageops::FilterType::Triangle,
            )
        } else {
            image
        };
        let (mask_width, mask_height) = image.dimensions();
        Ok(Self {
            name: name.into(),
            kind: TerrainBrushKind::Texture,
            texture_path,
            builtin: false,
            mask_width,
            mask_height,
            mask_data: image.into_raw(),
        })
    }

    pub fn is_custom(&self) -> bool {
        !self.builtin
    }

    /// How far the mask footprint can reach laterally, in multiples of the
    /// brush radius. Square and bitmap masks can occupy their corners.
    pub fn footprint_extent(&self) -> f32 {
        match self.kind {
            TerrainBrushKind::SoftSquare | TerrainBrushKind::Texture => 1.5,
            _ => 1.05,
        }
    }

    /// Sample the brush footprint at normalized coordinates in `-1..=1`.
    pub fn sample_mask(&self, u: f32, v: f32) -> f32 {
        let expected_mask_len = self.mask_width as usize * self.mask_height as usize;
        if expected_mask_len > 0 && self.mask_data.len() == expected_mask_len {
            if u < -1.0 || u > 1.0 || v < -1.0 || v > 1.0 {
                return 0.0;
            }
            let x = ((u * 0.5 + 0.5) * (self.mask_width.saturating_sub(1)) as f32)
                .clamp(0.0, self.mask_width.saturating_sub(1) as f32);
            let y = ((v * 0.5 + 0.5) * (self.mask_height.saturating_sub(1)) as f32)
                .clamp(0.0, self.mask_height.saturating_sub(1) as f32);
            let x0 = x.floor() as u32;
            let y0 = y.floor() as u32;
            let x1 = (x0 + 1).min(self.mask_width.saturating_sub(1));
            let y1 = (y0 + 1).min(self.mask_height.saturating_sub(1));
            let tx = x - x0 as f32;
            let ty = y - y0 as f32;
            let at =
                |x: u32, y: u32| self.mask_data[(y * self.mask_width + x) as usize] as f32 / 255.0;
            let top = at(x0, y0) * (1.0 - tx) + at(x1, y0) * tx;
            let bottom = at(x0, y1) * (1.0 - tx) + at(x1, y1) * tx;
            (top * (1.0 - ty) + bottom * ty).clamp(0.0, 1.0)
        } else {
            procedural_brush_alpha(self.kind, u, v)
        }
    }

    /// White-on-transparent RGBA preview used by the editor brush gallery.
    pub fn preview_rgba(&self, size: usize) -> Vec<u8> {
        let size = size.max(4);
        let mut pixels = Vec::with_capacity(size * size * 4);
        for y in 0..size {
            let v = (y as f32 + 0.5) / size as f32 * 2.0 - 1.0;
            for x in 0..size {
                let u = (x as f32 + 0.5) / size as f32 * 2.0 - 1.0;
                let alpha = (self.sample_mask(u, v) * 255.0).round().clamp(0.0, 255.0) as u8;
                pixels.extend_from_slice(&[255, 255, 255, alpha]);
            }
        }
        pixels
    }

    pub fn preview_hash(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.name.hash(&mut hasher);
        self.kind.hash(&mut hasher);
        self.texture_path.hash(&mut hasher);
        self.mask_width.hash(&mut hasher);
        self.mask_height.hash(&mut hasher);
        self.mask_data.hash(&mut hasher);
        hasher.finish()
    }
}

fn smooth_brush(value: f32) -> f32 {
    let value = value.clamp(0.0, 1.0);
    value * value * (3.0 - 2.0 * value)
}

fn polygon_vertices(kind: TerrainBrushKind) -> Vec<(f32, f32)> {
    match kind {
        TerrainBrushKind::Hexagon => (0..6)
            .map(|index| {
                let angle =
                    std::f32::consts::FRAC_PI_6 + index as f32 * std::f32::consts::FRAC_PI_3;
                (angle.cos(), angle.sin())
            })
            .collect(),
        TerrainBrushKind::Star | TerrainBrushKind::StarOutline => (0..10)
            .map(|index| {
                let angle =
                    -std::f32::consts::FRAC_PI_2 + index as f32 * std::f32::consts::PI / 5.0;
                let radius = if index % 2 == 0 { 1.0 } else { 0.44 };
                (angle.cos() * radius, angle.sin() * radius)
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn point_segment_distance(point: (f32, f32), a: (f32, f32), b: (f32, f32)) -> f32 {
    let ab = (b.0 - a.0, b.1 - a.1);
    let ap = (point.0 - a.0, point.1 - a.1);
    let length_squared = ab.0 * ab.0 + ab.1 * ab.1;
    let t = if length_squared <= 1.0e-10 {
        0.0
    } else {
        ((ap.0 * ab.0 + ap.1 * ab.1) / length_squared).clamp(0.0, 1.0)
    };
    let closest = (a.0 + ab.0 * t, a.1 + ab.1 * t);
    ((point.0 - closest.0).powi(2) + (point.1 - closest.1).powi(2)).sqrt()
}

fn polygon_boundary_distance(vertices: &[(f32, f32)], u: f32, v: f32) -> f32 {
    let mut distance = f32::INFINITY;
    for index in 0..vertices.len() {
        let a = vertices[index];
        let b = vertices[(index + 1) % vertices.len()];
        distance = distance.min(point_segment_distance((u, v), a, b));
    }
    distance
}

fn point_in_polygon(vertices: &[(f32, f32)], u: f32, v: f32) -> bool {
    let mut inside = false;
    for index in 0..vertices.len() {
        let a = vertices[index];
        let b = vertices[(index + 1) % vertices.len()];
        if (a.1 > v) != (b.1 > v) {
            let x = (b.0 - a.0) * (v - a.1) / (b.1 - a.1) + a.0;
            if u < x {
                inside = !inside;
            }
        }
    }
    inside
}

fn polygon_brush_alpha(kind: TerrainBrushKind, u: f32, v: f32) -> f32 {
    let vertices = polygon_vertices(kind);
    let distance = polygon_boundary_distance(&vertices, u, v);
    let inside = point_in_polygon(&vertices, u, v);
    match kind {
        TerrainBrushKind::StarOutline => {
            let half_width = 0.075;
            1.0 - smooth_brush((distance - half_width).max(0.0) / 0.055)
        }
        _ if inside => smooth_brush(distance / 0.045),
        _ => 0.0,
    }
}

fn value_noise(u: f32, v: f32) -> f32 {
    let hash = |x: i32, y: i32| {
        let mut value = (x as u32).wrapping_mul(0x8DA6_B343) ^ (y as u32).wrapping_mul(0xD816_3841);
        value ^= value >> 13;
        value = value.wrapping_mul(0x85EB_CA6B);
        value ^= value >> 16;
        value as f32 / u32::MAX as f32
    };
    let x0 = u.floor() as i32;
    let y0 = v.floor() as i32;
    let tx = smooth_brush(u - x0 as f32);
    let ty = smooth_brush(v - y0 as f32);
    let a = hash(x0, y0);
    let b = hash(x0 + 1, y0);
    let c = hash(x0, y0 + 1);
    let d = hash(x0 + 1, y0 + 1);
    let top = a + (b - a) * tx;
    let bottom = c + (d - c) * tx;
    top + (bottom - top) * ty
}

fn procedural_brush_alpha(kind: TerrainBrushKind, u: f32, v: f32) -> f32 {
    let radius = (u * u + v * v).sqrt();
    let radial = smooth_brush(1.0 - radius);
    match kind {
        // A broad, flat-topped clay stamp. Unlike a pure radial dome this can
        // raise a wide plateau with a large brush, which is what makes towers
        // and mesas possible without shrinking the brush.
        TerrainBrushKind::Clay => smooth_brush((1.0 - radius) / 0.35),
        TerrainBrushKind::SoftCircle => radial,
        TerrainBrushKind::HardCircle => {
            if radius <= 0.94 {
                1.0
            } else {
                smooth_brush((1.0 - radius) / 0.06)
            }
        }
        TerrainBrushKind::SoftSquare => {
            let square = u.abs().max(v.abs());
            smooth_brush((1.0 - square) * 2.8)
        }
        TerrainBrushKind::Hexagon | TerrainBrushKind::Star | TerrainBrushKind::StarOutline => {
            polygon_brush_alpha(kind, u, v)
        }
        TerrainBrushKind::Noise => {
            let noise = value_noise(u * 6.0 + 11.0, v * 6.0 + 7.0);
            radial * smooth_brush((noise - 0.18) * 2.5)
        }
        TerrainBrushKind::Clouds => {
            let noise = (value_noise(u * 3.0 + 2.0, v * 3.0 + 5.0)
                + value_noise(u * 7.0, v * 7.0) * 0.45)
                / 1.45;
            radial * smooth_brush((noise - 0.22) * 2.8)
        }
        TerrainBrushKind::Diagonal => {
            let line = (u - v).abs();
            radial * smooth_brush((0.22 - line) / 0.08)
        }
        TerrainBrushKind::Dots => {
            let mut dots = 0.0f32;
            for y in -1..=1 {
                for x in -1..=1 {
                    let center = (x as f32 * 0.58, y as f32 * 0.58);
                    let distance = ((u - center.0).powi(2) + (v - center.1).powi(2)).sqrt();
                    dots = dots.max(smooth_brush((0.18 - distance) / 0.07));
                }
            }
            radial * dots
        }
        TerrainBrushKind::Cracks => {
            let cracks = ((u * 8.0 + (v * 5.0).sin() * 1.7).sin().abs()
                * (v * 9.0 + (u * 4.0).cos() * 1.3).cos().abs())
            .powf(5.0);
            radial * smooth_brush(cracks * 4.0)
        }
        TerrainBrushKind::Grass => {
            let blades = (u * 24.0).sin().abs().powf(4.0);
            let noise = value_noise(u * 8.0, v * 12.0);
            radial * (0.25 + 0.75 * blades) * (0.45 + 0.55 * noise)
        }
        TerrainBrushKind::Texture => 0.0,
    }
}

/// UE5-style dynamic-mesh sculpt brushes.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SculptTool {
    #[default]
    SculptN,
    SculptV,
    Inflate,
    Move,
    Smooth,
    Flatten,
    Pinch,
    RaiseLower,
    SetHeight,
    Stamp,
    PaintLayer,
    PaintMesh,
    EraseMesh,
}

/// Inspector grouping for terrain tools.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum TerrainToolCategory {
    Terrain,
    #[default]
    Sculpt3D,
    Paint,
    Foliage,
}

impl TerrainToolCategory {
    pub const ALL: [Self; 4] = [Self::Terrain, Self::Sculpt3D, Self::Paint, Self::Foliage];

    pub fn label(self) -> &'static str {
        match self {
            Self::Terrain => "Terrain",
            Self::Sculpt3D => "3D Sculpt",
            Self::Paint => "Paint",
            Self::Foliage => "Foliage",
        }
    }

    pub fn index(self) -> usize {
        match self {
            Self::Terrain => 0,
            Self::Sculpt3D => 1,
            Self::Paint => 2,
            Self::Foliage => 3,
        }
    }

    pub fn default_tool(self) -> SculptTool {
        match self {
            Self::Terrain => SculptTool::RaiseLower,
            Self::Sculpt3D => SculptTool::SculptN,
            Self::Paint => SculptTool::PaintLayer,
            Self::Foliage => SculptTool::PaintMesh,
        }
    }
}

impl SculptTool {
    pub const ALL: [Self; 13] = [
        Self::SculptN,
        Self::SculptV,
        Self::Inflate,
        Self::Move,
        Self::Smooth,
        Self::Flatten,
        Self::Pinch,
        Self::RaiseLower,
        Self::SetHeight,
        Self::Stamp,
        Self::PaintLayer,
        Self::PaintMesh,
        Self::EraseMesh,
    ];

    pub fn category(self) -> TerrainToolCategory {
        match self {
            Self::RaiseLower | Self::SetHeight | Self::Stamp => TerrainToolCategory::Terrain,
            Self::SculptN
            | Self::SculptV
            | Self::Inflate
            | Self::Move
            | Self::Smooth
            | Self::Flatten
            | Self::Pinch => TerrainToolCategory::Sculpt3D,
            Self::PaintLayer => TerrainToolCategory::Paint,
            Self::PaintMesh | Self::EraseMesh => TerrainToolCategory::Foliage,
        }
    }

    /// Vertical landscape tools use a horizontal XZ brush footprint.
    pub fn is_vertical(self) -> bool {
        self.category() == TerrainToolCategory::Terrain
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::SculptN => "SculptN",
            Self::SculptV => "SculptV",
            Self::Inflate => "Inflate",
            Self::Move => "Move",
            Self::Smooth => "Smooth",
            Self::Flatten => "Flatten",
            Self::Pinch => "Pinch",
            Self::RaiseLower => "Raise / Lower",
            Self::SetHeight => "Set Height",
            Self::Stamp => "Stamp Terrain",
            Self::PaintLayer => "Paint Layer",
            Self::PaintMesh => "Scatter Mesh",
            Self::EraseMesh => "Erase Mesh",
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct TerrainMeshEntry {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub mesh_path: Option<String>,
    #[serde(default)]
    pub material_path: Option<String>,
    #[serde(default)]
    pub primitive: PrimitiveKind,
    #[serde(default = "default_scatter_scale_min")]
    pub scale_min: f32,
    #[serde(default = "default_scatter_scale_max")]
    pub scale_max: f32,
    #[serde(default = "default_scatter_spacing")]
    pub min_spacing: f32,
}
fn default_scatter_scale_min() -> f32 {
    0.75
}
fn default_scatter_scale_max() -> f32 {
    1.45
}
fn default_scatter_spacing() -> f32 {
    1.2
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct TerrainScatteredMeshInstance {
    #[serde(default)]
    pub mesh_entry_index: usize,
    #[serde(default)]
    pub local_pos: [f32; 3],
    #[serde(default)]
    pub rotation_y: f32,
    #[serde(default = "default_instance_scale")]
    pub scale: [f32; 3],
    #[serde(default)]
    pub material_weights: [u8; 4],
}
fn default_instance_scale() -> [f32; 3] {
    [1.0; 3]
}

/// One vertex in the dynamic terrain mesh.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct SculptVertex {
    #[serde(default)]
    pub position: [f32; 3],
    #[serde(default = "default_vertex_normal")]
    pub normal: [f32; 3],
    #[serde(default = "default_vertex_tangent")]
    pub tangent: [f32; 3],
    #[serde(default)]
    pub uv: [f32; 2],
    #[serde(default = "default_layer_weights")]
    pub layer_weights: [f32; 4],
    #[serde(default)]
    pub is_boundary: bool,
}

fn default_vertex_normal() -> [f32; 3] {
    [0.0, 1.0, 0.0]
}
fn default_vertex_tangent() -> [f32; 3] {
    [1.0, 0.0, 0.0]
}
fn default_layer_weights() -> [f32; 4] {
    [1.0, 0.0, 0.0, 0.0]
}

impl Default for SculptVertex {
    fn default() -> Self {
        Self {
            position: [0.0; 3],
            normal: default_vertex_normal(),
            tangent: default_vertex_tangent(),
            uv: [0.0; 2],
            layer_weights: default_layer_weights(),
            is_boundary: false,
        }
    }
}

/// Uniform 3D spatial hash grid over all live triangles.
#[derive(Clone, Debug)]
pub struct TriSpatialGrid {
    pub cell_size: f32,
    pub cells: HashMap<[i32; 3], Vec<u32>>,
    triangle_cells: Vec<Vec<[i32; 3]>>,
}

impl Default for TriSpatialGrid {
    fn default() -> Self {
        Self::new(TERRAIN_GRID_CELL_SIZE)
    }
}

impl TriSpatialGrid {
    pub fn new(cell_size: f32) -> Self {
        Self {
            cell_size: if cell_size.is_finite() && cell_size > 0.01 {
                cell_size
            } else {
                TERRAIN_GRID_CELL_SIZE
            },
            cells: HashMap::new(),
            triangle_cells: Vec::new(),
        }
    }

    pub fn clear(&mut self) {
        self.cells.clear();
        self.triangle_cells.clear();
    }

    pub fn cell_coord(&self, point: Vec3) -> [i32; 3] {
        let size = self.cell_size.max(0.01);
        [
            (point.x / size).floor() as i32,
            (point.y / size).floor() as i32,
            (point.z / size).floor() as i32,
        ]
    }

    fn cell_range(&self, min: Vec3, max: Vec3) -> ([i32; 3], [i32; 3]) {
        let size = self.cell_size.max(0.01);
        (
            [
                (min.x / size).floor() as i32,
                (min.y / size).floor() as i32,
                (min.z / size).floor() as i32,
            ],
            [
                (max.x / size).floor() as i32,
                (max.y / size).floor() as i32,
                (max.z / size).floor() as i32,
            ],
        )
    }

    pub fn insert_triangle(&mut self, triangle_index: u32, positions: [Vec3; 3]) {
        let min = positions[0].min(positions[1]).min(positions[2]);
        let max = positions[0].max(positions[1]).max(positions[2]);
        let (min_cell, max_cell) = self.cell_range(min, max);
        let slot = triangle_index as usize;
        if self.triangle_cells.len() <= slot {
            self.triangle_cells.resize(slot + 1, Vec::new());
        }
        self.triangle_cells[slot].clear();
        for z in min_cell[2]..=max_cell[2] {
            for y in min_cell[1]..=max_cell[1] {
                for x in min_cell[0]..=max_cell[0] {
                    let cell = [x, y, z];
                    self.cells.entry(cell).or_default().push(triangle_index);
                    self.triangle_cells[slot].push(cell);
                }
            }
        }
    }

    pub fn remove_triangle(&mut self, triangle_index: u32) {
        let slot = triangle_index as usize;
        if slot >= self.triangle_cells.len() {
            return;
        }
        let cells = std::mem::take(&mut self.triangle_cells[slot]);
        for cell in cells {
            let remove_cell = if let Some(list) = self.cells.get_mut(&cell) {
                list.retain(|index| *index != triangle_index);
                list.is_empty()
            } else {
                false
            };
            if remove_cell {
                self.cells.remove(&cell);
            }
        }
    }

    pub fn rebuild(
        &mut self,
        vertices: &[SculptVertex],
        triangles: &[[u32; 3]],
        tri_alive: &[bool],
    ) {
        self.clear();
        for (index, triangle) in triangles.iter().enumerate() {
            if !tri_alive.get(index).copied().unwrap_or(true) {
                continue;
            }
            let Some(positions) = triangle_positions(vertices, triangle) else {
                continue;
            };
            self.insert_triangle(index as u32, positions);
        }
    }

    pub fn query_sphere(&self, center: Vec3, radius: f32, out: &mut Vec<u32>) {
        self.query_aabb(
            center - Vec3::splat(radius.max(0.0)),
            center + Vec3::splat(radius.max(0.0)),
            out,
        );
    }

    pub fn query_aabb(&self, min: Vec3, max: Vec3, out: &mut Vec<u32>) {
        out.clear();
        let (min_cell, max_cell) = self.cell_range(min, max);
        for z in min_cell[2]..=max_cell[2] {
            for y in min_cell[1]..=max_cell[1] {
                for x in min_cell[0]..=max_cell[0] {
                    if let Some(list) = self.cells.get(&[x, y, z]) {
                        out.extend_from_slice(list);
                    }
                }
            }
        }
        out.sort_unstable();
        out.dedup();
    }
}

fn triangle_positions(vertices: &[SculptVertex], triangle: &[u32; 3]) -> Option<[Vec3; 3]> {
    let a = vertices.get(triangle[0] as usize)?.position;
    let b = vertices.get(triangle[1] as usize)?.position;
    let c = vertices.get(triangle[2] as usize)?.position;
    let result = [
        Vec3::from_array(a),
        Vec3::from_array(b),
        Vec3::from_array(c),
    ];
    result
        .iter()
        .all(|point| point.is_finite())
        .then_some(result)
}

/// Rotate `triangle` (without changing its winding) so the first two indices
/// are the directed edge `from -> to`. Returns `None` when the triangle does
/// not contain that directed edge.
fn directed_edge_cycle(triangle: [u32; 3], from: u32, to: u32) -> Option<[u32; 3]> {
    for index in 0..3 {
        let a = triangle[index];
        let b = triangle[(index + 1) % 3];
        let c = triangle[(index + 2) % 3];
        if a == from && b == to {
            return Some([a, b, c]);
        }
    }
    None
}

/// Split one triangle across `{edge_a, edge_b}` while preserving its exact
/// cyclic winding. The midpoint is inserted between the two edge endpoints.
fn split_triangle_edge(
    triangle: [u32; 3],
    edge_a: u32,
    edge_b: u32,
    midpoint: u32,
) -> Option<([u32; 3], [u32; 3])> {
    for index in 0..3 {
        let i0 = triangle[index];
        let i1 = triangle[(index + 1) % 3];
        let i2 = triangle[(index + 2) % 3];
        if (i0 == edge_a && i1 == edge_b) || (i0 == edge_b && i1 == edge_a) {
            return Some(([i0, midpoint, i2], [midpoint, i1, i2]));
        }
    }
    None
}

/// Plateau falloff used by the extrusion sculpt tools.
///
/// `q` is a normalised distance (`0.0` at the axis and `1.0` at the rim).
/// Everything up to `hardness` receives full weight so a pulled column keeps
/// the brush diameter instead of tapering into a needle.  The shoulder uses a
/// C2 quintic blend, which keeps normals continuous at both ends of the ramp.
pub fn compute_plateau_falloff(q: f32, hardness: f32) -> f32 {
    let q = q.clamp(0.0, 1.0);
    let h = hardness.clamp(0.0, 0.92);
    if q <= h {
        1.0
    } else {
        let t = (q - h) / (1.0 - h);
        let s = 1.0 - t;
        s * s * s * (s * (s * 6.0 - 15.0) + 10.0)
    }
}

fn max_channel_diff(left: [f32; 4], right: [f32; 4]) -> f32 {
    left.iter()
        .zip(right)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

fn triangle_normal_and_area(points: [Vec3; 3]) -> (Vec3, f32) {
    let cross = (points[1] - points[0]).cross(points[2] - points[0]);
    (cross.normalize_or(Vec3::Y), cross.length() * 0.5)
}

#[derive(Clone, Copy, Debug)]
struct GeodesicNode {
    distance: f32,
    vertex: u32,
}

impl PartialEq for GeodesicNode {
    fn eq(&self, other: &Self) -> bool {
        self.vertex == other.vertex && self.distance == other.distance
    }
}

impl Eq for GeodesicNode {}

impl PartialOrd for GeodesicNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for GeodesicNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .distance
            .total_cmp(&self.distance)
            .then_with(|| self.vertex.cmp(&other.vertex))
    }
}

fn normalised_weights(mut weights: [f32; 4]) -> [f32; 4] {
    for weight in &mut weights {
        if !weight.is_finite() || *weight < 0.0 {
            *weight = 0.0;
        }
    }
    let sum: f32 = weights.iter().sum();
    if sum <= 1.0e-6 {
        [1.0, 0.0, 0.0, 0.0]
    } else {
        for weight in &mut weights {
            *weight /= sum;
        }
        weights
    }
}

/// Indexed dynamic triangle mesh used by both the editor and runtime.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct DynamicMesh {
    #[serde(default)]
    pub vertices: Vec<SculptVertex>,
    #[serde(default)]
    pub triangles: Vec<[u32; 3]>,
    #[serde(default)]
    pub tri_alive: Vec<bool>,
    #[serde(default)]
    pub vert_alive: Vec<bool>,
    #[serde(skip)]
    pub spatial_grid: TriSpatialGrid,
    #[serde(skip)]
    pub vert_tris: Vec<Vec<u32>>,
    #[serde(skip)]
    pub aabb_min: Vec3,
    #[serde(skip)]
    pub aabb_max: Vec3,
}

impl PartialEq for DynamicMesh {
    fn eq(&self, other: &Self) -> bool {
        self.vertices == other.vertices
            && self.triangles == other.triangles
            && self.tri_alive == other.tri_alive
            && self.vert_alive == other.vert_alive
    }
}

impl Default for DynamicMesh {
    fn default() -> Self {
        Self {
            vertices: Vec::new(),
            triangles: Vec::new(),
            tri_alive: Vec::new(),
            vert_alive: Vec::new(),
            spatial_grid: TriSpatialGrid::default(),
            vert_tris: Vec::new(),
            aabb_min: Vec3::ZERO,
            aabb_max: Vec3::ZERO,
        }
    }
}

impl DynamicMesh {
    pub fn new(vertices: Vec<SculptVertex>, triangles: Vec<[u32; 3]>) -> Self {
        let mut mesh = Self {
            vert_alive: vec![true; vertices.len()],
            tri_alive: vec![true; triangles.len()],
            vertices,
            triangles,
            ..Self::default()
        };
        mesh.rebuild_topology();
        mesh.refresh_all_normals();
        mesh
    }

    pub fn alive_triangle_count(&self) -> usize {
        self.tri_alive.iter().filter(|alive| **alive).count()
    }

    pub fn triangle_normal(&self, triangle_index: usize) -> Vec3 {
        let Some(triangle) = self.triangles.get(triangle_index) else {
            return Vec3::Y;
        };
        let Some([a, b, c]) = triangle_positions(&self.vertices, triangle) else {
            return Vec3::Y;
        };
        (b - a).cross(c - a).normalize_or(Vec3::Y)
    }

    pub fn triangle_area(&self, triangle_index: usize) -> f32 {
        let Some(triangle) = self.triangles.get(triangle_index) else {
            return 0.0;
        };
        let Some([a, b, c]) = triangle_positions(&self.vertices, triangle) else {
            return 0.0;
        };
        (b - a).cross(c - a).length() * 0.5
    }

    pub fn raycast_local_with_tri(&self, ray: Ray) -> Option<(f32, Vec3, Vec3, u32)> {
        if self.triangles.is_empty() || ray.direction.length_squared() <= 1.0e-12 {
            return None;
        }
        let entry = ray_intersects_aabb(ray, self.aabb_min, self.aabb_max)?;
        let mut best: Option<(f32, Vec3, Vec3, u32)> = None;
        let mut cell = self.spatial_grid.cell_coord(ray.at(entry.max(0.0)));
        let step = [
            if ray.direction.x >= 0.0 { 1 } else { -1 },
            if ray.direction.y >= 0.0 { 1 } else { -1 },
            if ray.direction.z >= 0.0 { 1 } else { -1 },
        ];
        let cell_size = self.spatial_grid.cell_size.max(0.01);
        let next_boundary = [
            (cell[0] as f32 + if step[0] > 0 { 1.0 } else { 0.0 }) * cell_size,
            (cell[1] as f32 + if step[1] > 0 { 1.0 } else { 0.0 }) * cell_size,
            (cell[2] as f32 + if step[2] > 0 { 1.0 } else { 0.0 }) * cell_size,
        ];
        let mut t_max = [
            if ray.direction.x.abs() > 1.0e-8 {
                (next_boundary[0] - ray.origin.x) / ray.direction.x
            } else {
                f32::INFINITY
            },
            if ray.direction.y.abs() > 1.0e-8 {
                (next_boundary[1] - ray.origin.y) / ray.direction.y
            } else {
                f32::INFINITY
            },
            if ray.direction.z.abs() > 1.0e-8 {
                (next_boundary[2] - ray.origin.z) / ray.direction.z
            } else {
                f32::INFINITY
            },
        ];
        let t_delta = [
            if ray.direction.x.abs() > 1.0e-8 {
                (cell_size / ray.direction.x).abs()
            } else {
                f32::INFINITY
            },
            if ray.direction.y.abs() > 1.0e-8 {
                (cell_size / ray.direction.y).abs()
            } else {
                f32::INFINITY
            },
            if ray.direction.z.abs() > 1.0e-8 {
                (cell_size / ray.direction.z).abs()
            } else {
                f32::INFINITY
            },
        ];
        for _ in 0..8192 {
            if let Some(list) = self.spatial_grid.cells.get(&cell) {
                for triangle_index in list {
                    if !self
                        .tri_alive
                        .get(*triangle_index as usize)
                        .copied()
                        .unwrap_or(false)
                    {
                        continue;
                    }
                    let Some(triangle) = self.triangles.get(*triangle_index as usize) else {
                        continue;
                    };
                    let Some([a, b, c]) = triangle_positions(&self.vertices, triangle) else {
                        continue;
                    };
                    if let Some(t) = ray_triangle(ray, a, b, c) {
                        if best.is_none_or(|(best_t, _, _, _)| t < best_t) {
                            let point = ray.at(t);
                            let normal = (b - a).cross(c - a).normalize_or(Vec3::Y);
                            best = Some((t, point, normal, *triangle_index));
                        }
                    }
                }
            }
            let axis = if t_max[0] <= t_max[1] && t_max[0] <= t_max[2] {
                0
            } else if t_max[1] <= t_max[2] {
                1
            } else {
                2
            };
            let next_t = t_max[axis];
            if !next_t.is_finite() || next_t < 0.0 {
                break;
            }
            cell[axis] += step[axis];
            t_max[axis] += t_delta[axis];
        }
        if best.is_none() {
            for (index, triangle) in self.triangles.iter().enumerate() {
                if !self.tri_alive.get(index).copied().unwrap_or(false) {
                    continue;
                }
                let Some([a, b, c]) = triangle_positions(&self.vertices, triangle) else {
                    continue;
                };
                if let Some(t) = ray_triangle(ray, a, b, c) {
                    if best.is_none_or(|(best_t, _, _, _)| t < best_t) {
                        let point = ray.at(t);
                        let normal = (b - a).cross(c - a).normalize_or(Vec3::Y);
                        best = Some((t, point, normal, index as u32));
                    }
                }
            }
        }
        best
    }

    pub fn closest_triangle_index_at(&self, point: Vec3, search_radius: f32) -> Option<u32> {
        let mut candidates = Vec::new();
        self.spatial_grid
            .query_sphere(point, search_radius.max(0.01), &mut candidates);
        let mut best: Option<(f32, u32)> = None;
        for triangle_index in candidates {
            if !self
                .tri_alive
                .get(triangle_index as usize)
                .copied()
                .unwrap_or(false)
            {
                continue;
            }
            let Some(triangle) = self.triangles.get(triangle_index as usize) else {
                continue;
            };
            let Some([a, b, c]) = triangle_positions(&self.vertices, triangle) else {
                continue;
            };
            let closest = closest_point_on_triangle(point, a, b, c);
            let distance = closest.distance_squared(point);
            if best.is_none_or(|(best_distance, _)| distance < best_distance) {
                best = Some((distance, triangle_index));
            }
        }
        best.map(|(_, index)| index)
    }

    pub fn collect_geodesic_roi(
        &self,
        start_tri: u32,
        center: Vec3,
        radius: f32,
        max_geodesic_dist: f32,
    ) -> HashSet<u32> {
        let mut roi = HashSet::new();
        let Some(start_triangle) = self.triangles.get(start_tri as usize) else {
            return roi;
        };
        if !self
            .tri_alive
            .get(start_tri as usize)
            .copied()
            .unwrap_or(false)
        {
            return roi;
        }
        let radius_limit = radius.max(0.0) * 1.15;
        let geodesic_limit = max_geodesic_dist.max(0.0);
        let mut best = vec![f32::INFINITY; self.vertices.len()];
        let mut heap = BinaryHeap::new();
        for vertex in start_triangle {
            if let Some(alive) = self.vert_alive.get(*vertex as usize) {
                if *alive && best[*vertex as usize].is_infinite() {
                    best[*vertex as usize] = 0.0;
                    roi.insert(*vertex);
                    heap.push(GeodesicNode {
                        distance: 0.0,
                        vertex: *vertex,
                    });
                }
            }
        }
        while let Some(node) = heap.pop() {
            if node.distance > best[node.vertex as usize] + 1.0e-6 {
                continue;
            }
            if node.distance > geodesic_limit + 1.0e-6 {
                continue;
            }
            let Some(vertex) = self.vertices.get(node.vertex as usize) else {
                continue;
            };
            let position = Vec3::from_array(vertex.position);
            let Some(triangles) = self.vert_tris.get(node.vertex as usize) else {
                continue;
            };
            for triangle_index in triangles {
                if !self
                    .tri_alive
                    .get(*triangle_index as usize)
                    .copied()
                    .unwrap_or(false)
                {
                    continue;
                }
                let Some(triangle) = self.triangles.get(*triangle_index as usize) else {
                    continue;
                };
                for neighbor in triangle {
                    if *neighbor == node.vertex {
                        continue;
                    }
                    if !self
                        .vert_alive
                        .get(*neighbor as usize)
                        .copied()
                        .unwrap_or(false)
                    {
                        continue;
                    }
                    let Some(neighbor_vertex) = self.vertices.get(*neighbor as usize) else {
                        continue;
                    };
                    let neighbor_position = Vec3::from_array(neighbor_vertex.position);
                    if neighbor_position.distance(center) > radius_limit + 1.0e-6 {
                        continue;
                    }
                    let edge = position.distance(neighbor_position);
                    let next_distance = node.distance + edge;
                    if next_distance > geodesic_limit + 1.0e-6 {
                        continue;
                    }
                    if next_distance + 1.0e-6
                        < best
                            .get(*neighbor as usize)
                            .copied()
                            .unwrap_or(f32::INFINITY)
                    {
                        best[*neighbor as usize] = next_distance;
                        roi.insert(*neighbor);
                        heap.push(GeodesicNode {
                            distance: next_distance,
                            vertex: *neighbor,
                        });
                    }
                }
            }
        }
        roi
    }

    pub fn area_weighted_normal_for_roi(&self, roi: &HashSet<u32>) -> Option<Vec3> {
        if roi.is_empty() {
            return None;
        }
        let mut sum = Vec3::ZERO;
        let mut visited = HashSet::new();
        let mut vertices: Vec<u32> = roi.iter().copied().collect();
        vertices.sort_unstable();
        for vertex in vertices {
            let Some(triangles) = self.vert_tris.get(vertex as usize) else {
                continue;
            };
            for triangle_index in triangles {
                if !visited.insert(*triangle_index) {
                    continue;
                }
                if !self
                    .tri_alive
                    .get(*triangle_index as usize)
                    .copied()
                    .unwrap_or(false)
                {
                    continue;
                }
                let Some(triangle) = self.triangles.get(*triangle_index as usize) else {
                    continue;
                };
                if !triangle.iter().all(|index| roi.contains(index)) {
                    continue;
                }
                let Some([a, b, c]) = triangle_positions(&self.vertices, triangle) else {
                    continue;
                };
                sum += (b - a).cross(c - a);
            }
        }
        sum.try_normalize()
    }

    fn topological_exclusion_region(
        &self,
        start_tri: u32,
        max_hops: u32,
        max_geodesic_dist: f32,
    ) -> HashSet<u32> {
        let mut region = HashSet::new();
        let Some(start_triangle) = self.triangles.get(start_tri as usize) else {
            return region;
        };
        if !self
            .tri_alive
            .get(start_tri as usize)
            .copied()
            .unwrap_or(false)
        {
            return region;
        }
        let mut queue = VecDeque::new();
        let mut best_hops = HashMap::new();
        for vertex in start_triangle {
            if self
                .vert_alive
                .get(*vertex as usize)
                .copied()
                .unwrap_or(false)
            {
                region.insert(*vertex);
                best_hops.insert(*vertex, 0u32);
                queue.push_back((*vertex, 0u32, 0.0f32));
            }
        }
        while let Some((vertex, hops, distance)) = queue.pop_front() {
            if hops > max_hops && distance > max_geodesic_dist + 1.0e-6 {
                continue;
            }
            let Some(triangles) = self.vert_tris.get(vertex as usize) else {
                continue;
            };
            for triangle_index in triangles {
                if !self
                    .tri_alive
                    .get(*triangle_index as usize)
                    .copied()
                    .unwrap_or(false)
                {
                    continue;
                }
                let Some(triangle) = self.triangles.get(*triangle_index as usize) else {
                    continue;
                };
                let Some([a, b, c]) = triangle_positions(&self.vertices, triangle) else {
                    continue;
                };
                let positions = [a, b, c];
                let Some(index) = triangle.iter().position(|index| *index == vertex) else {
                    continue;
                };
                let here = positions[index];
                for (offset, neighbor) in triangle.iter().enumerate() {
                    if *neighbor == vertex {
                        continue;
                    }
                    if !self
                        .vert_alive
                        .get(*neighbor as usize)
                        .copied()
                        .unwrap_or(false)
                    {
                        continue;
                    }
                    let next_hops = hops.saturating_add(1);
                    let next_distance = distance + here.distance(positions[offset]);
                    if next_hops > max_hops && next_distance > max_geodesic_dist + 1.0e-6 {
                        continue;
                    }
                    let previous_hops = best_hops.get(neighbor).copied().unwrap_or(u32::MAX);
                    if next_hops < previous_hops {
                        best_hops.insert(*neighbor, next_hops);
                        region.insert(*neighbor);
                        queue.push_back((*neighbor, next_hops, next_distance));
                    }
                }
            }
        }
        region
    }

    fn triangle_is_usable(&self, triangle: &[u32; 3], forbidden: &HashSet<u32>) -> bool {
        triangle.iter().all(|index| {
            self.vert_alive
                .get(*index as usize)
                .copied()
                .unwrap_or(false)
                && !forbidden.contains(index)
                && self
                    .vertices
                    .get(*index as usize)
                    .is_some_and(|vertex| !vertex.is_boundary)
        })
    }

    fn patch_boundary_loop(&self, patch: &HashSet<u32>) -> Option<Vec<u32>> {
        if patch.is_empty() {
            return None;
        }
        let mut directed = HashSet::new();
        for triangle_index in patch {
            if !self
                .tri_alive
                .get(*triangle_index as usize)
                .copied()
                .unwrap_or(false)
            {
                return None;
            }
            let triangle = self.triangles.get(*triangle_index as usize)?;
            for index in 0..3 {
                let edge = (triangle[index], triangle[(index + 1) % 3]);
                if edge.0 == edge.1 || !directed.insert(edge) {
                    return None;
                }
            }
        }
        let mut outgoing: HashMap<u32, u32> = HashMap::new();
        let mut incoming: HashMap<u32, u32> = HashMap::new();
        for &(from, to) in &directed {
            if directed.contains(&(to, from)) {
                continue;
            }
            if outgoing.insert(from, to).is_some() || incoming.insert(to, from).is_some() {
                return None;
            }
        }
        if outgoing.is_empty() || outgoing.len() != incoming.len() {
            return None;
        }
        let start = *outgoing.keys().min()?;
        let mut loop_verts = Vec::with_capacity(outgoing.len());
        let mut current = start;
        loop {
            if loop_verts.contains(&current) {
                return None;
            }
            loop_verts.push(current);
            let next = *outgoing.get(&current)?;
            if next == start {
                break;
            }
            current = next;
            if loop_verts.len() > outgoing.len() {
                return None;
            }
        }
        (loop_verts.len() == outgoing.len() && loop_verts.len() >= 3).then_some(loop_verts)
    }

    fn grow_disk_patch(
        &self,
        seed_tri: u32,
        center: Vec3,
        radius: f32,
        facing_dir: Vec3,
        forbidden_verts: &HashSet<u32>,
    ) -> Option<(HashSet<u32>, Vec<u32>)> {
        if !self
            .tri_alive
            .get(seed_tri as usize)
            .copied()
            .unwrap_or(false)
        {
            return None;
        }
        let seed_triangle = *self.triangles.get(seed_tri as usize)?;
        if !self.triangle_is_usable(&seed_triangle, forbidden_verts) {
            return None;
        }
        if self.triangle_normal(seed_tri as usize).dot(facing_dir) <= 0.15 {
            return None;
        }
        let mut patch = HashSet::new();
        patch.insert(seed_tri);
        self.patch_boundary_loop(&patch)?;
        let max_patch = 2048usize;
        for _ in 0..max_patch {
            if patch.len() >= max_patch {
                break;
            }
            let mut candidates = HashSet::new();
            for triangle_index in &patch {
                let Some(triangle) = self.triangles.get(*triangle_index as usize) else {
                    continue;
                };
                for vertex in triangle {
                    let Some(incident) = self.vert_tris.get(*vertex as usize) else {
                        continue;
                    };
                    for candidate in incident {
                        if !patch.contains(candidate) {
                            candidates.insert(*candidate);
                        }
                    }
                }
            }
            let mut candidates: Vec<(f32, u32)> = candidates
                .into_iter()
                .filter_map(|candidate| {
                    if !self
                        .tri_alive
                        .get(candidate as usize)
                        .copied()
                        .unwrap_or(false)
                    {
                        return None;
                    }
                    let triangle = self.triangles.get(candidate as usize)?;
                    if !self.triangle_is_usable(triangle, forbidden_verts) {
                        return None;
                    }
                    let normal = self.triangle_normal(candidate as usize);
                    if normal.dot(facing_dir) <= 0.15 {
                        return None;
                    }
                    let positions = triangle_positions(&self.vertices, triangle)?;
                    let centroid = (positions[0] + positions[1] + positions[2]) / 3.0;
                    let distance = centroid.distance(center);
                    (distance <= radius + 1.0e-6).then_some((distance, candidate))
                })
                .collect();
            candidates.sort_by(|left, right| {
                left.0
                    .total_cmp(&right.0)
                    .then_with(|| left.1.cmp(&right.1))
            });
            if candidates.is_empty() {
                break;
            }
            let mut added = false;
            for (_, candidate) in candidates {
                if patch.contains(&candidate) {
                    continue;
                }
                patch.insert(candidate);
                if self.patch_boundary_loop(&patch).is_some() {
                    added = true;
                } else {
                    patch.remove(&candidate);
                }
            }
            if !added {
                break;
            }
        }
        let boundary = self.patch_boundary_loop(&patch)?;
        Some((patch, boundary))
    }

    fn stitch_boundary_loops(
        &self,
        loop_a: &[u32],
        loop_b: &[u32],
        patch_a: &HashSet<u32>,
        patch_b: &HashSet<u32>,
    ) -> Option<Vec<[u32; 3]>> {
        let m = loop_a.len();
        let n = loop_b.len();
        if m < 3 || n < 3 {
            return None;
        }
        let mut rev_b = Vec::with_capacity(n);
        rev_b.push(loop_b[0]);
        for index in (1..n).rev() {
            rev_b.push(loop_b[index]);
        }
        let sample_count = 32.min(m.max(n)).max(3);
        let mut best_shift = 0usize;
        let mut best_score = f32::INFINITY;
        for shift in 0..n {
            let mut score = 0.0f32;
            for sample in 0..sample_count {
                let a_index = (sample * m / sample_count) % m;
                let b_index = (shift + sample * n / sample_count) % n;
                let a = self.vertices.get(loop_a[a_index] as usize)?;
                let b = self.vertices.get(rev_b[b_index] as usize)?;
                score += Vec3::from_array(a.position).distance(Vec3::from_array(b.position));
            }
            if score < best_score {
                best_score = score;
                best_shift = shift;
            }
        }
        if best_shift > 0 {
            rev_b.rotate_left(best_shift);
        }

        let position = |index: u32| -> Option<Vec3> {
            self.vertices
                .get(index as usize)
                .map(|vertex| Vec3::from_array(vertex.position))
        };

        let mut existing_edges = HashSet::new();
        for (triangle_index, triangle) in self.triangles.iter().enumerate() {
            if !self.tri_alive.get(triangle_index).copied().unwrap_or(false) {
                continue;
            }
            if patch_a.contains(&(triangle_index as u32))
                || patch_b.contains(&(triangle_index as u32))
            {
                continue;
            }
            for index in 0..3 {
                let from = triangle[index];
                let to = triangle[(index + 1) % 3];
                existing_edges.insert((from.min(to), from.max(to)));
            }
        }

        let mut bridge = Vec::with_capacity(m + n);
        let mut directed_edges = HashSet::new();
        let mut cross_edges: HashMap<(u32, u32), Vec<(u32, u32)>> = HashMap::new();
        let mut i = 0usize;
        let mut j = 0usize;
        while i < m || j < n {
            let advance_i = if i >= m {
                false
            } else if j >= n {
                true
            } else {
                let next_a = position(loop_a[(i + 1) % m])?;
                let current_a = position(loop_a[i % m])?;
                let current_b = position(rev_b[j % n])?;
                let next_b = position(rev_b[(j + 1) % n])?;
                next_a.distance(current_b) <= current_a.distance(next_b)
            };
            let triangle = if advance_i {
                let triangle = [loop_a[i % m], loop_a[(i + 1) % m], rev_b[j % n]];
                i += 1;
                triangle
            } else {
                let triangle = [rev_b[(j + 1) % n], rev_b[j % n], loop_a[i % m]];
                j += 1;
                triangle
            };
            if triangle[0] == triangle[1]
                || triangle[1] == triangle[2]
                || triangle[2] == triangle[0]
            {
                return None;
            }
            let [a, b, c] = triangle;
            let area = (position(b)? - position(a)?)
                .cross(position(c)? - position(a)?)
                .length()
                * 0.5;
            if !area.is_finite() || area <= 1.0e-9 {
                return None;
            }
            for index in 0..3 {
                let from = triangle[index];
                let to = triangle[(index + 1) % 3];
                if !directed_edges.insert((from, to)) {
                    return None;
                }
                let in_a = loop_a.contains(&from) && loop_a.contains(&to);
                let in_b = loop_b.contains(&from) && loop_b.contains(&to);
                if !in_a && !in_b {
                    let key = (from.min(to), from.max(to));
                    if existing_edges.contains(&key) {
                        return None;
                    }
                    cross_edges.entry(key).or_default().push((from, to));
                }
            }
            bridge.push(triangle);
        }
        if bridge.len() != m + n {
            return None;
        }
        for edges in cross_edges.values() {
            if edges.len() != 2 {
                return None;
            }
            if edges[0].0 != edges[1].1 || edges[0].1 != edges[1].0 {
                return None;
            }
        }
        Some(bridge)
    }

    /// Cheap rejection test for automatic welding. A contact can only be
    /// bridged when another opposing triangle lies just beyond the merge
    /// distance ahead of the brush anchor. Probing one point keeps this
    /// affordable enough to run on every live stamp.
    pub fn has_near_surface_ahead(
        &self,
        roi: &HashSet<u32>,
        center: Vec3,
        _radius: f32,
        normal: Vec3,
        max_distance: f32,
    ) -> bool {
        if !normal.is_finite() || max_distance <= 0.0 {
            return false;
        }
        let normal = normal.try_normalize().unwrap_or(Vec3::Y);
        let anchor = roi
            .iter()
            .filter_map(|index| {
                if !self
                    .vert_alive
                    .get(*index as usize)
                    .copied()
                    .unwrap_or(false)
                {
                    return None;
                }
                let vertex = self.vertices.get(*index as usize)?;
                if vertex.is_boundary {
                    return None;
                }
                let position = Vec3::from_array(vertex.position);
                Some((position.distance_squared(center), *index, position))
            })
            .min_by(|left, right| {
                left.0
                    .total_cmp(&right.0)
                    .then_with(|| left.1.cmp(&right.1))
            })
            .map(|(_, _, position)| position)
            .unwrap_or(center);
        let probe = anchor + normal * (max_distance * 1.05);
        let mut candidates = Vec::new();
        self.spatial_grid
            .query_sphere(probe, max_distance * 0.95, &mut candidates);
        candidates.into_iter().any(|index| {
            if !self.tri_alive.get(index as usize).copied().unwrap_or(false) {
                return false;
            }
            let Some(triangle) = self.triangles.get(index as usize) else {
                return false;
            };
            let Some([a, b, c]) = triangle_positions(&self.vertices, triangle) else {
                return false;
            };
            let closest = closest_point_on_triangle(probe, a, b, c);
            if closest.distance(probe) > max_distance * 0.95 {
                return false;
            }
            let candidate_normal = (b - a).cross(c - a).normalize_or(Vec3::Y);
            candidate_normal.dot(normal) < -0.25
        })
    }

    /// Attempt to fuse two topologically distant opposing surfaces into a
    /// watertight bridge. Returns `true` only when the trial surgery passes
    /// `validate_watertight_manifold`.
    pub fn try_weld_colliding_surfaces(
        &mut self,
        roi: &HashSet<u32>,
        seed_tri: u32,
        center: Vec3,
        brush_radius: f32,
        merge_distance: f32,
        detail_size: f32,
    ) -> bool {
        self.try_weld_colliding_surfaces_with_center(
            roi,
            seed_tri,
            center,
            brush_radius,
            merge_distance,
            detail_size,
        )
        .is_some()
    }

    pub fn try_weld_colliding_surfaces_with_center(
        &mut self,
        roi: &HashSet<u32>,
        seed_tri: u32,
        center: Vec3,
        brush_radius: f32,
        merge_distance: f32,
        detail_size: f32,
    ) -> Option<(Vec3, f32)> {
        if roi.is_empty() || !center.is_finite() || !brush_radius.is_finite() {
            return None;
        }
        let seed_tri = if self
            .tri_alive
            .get(seed_tri as usize)
            .copied()
            .unwrap_or(false)
        {
            seed_tri
        } else {
            self.closest_triangle_index_at(center, brush_radius.max(0.1))?
        };
        let merge_dist = merge_distance.max(detail_size * 0.85).clamp(0.01, 8.0);
        let topo_near_a = self.topological_exclusion_region(
            seed_tri,
            6,
            (brush_radius * 1.6).max(merge_dist * 4.0),
        );
        let mut topo_triangles = vec![false; self.triangles.len()];
        for vertex in &topo_near_a {
            if let Some(incident) = self.vert_tris.get(*vertex as usize) {
                for triangle in incident {
                    if let Some(flag) = topo_triangles.get_mut(*triangle as usize) {
                        *flag = true;
                    }
                }
            }
        }

        let mut query = Vec::new();
        let mut best: Option<(f32, u32, u32, Vec3, Vec3, Vec3)> = None;
        for vertex_index in roi {
            if !self
                .vert_alive
                .get(*vertex_index as usize)
                .copied()
                .unwrap_or(false)
            {
                continue;
            }
            let Some(vertex) = self.vertices.get(*vertex_index as usize) else {
                continue;
            };
            if vertex.is_boundary {
                continue;
            }
            let position_a = Vec3::from_array(vertex.position);
            if position_a.distance_squared(center) > (brush_radius * 0.58).powi(2) {
                continue;
            }
            let normal_a = Vec3::from_array(vertex.normal)
                .try_normalize()
                .unwrap_or(Vec3::Y);
            self.spatial_grid
                .query_sphere(position_a, merge_dist * 1.5, &mut query);
            for triangle_b_index in &query {
                if !self
                    .tri_alive
                    .get(*triangle_b_index as usize)
                    .copied()
                    .unwrap_or(false)
                {
                    continue;
                }
                if topo_triangles
                    .get(*triangle_b_index as usize)
                    .copied()
                    .unwrap_or(true)
                {
                    continue;
                }
                let Some(triangle_b) = self.triangles.get(*triangle_b_index as usize) else {
                    continue;
                };
                if triangle_b.contains(vertex_index) {
                    continue;
                }
                let Some([b0, b1, b2]) = triangle_positions(&self.vertices, triangle_b) else {
                    continue;
                };
                let normal_b = (b1 - b0).cross(b2 - b0).normalize_or(Vec3::Y);
                if normal_a.dot(normal_b) >= -0.25 {
                    continue;
                }
                let closest_b = closest_point_on_triangle(position_a, b0, b1, b2);
                let distance = position_a.distance(closest_b);
                let penetration = (position_a - closest_b).dot(normal_b) <= merge_dist * 0.65
                    && distance <= merge_dist * 1.4;
                if distance > merge_dist && !penetration {
                    continue;
                }
                let mut best_a: Option<(f32, u32)> = None;
                if let Some(incident) = self.vert_tris.get(*vertex_index as usize) {
                    for triangle_a_index in incident {
                        if !self
                            .tri_alive
                            .get(*triangle_a_index as usize)
                            .copied()
                            .unwrap_or(false)
                        {
                            continue;
                        }
                        let Some(triangle_a) = self.triangles.get(*triangle_a_index as usize)
                        else {
                            continue;
                        };
                        if !triangle_a.iter().all(|index| {
                            self.vert_alive
                                .get(*index as usize)
                                .copied()
                                .unwrap_or(false)
                                && self
                                    .vertices
                                    .get(*index as usize)
                                    .is_some_and(|vertex| !vertex.is_boundary)
                        }) {
                            continue;
                        }
                        let Some(positions_a) = triangle_positions(&self.vertices, triangle_a)
                        else {
                            continue;
                        };
                        let normal_a_tri = (positions_a[1] - positions_a[0])
                            .cross(positions_a[2] - positions_a[0])
                            .normalize_or(Vec3::Y);
                        if normal_a_tri.dot(normal_a) <= 0.2 {
                            continue;
                        }
                        let centroid_a = (positions_a[0] + positions_a[1] + positions_a[2]) / 3.0;
                        let score = centroid_a.distance(closest_b);
                        if best_a.is_none_or(|(best_score, _)| score < best_score) {
                            best_a = Some((score, *triangle_a_index));
                        }
                    }
                }
                let Some((_, triangle_a_index)) = best_a else {
                    continue;
                };
                if triangle_a_index == *triangle_b_index {
                    continue;
                }
                let contact_mid = (position_a + closest_b) * 0.5;
                let weld_axis = (normal_a - normal_b).normalize_or(Vec3::Y);
                let replace = best.is_none_or(|(best_distance, best_a, best_b, _, _, _)| {
                    match distance.total_cmp(&best_distance) {
                        Ordering::Less => true,
                        Ordering::Equal => (triangle_a_index, *triangle_b_index) < (best_a, best_b),
                        Ordering::Greater => false,
                    }
                });
                if replace {
                    best = Some((
                        distance,
                        triangle_a_index,
                        *triangle_b_index,
                        contact_mid,
                        weld_axis,
                        normal_b,
                    ));
                }
            }
        }
        let (_, seed_a, seed_b, contact_mid, weld_axis, _) = best?;

        let patch_radius = {
            let minimum = detail_size * 1.15;
            let maximum = (brush_radius * 0.78).max(minimum);
            (brush_radius * 0.50).clamp(minimum, maximum)
        };
        let (patch_a, loop_a) = self.grow_disk_patch(
            seed_a,
            contact_mid,
            patch_radius,
            weld_axis,
            &HashSet::new(),
        )?;

        let mut forbidden_for_b = HashSet::new();
        for triangle_index in &patch_a {
            let triangle = self.triangles.get(*triangle_index as usize)?;
            for vertex in triangle {
                forbidden_for_b.insert(*vertex);
                forbidden_for_b.extend(self.vertex_neighbors(*vertex));
            }
        }
        let (patch_b, loop_b) = self.grow_disk_patch(
            seed_b,
            contact_mid,
            patch_radius,
            -weld_axis,
            &forbidden_for_b,
        )?;

        let patch_a_vertices: HashSet<u32> = patch_a
            .iter()
            .filter_map(|triangle_index| self.triangles.get(*triangle_index as usize))
            .flat_map(|triangle| triangle.iter().copied())
            .collect();
        let patch_b_vertices: HashSet<u32> = patch_b
            .iter()
            .filter_map(|triangle_index| self.triangles.get(*triangle_index as usize))
            .flat_map(|triangle| triangle.iter().copied())
            .collect();
        if patch_a_vertices
            .intersection(&patch_b_vertices)
            .next()
            .is_some()
        {
            return None;
        }

        let bridge = self.stitch_boundary_loops(&loop_a, &loop_b, &patch_a, &patch_b)?;

        let mut trial = self.clone();
        for triangle_index in patch_a.iter().chain(patch_b.iter()) {
            trial.remove_triangle(*triangle_index as usize);
        }
        let mut patch_vertices = patch_a_vertices;
        patch_vertices.extend(patch_b_vertices);
        for vertex_index in &patch_vertices {
            if let Some(triangles) = trial.vert_tris.get(*vertex_index as usize) {
                if triangles.is_empty() {
                    if let Some(alive) = trial.vert_alive.get_mut(*vertex_index as usize) {
                        *alive = false;
                    }
                }
            }
        }
        for triangle in &bridge {
            trial.add_triangle(*triangle);
        }
        if trial.validate_watertight_manifold().is_err() {
            return None;
        }

        let mut affected: Vec<u32> = loop_a.iter().chain(loop_b.iter()).copied().collect();
        affected.sort_unstable();
        affected.dedup();
        let old_positions: Vec<[f32; 3]> = affected
            .iter()
            .filter_map(|index| trial.vertices.get(*index as usize))
            .map(|vertex| vertex.position)
            .collect();
        for vertex_index in &loop_a {
            let Some(position) = trial
                .vertices
                .get(*vertex_index as usize)
                .map(|vertex| Vec3::from_array(vertex.position))
            else {
                continue;
            };
            let mut nearest = position;
            let mut nearest_distance = f32::INFINITY;
            for other in &loop_b {
                let Some(other_position) = trial
                    .vertices
                    .get(*other as usize)
                    .map(|vertex| Vec3::from_array(vertex.position))
                else {
                    continue;
                };
                let distance = position.distance_squared(other_position);
                if distance < nearest_distance {
                    nearest_distance = distance;
                    nearest = other_position;
                }
            }
            if nearest_distance.is_finite() && nearest_distance > 1.0e-12 {
                let next = position + (nearest - position) * 0.25;
                if let Some(vertex) = trial.vertices.get_mut(*vertex_index as usize) {
                    vertex.position = next.to_array();
                }
            }
        }
        for vertex_index in &loop_b {
            let Some(position) = trial
                .vertices
                .get(*vertex_index as usize)
                .map(|vertex| Vec3::from_array(vertex.position))
            else {
                continue;
            };
            let mut nearest = position;
            let mut nearest_distance = f32::INFINITY;
            for other in &loop_a {
                let Some(other_position) = trial
                    .vertices
                    .get(*other as usize)
                    .map(|vertex| Vec3::from_array(vertex.position))
                else {
                    continue;
                };
                let distance = position.distance_squared(other_position);
                if distance < nearest_distance {
                    nearest_distance = distance;
                    nearest = other_position;
                }
            }
            if nearest_distance.is_finite() && nearest_distance > 1.0e-12 {
                let next = position + (nearest - position) * 0.25;
                if let Some(vertex) = trial.vertices.get_mut(*vertex_index as usize) {
                    vertex.position = next.to_array();
                }
            }
        }
        let mut smooth_vertices = HashSet::new();
        for vertex_index in loop_a.iter().chain(loop_b.iter()) {
            smooth_vertices.insert(*vertex_index);
            smooth_vertices.extend(trial.vertex_neighbors(*vertex_index));
        }
        for _pass in 0..2 {
            let mut snapshot: Vec<(u32, Vec3)> = smooth_vertices
                .iter()
                .filter_map(|index| {
                    trial.vertices.get(*index as usize).and_then(|vertex| {
                        (!vertex.is_boundary).then_some((*index, Vec3::from_array(vertex.position)))
                    })
                })
                .collect();
            snapshot.sort_unstable_by_key(|(index, _)| *index);
            for (vertex_index, position) in snapshot {
                let Some(centroid) = trial.one_ring_centroid(vertex_index as usize) else {
                    continue;
                };
                let next = position + (centroid - position) * 0.06;
                if next.is_finite() {
                    if let Some(vertex) = trial.vertices.get_mut(vertex_index as usize) {
                        vertex.position = next.to_array();
                    }
                }
            }
        }
        let mut polish_vertices: Vec<u32> = smooth_vertices.iter().copied().collect();
        polish_vertices.sort_unstable();
        trial.refresh_geometry(&polish_vertices);
        if trial.validate_watertight_manifold().is_err() {
            for (index, position) in affected.iter().zip(old_positions.iter()) {
                if let Some(vertex) = trial.vertices.get_mut(*index as usize) {
                    vertex.position = *position;
                }
            }
            trial.refresh_geometry(&affected);
            if trial.validate_watertight_manifold().is_err() {
                return None;
            }
        }
        *self = trial;
        Some((contact_mid, patch_radius))
    }

    pub fn rebuild_topology(&mut self) {
        self.vert_alive.resize(self.vertices.len(), true);
        self.tri_alive.resize(self.triangles.len(), true);
        self.vert_tris = vec![Vec::new(); self.vertices.len()];
        self.spatial_grid.clear();
        for (index, triangle) in self.triangles.iter().enumerate() {
            if !self.tri_alive.get(index).copied().unwrap_or(true) {
                continue;
            }
            let Some(positions) = triangle_positions(&self.vertices, triangle) else {
                continue;
            };
            for vertex in triangle {
                if let Some(list) = self.vert_tris.get_mut(*vertex as usize) {
                    list.push(index as u32);
                }
            }
            self.spatial_grid.insert_triangle(index as u32, positions);
        }
        self.recompute_bounds();
    }

    pub fn recompute_bounds(&mut self) {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for (index, vertex) in self.vertices.iter().enumerate() {
            if !self.vert_alive.get(index).copied().unwrap_or(true) {
                continue;
            }
            let position = Vec3::from_array(vertex.position);
            if position.is_finite() {
                min = min.min(position);
                max = max.max(position);
            }
        }
        if min.is_finite() && max.is_finite() {
            self.aabb_min = min;
            self.aabb_max = max;
        } else {
            self.aabb_min = Vec3::ZERO;
            self.aabb_max = Vec3::ZERO;
        }
    }

    fn refresh_vertex_normal_and_tangent(&mut self, vertex_index: usize) {
        let mut normal = Vec3::ZERO;
        if let Some(triangles) = self.vert_tris.get(vertex_index) {
            for triangle_index in triangles {
                if !self
                    .tri_alive
                    .get(*triangle_index as usize)
                    .copied()
                    .unwrap_or(false)
                {
                    continue;
                }
                let Some(triangle) = self.triangles.get(*triangle_index as usize) else {
                    continue;
                };
                let Some([a, b, c]) = triangle_positions(&self.vertices, triangle) else {
                    continue;
                };
                normal += (b - a).cross(c - a);
            }
        }
        if let Some(vertex) = self.vertices.get_mut(vertex_index) {
            let current = Vec3::from_array(vertex.normal);
            let normal = normal.try_normalize().unwrap_or_else(|| {
                if current.length_squared() > 1.0e-8 {
                    current.normalize_or(Vec3::Y)
                } else {
                    Vec3::Y
                }
            });
            let mut tangent = Vec3::from_array(vertex.tangent);
            tangent -= normal * tangent.dot(normal);
            let tangent = tangent
                .try_normalize()
                .unwrap_or_else(|| orthonormal_tangent(normal));
            let mut tangent = tangent - normal * tangent.dot(normal);
            if tangent.length_squared() <= 1.0e-8 {
                tangent = orthonormal_tangent(normal);
            }
            vertex.normal = normal.to_array();
            vertex.tangent = tangent.normalize_or(Vec3::X).to_array();
            vertex.layer_weights = normalised_weights(vertex.layer_weights);
        }
    }

    pub fn refresh_normals(&mut self, seeds: &[u32]) {
        let mut vertices = HashSet::new();
        for seed in seeds {
            vertices.insert(*seed as usize);
            if let Some(triangles) = self.vert_tris.get(*seed as usize) {
                for triangle_index in triangles {
                    if let Some(triangle) = self.triangles.get(*triangle_index as usize) {
                        for vertex in triangle {
                            vertices.insert(*vertex as usize);
                        }
                    }
                }
            }
        }
        for vertex in vertices {
            self.refresh_vertex_normal_and_tangent(vertex);
        }
    }

    pub fn refresh_all_normals(&mut self) {
        for index in 0..self.vertices.len() {
            self.refresh_vertex_normal_and_tangent(index);
        }
    }

    /// Refresh only the spatial hash cells for triangles incident to `seeds`.
    ///
    /// Sculpting uses this before remeshing so brush queries see the moved
    /// triangles immediately; normals and bounds are refreshed once at the end
    /// of the remesh instead of after every intermediate operation.
    pub fn refresh_grid(&mut self, seeds: &[u32]) {
        let mut triangles = HashSet::new();
        for seed in seeds {
            if let Some(list) = self.vert_tris.get(*seed as usize) {
                triangles.extend(list.iter().copied());
            }
        }
        for triangle_index in triangles {
            let index = triangle_index as usize;
            if !self.tri_alive.get(index).copied().unwrap_or(false) {
                continue;
            }
            let Some(triangle) = self.triangles.get(index) else {
                continue;
            };
            let Some(positions) = triangle_positions(&self.vertices, triangle) else {
                continue;
            };
            self.spatial_grid.remove_triangle(index as u32);
            self.spatial_grid.insert_triangle(index as u32, positions);
        }
    }

    /// Refresh triangle hashes and area-weighted normals after vertex motion.
    pub fn refresh_geometry(&mut self, seeds: &[u32]) {
        let mut triangles = HashSet::new();
        for seed in seeds {
            if let Some(list) = self.vert_tris.get(*seed as usize) {
                triangles.extend(list.iter().copied());
            }
        }
        for triangle_index in &triangles {
            let index = *triangle_index as usize;
            if !self.tri_alive.get(index).copied().unwrap_or(false) {
                continue;
            }
            let Some(triangle) = self.triangles.get(index) else {
                continue;
            };
            let Some(positions) = triangle_positions(&self.vertices, triangle) else {
                continue;
            };
            self.spatial_grid.remove_triangle(index as u32);
            self.spatial_grid.insert_triangle(index as u32, positions);
        }
        let mut vertices = HashSet::new();
        for triangle_index in triangles {
            if let Some(triangle) = self.triangles.get(triangle_index as usize) {
                for vertex in triangle {
                    vertices.insert(*vertex);
                }
            }
        }
        let mut seeds_vec: Vec<u32> = vertices.into_iter().collect();
        seeds_vec.sort_unstable();
        for index in &seeds_vec {
            if let Some(vertex) = self.vertices.get(*index as usize) {
                let position = Vec3::from_array(vertex.position);
                if position.is_finite() {
                    self.aabb_min = self.aabb_min.min(position);
                    self.aabb_max = self.aabb_max.max(position);
                }
            }
        }
        self.refresh_normals(&seeds_vec);
    }

    pub fn add_vertex(&mut self, vertex: SculptVertex) -> u32 {
        let index = self.vertices.len() as u32;
        self.vertices.push(vertex);
        self.vert_alive.push(true);
        self.vert_tris.push(Vec::new());
        index
    }

    pub fn add_triangle(&mut self, triangle: [u32; 3]) -> u32 {
        let index = self.triangles.len() as u32;
        self.triangles.push(triangle);
        self.tri_alive.push(true);
        if let Some(positions) = triangle_positions(&self.vertices, &triangle) {
            self.spatial_grid.insert_triangle(index, positions);
        }
        for vertex in triangle {
            if let Some(list) = self.vert_tris.get_mut(vertex as usize) {
                list.push(index);
            }
        }
        index
    }

    pub fn remove_triangle(&mut self, triangle_index: usize) {
        if !self.tri_alive.get(triangle_index).copied().unwrap_or(false) {
            return;
        }
        if let Some(triangle) = self.triangles.get(triangle_index).copied() {
            for vertex in triangle {
                if let Some(list) = self.vert_tris.get_mut(vertex as usize) {
                    list.retain(|index| *index as usize != triangle_index);
                }
            }
        }
        if let Some(alive) = self.tri_alive.get_mut(triangle_index) {
            *alive = false;
        }
        self.spatial_grid.remove_triangle(triangle_index as u32);
    }

    pub fn replace_triangle(&mut self, triangle_index: usize, triangle: [u32; 3]) {
        if !self.tri_alive.get(triangle_index).copied().unwrap_or(false) {
            return;
        }
        if let Some(old) = self.triangles.get(triangle_index).copied() {
            for vertex in old {
                if let Some(list) = self.vert_tris.get_mut(vertex as usize) {
                    list.retain(|index| *index as usize != triangle_index);
                }
            }
        }
        self.spatial_grid.remove_triangle(triangle_index as u32);
        self.triangles[triangle_index] = triangle;
        if let Some(positions) = triangle_positions(&self.vertices, &triangle) {
            self.spatial_grid
                .insert_triangle(triangle_index as u32, positions);
        }
        for vertex in triangle {
            if let Some(list) = self.vert_tris.get_mut(vertex as usize) {
                list.push(triangle_index as u32);
            }
        }
    }

    pub fn replace_vertex_in_triangle(
        &mut self,
        triangle_index: usize,
        old_vertex: u32,
        new_vertex: u32,
    ) {
        let Some(triangle) = self.triangles.get(triangle_index).copied() else {
            return;
        };
        if !triangle.contains(&old_vertex) {
            return;
        }
        let mut updated = triangle;
        for vertex in &mut updated {
            if *vertex == old_vertex {
                *vertex = new_vertex;
            }
        }
        self.replace_triangle(triangle_index, updated);
    }

    pub fn find_edge_triangles(&self, a: u32, b: u32) -> Vec<usize> {
        let mut result = Vec::new();
        if let Some(list) = self.vert_tris.get(a as usize) {
            for triangle_index in list {
                if let Some(triangle) = self.triangles.get(*triangle_index as usize) {
                    if triangle.contains(&b)
                        && self
                            .tri_alive
                            .get(*triangle_index as usize)
                            .copied()
                            .unwrap_or(false)
                    {
                        result.push(*triangle_index as usize);
                    }
                }
            }
        }
        result
    }

    fn alive_edge_triangle_count(&self, a: u32, b: u32) -> usize {
        let Some(list) = self.vert_tris.get(a as usize) else {
            return 0;
        };
        list.iter()
            .filter(|triangle_index| {
                self.triangles
                    .get(**triangle_index as usize)
                    .is_some_and(|triangle| triangle.contains(&b))
                    && self
                        .tri_alive
                        .get(**triangle_index as usize)
                        .copied()
                        .unwrap_or(false)
            })
            .count()
    }

    pub fn one_ring_centroid(&self, vertex_index: usize) -> Option<Vec3> {
        let mut sum = Vec3::ZERO;
        let mut count = 0.0f32;
        if let Some(triangles) = self.vert_tris.get(vertex_index) {
            for triangle_index in triangles {
                let Some(triangle) = self.triangles.get(*triangle_index as usize) else {
                    continue;
                };
                for vertex in triangle {
                    if *vertex as usize == vertex_index {
                        continue;
                    }
                    if let Some(other) = self.vertices.get(*vertex as usize) {
                        let position = Vec3::from_array(other.position);
                        if position.is_finite() {
                            sum += position;
                            count += 1.0;
                        }
                    }
                }
            }
        }
        (count > 0.0).then_some(sum / count)
    }

    fn vertex_touches_boundary_edge(&self, vertex: u32) -> bool {
        let Some(triangles) = self.vert_tris.get(vertex as usize) else {
            return true;
        };
        let mut edge_counts: Vec<((u32, u32), u32)> = Vec::new();
        for triangle_index in triangles {
            if !self
                .tri_alive
                .get(*triangle_index as usize)
                .copied()
                .unwrap_or(false)
            {
                continue;
            }
            let Some(triangle) = self.triangles.get(*triangle_index as usize) else {
                continue;
            };
            let [i0, i1, i2] = *triangle;
            for (left, right) in [(i0, i1), (i1, i2), (i2, i0)] {
                if left != vertex && right != vertex {
                    continue;
                }
                let key = if left < right {
                    (left, right)
                } else {
                    (right, left)
                };
                if let Some((_, count)) = edge_counts.iter_mut().find(|(edge, _)| *edge == key) {
                    *count += 1;
                } else {
                    edge_counts.push((key, 1));
                }
            }
        }
        edge_counts.iter().any(|(_, count)| *count != 2)
    }

    fn vertex_neighbors(&self, vertex: u32) -> HashSet<u32> {
        let mut neighbors = HashSet::new();
        if let Some(triangles) = self.vert_tris.get(vertex as usize) {
            for triangle_index in triangles {
                if !self
                    .tri_alive
                    .get(*triangle_index as usize)
                    .copied()
                    .unwrap_or(false)
                {
                    continue;
                }
                if let Some(triangle) = self.triangles.get(*triangle_index as usize) {
                    for other in triangle {
                        if *other != vertex {
                            neighbors.insert(*other);
                        }
                    }
                }
            }
        }
        neighbors
    }

    /// Collapse an interior edge only when the strict manifold link condition,
    /// boundary safety, and fold guards all pass. The survivor is moved to the
    /// edge midpoint and already-present triangles are rewired atomically.
    pub fn collapse_edge_strict(&mut self, a: u32, b: u32) -> bool {
        let Some(va) = self.vertices.get(a as usize) else {
            return false;
        };
        let Some(vb) = self.vertices.get(b as usize) else {
            return false;
        };
        let target = (Vec3::from_array(va.position) + Vec3::from_array(vb.position)) * 0.5;
        self.collapse_edge_strict_to(a, b, target)
    }

    fn collapse_edge_strict_to(&mut self, a: u32, b: u32, target: Vec3) -> bool {
        if a == b {
            return false;
        }
        if !target.is_finite() {
            return false;
        }
        let incident = self.find_edge_triangles(a, b);
        if incident.len() != 2 {
            return false;
        }
        let Some(va) = self.vertices.get(a as usize).copied() else {
            return false;
        };
        let Some(vb) = self.vertices.get(b as usize).copied() else {
            return false;
        };
        if va.is_boundary
            || vb.is_boundary
            || !self.vert_alive.get(a as usize).copied().unwrap_or(false)
            || !self.vert_alive.get(b as usize).copied().unwrap_or(false)
            || self.vertex_touches_boundary_edge(a)
            || self.vertex_touches_boundary_edge(b)
        {
            return false;
        }

        let mut first_cycle = None;
        let mut second_cycle = None;
        for triangle_index in incident {
            let Some(triangle) = self.triangles.get(triangle_index).copied() else {
                return false;
            };
            if let Some(cycle) = directed_edge_cycle(triangle, a, b) {
                first_cycle = Some((triangle_index, cycle));
            } else if let Some(cycle) = directed_edge_cycle(triangle, b, a) {
                second_cycle = Some((triangle_index, cycle));
            } else {
                return false;
            }
        }
        let (Some((t1, [_first_a, _first_b, c])), Some((t2, [_second_a, _second_b, d]))) =
            (first_cycle, second_cycle)
        else {
            return false;
        };
        if c == d || c == a || c == b || d == a || d == b {
            return false;
        }

        let neighbors_a = self.vertex_neighbors(a);
        let neighbors_b = self.vertex_neighbors(b);
        let shared: Vec<u32> = neighbors_a.intersection(&neighbors_b).copied().collect();
        if shared.len() != 2 || !shared.contains(&c) || !shared.contains(&d) {
            return false;
        }

        let mut survivors = HashSet::new();
        for vertex in [a, b] {
            if let Some(triangles) = self.vert_tris.get(vertex as usize) {
                survivors.extend(triangles.iter().copied());
            }
        }
        survivors.remove(&(t1 as u32));
        survivors.remove(&(t2 as u32));
        for triangle_index in survivors {
            let Some(triangle) = self.triangles.get(triangle_index as usize).copied() else {
                return false;
            };
            if triangle.contains(&a) && triangle.contains(&b) {
                return false;
            }
            let Some(old_points) = triangle_positions(&self.vertices, &triangle) else {
                return false;
            };
            let (old_normal, old_area) = triangle_normal_and_area(old_points);
            if old_area <= 1.0e-10 {
                return false;
            }
            let mut new_points = old_points;
            for (slot, vertex) in triangle.iter().enumerate() {
                if *vertex == a || *vertex == b {
                    new_points[slot] = target;
                }
            }
            let (new_normal, new_area) = triangle_normal_and_area(new_points);
            if new_area < 1.0e-6 || old_normal.dot(new_normal) < 0.4 {
                return false;
            }
        }

        let mut merged = va;
        merged.position = target.to_array();
        merged.normal = (Vec3::from_array(va.normal) + Vec3::from_array(vb.normal))
            .try_normalize()
            .unwrap_or(Vec3::Y)
            .to_array();
        merged.tangent = orthonormal_tangent(Vec3::from_array(merged.normal)).to_array();
        merged.uv = [(va.uv[0] + vb.uv[0]) * 0.5, (va.uv[1] + vb.uv[1]) * 0.5];
        merged.layer_weights = normalised_weights([
            va.layer_weights[0] + vb.layer_weights[0],
            va.layer_weights[1] + vb.layer_weights[1],
            va.layer_weights[2] + vb.layer_weights[2],
            va.layer_weights[3] + vb.layer_weights[3],
        ]);
        merged.is_boundary = false;
        self.vertices[a as usize] = merged;

        self.remove_triangle(t1);
        self.remove_triangle(t2);
        let moved = self.vert_tris.get(b as usize).cloned().unwrap_or_default();
        for triangle_index in moved {
            let triangle_index = triangle_index as usize;
            if !self.tri_alive.get(triangle_index).copied().unwrap_or(false) {
                continue;
            }
            let Some(triangle) = self.triangles.get(triangle_index).copied() else {
                continue;
            };
            if triangle.contains(&b) {
                self.replace_vertex_in_triangle(triangle_index, b, a);
            }
        }
        self.refresh_grid(&[a]);
        if let Some(triangles) = self.vert_tris.get_mut(b as usize) {
            triangles.clear();
        }
        if let Some(alive) = self.vert_alive.get_mut(b as usize) {
            *alive = false;
        }
        if let Some(vertex) = self.vertices.get_mut(b as usize) {
            vertex.is_boundary = false;
        }
        true
    }

    /// Strict flat-collapse gate. Returns the best valid target position and
    /// its Garland-Heckbert quadric error, or `None` when the one-ring is not
    /// inside the configured normal cone / QEM tolerance.
    fn flat_collapse_candidate(
        &self,
        a: u32,
        b: u32,
        max_flat_edge_len: f32,
        flat_angle_deg: f32,
        qem_tolerance: f32,
    ) -> Option<(f32, Vec3)> {
        self.flat_collapse_candidate_impl(
            a,
            b,
            max_flat_edge_len,
            flat_angle_deg,
            qem_tolerance,
            true,
        )
    }

    fn flat_collapse_sort_score(
        &self,
        a: u32,
        b: u32,
        max_flat_edge_len: f32,
        flat_angle_deg: f32,
        qem_tolerance: f32,
    ) -> Option<f32> {
        self.flat_collapse_candidate_impl(
            a,
            b,
            max_flat_edge_len,
            flat_angle_deg,
            qem_tolerance,
            false,
        )
        .map(|(error, _)| error)
    }

    fn flat_collapse_candidate_impl(
        &self,
        a: u32,
        b: u32,
        max_flat_edge_len: f32,
        flat_angle_deg: f32,
        qem_tolerance: f32,
        validate_shape: bool,
    ) -> Option<(f32, Vec3)> {
        if a == b || max_flat_edge_len <= 0.0 || !qem_tolerance.is_finite() {
            return None;
        }
        let va = self.vertices.get(a as usize)?;
        let vb = self.vertices.get(b as usize)?;
        if va.is_boundary
            || vb.is_boundary
            || !self.vert_alive.get(a as usize).copied().unwrap_or(false)
            || !self.vert_alive.get(b as usize).copied().unwrap_or(false)
        {
            return None;
        }
        let pos_a = Vec3::from_array(va.position);
        let pos_b = Vec3::from_array(vb.position);
        let edge_length = pos_a.distance(pos_b);
        if edge_length > max_flat_edge_len + 1.0e-6 {
            return None;
        }
        if max_channel_diff(va.layer_weights, vb.layer_weights) > 0.20 {
            return None;
        }
        let incident = self.find_edge_triangles(a, b);
        if incident.len() != 2 {
            return None;
        }
        if self.vertex_touches_boundary_edge(a) || self.vertex_touches_boundary_edge(b) {
            return None;
        }

        let removed: HashSet<usize> = if validate_shape {
            incident.iter().copied().collect()
        } else {
            HashSet::new()
        };
        let mut all: Vec<usize> = self
            .vert_tris
            .get(a as usize)
            .into_iter()
            .flatten()
            .chain(self.vert_tris.get(b as usize).into_iter().flatten())
            .map(|index| *index as usize)
            .collect();
        all.sort_unstable();
        all.dedup();
        if all.len() < 4 {
            return None;
        }

        let mut ring: Vec<(usize, [Vec3; 3], Vec3)> = Vec::with_capacity(all.len());
        let mut normal_sum = Vec3::ZERO;
        for triangle_index in &all {
            let triangle = self.triangles.get(*triangle_index).copied()?;
            let points = triangle_positions(&self.vertices, &triangle)?;
            let (normal, area) = triangle_normal_and_area(points);
            if area <= 1.0e-10 || !normal.is_finite() {
                return None;
            }
            normal_sum += normal * area;
            ring.push((*triangle_index, points, normal));
        }
        let average_normal = normal_sum.try_normalize()?;
        let cos_thresh = flat_angle_deg.clamp(0.5, 8.0).to_radians().cos();
        for (_, _, normal) in &ring {
            if normal.dot(average_normal) < cos_thresh {
                return None;
            }
        }

        let midpoint = (pos_a + pos_b) * 0.5;
        let mut best: Option<(f32, Vec3)> = None;
        let candidates: &[Vec3] = if validate_shape {
            &[midpoint, pos_a, pos_b]
        } else {
            &[midpoint]
        };
        for &candidate in candidates {
            if !candidate.is_finite() {
                continue;
            }
            let mut qem = 0.0f32;
            for (_, points, normal) in &ring {
                let plane_distance = (candidate - points[0]).dot(*normal);
                qem += plane_distance * plane_distance;
            }
            if !qem.is_finite() {
                continue;
            }
            let error = qem.max(0.0).sqrt();
            if error > qem_tolerance + 1.0e-6 {
                continue;
            }
            let valid = if validate_shape {
                let mut valid = true;
                for (triangle_index, old_points, old_normal) in &ring {
                    if removed.contains(triangle_index) {
                        continue;
                    }
                    let triangle = self.triangles.get(*triangle_index).copied()?;
                    let mut new_points = *old_points;
                    for (slot, vertex) in triangle.iter().enumerate() {
                        if *vertex == a || *vertex == b {
                            new_points[slot] = candidate;
                        }
                    }
                    let (new_normal, new_area) = triangle_normal_and_area(new_points);
                    if new_area < 1.0e-6 || old_normal.dot(new_normal) <= 0.6 {
                        valid = false;
                        break;
                    }
                    for (left, right) in [(0, 1), (1, 2), (2, 0)] {
                        if triangle[left] != a
                            && triangle[left] != b
                            && triangle[right] != a
                            && triangle[right] != b
                        {
                            continue;
                        }
                        if new_points[left].distance(new_points[right]) > max_flat_edge_len * 1.35 {
                            valid = false;
                            break;
                        }
                    }
                    if !valid {
                        break;
                    }
                }
                valid
            } else {
                true
            };
            if valid && best.is_none_or(|(best_error, _)| error < best_error) {
                best = Some((error, candidate));
            }
        }
        best
    }

    /// Curvature-adaptive coplanar decimation used by Flatten/Smooth/SetHeight
    /// and whole-terrain optimization. Only interior edges with two incident
    /// triangles whose complete one-ring fits the strict 2-degree normal cone
    /// and QEM tolerance are eligible.
    pub fn decimate_flat_roi(
        &mut self,
        center: Vec3,
        radius: f32,
        max_flat_edge_len: f32,
        flat_angle_deg: f32,
        qem_tolerance: f32,
        max_collapses: usize,
    ) -> usize {
        if max_collapses == 0
            || max_flat_edge_len <= 0.0
            || !center.is_finite()
            || !qem_tolerance.is_finite()
        {
            return 0;
        }
        let radius = radius.max(0.1);
        let mut edges: HashMap<(u32, u32), ()> = HashMap::new();
        for triangle_index in self.triangles_in_sphere(center, radius) {
            let Some(triangle) = self.triangles.get(triangle_index as usize) else {
                continue;
            };
            for (left, right) in [
                (triangle[0], triangle[1]),
                (triangle[1], triangle[2]),
                (triangle[2], triangle[0]),
            ] {
                if left == right {
                    continue;
                }
                let key = if left < right {
                    (left, right)
                } else {
                    (right, left)
                };
                edges.insert(key, ());
            }
        }
        let mut candidates: Vec<(f32, f32, u32, u32)> = edges
            .into_keys()
            .filter_map(|(a, b)| {
                let va = self.vertices.get(a as usize)?;
                let vb = self.vertices.get(b as usize)?;
                if va.is_boundary || vb.is_boundary {
                    return None;
                }
                let length = Vec3::from_array(va.position).distance(Vec3::from_array(vb.position));
                if length > max_flat_edge_len + 1.0e-6 {
                    return None;
                }
                if self.alive_edge_triangle_count(a, b) != 2 {
                    return None;
                }
                let error = self.flat_collapse_sort_score(
                    a,
                    b,
                    max_flat_edge_len,
                    flat_angle_deg,
                    qem_tolerance,
                )?;
                Some((error, length, a, b))
            })
            .collect();
        candidates.sort_by(|left, right| {
            left.0
                .total_cmp(&right.0)
                .then_with(|| left.1.total_cmp(&right.1))
                .then_with(|| left.2.cmp(&right.2))
                .then_with(|| left.3.cmp(&right.3))
        });
        let mut collapsed = 0usize;
        for (_, _, a, b) in candidates {
            if collapsed >= max_collapses {
                break;
            }
            let Some((error, best_position)) = self.flat_collapse_candidate(
                a,
                b,
                max_flat_edge_len,
                flat_angle_deg,
                qem_tolerance,
            ) else {
                continue;
            };
            if error > qem_tolerance + 1.0e-6 {
                continue;
            }
            if self.collapse_edge_strict_to(a, b, best_position) {
                collapsed += 1;
            }
        }
        if collapsed > 0 {
            let seeds = self.vertices_in_sphere(center, radius * 1.25);
            if !seeds.is_empty() {
                self.refresh_geometry(&seeds);
            }
        }
        collapsed
    }

    pub fn vertices_in_sphere(&self, center: Vec3, radius: f32) -> Vec<u32> {
        let mut triangles = Vec::new();
        self.spatial_grid
            .query_sphere(center, radius, &mut triangles);
        let mut vertices = Vec::new();
        for triangle_index in triangles {
            if !self
                .tri_alive
                .get(triangle_index as usize)
                .copied()
                .unwrap_or(false)
            {
                continue;
            }
            if let Some(triangle) = self.triangles.get(triangle_index as usize) {
                vertices.extend_from_slice(triangle);
            }
        }
        vertices.sort_unstable();
        vertices.dedup();
        vertices.retain(|index| {
            self.vert_alive
                .get(*index as usize)
                .copied()
                .unwrap_or(false)
                && self.vertices.get(*index as usize).is_some_and(|vertex| {
                    Vec3::from_array(vertex.position).distance(center) <= radius
                })
        });
        vertices
    }

    pub fn triangles_in_sphere(&self, center: Vec3, radius: f32) -> Vec<u32> {
        let mut triangles = Vec::new();
        self.spatial_grid
            .query_sphere(center, radius, &mut triangles);
        triangles.retain(|triangle_index| {
            self.tri_alive
                .get(*triangle_index as usize)
                .copied()
                .unwrap_or(false)
                && triangle_positions(
                    &self.vertices,
                    self.triangles
                        .get(*triangle_index as usize)
                        .unwrap_or(&[0, 0, 0]),
                )
                .is_some_and(|positions| {
                    positions
                        .iter()
                        .any(|point| point.distance(center) <= radius)
                })
        });
        triangles
    }

    /// Strict watertight-manifold diagnostic used by tests and editor hot
    /// reload checks.
    ///
    /// Every alive triangle must be non-degenerate, reference alive vertices
    /// with finite positions/normals, and every directed half-edge must appear
    /// exactly once. Interior half-edges need an exact opposite twin; open
    /// half-edges are only legal when both endpoints are marked boundary.
    pub fn validate_watertight_manifold(&self) -> Result<(), String> {
        if self.tri_alive.len() != self.triangles.len() {
            return Err(format!(
                "triangle alive mask has {} entries for {} triangles",
                self.tri_alive.len(),
                self.triangles.len()
            ));
        }
        if self.vert_alive.len() != self.vertices.len() {
            return Err(format!(
                "vertex alive mask has {} entries for {} vertices",
                self.vert_alive.len(),
                self.vertices.len()
            ));
        }
        if self.vert_tris.len() != self.vertices.len() {
            return Err(format!(
                "adjacency has {} entries for {} vertices",
                self.vert_tris.len(),
                self.vertices.len()
            ));
        }

        let mut directed: HashMap<(u32, u32), usize> = HashMap::new();
        for (triangle_index, triangle) in self.triangles.iter().enumerate() {
            if !self.tri_alive.get(triangle_index).copied().unwrap_or(false) {
                continue;
            }
            let [i0, i1, i2] = *triangle;
            if i0 == i1 || i1 == i2 || i2 == i0 {
                return Err(format!(
                    "DEGENERATE TRIANGLE {triangle_index} has repeated vertices {i0}, {i1}, {i2}"
                ));
            }
            for vertex_index in triangle {
                let Some(vertex) = self.vertices.get(*vertex_index as usize) else {
                    return Err(format!(
                        "triangle {triangle_index} references missing vertex {vertex_index}"
                    ));
                };
                if !self
                    .vert_alive
                    .get(*vertex_index as usize)
                    .copied()
                    .unwrap_or(false)
                {
                    return Err(format!(
                        "triangle {triangle_index} references dead vertex {vertex_index}"
                    ));
                }
                if !vertex.position.iter().all(|value| value.is_finite()) {
                    return Err(format!(
                        "triangle {triangle_index} vertex {vertex_index} has a non-finite position"
                    ));
                }
                if !vertex.normal.iter().all(|value| value.is_finite()) {
                    return Err(format!(
                        "triangle {triangle_index} vertex {vertex_index} has a non-finite normal"
                    ));
                }
            }
            for edge in [(i0, i1), (i1, i2), (i2, i0)] {
                *directed.entry(edge).or_insert(0) += 1;
            }
        }

        for (&(u, v), &count) in &directed {
            if count > 1 {
                return Err(format!(
                    "INVERTED WINDING DETECTED at directed edge {u} -> {v}: it appears {count} times"
                ));
            }
            if !directed.contains_key(&(v, u)) {
                let boundary_u = self
                    .vertices
                    .get(u as usize)
                    .is_some_and(|vertex| vertex.is_boundary);
                let boundary_v = self
                    .vertices
                    .get(v as usize)
                    .is_some_and(|vertex| vertex.is_boundary);
                if !(boundary_u && boundary_v) {
                    return Err(format!(
                        "TEAR / HOLE / T-JUNCTION DETECTED at edge {u} -> {v}: missing opposite half-edge"
                    ));
                }
            }
        }

        for (triangle_index, triangle) in self.triangles.iter().enumerate() {
            if !self.tri_alive.get(triangle_index).copied().unwrap_or(false) {
                continue;
            }
            for vertex_index in triangle {
                let Some(triangles) = self.vert_tris.get(*vertex_index as usize) else {
                    return Err(format!(
                        "adjacency missing vertex {vertex_index} for triangle {triangle_index}"
                    ));
                };
                let occurrences = triangles
                    .iter()
                    .filter(|index| **index as usize == triangle_index)
                    .count();
                if occurrences != 1 {
                    return Err(format!(
                        "ADJACENCY MISMATCH: triangle {triangle_index} appears {occurrences} times in vert_tris[{vertex_index}]"
                    ));
                }
            }
        }

        for (vertex_index, triangles) in self.vert_tris.iter().enumerate() {
            let mut seen = HashSet::new();
            for triangle_index in triangles {
                if !seen.insert(*triangle_index) {
                    return Err(format!(
                        "DUPLICATE ADJACENCY: triangle {triangle_index} appears twice in vert_tris[{vertex_index}]"
                    ));
                }
                let Some(triangle) = self.triangles.get(*triangle_index as usize) else {
                    return Err(format!(
                        "adjacency references missing triangle {triangle_index} from vertex {vertex_index}"
                    ));
                };
                if !self
                    .tri_alive
                    .get(*triangle_index as usize)
                    .copied()
                    .unwrap_or(false)
                {
                    return Err(format!(
                        "DEAD TRIANGLE {triangle_index} is still present in vert_tris[{vertex_index}]"
                    ));
                }
                if !triangle.contains(&(vertex_index as u32)) {
                    return Err(format!(
                        "adjacency mismatch: triangle {triangle_index} does not contain vertex {vertex_index}"
                    ));
                }
                if !self.vert_alive.get(vertex_index).copied().unwrap_or(false) {
                    return Err(format!(
                        "DEAD VERTEX {vertex_index} still owns triangle {triangle_index}"
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn compact(&mut self) {
        let mut remap = vec![u32::MAX; self.vertices.len()];
        let mut vertices = Vec::new();
        for (index, vertex) in self.vertices.iter().enumerate() {
            if self.vert_alive.get(index).copied().unwrap_or(true) {
                remap[index] = vertices.len() as u32;
                vertices.push(*vertex);
            }
        }
        let mut triangles = Vec::new();
        for (index, triangle) in self.triangles.iter().enumerate() {
            if !self.tri_alive.get(index).copied().unwrap_or(true) {
                continue;
            }
            let a = remap.get(triangle[0] as usize).copied().unwrap_or(u32::MAX);
            let b = remap.get(triangle[1] as usize).copied().unwrap_or(u32::MAX);
            let c = remap.get(triangle[2] as usize).copied().unwrap_or(u32::MAX);
            if a == u32::MAX || b == u32::MAX || c == u32::MAX || a == b || b == c || c == a {
                continue;
            }
            triangles.push([a, b, c]);
        }
        self.vertices = vertices;
        self.triangles = triangles;
        self.tri_alive = vec![true; self.triangles.len()];
        self.vert_alive = vec![true; self.vertices.len()];
        self.rebuild_topology();
        self.refresh_all_normals();
    }
}

impl TerrainComponent {
    fn closest_triangle(&self, point: Vec3) -> Option<(Vec3, Vec3, f32)> {
        let mut candidates = Vec::new();
        self.mesh.spatial_grid.query_sphere(
            point,
            self.mesh.spatial_grid.cell_size * 2.0,
            &mut candidates,
        );
        if candidates.is_empty() {
            for (index, _triangle) in self.mesh.triangles.iter().enumerate() {
                if self.mesh.tri_alive.get(index).copied().unwrap_or(false) {
                    candidates.push(index as u32);
                }
            }
        }
        let mut best: Option<(Vec3, Vec3, f32)> = None;
        for triangle_index in candidates {
            let Some(triangle) = self.mesh.triangles.get(triangle_index as usize) else {
                continue;
            };
            let Some([a, b, c]) = triangle_positions(&self.mesh.vertices, triangle) else {
                continue;
            };
            let closest = closest_point_on_triangle(point, a, b, c);
            let distance = point.distance(closest);
            if best.is_none_or(|(_, _, best_distance)| distance < best_distance) {
                let normal = (b - a).cross(c - a).normalize_or(Vec3::Y);
                best = Some((closest, normal, distance));
            }
        }
        best
    }

    pub fn collide_sphere(&self, center: Vec3, radius: f32) -> Option<(Vec3, f32)> {
        if radius <= 0.0 || !center.is_finite() {
            return None;
        }
        let mut candidates = Vec::new();
        self.mesh
            .spatial_grid
            .query_sphere(center, radius, &mut candidates);
        let mut best: Option<(Vec3, f32)> = None;
        for triangle_index in candidates {
            if !self
                .mesh
                .tri_alive
                .get(triangle_index as usize)
                .copied()
                .unwrap_or(false)
            {
                continue;
            }
            let Some(triangle) = self.mesh.triangles.get(triangle_index as usize) else {
                continue;
            };
            let Some([a, b, c]) = triangle_positions(&self.mesh.vertices, triangle) else {
                continue;
            };
            let closest = closest_point_on_triangle(center, a, b, c);
            let distance = center.distance(closest);
            if distance > radius {
                continue;
            }
            let normal = (b - a).cross(c - a).normalize_or(Vec3::Y);
            let penetration = radius - distance;
            if best.is_none_or(|(_, best_penetration)| penetration > best_penetration) {
                best = Some((normal, penetration));
            }
        }
        best
    }
}

fn build_flat_mesh(
    size_x: f32,
    size_z: f32,
    subdivisions_x: u32,
    subdivisions_z: u32,
) -> DynamicMesh {
    let columns = subdivisions_x.max(1);
    let rows = subdivisions_z.max(1);
    let mut vertices = Vec::with_capacity(((columns + 1) * (rows + 1)) as usize);
    for row in 0..=rows {
        let z = -size_z * 0.5 + size_z * row as f32 / rows as f32;
        for column in 0..=columns {
            let x = -size_x * 0.5 + size_x * column as f32 / columns as f32;
            vertices.push(SculptVertex {
                position: [x, 0.0, z],
                normal: [0.0, 1.0, 0.0],
                tangent: [1.0, 0.0, 0.0],
                uv: [column as f32 / columns as f32, row as f32 / rows as f32],
                layer_weights: [1.0, 0.0, 0.0, 0.0],
                is_boundary: column == 0 || column == columns || row == 0 || row == rows,
            });
        }
    }
    let stride = columns + 1;
    let mut triangles = Vec::with_capacity((columns * rows * 2) as usize);
    for row in 0..rows {
        for column in 0..columns {
            let a = row * stride + column;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            // CCW when viewed from +Y.
            triangles.push([a, c, b]);
            triangles.push([b, c, d]);
        }
    }
    DynamicMesh::new(vertices, triangles)
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct TerrainComponent {
    #[serde(default)]
    pub mesh: DynamicMesh,
    #[serde(default = "default_terrain_size")]
    pub size_x: f32,
    #[serde(default = "default_terrain_size")]
    pub size_z: f32,
    #[serde(default = "default_terrain_subdivisions")]
    pub subdivisions_x: u32,
    #[serde(default = "default_terrain_subdivisions")]
    pub subdivisions_z: u32,
    #[serde(default = "default_layers")]
    pub layers: Vec<TerrainLayer>,
    #[serde(default)]
    pub selected_layer: usize,
    #[serde(default = "default_tool")]
    pub tool: SculptTool,
    #[serde(default = "default_brush_radius")]
    pub brush_radius: f32,
    #[serde(default = "default_brush_strength")]
    pub brush_strength: f32,
    #[serde(default = "default_brush_hardness")]
    pub brush_hardness: f32,
    #[serde(default = "default_build_smoothing")]
    pub build_smoothing: f32,
    #[serde(default = "default_target_height")]
    pub target_height: f32,
    #[serde(default = "default_stamp_height")]
    pub stamp_height: f32,
    #[serde(default)]
    pub stamp_subtract: bool,
    #[serde(default = "default_foliage_density")]
    pub foliage_density: f32,
    #[serde(default = "default_true")]
    pub dynamic_remesh: bool,
    #[serde(default = "default_true")]
    pub auto_decimate_flat: bool,
    #[serde(default = "default_detail_size")]
    pub detail_size: f32,
    #[serde(default = "default_flat_decimate_angle_deg")]
    pub flat_decimate_angle_deg: f32,
    #[serde(default = "default_max_flat_edge_multiplier")]
    pub max_flat_edge_multiplier: f32,
    #[serde(default = "default_crease_detail_multiplier")]
    pub crease_detail_multiplier: f32,
    #[serde(default = "default_true")]
    pub smooth_subdivide_corners: bool,
    #[serde(default = "default_true")]
    pub auto_merge_collisions: bool,
    #[serde(default = "default_merge_distance")]
    pub merge_distance: f32,
    #[serde(default = "default_base_edge_length")]
    pub base_edge_length: f32,
    #[serde(default)]
    pub relative_detail: bool,
    #[serde(default = "default_max_triangles")]
    pub max_triangles: usize,
    #[serde(default)]
    pub show_wireframe: bool,
    #[serde(default = "default_brushes")]
    pub brushes: Vec<TerrainBrush>,
    #[serde(default)]
    pub active_brush: usize,
    #[serde(default)]
    pub brush_lock_axis: Option<TerrainBrushAxis>,
    #[serde(default)]
    pub mesh_prototypes: Vec<TerrainMeshEntry>,
    #[serde(default)]
    pub scattered_meshes: Vec<TerrainScatteredMeshInstance>,
    #[serde(default)]
    pub active_prototype: usize,
    #[serde(skip)]
    pub flatten_plane: Option<(Vec3, Vec3)>,
    #[serde(skip)]
    pub brush_basis: Option<(Vec3, Vec3)>,
    #[serde(skip)]
    pub stroke_active: bool,
    #[serde(skip)]
    pub stroke_pos: Vec3,
    #[serde(skip)]
    pub stroke_normal: Vec3,
    #[serde(skip)]
    pub stroke_plane_origin: Vec3,
    #[serde(skip)]
    pub stroke_last_ray_dir: Vec3,
    #[serde(skip)]
    pub stroke_accum_time: f32,
    #[serde(skip)]
    pub stroke_smoothed_normal: Vec3,
    #[serde(skip)]
    pub stamp_axis: Option<(Vec3, Vec3)>,
    #[serde(skip)]
    pub move_vertices: Vec<(u32, f32)>,
    #[serde(skip)]
    pub move_plane: Option<(Vec3, Vec3)>,
    #[serde(skip)]
    pub move_last_hit: Option<Vec3>,
    #[serde(skip)]
    pub revision: u64,
}

impl Default for TerrainComponent {
    fn default() -> Self {
        Self::new_flat(
            DEFAULT_TERRAIN_SIZE,
            DEFAULT_TERRAIN_SIZE,
            DEFAULT_TERRAIN_SUBDIVISIONS,
            DEFAULT_TERRAIN_SUBDIVISIONS,
        )
    }
}

impl TerrainComponent {
    pub fn new_flat(size_x: f32, size_z: f32, subdivisions_x: u32, subdivisions_z: u32) -> Self {
        let size_x = if size_x.is_finite() {
            size_x.clamp(1.0, 4096.0)
        } else {
            DEFAULT_TERRAIN_SIZE
        };
        let size_z = if size_z.is_finite() {
            size_z.clamp(1.0, 4096.0)
        } else {
            DEFAULT_TERRAIN_SIZE
        };
        let subdivisions_x = subdivisions_x.clamp(1, 512);
        let subdivisions_z = subdivisions_z.clamp(1, 512);
        let base_edge_length =
            ((size_x / subdivisions_x as f32) + (size_z / subdivisions_z as f32)) * 0.5;
        let brushes = default_brushes();
        let active_brush = brushes
            .iter()
            .position(|brush| brush.kind == TerrainBrushKind::Clay)
            .unwrap_or(0);
        Self {
            mesh: build_flat_mesh(size_x, size_z, subdivisions_x, subdivisions_z),
            size_x,
            size_z,
            subdivisions_x,
            subdivisions_z,
            layers: default_layers(),
            selected_layer: 0,
            tool: default_tool(),
            brush_radius: default_brush_radius(),
            brush_strength: default_brush_strength(),
            brush_hardness: default_brush_hardness(),
            build_smoothing: default_build_smoothing(),
            target_height: default_target_height(),
            stamp_height: default_stamp_height(),
            stamp_subtract: false,
            foliage_density: default_foliage_density(),
            dynamic_remesh: true,
            auto_decimate_flat: true,
            detail_size: default_detail_size(),
            flat_decimate_angle_deg: default_flat_decimate_angle_deg(),
            max_flat_edge_multiplier: default_max_flat_edge_multiplier(),
            crease_detail_multiplier: default_crease_detail_multiplier(),
            smooth_subdivide_corners: true,
            auto_merge_collisions: true,
            merge_distance: default_merge_distance(),
            base_edge_length: base_edge_length.clamp(0.05, 32.0),
            relative_detail: false,
            max_triangles: default_max_triangles(),
            show_wireframe: false,
            brushes,
            active_brush,
            brush_lock_axis: None,
            mesh_prototypes: Vec::new(),
            scattered_meshes: Vec::new(),
            active_prototype: 0,
            flatten_plane: None,
            brush_basis: None,
            stroke_active: false,
            stroke_pos: Vec3::ZERO,
            stroke_normal: Vec3::Y,
            stroke_plane_origin: Vec3::ZERO,
            stroke_last_ray_dir: Vec3::ZERO,
            stroke_accum_time: 0.0,
            stroke_smoothed_normal: Vec3::Y,
            stamp_axis: None,
            move_vertices: Vec::new(),
            move_plane: None,
            move_last_hit: None,
            revision: 1,
        }
    }

    pub fn reset_flat(&mut self) {
        self.mesh = build_flat_mesh(
            self.size_x,
            self.size_z,
            self.subdivisions_x,
            self.subdivisions_z,
        );
        self.base_edge_length = (((self.size_x / self.subdivisions_x as f32)
            + (self.size_z / self.subdivisions_z as f32))
            * 0.5)
            .clamp(0.05, 32.0);
        self.scattered_meshes.clear();
        self.flatten_plane = None;
        self.brush_basis = None;
        self.stroke_active = false;
        self.stroke_pos = Vec3::ZERO;
        self.stroke_normal = Vec3::Y;
        self.stroke_plane_origin = Vec3::ZERO;
        self.stroke_last_ray_dir = Vec3::ZERO;
        self.stroke_accum_time = 0.0;
        self.stroke_smoothed_normal = Vec3::Y;
        self.stamp_axis = None;
        self.move_vertices.clear();
        self.move_plane = None;
        self.move_last_hit = None;
        self.revision = self.revision.wrapping_add(1).max(1);
    }

    pub fn ensure_valid(&mut self) {
        self.size_x = self.size_x.clamp(1.0, 4096.0);
        self.size_z = self.size_z.clamp(1.0, 4096.0);
        self.subdivisions_x = self.subdivisions_x.clamp(1, 512);
        self.subdivisions_z = self.subdivisions_z.clamp(1, 512);
        self.brush_radius = self.brush_radius.clamp(0.3, 25.0);
        self.brush_strength = self.brush_strength.clamp(0.05, 3.0);
        self.brush_hardness = if self.brush_hardness.is_finite() {
            self.brush_hardness.clamp(0.0, 0.90)
        } else {
            default_brush_hardness()
        };
        self.build_smoothing = self.build_smoothing.clamp(0.0, 0.9);
        self.target_height = self.target_height.clamp(-1000.0, 1000.0);
        self.stamp_height = self.stamp_height.clamp(0.1, 30.0);
        self.foliage_density = self.foliage_density.clamp(0.0, 1.0);
        self.detail_size = self.detail_size.clamp(0.15, 2.0);
        self.flat_decimate_angle_deg = if self.flat_decimate_angle_deg.is_finite() {
            self.flat_decimate_angle_deg.clamp(0.5, 8.0)
        } else {
            default_flat_decimate_angle_deg()
        };
        self.max_flat_edge_multiplier = if self.max_flat_edge_multiplier.is_finite() {
            self.max_flat_edge_multiplier.clamp(1.0, 3.5)
        } else {
            default_max_flat_edge_multiplier()
        };
        self.crease_detail_multiplier = if self.crease_detail_multiplier.is_finite() {
            self.crease_detail_multiplier.clamp(0.25, 1.0)
        } else {
            default_crease_detail_multiplier()
        };
        self.merge_distance = if self.merge_distance.is_finite() {
            self.merge_distance.clamp(0.15, 2.5)
        } else {
            default_merge_distance()
        };
        let computed_base_edge_length = (((self.size_x / self.subdivisions_x as f32)
            + (self.size_z / self.subdivisions_z as f32))
            * 0.5)
            .clamp(0.05, 32.0);
        self.base_edge_length = if self.base_edge_length.is_finite() && self.base_edge_length > 0.05
        {
            self.base_edge_length.clamp(0.05, 32.0)
        } else {
            computed_base_edge_length
        };
        self.max_triangles = self.max_triangles.clamp(1024, MAX_TERRAIN_TRIANGLES * 4);
        if self.brushes.is_empty() {
            self.brushes = default_brushes();
        }
        if !self
            .brushes
            .iter()
            .any(|brush| brush.builtin && brush.kind == TerrainBrushKind::Clay)
        {
            self.brushes
                .push(TerrainBrush::preset(TerrainBrushKind::Clay));
        }
        for brush in &mut self.brushes {
            let expected = brush.mask_width as usize * brush.mask_height as usize;
            if expected == 0 || brush.mask_data.len() != expected {
                brush.mask_data.clear();
                brush.mask_width = 0;
                brush.mask_height = 0;
            }
            if brush.kind == TerrainBrushKind::Texture && brush.mask_data.is_empty() {
                brush.kind = TerrainBrushKind::SoftCircle;
            }
        }
        self.active_brush = self.active_brush.min(self.brushes.len().saturating_sub(1));
        if self.layers.is_empty() {
            self.layers = default_layers();
        }
        self.layers.truncate(4);
        for layer in &mut self.layers {
            layer.normalize();
        }
        self.selected_layer = self.selected_layer.min(self.layers.len().saturating_sub(1));
        if self.mesh.vertices.is_empty() || self.mesh.triangles.is_empty() {
            self.mesh = build_flat_mesh(
                self.size_x,
                self.size_z,
                self.subdivisions_x,
                self.subdivisions_z,
            );
        } else {
            for vertex in &mut self.mesh.vertices {
                for value in &mut vertex.position {
                    if !value.is_finite() {
                        *value = 0.0;
                    }
                }
                for value in &mut vertex.normal {
                    if !value.is_finite() {
                        *value = 0.0;
                    }
                }
                for value in &mut vertex.tangent {
                    if !value.is_finite() {
                        *value = 0.0;
                    }
                }
                for value in &mut vertex.uv {
                    if !value.is_finite() {
                        *value = 0.0;
                    }
                }
                vertex.layer_weights = normalised_weights(vertex.layer_weights);
            }
            self.mesh.rebuild_topology();
            self.mesh.refresh_all_normals();
        }
        self.scattered_meshes.retain(|instance| {
            instance.mesh_entry_index < self.mesh_prototypes.len()
                && instance.local_pos.iter().all(|value| value.is_finite())
        });
        self.active_prototype = self
            .active_prototype
            .min(self.mesh_prototypes.len().saturating_sub(1));
        self.revision = self.revision.max(1);
    }

    pub fn effective_target_edge_len(&self) -> f32 {
        let detail = self.detail_size.clamp(0.15, 2.0);
        if self.relative_detail {
            (self.brush_radius * 0.16).clamp(detail * 0.5, detail * 2.0)
        } else {
            detail
        }
    }

    fn flat_decimation_max_edge_len(&self) -> f32 {
        (self.base_edge_length * self.max_flat_edge_multiplier).max(0.05)
    }

    fn flat_qem_tolerance(&self) -> f32 {
        (self.base_edge_length * 0.006).max(1.0e-6)
    }

    fn edge_crease_angle_deg(&self, a: u32, b: u32) -> Option<f32> {
        if a == b {
            return None;
        }
        let incident = self.mesh.find_edge_triangles(a, b);
        if incident.len() != 2 {
            return None;
        }
        let va = self.mesh.vertices.get(a as usize)?;
        let vb = self.mesh.vertices.get(b as usize)?;
        let n1 = self.mesh.triangle_normal(incident[0]);
        let n2 = self.mesh.triangle_normal(incident[1]);
        let na = Vec3::from_array(va.normal)
            .try_normalize()
            .unwrap_or(Vec3::Y);
        let nb = Vec3::from_array(vb.normal)
            .try_normalize()
            .unwrap_or(Vec3::Y);
        let min_dot = n1.dot(n2).min(na.dot(nb)).clamp(-1.0, 1.0);
        Some(min_dot.acos().to_degrees())
    }

    /// Curvature-adaptive split threshold for an interior edge.
    ///
    /// Flat edges relax toward the maximum flat edge length, while sharp
    /// creases shrink toward `crease_detail_multiplier * detail_size`.
    fn curvature_target_edge_len(&self, a: u32, b: u32) -> Option<f32> {
        let angle_deg = self.edge_crease_angle_deg(a, b)?;
        if angle_deg <= self.flat_decimate_angle_deg {
            return Some(self.base_edge_length * self.max_flat_edge_multiplier);
        }
        let curv_t = ((angle_deg - self.flat_decimate_angle_deg) / 28.0).clamp(0.0, 1.0);
        let target_len = self.effective_target_edge_len();
        let local_target = target_len * (1.0 - (1.0 - self.crease_detail_multiplier) * curv_t);
        Some(local_target.max(0.12) * 1.35)
    }

    /// Blend the linear split point toward a Phong-tessellated surface point.
    ///
    /// The curved point is only accepted when all four child triangles keep a
    /// positive area and preserve the parent winding/normal.
    fn compute_curved_split_midpoint(&self, a: u32, b: u32) -> Option<Vec3> {
        if a == b {
            return None;
        }
        let incident = self.mesh.find_edge_triangles(a, b);
        if incident.len() != 2 {
            return None;
        }
        let va = self.mesh.vertices.get(a as usize)?;
        let vb = self.mesh.vertices.get(b as usize)?;
        let pa = Vec3::from_array(va.position);
        let pb = Vec3::from_array(vb.position);
        let na = Vec3::from_array(va.normal).try_normalize()?;
        let nb = Vec3::from_array(vb.normal).try_normalize()?;
        let m_lin = (pa + pb) * 0.5;
        let proj_a = m_lin - na * (m_lin - pa).dot(na);
        let proj_b = m_lin - nb * (m_lin - pb).dot(nb);
        let m_phong = (proj_a + proj_b) * 0.5;
        let m_curved = m_lin.lerp(m_phong, 0.35);
        if !m_curved.is_finite() {
            return None;
        }

        let placeholder = self.mesh.vertices.len() as u32;
        for triangle_index in incident {
            let triangle = self.mesh.triangles.get(triangle_index).copied()?;
            let old_normal = self.mesh.triangle_normal(triangle_index);
            let (first, second) = split_triangle_edge(triangle, a, b, placeholder)?;
            for child in [first, second] {
                let mut points = [Vec3::ZERO; 3];
                for (slot, vertex) in child.iter().enumerate() {
                    points[slot] = if *vertex == placeholder {
                        m_curved
                    } else {
                        Vec3::from_array(self.mesh.vertices.get(*vertex as usize)?.position)
                    };
                }
                let (normal, area) = triangle_normal_and_area(points);
                if area <= 1.0e-6 || normal.dot(old_normal) <= 0.3 {
                    return None;
                }
            }
        }
        Some(m_curved)
    }

    fn decimate_flat_at(&mut self, center: Vec3, radius: f32, max_collapses: usize) -> usize {
        if !self.auto_decimate_flat {
            return 0;
        }
        let max_flat = self.flat_decimation_max_edge_len();
        self.mesh.decimate_flat_roi(
            center,
            radius,
            max_flat,
            self.flat_decimate_angle_deg,
            self.flat_qem_tolerance(),
            max_collapses,
        )
    }

    pub fn selected_layer_weights(&self) -> [f32; 4] {
        let mut weights = [0.0f32; 4];
        weights[self.selected_layer.min(3)] = 1.0;
        weights
    }

    pub fn begin_stroke(&mut self, hit_pos: Vec3, hit_normal: Vec3, ray_dir: Vec3) {
        self.begin_stroke_with_invert(hit_pos, hit_normal, ray_dir, false);
    }

    pub fn begin_stroke_with_invert(
        &mut self,
        hit_pos: Vec3,
        hit_normal: Vec3,
        ray_dir: Vec3,
        invert: bool,
    ) {
        if !hit_pos.is_finite() {
            return;
        }
        self.stroke_active = true;
        self.stroke_pos = hit_pos;
        self.stroke_plane_origin = hit_pos;
        self.stroke_last_ray_dir = ray_dir.try_normalize().unwrap_or(Vec3::ZERO);
        self.stroke_accum_time = 0.0;
        let normal = hit_normal.try_normalize().unwrap_or(Vec3::Y);
        self.stroke_normal = normal;
        let start_tri = self
            .mesh
            .closest_triangle_index_at(hit_pos, self.brush_radius.max(0.1));
        let geodesic_tool = matches!(
            self.tool,
            SculptTool::SculptN
                | SculptTool::SculptV
                | SculptTool::Inflate
                | SculptTool::Move
                | SculptTool::Pinch
        );
        let roi = if geodesic_tool {
            start_tri
                .map(|triangle| {
                    self.mesh.collect_geodesic_roi(
                        triangle,
                        hit_pos,
                        self.brush_radius,
                        self.brush_radius * 1.9,
                    )
                })
                .unwrap_or_default()
        } else {
            HashSet::new()
        };
        self.stroke_smoothed_normal = if geodesic_tool {
            self.mesh
                .area_weighted_normal_for_roi(&roi)
                .unwrap_or(normal)
        } else {
            self.area_weighted_normal_at(hit_pos, self.brush_radius * 0.65)
                .unwrap_or(normal)
        };
        self.flatten_plane = if self.tool == SculptTool::Flatten {
            Some((hit_pos, self.stroke_smoothed_normal))
        } else {
            None
        };
        self.brush_basis = self.make_brush_basis(self.stroke_smoothed_normal);
        self.move_vertices.clear();
        self.move_plane = None;
        self.move_last_hit = None;
        if self.tool == SculptTool::Move {
            self.begin_move(hit_pos, ray_dir);
        } else if matches!(
            self.tool,
            SculptTool::SculptN
                | SculptTool::SculptV
                | SculptTool::Inflate
                | SculptTool::Smooth
                | SculptTool::Pinch
                | SculptTool::RaiseLower
                | SculptTool::SetHeight
        ) {
            self.apply_stamp_step(hit_pos, normal, ray_dir, 1.0 / 60.0, invert, start_tri);
        } else if self.tool == SculptTool::PaintLayer {
            self.apply_paint_layer(hit_pos, normal, 0.05, invert);
        } else if matches!(self.tool, SculptTool::PaintMesh | SculptTool::EraseMesh) {
            self.apply_foliage(hit_pos, self.tool == SculptTool::EraseMesh);
        }
    }

    pub fn end_stroke(&mut self) {
        let final_decimate_center = self.stroke_pos;
        let final_decimate_radius = (self.brush_radius * 1.15).max(0.1);
        let final_decimate = self.auto_decimate_flat
            && matches!(
                self.tool,
                SculptTool::Flatten | SculptTool::Smooth | SculptTool::SetHeight
            )
            && final_decimate_center.is_finite();
        if final_decimate {
            self.decimate_flat_at(final_decimate_center, final_decimate_radius, 96);
        }
        self.stroke_active = false;
        self.stroke_pos = Vec3::ZERO;
        self.stroke_normal = Vec3::Y;
        self.stroke_plane_origin = Vec3::ZERO;
        self.stroke_last_ray_dir = Vec3::ZERO;
        self.stroke_accum_time = 0.0;
        self.stroke_smoothed_normal = Vec3::Y;
        self.stamp_axis = None;
        self.flatten_plane = None;
        self.brush_basis = None;
        self.move_vertices.clear();
        self.move_plane = None;
        self.move_last_hit = None;
        self.mesh.compact();
        self.revision = self.revision.wrapping_add(1);
    }

    pub fn apply_brush(&mut self, local_ray: Ray, dt: f32, shift_held: bool) {
        if !self.stroke_active {
            return;
        }
        if self.tool == SculptTool::Move {
            self.apply_move(local_ray);
            return;
        }
        let Some((_, hit_pos, hit_normal, hit_tri)) = self.raycast_local_with_tri(local_ray) else {
            return;
        };
        self.stroke_accum_time += dt.clamp(0.0, 0.25);
        let geodesic_tool = matches!(
            self.tool,
            SculptTool::SculptN
                | SculptTool::SculptV
                | SculptTool::Inflate
                | SculptTool::Move
                | SculptTool::Pinch
        );
        let roi = if geodesic_tool {
            self.mesh.collect_geodesic_roi(
                hit_tri,
                hit_pos,
                self.brush_radius,
                self.brush_radius * 1.9,
            )
        } else {
            HashSet::new()
        };
        let base_normal = if geodesic_tool {
            self.mesh
                .area_weighted_normal_for_roi(&roi)
                .unwrap_or(hit_normal)
        } else {
            self.area_weighted_normal_at(hit_pos, self.brush_radius * 0.65)
                .unwrap_or(hit_normal)
        };
        self.stroke_smoothed_normal = self
            .stroke_smoothed_normal
            .lerp(base_normal, 0.35)
            .try_normalize()
            .unwrap_or(base_normal);
        match self.tool {
            SculptTool::PaintLayer => {
                self.apply_paint_layer(hit_pos, hit_normal, dt, shift_held);
            }
            SculptTool::PaintMesh | SculptTool::EraseMesh => {
                self.apply_foliage(hit_pos, self.tool == SculptTool::EraseMesh);
            }
            SculptTool::Stamp => {}
            _ => {
                self.apply_stamp_step(
                    hit_pos,
                    self.stroke_smoothed_normal,
                    local_ray.direction,
                    dt,
                    shift_held,
                    Some(hit_tri),
                );
            }
        }
        self.stroke_pos = hit_pos;
        self.stroke_normal = self.stroke_smoothed_normal;
    }

    pub fn sculpt_stroke_ray(&mut self, local_ray: Ray, dt: f32, invert: bool) {
        self.apply_brush(local_ray, dt, invert);
    }

    pub fn sculpt_stroke_at(
        &mut self,
        hit_pos: Vec3,
        hit_normal: Vec3,
        ray_dir: Vec3,
        dt: f32,
        invert: bool,
    ) {
        self.sculpt_at(hit_pos, Vec3::ZERO, dt, invert);
        if self.tool != SculptTool::Move {
            self.stroke_normal = hit_normal;
        }
        let _ = ray_dir;
    }

    pub fn sculpt_at(&mut self, hit_pos: Vec3, stroke_delta: Vec3, dt: f32, invert: bool) {
        if !hit_pos.is_finite() {
            return;
        }
        if self.tool == SculptTool::Move {
            if self.stroke_active {
                self.apply_move_delta(stroke_delta);
                self.stroke_pos = hit_pos;
                self.maybe_auto_weld_after_move(hit_pos);
            }
            return;
        }
        let radius = self.brush_radius.clamp(0.05, 25.0);
        let start_tri = self.mesh.closest_triangle_index_at(hit_pos, radius);
        let geodesic_tool = matches!(
            self.tool,
            SculptTool::SculptN | SculptTool::SculptV | SculptTool::Inflate | SculptTool::Pinch
        );
        let roi = if geodesic_tool {
            start_tri
                .map(|triangle| {
                    self.mesh
                        .collect_geodesic_roi(triangle, hit_pos, radius, radius * 1.9)
                })
                .unwrap_or_default()
        } else {
            HashSet::new()
        };
        let normal = if geodesic_tool {
            self.mesh
                .area_weighted_normal_for_roi(&roi)
                .or_else(|| self.surface_normal(hit_pos).try_normalize())
                .unwrap_or(Vec3::Y)
        } else {
            self.area_weighted_normal_at(hit_pos, self.brush_radius * 0.65)
                .unwrap_or_else(|| self.surface_normal(hit_pos))
        };
        match self.tool {
            SculptTool::PaintLayer => {
                self.apply_paint_layer(hit_pos, normal, dt, invert);
            }
            SculptTool::PaintMesh | SculptTool::EraseMesh => {
                self.apply_foliage(hit_pos, self.tool == SculptTool::EraseMesh);
            }
            SculptTool::Stamp => {
                self.stamp_terrain(hit_pos, invert);
            }
            _ => {
                self.apply_stamp_step(hit_pos, normal, Vec3::NEG_Z, dt, invert, start_tri);
            }
        }
        self.stroke_pos = hit_pos;
        self.stroke_normal = normal;
    }

    pub fn stamp_terrain(&mut self, hit_pos: Vec3, invert: bool) -> bool {
        if !hit_pos.is_finite() {
            return false;
        }
        let normal = self.surface_normal(hit_pos);
        let radius = self.brush_radius.max(0.05);
        let stamp_height = self.stamp_height.abs().clamp(0.1, 30.0);
        let sign = if self.stamp_subtract ^ invert {
            -1.0
        } else {
            1.0
        };
        let vertices = self.mesh.vertices_in_sphere(hit_pos, radius);
        let mut affected = Vec::new();
        for vertex_index in vertices {
            let position = Vec3::from_array(self.mesh.vertices[vertex_index as usize].position);
            if self.mesh.vertices[vertex_index as usize].is_boundary {
                continue;
            }
            let offset = position - hit_pos;
            let distance = offset.length();
            if distance > radius {
                continue;
            }
            let q = (distance / radius).clamp(0.0, 1.0);
            let falloff = (1.0 - q * q).powi(3);
            let mask = self.brush_mask_at(position, hit_pos, normal, radius, true);
            let weight = falloff * mask;
            if weight <= 1.0e-6 {
                continue;
            }
            let delta = Vec3::Y * (sign * stamp_height * weight * self.brush_strength);
            if delta.is_finite() {
                self.mesh.vertices[vertex_index as usize].position = (position + delta).to_array();
                affected.push(vertex_index);
            }
        }
        if affected.is_empty() {
            return false;
        }
        self.mesh.refresh_geometry(&affected);
        if self.dynamic_remesh {
            self.remesh_roi(hit_pos, radius * 1.15);
        }
        self.revision = self.revision.wrapping_add(1);
        true
    }

    pub fn add_sphere(&mut self, center: Vec3, radius: f32, strength: f32) -> bool {
        self.apply_sphere_stamp(center, radius, strength, false)
    }

    pub fn carve_sphere(&mut self, center: Vec3, radius: f32, strength: f32) -> bool {
        self.apply_sphere_stamp(center, radius, strength, true)
    }

    fn apply_sphere_stamp(
        &mut self,
        center: Vec3,
        radius: f32,
        strength: f32,
        carve: bool,
    ) -> bool {
        if !center.is_finite() || !radius.is_finite() {
            return false;
        }
        let radius = radius.clamp(0.05, 500.0);
        let strength = strength.clamp(0.0, 1.0);
        if strength <= 0.0 {
            return false;
        }
        let normal = self
            .area_weighted_normal_at(center, radius * 0.75)
            .or_else(|| self.closest_triangle(center).map(|(_, normal, _)| normal))
            .unwrap_or(Vec3::Y);
        let vertices = self.mesh.vertices_in_sphere(center, radius);
        let mut affected = Vec::new();
        let sign = if carve { -1.0 } else { 1.0 };
        for vertex_index in vertices {
            let vertex = self.mesh.vertices[vertex_index as usize];
            if vertex.is_boundary {
                continue;
            }
            let position = Vec3::from_array(vertex.position);
            let distance = position.distance(center);
            if distance > radius {
                continue;
            }
            let q = (distance / radius).clamp(0.0, 1.0);
            let falloff = (1.0 - q * q).powi(3);
            if falloff <= 1.0e-6 {
                continue;
            }
            let vertex_normal = Vec3::from_array(vertex.normal);
            let direction = (normal * 0.75 + vertex_normal * 0.25)
                .try_normalize()
                .unwrap_or(normal);
            let delta = direction * (sign * radius * 0.5 * strength * falloff);
            if delta.is_finite() {
                self.mesh.vertices[vertex_index as usize].position = (position + delta).to_array();
                affected.push(vertex_index);
            }
        }
        if affected.is_empty() {
            return false;
        }
        self.mesh.refresh_geometry(&affected);
        if self.dynamic_remesh {
            self.remesh_roi(center, radius * 1.15);
        }
        self.revision = self.revision.wrapping_add(1);
        true
    }

    pub fn relax_surface_at(&mut self, center: Vec3, radius: f32, strength: f32) -> bool {
        self.relax_surface_path(std::slice::from_ref(&center), radius, strength)
    }

    pub fn relax_surface_path(&mut self, centers: &[Vec3], radius: f32, strength: f32) -> bool {
        if centers.is_empty() || strength <= 0.0 {
            return false;
        }
        let radius = radius.clamp(0.2, 50.0);
        let strength = strength.clamp(0.0, 0.95);
        let mut changed = false;
        let mut affected = Vec::new();
        for center in centers {
            for vertex_index in self.mesh.vertices_in_sphere(*center, radius) {
                let vertex = self.mesh.vertices[vertex_index as usize];
                if vertex.is_boundary {
                    continue;
                }
                let position = Vec3::from_array(vertex.position);
                let distance = position.distance(*center);
                if distance >= radius {
                    continue;
                }
                let Some(centroid) = self.mesh.one_ring_centroid(vertex_index as usize) else {
                    continue;
                };
                let normal = Vec3::from_array(self.mesh.vertices[vertex_index as usize].normal)
                    .try_normalize()
                    .unwrap_or(Vec3::Y);
                let centroid_offset = centroid - position;
                if centroid_offset.dot(normal) < -0.01 {
                    continue;
                }
                let mut delta = centroid_offset;
                delta -= normal * delta.dot(normal);
                let weight = smooth_brush(1.0 - distance / radius) * strength;
                let delta = delta * weight;
                if delta.length_squared() > 1.0e-10 {
                    self.mesh.vertices[vertex_index as usize].position =
                        (position + delta).to_array();
                    affected.push(vertex_index);
                    changed = true;
                }
            }
        }
        if changed {
            affected.sort_unstable();
            affected.dedup();
            self.mesh.refresh_geometry(&affected);
            self.revision = self.revision.wrapping_add(1);
        }
        changed
    }

    fn make_brush_basis(&self, normal: Vec3) -> Option<(Vec3, Vec3)> {
        let axis = self
            .brush_lock_axis
            .map(TerrainBrushAxis::vector)
            .unwrap_or(normal);
        let tangent = orthonormal_tangent(axis);
        let bitangent = axis.cross(tangent).try_normalize()?;
        Some((tangent, bitangent))
    }

    fn brush_mask_at(
        &self,
        position: Vec3,
        center: Vec3,
        normal: Vec3,
        radius: f32,
        vertical: bool,
    ) -> f32 {
        let brush = self.brushes.get(self.active_brush);
        if brush.is_none() {
            return 1.0;
        }
        let brush = brush.expect("brush");
        let footprint = brush.footprint_extent().max(1.0);
        let offset = position - center;
        let (u, v) = if vertical {
            (
                offset.x / (radius * footprint),
                offset.z / (radius * footprint),
            )
        } else {
            let (tangent, bitangent) = self
                .brush_basis
                .unwrap_or_else(|| self.make_brush_basis(normal).unwrap_or((Vec3::X, Vec3::Z)));
            (
                offset.dot(tangent) / (radius * footprint),
                offset.dot(bitangent) / (radius * footprint),
            )
        };
        brush.sample_mask(u, v).clamp(0.0, 1.0)
    }

    pub fn area_weighted_normal_at(&self, center: Vec3, radius: f32) -> Option<Vec3> {
        let triangles = self.mesh.triangles_in_sphere(center, radius.max(0.05));
        let mut sum = Vec3::ZERO;
        for triangle_index in triangles {
            let Some([a, b, c]) = triangle_positions(
                &self.mesh.vertices,
                self.mesh
                    .triangles
                    .get(triangle_index as usize)
                    .unwrap_or(&[0, 0, 0]),
            ) else {
                continue;
            };
            let normal = (b - a).cross(c - a);
            if normal.is_finite() {
                sum += normal;
            }
        }
        sum.try_normalize()
    }

    fn apply_stamp_step(
        &mut self,
        hit_pos: Vec3,
        hit_normal: Vec3,
        ray_dir: Vec3,
        dt: f32,
        invert: bool,
        start_tri: Option<u32>,
    ) -> bool {
        if !hit_pos.is_finite() || dt <= 0.0 {
            return false;
        }
        let radius = self.brush_radius.clamp(0.05, 25.0);
        let strength = self.brush_strength.clamp(0.05, 3.0);
        let tool = self.tool;
        if tool == SculptTool::Smooth {
            return self.apply_smooth_stamp(hit_pos, hit_normal, radius, strength, dt);
        }
        let geodesic_tool = matches!(
            tool,
            SculptTool::SculptN
                | SculptTool::SculptV
                | SculptTool::Inflate
                | SculptTool::Move
                | SculptTool::Pinch
        );
        let seed_tri = start_tri
            .filter(|triangle| {
                self.mesh
                    .tri_alive
                    .get(*triangle as usize)
                    .copied()
                    .unwrap_or(false)
            })
            .or_else(|| self.mesh.closest_triangle_index_at(hit_pos, radius));
        let roi = if geodesic_tool {
            seed_tri
                .map(|triangle| {
                    self.mesh
                        .collect_geodesic_roi(triangle, hit_pos, radius, radius * 1.9)
                })
                .unwrap_or_default()
        } else {
            HashSet::new()
        };
        let sign = if invert { -1.0 } else { 1.0 };
        let step_dist = (strength * radius * 0.65 * dt).min(radius * 0.14);
        let view_dir = (-ray_dir).try_normalize().unwrap_or(Vec3::NEG_Z);
        let area_normal = if geodesic_tool {
            self.mesh
                .area_weighted_normal_for_roi(&roi)
                .unwrap_or_else(|| hit_normal.try_normalize().unwrap_or(Vec3::Y))
        } else {
            self.area_weighted_normal_at(hit_pos, radius * 0.65)
                .unwrap_or_else(|| hit_normal.try_normalize().unwrap_or(Vec3::Y))
        };
        let normal = if tool == SculptTool::SculptN {
            if self.stroke_active {
                self.stroke_smoothed_normal
                    .try_normalize()
                    .unwrap_or(area_normal)
            } else if let Some((axis, axis_center)) = self.stamp_axis {
                if axis_center.distance(hit_pos) <= radius * 0.25 {
                    axis.try_normalize().unwrap_or(area_normal)
                } else {
                    self.stamp_axis = Some((area_normal, hit_pos));
                    area_normal
                }
            } else {
                self.stamp_axis = Some((area_normal, hit_pos));
                area_normal
            }
        } else {
            area_normal
        };
        let flatten = self.flatten_plane;
        let extrusion_axis = match tool {
            SculptTool::SculptN => Some(normal),
            SculptTool::SculptV => Some(view_dir),
            SculptTool::RaiseLower => Some(Vec3::Y),
            _ => None,
        };
        let query_radius = if extrusion_axis.is_some() {
            radius * 1.5
        } else {
            radius
        };
        let vertices = if geodesic_tool {
            let mut vertices: Vec<u32> = roi
                .iter()
                .copied()
                .filter(|index| {
                    self.mesh
                        .vert_alive
                        .get(*index as usize)
                        .copied()
                        .unwrap_or(false)
                })
                .collect();
            vertices.sort_unstable();
            vertices
        } else {
            self.mesh.vertices_in_sphere(hit_pos, query_radius)
        };
        let mut affected = Vec::new();
        let mut moved = false;
        let facing_axis = extrusion_axis.unwrap_or(normal);
        for vertex_index in vertices {
            let vertex = self.mesh.vertices[vertex_index as usize];
            if vertex.is_boundary {
                continue;
            }
            let position = Vec3::from_array(vertex.position);
            let side_normal = Vec3::from_array(vertex.normal)
                .try_normalize()
                .unwrap_or(Vec3::Y);
            if geodesic_tool && side_normal.dot(facing_axis) < -0.25 {
                continue;
            }
            let mask = self.brush_mask_at(position, hit_pos, normal, radius, tool.is_vertical());
            let weight = if let Some(axis) = extrusion_axis {
                let offset = position - hit_pos;
                let axial = offset.dot(axis);
                let radial = (offset - axis * axial).length();
                if radial >= radius || axial.abs() >= radius * 1.05 {
                    continue;
                }
                let w_rad = compute_plateau_falloff(radial / radius, self.brush_hardness);
                let w_ax = compute_plateau_falloff(axial.abs() / (radius * 1.05), 0.55);
                w_rad * w_ax * mask
            } else {
                let distance = position.distance(hit_pos);
                if distance > radius {
                    continue;
                }
                let q = (distance / radius).clamp(0.0, 1.0);
                let falloff = (1.0 - q * q).powi(3);
                falloff * mask
            };
            if weight <= 1.0e-6 {
                continue;
            }
            let vertex_normal = Vec3::from_array(vertex.normal)
                .try_normalize()
                .unwrap_or(Vec3::Y);
            let delta = match tool {
                SculptTool::SculptN => normal * (sign * step_dist * weight),
                SculptTool::SculptV => view_dir * (sign * step_dist * weight),
                SculptTool::Inflate => vertex_normal * (sign * step_dist * weight),
                SculptTool::RaiseLower => Vec3::Y * (sign * step_dist * weight),
                SculptTool::Smooth => {
                    let Some(centroid) = self.mesh.one_ring_centroid(vertex_index as usize) else {
                        continue;
                    };
                    let mut delta = centroid - position;
                    delta -= vertex_normal * delta.dot(vertex_normal);
                    delta * (weight * strength * dt * 6.0).clamp(0.0, 0.65)
                }
                SculptTool::Flatten => {
                    let Some((origin, plane_normal)) = flatten else {
                        continue;
                    };
                    let plane_normal = plane_normal.try_normalize().unwrap_or(area_normal);
                    let target = (origin - position).dot(plane_normal);
                    plane_normal * (target * weight * strength * dt * 5.0).clamp(-radius, radius)
                }
                SculptTool::Pinch => {
                    let mut delta = hit_pos - position;
                    delta -= normal * delta.dot(normal);
                    delta * (weight * strength * dt * 2.5).clamp(0.0, 0.5)
                }
                SculptTool::SetHeight => {
                    let target_y = self.target_height;
                    let amount =
                        (target_y - position.y) * (weight * strength * dt * 4.0).clamp(0.0, 1.0);
                    Vec3::Y * amount
                }
                SculptTool::Stamp => {
                    Vec3::Y * (sign * self.stamp_height.abs().clamp(0.1, 30.0) * weight * strength)
                }
                SculptTool::Move
                | SculptTool::PaintLayer
                | SculptTool::PaintMesh
                | SculptTool::EraseMesh => continue,
            };
            if delta.is_finite() && delta.length_squared() > 1.0e-12 {
                self.mesh.vertices[vertex_index as usize].position = (position + delta).to_array();
                affected.push(vertex_index);
                moved = true;
            }
        }
        if !moved {
            return false;
        }
        if self.dynamic_remesh {
            self.mesh.refresh_grid(&affected);
            self.remesh_roi(hit_pos, radius * 1.15);
        } else {
            self.mesh.refresh_geometry(&affected);
        }
        if matches!(
            tool,
            SculptTool::Flatten | SculptTool::Smooth | SculptTool::SetHeight
        ) {
            self.decimate_flat_at(hit_pos, radius * 1.15, 96);
        }
        if self.auto_merge_collisions
            && matches!(
                tool,
                SculptTool::SculptN | SculptTool::SculptV | SculptTool::Inflate
            )
        {
            let stamp_normal =
                matches!(tool, SculptTool::SculptN | SculptTool::Inflate).then_some(normal);
            self.maybe_auto_weld_after_stamp(&roi, seed_tri, hit_pos, radius, stamp_normal);
        }
        self.revision = self.revision.wrapping_add(1);
        true
    }

    fn smooth_move_is_safe(&self, vertex_index: u32, target: Vec3) -> bool {
        if !target.is_finite() {
            return false;
        }
        let Some(triangles) = self.mesh.vert_tris.get(vertex_index as usize) else {
            return false;
        };
        let mut edges = HashSet::new();
        for triangle_index in triangles {
            if !self
                .mesh
                .tri_alive
                .get(*triangle_index as usize)
                .copied()
                .unwrap_or(false)
            {
                continue;
            }
            let Some(triangle) = self.mesh.triangles.get(*triangle_index as usize).copied() else {
                return false;
            };
            for (left, right) in [
                (triangle[0], triangle[1]),
                (triangle[1], triangle[2]),
                (triangle[2], triangle[0]),
            ] {
                if left == vertex_index || right == vertex_index {
                    edges.insert((left.min(right), left.max(right)));
                }
            }
            let Some(old_points) = triangle_positions(&self.mesh.vertices, &triangle) else {
                return false;
            };
            let (old_normal, old_area) = triangle_normal_and_area(old_points);
            if old_area <= 1.0e-10 {
                return false;
            }
            let mut new_points = old_points;
            for (slot, vertex) in triangle.iter().enumerate() {
                if *vertex == vertex_index {
                    new_points[slot] = target;
                }
            }
            let (new_normal, new_area) = triangle_normal_and_area(new_points);
            if new_area <= 1.0e-7 || old_normal.dot(new_normal) <= 0.35 {
                return false;
            }
        }
        for (left, right) in edges {
            let incident = self.mesh.find_edge_triangles(left, right);
            if incident.len() != 2 {
                continue;
            }
            let mut old_normals = [Vec3::Y; 2];
            let mut new_normals = [Vec3::Y; 2];
            for (slot, triangle_index) in incident.iter().enumerate() {
                let Some(triangle) = self.mesh.triangles.get(*triangle_index).copied() else {
                    return false;
                };
                let Some(old_points) = triangle_positions(&self.mesh.vertices, &triangle) else {
                    return false;
                };
                let mut new_points = old_points;
                for (point_slot, vertex) in triangle.iter().enumerate() {
                    if *vertex == vertex_index {
                        new_points[point_slot] = target;
                    }
                }
                old_normals[slot] = triangle_normal_and_area(old_points).0;
                new_normals[slot] = triangle_normal_and_area(new_points).0;
            }
            let old_dot = old_normals[0].dot(old_normals[1]);
            let new_dot = new_normals[0].dot(new_normals[1]);
            if new_dot + 0.05 < old_dot || new_dot < -0.2 {
                return false;
            }
        }
        true
    }

    /// `Smooth` pipeline: curvature corner splits, Taubin volume-preserving
    /// relaxation, sliver flips, then strict 2-degree QEM flat decimation.
    fn apply_smooth_stamp(
        &mut self,
        hit_pos: Vec3,
        hit_normal: Vec3,
        radius: f32,
        strength: f32,
        dt: f32,
    ) -> bool {
        if !hit_pos.is_finite() || dt <= 0.0 {
            return false;
        }
        let mut changed = false;
        if self.dynamic_remesh && self.smooth_subdivide_corners {
            changed |= self.split_curvature_edges_in_roi(hit_pos, radius, 48) > 0;
        }

        let normal = hit_normal.try_normalize().unwrap_or_else(|| {
            self.area_weighted_normal_at(hit_pos, radius * 0.65)
                .unwrap_or(Vec3::Y)
        });
        let vertices = self.mesh.vertices_in_sphere(hit_pos, radius);
        let mut targets: Vec<(u32, f32)> = Vec::new();
        for vertex_index in vertices {
            let vertex = self.mesh.vertices[vertex_index as usize];
            if vertex.is_boundary {
                continue;
            }
            let position = Vec3::from_array(vertex.position);
            let distance = position.distance(hit_pos);
            if distance > radius {
                continue;
            }
            let q = (distance / radius).clamp(0.0, 1.0);
            let falloff = (1.0 - q * q).powi(3);
            let mask = self.brush_mask_at(position, hit_pos, normal, radius, false);
            let weight = (falloff * mask).clamp(0.0, 1.0);
            if weight <= 1.0e-4 || self.mesh.one_ring_centroid(vertex_index as usize).is_none() {
                continue;
            }
            targets.push((vertex_index, weight));
        }
        if targets.is_empty() {
            if changed {
                self.revision = self.revision.wrapping_add(1);
            }
            return changed;
        }

        let lambda = (strength * dt * 10.0).clamp(0.05, 0.48);
        let mu = lambda * 0.65;

        // Pass A: round/shrink toward the one-ring centroid.
        for (vertex_index, weight) in &targets {
            let Some(centroid) = self.mesh.one_ring_centroid(*vertex_index as usize) else {
                continue;
            };
            let position = Vec3::from_array(self.mesh.vertices[*vertex_index as usize].position);
            let delta = (centroid - position) * (lambda * *weight);
            let mut scale = 1.0f32;
            for _ in 0..5 {
                let next = position + delta * scale;
                if self.smooth_move_is_safe(*vertex_index, next) {
                    self.mesh.vertices[*vertex_index as usize].position = next.to_array();
                    break;
                }
                scale *= 0.5;
            }
        }

        // Pass B: push slightly away from the new centroid to restore volume.
        for (vertex_index, weight) in &targets {
            let Some(centroid) = self.mesh.one_ring_centroid(*vertex_index as usize) else {
                continue;
            };
            let position = Vec3::from_array(self.mesh.vertices[*vertex_index as usize].position);
            let delta = (centroid - position) * (-mu * *weight);
            let mut scale = 1.0f32;
            for _ in 0..5 {
                let next = position + delta * scale;
                if self.smooth_move_is_safe(*vertex_index, next) {
                    self.mesh.vertices[*vertex_index as usize].position = next.to_array();
                    break;
                }
                scale *= 0.5;
            }
        }

        let mut seeds: Vec<u32> = targets.iter().map(|(index, _)| *index).collect();
        seeds.sort_unstable();
        self.mesh.refresh_geometry(&seeds);

        if self.dynamic_remesh {
            self.flip_sliver_edges(hit_pos, radius * 1.15);
        }
        if self.auto_decimate_flat {
            changed |= self.decimate_flat_at(hit_pos, radius * 1.15, 96) > 0;
        }
        if changed || !seeds.is_empty() {
            self.revision = self.revision.wrapping_add(1);
        }
        true
    }

    fn apply_paint_layer(&mut self, hit_pos: Vec3, hit_normal: Vec3, dt: f32, erase: bool) -> bool {
        let radius = self.brush_radius.clamp(0.05, 25.0);
        let strength = self.brush_strength.clamp(0.05, 3.0);
        let normal = hit_normal.try_normalize().unwrap_or(Vec3::Y);
        let target = if erase {
            [1.0, 0.0, 0.0, 0.0]
        } else {
            self.selected_layer_weights()
        };
        let vertices = self.mesh.vertices_in_sphere(hit_pos, radius);
        let mut changed = false;
        let mut affected = Vec::new();
        for vertex_index in vertices {
            let vertex = self.mesh.vertices[vertex_index as usize];
            let position = Vec3::from_array(vertex.position);
            let vertex_normal = Vec3::from_array(vertex.normal);
            if vertex_normal.dot(normal) < -0.2 {
                continue;
            }
            let distance = position.distance(hit_pos);
            if distance > radius {
                continue;
            }
            let q = (distance / radius).clamp(0.0, 1.0);
            let falloff = (1.0 - q * q).powi(3);
            let mask = self.brush_mask_at(position, hit_pos, normal, radius, false);
            let blend = (falloff * mask * strength * dt.max(0.02) * 5.0).clamp(0.0, 1.0);
            if blend <= 1.0e-6 {
                continue;
            }
            let mut weights = vertex.layer_weights;
            for (weight, target_weight) in weights.iter_mut().zip(target) {
                *weight += (target_weight - *weight) * blend;
            }
            self.mesh.vertices[vertex_index as usize].layer_weights = normalised_weights(weights);
            affected.push(vertex_index);
            changed = true;
        }
        if changed {
            self.mesh.refresh_geometry(&affected);
            if self.dynamic_remesh {
                self.remesh_roi(hit_pos, radius * 1.15);
            }
            self.revision = self.revision.wrapping_add(1);
        }
        changed
    }

    fn apply_foliage(&mut self, hit_pos: Vec3, erase: bool) -> bool {
        if self.mesh_prototypes.is_empty() {
            return false;
        }
        let radius = self.brush_radius.max(0.1);
        if erase {
            let before = self.scattered_meshes.len();
            self.scattered_meshes.retain(|instance| {
                let position = Vec3::from_array(instance.local_pos);
                position.distance(hit_pos) > radius
            });
            let changed = before != self.scattered_meshes.len();
            if changed {
                self.revision = self.revision.wrapping_add(1);
            }
            return changed;
        }
        if self.foliage_density <= 0.0 {
            return false;
        }
        let prototype_index = self
            .active_prototype
            .min(self.mesh_prototypes.len().saturating_sub(1));
        let prototype = &self.mesh_prototypes[prototype_index];
        let spacing = prototype.min_spacing.max(0.05);
        let hash = (hit_pos.x * 12.9898 + hit_pos.z * 78.233).sin() * 43758.5453;
        let jitter = hash.fract().abs();
        let position = hit_pos + Vec3::new(jitter - 0.5, 0.0, (1.0 - jitter) - 0.5) * spacing;
        if self
            .scattered_meshes
            .iter()
            .any(|instance| Vec3::from_array(instance.local_pos).distance(position) < spacing)
        {
            return false;
        }
        let scale = prototype.scale_min + (prototype.scale_max - prototype.scale_min) * jitter;
        self.scattered_meshes.push(TerrainScatteredMeshInstance {
            mesh_entry_index: prototype_index,
            local_pos: position.to_array(),
            rotation_y: jitter * std::f32::consts::TAU,
            scale: [scale; 3],
            material_weights: [255, 0, 0, 0],
        });
        self.revision = self.revision.wrapping_add(1);
        true
    }

    fn begin_move(&mut self, hit_pos: Vec3, ray_dir: Vec3) {
        let radius = self.brush_radius.clamp(0.05, 25.0);
        let normal = self.stroke_smoothed_normal;
        let roi = self
            .mesh
            .closest_triangle_index_at(hit_pos, radius)
            .map(|triangle| {
                self.mesh
                    .collect_geodesic_roi(triangle, hit_pos, radius, radius * 1.9)
            })
            .unwrap_or_default();
        let mut candidates: Vec<u32> = roi.into_iter().collect();
        candidates.sort_unstable();
        self.move_vertices = candidates
            .into_iter()
            .filter_map(|vertex_index| {
                let vertex = self.mesh.vertices[vertex_index as usize];
                if vertex.is_boundary {
                    return None;
                }
                let position = Vec3::from_array(vertex.position);
                let vertex_normal = Vec3::from_array(vertex.normal)
                    .try_normalize()
                    .unwrap_or(Vec3::Y);
                if vertex_normal.dot(normal) < -0.25 {
                    return None;
                }
                let distance = position.distance(hit_pos);
                if distance > radius {
                    return None;
                }
                let q = (distance / radius).clamp(0.0, 1.0);
                let falloff = (1.0 - q * q).powi(3);
                let mask = self.brush_mask_at(position, hit_pos, normal, radius, false);
                (falloff * mask > 1.0e-6).then_some((vertex_index, falloff * mask))
            })
            .collect();
        let plane_normal = (-ray_dir).try_normalize().unwrap_or(Vec3::NEG_Z);
        self.move_plane = Some((hit_pos, plane_normal));
        self.move_last_hit = Some(hit_pos);
    }

    fn apply_move(&mut self, local_ray: Ray) {
        let Some((origin, normal)) = self.move_plane else {
            return;
        };
        let denominator = local_ray.direction.dot(normal);
        if denominator.abs() <= 1.0e-5 {
            return;
        }
        let t = (origin - local_ray.origin).dot(normal) / denominator;
        if t <= 0.0 {
            return;
        }
        let hit = local_ray.origin + local_ray.direction * t;
        let Some(last) = self.move_last_hit else {
            self.move_last_hit = Some(hit);
            return;
        };
        self.apply_move_delta(hit - last);
        self.move_last_hit = Some(hit);
        self.stroke_pos = hit;
        self.maybe_auto_weld_after_move(hit);
    }

    fn maybe_auto_weld_after_stamp(
        &mut self,
        roi: &HashSet<u32>,
        seed_tri: Option<u32>,
        center: Vec3,
        radius: f32,
        stamp_normal: Option<Vec3>,
    ) {
        if !self.auto_merge_collisions || roi.is_empty() || !center.is_finite() {
            return;
        }
        let seed_tri = seed_tri
            .filter(|triangle| {
                self.mesh
                    .tri_alive
                    .get(*triangle as usize)
                    .copied()
                    .unwrap_or(false)
            })
            .or_else(|| self.mesh.closest_triangle_index_at(center, radius.max(0.1)));
        let Some(seed_tri) = seed_tri else {
            return;
        };
        let merge_dist = self.merge_distance.max(self.detail_size * 0.85);
        if let Some(normal) = stamp_normal {
            if !self
                .mesh
                .has_near_surface_ahead(roi, center, radius, normal, merge_dist)
            {
                return;
            }
        }
        if let Some((contact_mid, patch_radius)) =
            self.mesh.try_weld_colliding_surfaces_with_center(
                roi,
                seed_tri,
                center,
                radius,
                merge_dist,
                self.detail_size,
            )
        {
            self.remesh_roi(contact_mid, patch_radius * 1.6);
            self.revision = self.revision.wrapping_add(1);
        }
    }

    fn maybe_auto_weld_after_move(&mut self, center: Vec3) {
        if !self.auto_merge_collisions || !center.is_finite() {
            return;
        }
        let radius = self.brush_radius.clamp(0.05, 25.0);
        let Some(seed_tri) = self.mesh.closest_triangle_index_at(center, radius) else {
            return;
        };
        let roi = self
            .mesh
            .collect_geodesic_roi(seed_tri, center, radius, radius * 1.9);
        self.maybe_auto_weld_after_stamp(&roi, Some(seed_tri), center, radius, None);
    }

    fn apply_move_delta(&mut self, delta: Vec3) {
        if delta.length_squared() <= 1.0e-10 {
            return;
        }
        let mut affected = Vec::new();
        for (vertex_index, weight) in &self.move_vertices {
            let vertex = self.mesh.vertices[*vertex_index as usize];
            if vertex.is_boundary {
                continue;
            }
            let position = Vec3::from_array(vertex.position);
            let next = position + delta * *weight;
            if next.is_finite() {
                self.mesh.vertices[*vertex_index as usize].position = next.to_array();
                affected.push(*vertex_index);
            }
        }
        if affected.is_empty() {
            return;
        }
        self.mesh.refresh_geometry(&affected);
        self.revision = self.revision.wrapping_add(1);
    }

    fn remesh_roi(&mut self, center: Vec3, radius: f32) {
        let radius = radius.max(0.1);
        let target = self.effective_target_edge_len();
        let min_len = target * 0.5;
        self.split_long_edges(center, radius, target);
        self.collapse_short_edges(center, radius, min_len);
        self.flip_sliver_edges(center, radius);
        self.relax_roi(center, radius);
        // The light pass is comparatively expensive in debug builds, so run it
        // every fourth revision to keep live SculptN/SculptV strokes responsive.
        // The heavy Flatten/Smooth/SetHeight passes below still run per stamp.
        if matches!(
            self.tool,
            SculptTool::SculptN
                | SculptTool::SculptV
                | SculptTool::Inflate
                | SculptTool::RaiseLower
        ) && self.revision % 4 == 0
        {
            self.decimate_flat_at(center, radius, 32);
        }
        let vertices = self.mesh.vertices_in_sphere(center, radius);
        if !vertices.is_empty() {
            self.mesh.refresh_geometry(&vertices);
        }
    }

    pub fn remesh_entire_terrain(&mut self) {
        let center = (self.mesh.aabb_min + self.mesh.aabb_max) * 0.5;
        let radius = (self.mesh.aabb_max - self.mesh.aabb_min).length() * 0.55 + 0.1;
        self.remesh_roi(center, radius);
        self.mesh.compact();
        self.revision = self.revision.wrapping_add(1);
    }

    /// Reduce redundant coplanar triangles across the entire terrain.
    ///
    /// The decimator only accepts nearly coplanar one-rings, so sharp sculpted
    /// features survive while dense flat areas collapse back toward the base
    /// grid size. Patches overlap so edges are considered from both sides.
    pub fn optimize_flat_mesh(&mut self) -> usize {
        let max_flat = self.flat_decimation_max_edge_len();
        let patch_radius = (self.base_edge_length * 16.0).clamp(12.0, 32.0);
        let step = (patch_radius * 0.75).max(2.0);
        let min = self.mesh.aabb_min;
        let max = self.mesh.aabb_max;
        let y = (min.y + max.y) * 0.5;
        let nx = (((max.x - min.x).max(0.0) / step).ceil() as usize) + 1;
        let nz = (((max.z - min.z).max(0.0) / step).ceil() as usize) + 1;
        let mut total = 0usize;
        for _pass in 0..6 {
            let mut pass_total = 0usize;
            for iz in 0..nz {
                let z = (min.z + iz as f32 * step).min(max.z);
                for ix in 0..nx {
                    let x = (min.x + ix as f32 * step).min(max.x);
                    pass_total += self.mesh.decimate_flat_roi(
                        Vec3::new(x, y, z),
                        patch_radius,
                        max_flat,
                        self.flat_decimate_angle_deg,
                        self.flat_qem_tolerance(),
                        96,
                    );
                }
            }
            total += pass_total;
            if pass_total == 0 {
                break;
            }
            self.mesh.compact();
        }
        if total > 0 {
            self.mesh.compact();
            self.revision = self.revision.wrapping_add(1);
        }
        total
    }

    fn roi_edges(&self, center: Vec3, radius: f32) -> HashMap<(u32, u32), Vec<usize>> {
        let mut edges: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
        for triangle_index in self.mesh.triangles_in_sphere(center, radius) {
            let Some(triangle) = self.mesh.triangles.get(triangle_index as usize) else {
                continue;
            };
            let [a, b, c] = *triangle;
            for (left, right) in [(a, b), (b, c), (c, a)] {
                let key = if left < right {
                    (left, right)
                } else {
                    (right, left)
                };
                edges.entry(key).or_default().push(triangle_index as usize);
            }
        }
        edges
    }

    fn split_long_edges(&mut self, center: Vec3, radius: f32, target_len: f32) {
        let curved_max_len = target_len * 1.35;
        let flat_max_len = (self.base_edge_length * 1.25).max(curved_max_len);
        let edges = self.roi_edges(center, radius);
        let mut candidates: Vec<(f32, u32, u32)> = edges
            .iter()
            .filter_map(|((a, b), _triangles)| {
                let va = self.mesh.vertices.get(*a as usize)?;
                let vb = self.mesh.vertices.get(*b as usize)?;
                if va.is_boundary && vb.is_boundary {
                    return None;
                }
                let length = Vec3::from_array(va.position).distance(Vec3::from_array(vb.position));
                if length <= curved_max_len {
                    return None;
                }
                // Use global incidence rather than the ROI-local list: both
                // children of an interior edge must always be split together.
                let incident = self.mesh.find_edge_triangles(*a, *b);
                if incident.len() != 2 {
                    return None;
                }
                let normal_a = Vec3::from_array(va.normal)
                    .try_normalize()
                    .unwrap_or(Vec3::Y);
                let normal_b = Vec3::from_array(vb.normal)
                    .try_normalize()
                    .unwrap_or(Vec3::Y);
                let dihedral = self
                    .mesh
                    .triangle_normal(incident[0])
                    .dot(self.mesh.triangle_normal(incident[1]));
                let flatness = normal_a.dot(normal_b).min(dihedral);
                let local_max_len = if flatness < 0.992 {
                    curved_max_len
                } else if flatness >= 0.996 {
                    flat_max_len
                } else {
                    let t = (flatness - 0.992) / 0.004;
                    curved_max_len + (flat_max_len - curved_max_len) * t
                };
                if length <= local_max_len {
                    return None;
                }
                Some((length, *a, *b))
            })
            .collect();
        candidates.sort_by(|left, right| right.0.total_cmp(&left.0));
        candidates.truncate(12);
        for (_, a, b) in candidates {
            if self.mesh.triangles.len() >= self.max_triangles {
                break;
            }
            self.split_edge(a, b);
        }
    }

    /// Split an interior edge shared by exactly two alive triangles.
    ///
    /// Both incident triangles are replaced in the same atomic operation and
    /// share one midpoint vertex. Each child keeps the exact cyclic order of
    /// its parent, so the two children of every split retain the parent normal
    /// and the shared edge remains paired as `a -> m` / `m -> a`.
    fn split_edge(&mut self, a: u32, b: u32) -> bool {
        self.split_edge_with_curvature(a, b, false)
    }

    fn split_edge_with_curvature(&mut self, a: u32, b: u32, force_curved: bool) -> bool {
        if a == b || self.mesh.triangles.len() >= self.max_triangles {
            return false;
        }
        let incident = self.mesh.find_edge_triangles(a, b);
        if incident.len() != 2 {
            return false;
        }
        let Some(va) = self.mesh.vertices.get(a as usize).copied() else {
            return false;
        };
        let Some(vb) = self.mesh.vertices.get(b as usize).copied() else {
            return false;
        };
        if (va.is_boundary && vb.is_boundary)
            || !self
                .mesh
                .vert_alive
                .get(a as usize)
                .copied()
                .unwrap_or(false)
            || !self
                .mesh
                .vert_alive
                .get(b as usize)
                .copied()
                .unwrap_or(false)
        {
            return false;
        }
        let linear_midpoint = (Vec3::from_array(va.position) + Vec3::from_array(vb.position)) * 0.5;
        let crease_angle = self.edge_crease_angle_deg(a, b).unwrap_or(0.0);
        let midpoint = if force_curved || crease_angle > 10.0 {
            self.compute_curved_split_midpoint(a, b)
                .unwrap_or(linear_midpoint)
        } else {
            linear_midpoint
        };
        if !midpoint.is_finite() {
            return false;
        }
        let midpoint_index = self.mesh.vertices.len() as u32;

        let mut plans = Vec::with_capacity(2);
        let mut opposites = Vec::with_capacity(2);
        for triangle_index in incident {
            let Some(triangle) = self.mesh.triangles.get(triangle_index).copied() else {
                return false;
            };
            let Some(points) = triangle_positions(&self.mesh.vertices, &triangle) else {
                return false;
            };
            let (old_normal, old_area) = triangle_normal_and_area(points);
            if old_area <= 1.0e-10 {
                return false;
            }
            let Some(opposite) = triangle
                .iter()
                .copied()
                .find(|index| *index != a && *index != b)
            else {
                return false;
            };
            let Some((first, second)) = split_triangle_edge(triangle, a, b, midpoint_index) else {
                return false;
            };
            let point = |index: u32| -> Option<Vec3> {
                if index == midpoint_index {
                    Some(midpoint)
                } else {
                    self.mesh
                        .vertices
                        .get(index as usize)
                        .map(|vertex| Vec3::from_array(vertex.position))
                }
            };
            let (Some(p0), Some(p1), Some(p2)) =
                (point(first[0]), point(first[1]), point(first[2]))
            else {
                return false;
            };
            let (Some(q0), Some(q1), Some(q2)) =
                (point(second[0]), point(second[1]), point(second[2]))
            else {
                return false;
            };
            let (first_normal, first_area) = triangle_normal_and_area([p0, p1, p2]);
            let (second_normal, second_area) = triangle_normal_and_area([q0, q1, q2]);
            if first_area <= 1.0e-10
                || second_area <= 1.0e-10
                || first_normal.dot(old_normal) <= 0.0
                || second_normal.dot(old_normal) <= 0.0
            {
                return false;
            }
            plans.push((triangle_index, first, second));
            opposites.push(opposite);
        }
        if opposites[0] == opposites[1] {
            return false;
        }

        let normal = (Vec3::from_array(va.normal) + Vec3::from_array(vb.normal))
            .try_normalize()
            .unwrap_or(Vec3::Y);
        let tangent = (Vec3::from_array(va.tangent) + Vec3::from_array(vb.tangent))
            .try_normalize()
            .unwrap_or_else(|| orthonormal_tangent(normal));
        let mut tangent = tangent - normal * tangent.dot(normal);
        if tangent.length_squared() <= 1.0e-8 {
            tangent = orthonormal_tangent(normal);
        }
        let new_vertex = self.mesh.add_vertex(SculptVertex {
            position: midpoint.to_array(),
            normal: normal.to_array(),
            tangent: tangent.normalize_or(Vec3::X).to_array(),
            uv: [(va.uv[0] + vb.uv[0]) * 0.5, (va.uv[1] + vb.uv[1]) * 0.5],
            layer_weights: normalised_weights([
                (va.layer_weights[0] + vb.layer_weights[0]) * 0.5,
                (va.layer_weights[1] + vb.layer_weights[1]) * 0.5,
                (va.layer_weights[2] + vb.layer_weights[2]) * 0.5,
                (va.layer_weights[3] + vb.layer_weights[3]) * 0.5,
            ]),
            // This edge has exactly two incident triangles, so the midpoint is
            // an interior vertex even when one endpoint lies on the border.
            is_boundary: false,
        });
        debug_assert_eq!(new_vertex, midpoint_index);
        for (triangle_index, first, second) in plans {
            self.mesh.replace_triangle(triangle_index, first);
            self.mesh.add_triangle(second);
        }
        true
    }

    fn split_curvature_edges_in_roi(
        &mut self,
        center: Vec3,
        radius: f32,
        max_splits: usize,
    ) -> usize {
        if max_splits == 0 {
            return 0;
        }
        let edges = self.roi_edges(center, radius);
        let mut candidates: Vec<(f32, f32, u32, u32)> = edges
            .keys()
            .filter_map(|(a, b)| {
                let va = self.mesh.vertices.get(*a as usize)?;
                let vb = self.mesh.vertices.get(*b as usize)?;
                if va.is_boundary && vb.is_boundary {
                    return None;
                }
                let length = Vec3::from_array(va.position).distance(Vec3::from_array(vb.position));
                if length <= 1.0e-6 {
                    return None;
                }
                let threshold = self.curvature_target_edge_len(*a, *b)?;
                if length <= threshold {
                    return None;
                }
                let angle = self.edge_crease_angle_deg(*a, *b)?;
                Some((angle * length, length, *a, *b))
            })
            .collect();
        candidates.sort_by(|left, right| {
            right
                .0
                .total_cmp(&left.0)
                .then_with(|| right.1.total_cmp(&left.1))
                .then_with(|| left.2.cmp(&right.2))
                .then_with(|| left.3.cmp(&right.3))
        });
        candidates.truncate(max_splits);
        let mut split_count = 0usize;
        for (_, _, a, b) in candidates {
            if self.mesh.triangles.len() >= self.max_triangles {
                break;
            }
            if self.split_edge_with_curvature(a, b, true) {
                split_count += 1;
            }
        }
        split_count
    }

    fn collapse_short_edges(&mut self, center: Vec3, radius: f32, min_len: f32) {
        let edges = self.roi_edges(center, radius);
        let mut candidates: Vec<(f32, u32, u32)> = edges
            .iter()
            .filter_map(|((a, b), _triangles)| {
                let va = self.mesh.vertices.get(*a as usize)?;
                let vb = self.mesh.vertices.get(*b as usize)?;
                if va.is_boundary || vb.is_boundary {
                    return None;
                }
                let length = Vec3::from_array(va.position).distance(Vec3::from_array(vb.position));
                if length >= min_len {
                    return None;
                }
                if self.mesh.alive_edge_triangle_count(*a, *b) != 2 {
                    return None;
                }
                if self.mesh.vertex_touches_boundary_edge(*a)
                    || self.mesh.vertex_touches_boundary_edge(*b)
                {
                    return None;
                }
                Some((length, *a, *b))
            })
            .collect();
        candidates.sort_by(|left, right| left.0.total_cmp(&right.0));
        candidates.truncate(12);
        for (_, a, b) in candidates {
            self.collapse_edge(a, b);
        }
    }

    /// Collapse an interior edge through the strict Phase 36.1 manifold path.
    fn collapse_edge(&mut self, a: u32, b: u32) -> bool {
        self.mesh.collapse_edge_strict(a, b)
    }

    fn flip_sliver_edges(&mut self, center: Vec3, radius: f32) {
        let edges = self.roi_edges(center, radius);
        let mut candidates: Vec<(f32, u32, u32)> = edges
            .iter()
            .filter_map(|((a, b), _triangles)| {
                let incident = self.mesh.find_edge_triangles(*a, *b);
                if incident.len() != 2 {
                    return None;
                }
                let t1 = incident[0];
                let t2 = incident[1];
                let n1 = self.mesh.triangle_normal(t1);
                let n2 = self.mesh.triangle_normal(t2);
                (n1.dot(n2) > 0.75).then_some((n1.dot(n2), *a, *b))
            })
            .collect();
        candidates.sort_by(|left, right| {
            right
                .0
                .total_cmp(&left.0)
                .then_with(|| left.1.cmp(&right.1))
                .then_with(|| left.2.cmp(&right.2))
        });
        candidates.truncate(6);
        for (_, a, b) in candidates {
            self.flip_edge(a, b);
        }
    }

    /// Flip the shared diagonal of two coplanar triangles using the only
    /// winding-preserving layout: `[a, b, c] + [b, a, d] -> [a, d, c] + [b, c, d]`.
    fn flip_edge(&mut self, a: u32, b: u32) -> bool {
        if a == b {
            return false;
        }
        let incident = self.mesh.find_edge_triangles(a, b);
        if incident.len() != 2 {
            return false;
        }
        let mut first_cycle = None;
        let mut second_cycle = None;
        for triangle_index in incident {
            let Some(triangle) = self.mesh.triangles.get(triangle_index).copied() else {
                return false;
            };
            if let Some(cycle) = directed_edge_cycle(triangle, a, b) {
                first_cycle = Some((triangle_index, cycle));
            } else if let Some(cycle) = directed_edge_cycle(triangle, b, a) {
                second_cycle = Some((triangle_index, cycle));
            } else {
                return false;
            }
        }
        let (Some((t1, [edge_a, edge_b, c])), Some((t2, [opposite_b, opposite_a, d]))) =
            (first_cycle, second_cycle)
        else {
            return false;
        };
        if edge_a != a || edge_b != b || opposite_a != a || opposite_b != b || c == d {
            return false;
        }
        if !self.mesh.find_edge_triangles(c, d).is_empty() {
            return false;
        }
        let old_normal1 = self.mesh.triangle_normal(t1);
        let old_normal2 = self.mesh.triangle_normal(t2);
        let Some(points1) = triangle_positions(&self.mesh.vertices, &[a, d, c]) else {
            return false;
        };
        let Some(points2) = triangle_positions(&self.mesh.vertices, &[b, c, d]) else {
            return false;
        };
        let (new_normal1, area1) = triangle_normal_and_area(points1);
        let (new_normal2, area2) = triangle_normal_and_area(points2);
        if area1 < 1.0e-6
            || area2 < 1.0e-6
            || old_normal1.dot(new_normal1) <= 0.75
            || old_normal2.dot(new_normal2) <= 0.75
        {
            return false;
        }
        self.mesh.replace_triangle(t1, [a, d, c]);
        self.mesh.replace_triangle(t2, [b, c, d]);
        true
    }

    fn relax_roi(&mut self, center: Vec3, radius: f32) {
        let vertices = self.mesh.vertices_in_sphere(center, radius);
        for vertex_index in vertices {
            let vertex = self.mesh.vertices[vertex_index as usize];
            if vertex.is_boundary {
                continue;
            }
            let position = Vec3::from_array(vertex.position);
            let Some(centroid) = self.mesh.one_ring_centroid(vertex_index as usize) else {
                continue;
            };
            let normal = Vec3::from_array(vertex.normal)
                .try_normalize()
                .unwrap_or(Vec3::Y);
            let centroid_offset = centroid - position;
            // Positive convex curvature has the one-ring centroid behind the
            // tangent plane. Do not slide those vertices tangentially: doing so
            // is what used to pinch pulled-out SculptN columns into needles.
            if centroid_offset.dot(normal) < -0.01 {
                continue;
            }
            let mut delta = centroid_offset * 0.08;
            delta -= normal * delta.dot(normal);
            if delta.length_squared() > 1.0e-10 {
                self.mesh.vertices[vertex_index as usize].position = (position + delta).to_array();
            }
        }
    }
}

impl TerrainComponent {
    pub fn raycast_local(&self, ray: Ray) -> Option<(f32, Vec3, Vec3)> {
        self.raycast_local_with_tri(ray)
            .map(|(t, point, normal, _)| (t, point, normal))
    }

    pub fn raycast_local_with_tri(&self, ray: Ray) -> Option<(f32, Vec3, Vec3, u32)> {
        self.mesh.raycast_local_with_tri(ray)
    }
    pub fn raycast_local_excluding_points(
        &self,
        ray: Ray,
        points: &[Vec3],
        exclusion_radius: f32,
    ) -> Option<(f32, Vec3, Vec3)> {
        let hit = self.raycast_local(ray)?;
        let excluded = points
            .iter()
            .any(|point| point.distance(hit.1) <= exclusion_radius);
        (!excluded).then_some(hit)
    }

    pub fn signed_distance(&self, point: Vec3) -> f32 {
        let Some((closest, normal, distance)) = self.closest_triangle(point) else {
            return 1.0;
        };
        let sign = if (point - closest).dot(normal) >= 0.0 {
            1.0
        } else {
            -1.0
        };
        sign * distance
    }

    pub fn surface_normal(&self, point: Vec3) -> Vec3 {
        self.closest_triangle(point)
            .map(|(_, normal, _)| normal)
            .unwrap_or(Vec3::Y)
    }

    pub fn sample_material_weights(&self, point: Vec3) -> [f32; 4] {
        let mut best: Option<(f32, [f32; 4])> = None;
        for (index, vertex) in self.mesh.vertices.iter().enumerate() {
            if !self.mesh.vert_alive.get(index).copied().unwrap_or(false) {
                continue;
            }
            let distance = Vec3::from_array(vertex.position).distance_squared(point);
            if best.is_none_or(|(best_distance, _)| distance < best_distance) {
                best = Some((distance, vertex.layer_weights));
            }
        }
        best.map(|(_, weights)| weights)
            .unwrap_or([1.0, 0.0, 0.0, 0.0])
    }

    pub fn build_debug_mesh(&self) -> TerrainMeshData {
        self.mesh_data()
    }

    pub fn mesh_data(&self) -> TerrainMeshData {
        TerrainMeshData {
            vertices: self
                .mesh
                .vertices
                .iter()
                .map(|vertex| TerrainMeshVertex {
                    position: Vec3::from_array(vertex.position),
                    normal: Vec3::from_array(vertex.normal),
                    tangent: Vec3::from_array(vertex.tangent),
                    uv: Vec2::from_array(vertex.uv),
                    material_weights: vertex.layer_weights,
                })
                .collect(),
            indices: self
                .mesh
                .triangles
                .iter()
                .enumerate()
                .filter(|(index, triangle)| {
                    self.mesh.tri_alive.get(*index).copied().unwrap_or(false)
                        && triangle[0] != triangle[1]
                        && triangle[1] != triangle[2]
                        && triangle[2] != triangle[0]
                        && triangle.iter().all(|vertex| {
                            self.mesh
                                .vert_alive
                                .get(*vertex as usize)
                                .copied()
                                .unwrap_or(false)
                        })
                })
                .flat_map(|(_, triangle)| triangle.iter().copied())
                .collect(),
        }
    }
}

fn closest_point_on_triangle(point: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = point - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = point - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }
    let cp = point - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }
    let denominator = 1.0 / (va + vb + vc).max(1.0e-12);
    let v = vb * denominator;
    let w = vc * denominator;
    a + ab * v + ac * w
}

fn ray_intersects_aabb(ray: Ray, min: Vec3, max: Vec3) -> Option<f32> {
    let mut t_min = f32::NEG_INFINITY;
    let mut t_max = f32::INFINITY;
    for axis in 0..3 {
        let origin = ray.origin[axis];
        let direction = ray.direction[axis];
        if direction.abs() < 1.0e-8 {
            if origin < min[axis] || origin > max[axis] {
                return None;
            }
            continue;
        }
        let inverse = 1.0 / direction;
        let mut t0 = (min[axis] - origin) * inverse;
        let mut t1 = (max[axis] - origin) * inverse;
        if t0 > t1 {
            std::mem::swap(&mut t0, &mut t1);
        }
        t_min = t_min.max(t0);
        t_max = t_max.min(t1);
        if t_min > t_max {
            return None;
        }
    }
    (t_max >= 0.0).then_some(t_min)
}

fn ray_triangle(ray: Ray, a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
    let edge1 = b - a;
    let edge2 = c - a;
    let p = ray.direction.cross(edge2);
    let determinant = edge1.dot(p);
    if determinant.abs() < 1.0e-8 {
        return None;
    }
    let inverse = 1.0 / determinant;
    let tvec = ray.origin - a;
    let u = tvec.dot(p) * inverse;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = tvec.cross(edge1);
    let v = ray.direction.dot(q) * inverse;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = edge2.dot(q) * inverse;
    (t > 1.0e-6).then_some(t)
}

pub fn orthonormal_tangent(normal: Vec3) -> Vec3 {
    let n = normal.normalize_or(Vec3::Y);
    let hint = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Z };
    (hint - n * n.dot(hint))
        .try_normalize()
        .unwrap_or_else(|| n.cross(Vec3::Y).normalize_or(Vec3::X))
}

/// Read-only handle to a terrain component stored in a hecs world.
pub struct TerrainComponentRef<'a> {
    inner: hecs::Ref<'a, TerrainComponent>,
}

impl<'a> TerrainComponentRef<'a> {
    pub fn from_world(world: &'a hecs::World, entity: hecs::Entity) -> Option<Self> {
        world
            .get::<&TerrainComponent>(entity)
            .ok()
            .map(|inner| Self { inner })
    }
}

impl std::ops::Deref for TerrainComponentRef<'_> {
    type Target = TerrainComponent;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl std::fmt::Debug for TerrainComponentRef<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.inner.fmt(formatter)
    }
}

/// GPU-friendly view of a terrain mesh used by the renderer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct TerrainMeshVertex {
    #[serde(default)]
    pub position: Vec3,
    #[serde(default)]
    pub normal: Vec3,
    #[serde(default)]
    pub tangent: Vec3,
    #[serde(default)]
    pub uv: Vec2,
    #[serde(default = "default_layer_weights")]
    pub material_weights: [f32; 4],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct TerrainMeshData {
    #[serde(default)]
    pub vertices: Vec<TerrainMeshVertex>,
    #[serde(default)]
    pub indices: Vec<u32>,
}

#[cfg(test)]
mod phase36_tests {
    use super::*;
    use std::sync::{Mutex, MutexGuard};
    use std::time::Instant;

    static REMESH_STRESS_LOCK: Mutex<()> = Mutex::new(());

    fn remesh_stress_lock() -> MutexGuard<'static, ()> {
        REMESH_STRESS_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn flat() -> TerrainComponent {
        TerrainComponent::new_flat(64.0, 64.0, 64, 64)
    }

    fn max_y(terrain: &TerrainComponent) -> f32 {
        terrain
            .mesh
            .vertices
            .iter()
            .enumerate()
            .filter(|(index, vertex)| {
                terrain
                    .mesh
                    .vert_alive
                    .get(*index)
                    .copied()
                    .unwrap_or(false)
                    && vertex.position[1].is_finite()
            })
            .map(|(_, vertex)| vertex.position[1])
            .fold(f32::NEG_INFINITY, f32::max)
    }

    fn folded_overhang_terrain() -> TerrainComponent {
        let mut path = Vec::new();
        let floor_end = 1.2;
        let mut x = -6.0f32;
        while x <= floor_end + 1.0e-4 {
            path.push(Vec2::new(x, 0.0));
            x += 0.3;
        }
        let center = Vec2::new(floor_end, 0.75);
        for index in 1..8 {
            let angle = -std::f32::consts::FRAC_PI_2 + std::f32::consts::PI * index as f32 / 8.0;
            path.push(Vec2::new(
                center.x + 0.75 * angle.cos(),
                center.y + 0.75 * angle.sin(),
            ));
        }
        let mut roof_x = floor_end - 0.3;
        while roof_x >= -3.0 - 1.0e-4 {
            path.push(Vec2::new(roof_x, 1.5));
            roof_x -= 0.3;
        }

        let z_segments = 16usize;
        let columns = z_segments + 1;
        let mut vertices = Vec::new();
        for (row, point) in path.iter().enumerate() {
            for column in 0..columns {
                let z = -4.0 + 8.0 * column as f32 / z_segments as f32;
                let is_boundary =
                    row == 0 || row + 1 == path.len() || column == 0 || column == z_segments;
                vertices.push(SculptVertex {
                    position: [point.x, point.y, z],
                    is_boundary,
                    ..SculptVertex::default()
                });
            }
        }
        let mut triangles = Vec::new();
        for row in 0..path.len() - 1 {
            for column in 0..z_segments {
                let a = (row * columns + column) as u32;
                let b = a + 1;
                let c = ((row + 1) * columns + column) as u32;
                let d = c + 1;
                triangles.push([a, b, d]);
                triangles.push([a, d, c]);
            }
        }

        let mut terrain = TerrainComponent::new_flat(16.0, 16.0, 1, 1);
        terrain.size_x = 16.0;
        terrain.size_z = 16.0;
        terrain.subdivisions_x = 1;
        terrain.subdivisions_z = 1;
        terrain.mesh = DynamicMesh::new(vertices, triangles);
        terrain.detail_size = 0.3;
        terrain.brush_radius = 3.0;
        terrain.brush_strength = 1.0;
        terrain.brush_hardness = 0.55;
        terrain.dynamic_remesh = false;
        terrain.auto_decimate_flat = false;
        terrain.auto_merge_collisions = false;
        terrain.stamp_axis = None;
        terrain
    }

    fn euler_characteristic(mesh: &DynamicMesh) -> i64 {
        let vertices = mesh.vert_alive.iter().filter(|alive| **alive).count() as i64;
        let mut edges = HashSet::new();
        let mut faces = 0i64;
        for (index, triangle) in mesh.triangles.iter().enumerate() {
            if !mesh.tri_alive.get(index).copied().unwrap_or(false) {
                continue;
            }
            faces += 1;
            for edge in 0..3 {
                let a = triangle[edge];
                let b = triangle[(edge + 1) % 3];
                edges.insert((a.min(b), a.max(b)));
            }
        }
        vertices - edges.len() as i64 + faces
    }

    fn sharp_plateau_terrain() -> TerrainComponent {
        let mut path = Vec::new();
        let mut x = -3.0f32;
        while x <= 3.0 + 1.0e-4 {
            path.push(Vec2::new(x, 2.0));
            x += 1.0;
        }
        path.push(Vec2::new(3.0, 1.0));
        path.push(Vec2::new(3.0, 0.0));

        let z_segments = 8usize;
        let columns = z_segments + 1;
        let mut vertices = Vec::new();
        for (row, point) in path.iter().enumerate() {
            for column in 0..columns {
                let z = -4.0 + 8.0 * column as f32 / z_segments as f32;
                let is_boundary =
                    row == 0 || row + 1 == path.len() || column == 0 || column == z_segments;
                vertices.push(SculptVertex {
                    position: [point.x, point.y, z],
                    is_boundary,
                    ..SculptVertex::default()
                });
            }
        }
        let mut triangles = Vec::new();
        for row in 0..path.len() - 1 {
            for column in 0..z_segments {
                let a = (row * columns + column) as u32;
                let b = a + 1;
                let c = ((row + 1) * columns + column) as u32;
                let d = c + 1;
                triangles.push([a, b, d]);
                triangles.push([a, d, c]);
            }
        }

        let mut terrain = TerrainComponent::new_flat(8.0, 8.0, 8, 8);
        terrain.size_x = 8.0;
        terrain.size_z = 8.0;
        terrain.subdivisions_x = 8;
        terrain.subdivisions_z = 8;
        terrain.base_edge_length = 1.0;
        terrain.mesh = DynamicMesh::new(vertices, triangles);
        terrain.tool = SculptTool::Smooth;
        terrain.detail_size = 0.45;
        terrain.brush_radius = 2.5;
        terrain.brush_strength = 1.5;
        terrain.brush_hardness = 0.6;
        terrain.dynamic_remesh = true;
        terrain.smooth_subdivide_corners = true;
        terrain.auto_decimate_flat = false;
        terrain.auto_merge_collisions = false;
        terrain.stamp_axis = None;
        terrain
    }

    fn max_dihedral_in_region(mesh: &DynamicMesh, region: impl Fn(Vec3) -> bool) -> f32 {
        let mut seen = HashSet::new();
        let mut max_angle = 0.0f32;
        for (triangle_index, triangle) in mesh.triangles.iter().enumerate() {
            if !mesh.tri_alive.get(triangle_index).copied().unwrap_or(false) {
                continue;
            }
            for (left, right) in [
                (triangle[0], triangle[1]),
                (triangle[1], triangle[2]),
                (triangle[2], triangle[0]),
            ] {
                let key = (left.min(right), left.max(right));
                if !seen.insert(key) {
                    continue;
                }
                let incident = mesh.find_edge_triangles(left, right);
                if incident.len() != 2 {
                    continue;
                }
                let Some(left_position) = mesh
                    .vertices
                    .get(left as usize)
                    .map(|vertex| Vec3::from_array(vertex.position))
                else {
                    continue;
                };
                let Some(right_position) = mesh
                    .vertices
                    .get(right as usize)
                    .map(|vertex| Vec3::from_array(vertex.position))
                else {
                    continue;
                };
                if !region((left_position + right_position) * 0.5) {
                    continue;
                }
                let dot = mesh
                    .triangle_normal(incident[0])
                    .dot(mesh.triangle_normal(incident[1]))
                    .clamp(-1.0, 1.0);
                max_angle = max_angle.max(dot.acos().to_degrees());
            }
        }
        max_angle
    }

    fn curved_slope_height(x: f32) -> f32 {
        if x <= 0.0 {
            return 0.0;
        }
        let mut height = 0.0f32;
        let mut cursor = 0.0f32;
        let mut angle_deg = 5.0f32;
        while cursor < x - 1.0e-5 {
            let step = (x - cursor).min(0.5);
            height += step * angle_deg.to_radians().tan();
            cursor += step;
            angle_deg += 5.0;
        }
        height
    }

    fn mixed_flat_slope_terrain() -> TerrainComponent {
        let mut terrain = TerrainComponent::new_flat(8.0, 8.0, 16, 16);
        for vertex in &mut terrain.mesh.vertices {
            vertex.position[1] = curved_slope_height(vertex.position[0]);
        }
        terrain.mesh.rebuild_topology();
        terrain.mesh.refresh_all_normals();
        terrain.base_edge_length = 0.5;
        terrain.detail_size = 0.5;
        terrain.flat_decimate_angle_deg = 2.0;
        terrain.max_flat_edge_multiplier = 2.0;
        terrain.auto_decimate_flat = false;
        terrain.dynamic_remesh = false;
        terrain
    }

    fn zone_triangle_count(mesh: &DynamicMesh, min_x: f32, max_x: f32) -> usize {
        mesh.triangles
            .iter()
            .enumerate()
            .filter(|(index, _)| mesh.tri_alive.get(*index).copied().unwrap_or(false))
            .filter(|(_, triangle)| {
                let centroid_x = triangle
                    .iter()
                    .filter_map(|index| mesh.vertices.get(*index as usize))
                    .map(|vertex| vertex.position[0])
                    .sum::<f32>()
                    / 3.0;
                centroid_x >= min_x && centroid_x <= max_x
            })
            .count()
    }

    fn roof_hit(terrain: &TerrainComponent, x: f32, z: f32) -> Option<(f32, Vec3, Vec3, u32)> {
        terrain.mesh.raycast_local_with_tri(Ray {
            origin: Vec3::new(x, 20.0, z),
            direction: Vec3::NEG_Y,
        })
    }

    #[test]
    fn flat_mesh_matches_ue_starter_dimensions() {
        let terrain = flat();
        terrain.mesh.validate_watertight_manifold().unwrap();
        assert_eq!(terrain.mesh.vertices.len(), 65 * 65);
        assert_eq!(terrain.mesh.triangles.len(), 8192);
        assert_eq!(terrain.mesh.alive_triangle_count(), 8192);
        assert!(terrain
            .mesh
            .vertices
            .iter()
            .all(|vertex| vertex.position[1] == 0.0));
        assert!(terrain.mesh.vertices.iter().all(|vertex| vertex.is_boundary
            == (vertex.position[0].abs() >= 31.999 || vertex.position[2].abs() >= 31.999)));
        let hit = terrain
            .raycast_local(Ray {
                origin: Vec3::new(0.0, 10.0, 0.0),
                direction: Vec3::NEG_Y,
            })
            .expect("flat raycast");
        assert!((hit.0 - 10.0).abs() < 0.001);
        assert!(hit.2.dot(Vec3::Y) > 0.999);
    }

    #[test]
    fn sculpt_n_keeps_surface_cohesive_and_remeshes_locally() {
        let mut terrain = flat();
        terrain.detail_size = 0.4;
        terrain.brush_radius = 4.0;
        terrain.brush_strength = 1.0;
        terrain.dynamic_remesh = true;
        let start_triangles = terrain.mesh.alive_triangle_count();
        for _ in 0..30 {
            terrain.sculpt_at(Vec3::ZERO, Vec3::ZERO, 0.05, false);
        }
        let height = max_y(&terrain);
        assert!(
            height > 1.5,
            "expected a raised cohesive hill, got {height}"
        );
        assert!(terrain.mesh.alive_triangle_count() > start_triangles);
        assert!(terrain.mesh.alive_triangle_count() <= terrain.max_triangles);
        assert!(terrain.mesh.vertices.iter().all(|vertex| {
            vertex.normal.iter().all(|value| value.is_finite())
                && vertex.tangent.iter().all(|value| value.is_finite())
                && (Vec3::from_array(vertex.normal).length() - 1.0).abs() < 0.05
                && Vec3::from_array(vertex.normal)
                    .dot(Vec3::from_array(vertex.tangent))
                    .abs()
                    < 1.0e-3
        }));
        let before = height;
        for _ in 0..10 {
            terrain.sculpt_at(Vec3::ZERO, Vec3::ZERO, 0.05, true);
        }
        assert!(max_y(&terrain) < before);
    }

    #[test]
    fn sculpt_n_extrudes_side_walls_horizontally() {
        let mut terrain = flat();
        terrain.detail_size = 0.4;
        terrain.brush_radius = 4.0;
        terrain.brush_strength = 1.0;
        for _ in 0..24 {
            terrain.sculpt_at(Vec3::ZERO, Vec3::ZERO, 0.05, false);
        }
        let side = terrain
            .mesh
            .vertices
            .iter()
            .filter(|vertex| vertex.position[1] > 0.8)
            .filter(|vertex| Vec3::from_array(vertex.normal).x.abs() > 0.55)
            .max_by(|left, right| left.position[1].total_cmp(&right.position[1]))
            .copied()
            .expect("side wall vertex");
        let center = Vec3::from_array(side.position);
        let before_x = center.x.abs();
        let before_top = max_y(&terrain);
        terrain.brush_radius = 1.5;
        for _ in 0..18 {
            terrain.sculpt_at(center, Vec3::ZERO, 0.05, false);
        }
        let after_x = terrain
            .mesh
            .vertices
            .iter()
            .filter(|vertex| vertex.position[1] > 0.4)
            .map(|vertex| vertex.position[0].abs())
            .fold(0.0, f32::max);
        assert!(
            after_x > before_x + 0.35,
            "side wall should extrude outward, {before_x} -> {after_x}"
        );
        assert!(
            max_y(&terrain) < before_top + 1.0,
            "side-wall stroke should be mostly horizontal"
        );
    }

    #[test]
    fn flatten_and_move_lock_their_stroke_planes_and_weights() {
        let mut terrain = flat();
        terrain.brush_radius = 4.0;
        terrain.brush_strength = 1.0;
        terrain.dynamic_remesh = false;
        for _ in 0..18 {
            terrain.sculpt_at(Vec3::ZERO, Vec3::ZERO, 0.05, false);
        }
        let peak = max_y(&terrain);
        terrain.tool = SculptTool::Flatten;
        terrain.begin_stroke(Vec3::new(0.0, peak, 0.0), Vec3::Y, Vec3::NEG_Y);
        for _ in 0..20 {
            terrain.sculpt_at(Vec3::ZERO, Vec3::ZERO, 0.05, false);
        }
        let center = Vec3::ZERO;
        let flatten_height = terrain
            .mesh
            .vertices
            .iter()
            .filter(|vertex| {
                Vec3::new(vertex.position[0], 0.0, vertex.position[2]).distance(center) < 1.2
            })
            .map(|vertex| vertex.position[1])
            .fold(0.0f32, |max, value| max.max(value));
        assert!(
            flatten_height <= peak + 0.05,
            "flatten plane should not keep raising, peak {peak}, {flatten_height}"
        );
        terrain.end_stroke();

        terrain.tool = SculptTool::Move;
        terrain.begin_stroke(Vec3::ZERO, Vec3::Y, Vec3::NEG_Y);
        let captured = terrain.move_vertices.len();
        assert!(captured > 0);
        let tracked = terrain
            .move_vertices
            .iter()
            .max_by(|left, right| left.1.total_cmp(&right.1))
            .map(|(index, _)| *index as usize)
            .expect("move vertex");
        let before = Vec3::from_array(terrain.mesh.vertices[tracked].position);
        for _ in 0..8 {
            terrain.sculpt_at(
                Vec3::new(0.5, 0.0, 0.0),
                Vec3::new(0.5, 0.0, 0.0),
                0.05,
                false,
            );
        }
        let after = Vec3::from_array(terrain.mesh.vertices[tracked].position);
        assert!(after.distance(before) > 0.1);
        terrain.end_stroke();
    }

    #[test]
    fn interior_edge_split_preserves_manifold_and_winding() {
        let mut terrain = TerrainComponent::new_flat(4.0, 4.0, 4, 4);
        assert_eq!(terrain.mesh.find_edge_triangles(12, 13).len(), 2);
        assert!(!terrain.split_edge(0, 1));
        assert_eq!(terrain.mesh.vertices.len(), 25);
        assert!(terrain.split_edge(12, 13));
        assert_eq!(terrain.mesh.vertices.len(), 26);
        assert_eq!(terrain.mesh.alive_triangle_count(), 34);
        terrain.mesh.validate_watertight_manifold().unwrap();
        for (index, _) in terrain.mesh.triangles.iter().enumerate() {
            if terrain.mesh.tri_alive.get(index).copied().unwrap_or(false) {
                assert!(terrain.mesh.triangle_normal(index).dot(Vec3::Y) > 0.99);
            }
        }
    }

    #[test]
    fn edge_flip_preserves_winding_and_manifold() {
        let mut terrain = TerrainComponent::new_flat(2.0, 2.0, 1, 1);
        assert_eq!(terrain.mesh.find_edge_triangles(1, 2).len(), 2);
        assert!(terrain.mesh.find_edge_triangles(0, 3).is_empty());
        assert!(terrain.flip_edge(1, 2));
        terrain.mesh.validate_watertight_manifold().unwrap();
        assert_eq!(terrain.mesh.find_edge_triangles(0, 3).len(), 2);
        for (index, _) in terrain.mesh.triangles.iter().enumerate() {
            assert!(terrain.mesh.triangle_normal(index).dot(Vec3::Y) > 0.99);
        }
    }

    #[test]
    fn strict_edge_collapse_preserves_manifold_and_reduces_triangles() {
        let mut terrain = TerrainComponent::new_flat(8.0, 8.0, 8, 8);
        let a = 4 * 9 + 4;
        let b = a + 1;
        let before = terrain.mesh.alive_triangle_count();
        let midpoint = (Vec3::from_array(terrain.mesh.vertices[a].position)
            + Vec3::from_array(terrain.mesh.vertices[b].position))
            * 0.5;
        assert_eq!(
            terrain.mesh.find_edge_triangles(a as u32, b as u32).len(),
            2
        );
        assert!(terrain.collapse_edge(a as u32, b as u32));
        terrain.mesh.validate_watertight_manifold().unwrap();
        assert_eq!(terrain.mesh.alive_triangle_count(), before - 2);
        assert!(!terrain.mesh.vert_alive[b]);
        assert!(Vec3::from_array(terrain.mesh.vertices[a].position).distance(midpoint) < 1.0e-6);
    }

    #[test]
    fn aggressive_remeshing_stays_watertight_after_every_stamp() {
        let _guard = remesh_stress_lock();
        let mut terrain = flat();
        terrain.dynamic_remesh = true;
        terrain.detail_size = 0.3;
        terrain.max_triangles = MAX_TERRAIN_TRIANGLES;
        let initial_triangles = terrain.mesh.alive_triangle_count();
        let validate = |terrain: &TerrainComponent, stage: &str| {
            terrain
                .mesh
                .validate_watertight_manifold()
                .unwrap_or_else(|error| {
                    panic!("watertight manifold failed after {stage}: {error}")
                });
        };
        for step in 0..60 {
            let phase = step as f32 * 0.37;
            let x = 17.0 * (phase * 0.9).sin();
            let z = 13.0 * (phase * 1.3).cos();
            let ray = Ray {
                origin: Vec3::new(x, 100.0, z),
                direction: Vec3::NEG_Y,
            };
            let (hit_pos, hit_normal) = terrain
                .raycast_local(ray)
                .map(|hit| (hit.1, hit.2))
                .unwrap_or((Vec3::new(x, 0.0, z), Vec3::Y));
            terrain.tool = SculptTool::SculptN;
            terrain.brush_radius = 2.2 + (step % 5) as f32 * 0.35;
            terrain.brush_strength = 2.6;
            let invert = step % 4 == 3;
            terrain.sculpt_at(hit_pos, Vec3::new(0.12, 0.04, -0.08), 0.06, invert);
            validate(&terrain, &format!("SculptN stamp {step}"));
            terrain.end_stroke();
            validate(&terrain, &format!("SculptN compaction {step}"));

            if step % 6 == 0 {
                let extra_tool = match (step / 6) % 3 {
                    0 => SculptTool::Smooth,
                    1 => SculptTool::Flatten,
                    _ => SculptTool::Pinch,
                };
                let ray = Ray {
                    origin: Vec3::new(x, 100.0, z),
                    direction: Vec3::NEG_Y,
                };
                let (extra_hit, extra_normal) = terrain
                    .raycast_local(ray)
                    .map(|hit| (hit.1, hit.2))
                    .unwrap_or((hit_pos, hit_normal));
                terrain.tool = extra_tool;
                terrain.brush_radius = 3.0;
                if extra_tool == SculptTool::Flatten {
                    terrain.begin_stroke(extra_hit, extra_normal, Vec3::NEG_Y);
                }
                terrain.sculpt_at(extra_hit, Vec3::new(-0.1, -0.05, 0.08), 0.05, false);
                validate(&terrain, &format!("{extra_tool:?} stamp {step}"));
                terrain.end_stroke();
                validate(&terrain, &format!("{extra_tool:?} compaction {step}"));
            }
        }
        let final_triangles = terrain.mesh.alive_triangle_count();
        assert!(
            final_triangles > initial_triangles + 100,
            "remeshing should actively add triangles: {initial_triangles} -> {final_triangles}"
        );
    }

    #[test]
    fn plateau_sculpt_n_keeps_a_wide_cap_without_needle_thinning() {
        let _guard = remesh_stress_lock();
        let mut terrain = flat();
        terrain.detail_size = 0.35;
        terrain.brush_radius = 4.0;
        terrain.brush_strength = 1.0;
        terrain.brush_hardness = 0.55;
        terrain.dynamic_remesh = true;
        terrain.auto_decimate_flat = true;
        for step in 0..35 {
            terrain.sculpt_at(Vec3::ZERO, Vec3::ZERO, 1.0 / 30.0, false);
            terrain
                .mesh
                .validate_watertight_manifold()
                .unwrap_or_else(|error| panic!("watertight failed after SculptN {step}: {error}"));
        }
        terrain.end_stroke();
        terrain.mesh.validate_watertight_manifold().unwrap();
        let peak = max_y(&terrain);
        assert!(peak > 0.6, "expected a raised plateau, got {peak}");
        let elevated_radius = terrain
            .mesh
            .vertices
            .iter()
            .filter(|vertex| !vertex.is_boundary)
            .filter(|vertex| vertex.position[1] >= peak * 0.5)
            .map(|vertex| Vec3::new(vertex.position[0], 0.0, vertex.position[2]).length())
            .fold(0.0f32, f32::max);
        let diameter = elevated_radius * 2.0;
        let required = 0.55 * (2.0 * terrain.brush_radius);
        assert!(
            diameter >= required,
            "plateau width {diameter} should stay above {required} (peak {peak})"
        );
    }

    #[test]
    fn flattening_a_detailed_hill_auto_decimates_flat_triangles() {
        let _guard = remesh_stress_lock();
        let mut terrain = flat();
        terrain.detail_size = 0.35;
        terrain.brush_radius = 4.0;
        terrain.brush_strength = 2.4;
        terrain.brush_hardness = 0.0;
        terrain.dynamic_remesh = true;
        terrain.auto_decimate_flat = false;
        let base_triangles = terrain.mesh.alive_triangle_count();
        for step in 0..42 {
            let angle = step as f32 * 0.71;
            let radius = 1.6 * (step as f32 * 0.37).sin().abs();
            let x = angle.cos() * radius;
            let z = angle.sin() * radius;
            let hit = terrain
                .raycast_local(Ray {
                    origin: Vec3::new(x, 80.0, z),
                    direction: Vec3::NEG_Y,
                })
                .map(|hit| hit.1)
                .unwrap_or(Vec3::new(x, 0.0, z));
            terrain.sculpt_at(hit, Vec3::ZERO, 0.12, step % 5 == 3);
        }
        terrain.mesh.validate_watertight_manifold().unwrap();
        let detailed_triangles = terrain.mesh.alive_triangle_count();
        assert!(
            detailed_triangles > base_triangles + 200,
            "sculpting should create real detail: {base_triangles} -> {detailed_triangles}"
        );

        terrain.auto_decimate_flat = true;
        terrain.tool = SculptTool::Flatten;
        terrain.brush_radius = 6.0;
        terrain.brush_strength = 2.8;
        terrain.dynamic_remesh = true;
        terrain.begin_stroke(Vec3::ZERO, Vec3::Y, Vec3::NEG_Y);
        terrain.flatten_plane = Some((Vec3::ZERO, Vec3::Y));
        for step in 0..25 {
            let angle = step as f32 * 0.55;
            let radius = 1.4;
            let x = angle.cos() * radius;
            let z = angle.sin() * radius;
            let hit = terrain
                .raycast_local(Ray {
                    origin: Vec3::new(x, 80.0, z),
                    direction: Vec3::NEG_Y,
                })
                .map(|hit| hit.1)
                .unwrap_or(Vec3::new(x, 0.0, z));
            terrain.sculpt_at(hit, Vec3::ZERO, 0.18, false);
            terrain
                .mesh
                .validate_watertight_manifold()
                .unwrap_or_else(|error| panic!("watertight failed after Flatten {step}: {error}"));
        }
        terrain.end_stroke();
        terrain.mesh.validate_watertight_manifold().unwrap();
        let flattened_triangles = terrain.mesh.alive_triangle_count();
        assert!(
            flattened_triangles + 150 < detailed_triangles,
            "flattening should collapse redundant triangles: {detailed_triangles} -> {flattened_triangles}"
        );
    }

    #[test]
    fn whole_terrain_optimize_reduces_flat_triangles_and_keeps_a_sharp_hill() {
        let _guard = remesh_stress_lock();
        let mut terrain = TerrainComponent::new_flat(16.0, 16.0, 64, 64);
        terrain.detail_size = 0.25;
        terrain.brush_radius = 1.6;
        terrain.brush_strength = 4.0;
        terrain.brush_hardness = 0.0;
        terrain.dynamic_remesh = false;
        terrain.auto_decimate_flat = false;
        for _ in 0..26 {
            terrain.sculpt_at(Vec3::ZERO, Vec3::ZERO, 0.12, false);
        }
        let peak_before = max_y(&terrain);
        assert!(peak_before > 1.0, "expected a tall hill, got {peak_before}");
        let before = terrain.mesh.alive_triangle_count();
        let collapsed = terrain.optimize_flat_mesh();
        terrain.mesh.validate_watertight_manifold().unwrap();
        let after = terrain.mesh.alive_triangle_count();
        assert!(collapsed > 0, "optimize should collapse flat edges");
        assert!(
            after + 300 < before,
            "whole-terrain optimize should reduce flat triangles: {before} -> {after}"
        );
        let peak_after = max_y(&terrain);
        assert!(
            peak_after >= peak_before * 0.85,
            "sharp hill should survive optimization: {peak_before} -> {peak_after}"
        );
        let near_peak = terrain.mesh.vertices.iter().any(|vertex| {
            let xz = Vec3::new(vertex.position[0], 0.0, vertex.position[2]).length();
            xz < 2.5 && vertex.position[1] >= peak_before * 0.5
        });
        assert!(near_peak, "the sculpted hill shape should remain intact");
    }

    #[test]
    fn raycast_and_ten_stamps_stay_interactive_in_debug() {
        let _guard = remesh_stress_lock();
        let mut terrain = flat();
        terrain.detail_size = 0.5;
        terrain.brush_radius = 3.0;
        let start = Instant::now();
        for _ in 0..10 {
            let hit = terrain
                .raycast_local(Ray {
                    origin: Vec3::new(0.2, 20.0, 0.2),
                    direction: Vec3::NEG_Y,
                })
                .expect("terrain hit");
            terrain.sculpt_at(hit.1, Vec3::ZERO, 1.0 / 30.0, false);
        }
        let elapsed = start.elapsed();
        assert!(
            elapsed.as_millis() < 100,
            "ten live stamps took {elapsed:?}"
        );
        assert!(max_y(&terrain) > 0.0);
    }

    fn pull_and_weld_overhang(terrain: &mut TerrainComponent) -> Option<Vec3> {
        let mut seed = None;
        for _ in 0..16 {
            let (_, hit, _, triangle) = roof_hit(terrain, -2.0, 0.0)?;
            if hit.y <= terrain.merge_distance * 0.90 {
                seed = Some((hit, triangle));
                break;
            }
            terrain.sculpt_at(hit, Vec3::ZERO, 0.08, false);
        }
        let (hit, triangle) = seed?;
        let roi = terrain.mesh.collect_geodesic_roi(
            triangle,
            hit,
            terrain.brush_radius,
            terrain.brush_radius * 1.9,
        );
        let merge_dist = terrain.merge_distance.max(terrain.detail_size * 0.85);
        terrain
            .mesh
            .try_weld_colliding_surfaces(
                &roi,
                triangle,
                hit,
                terrain.brush_radius,
                merge_dist,
                terrain.detail_size,
            )
            .then_some(Vec3::new(hit.x, hit.y * 0.5, hit.z))
    }

    #[test]
    fn geodesic_roi_keeps_floor_stationary_when_pulling_overhang_tip() {
        let mut terrain = folded_overhang_terrain();
        terrain.mesh.validate_watertight_manifold().unwrap();
        assert_eq!(euler_characteristic(&terrain.mesh), 1);

        let (_, initial_hit, initial_normal, _) = roof_hit(&terrain, -2.0, 0.0).expect("roof hit");
        assert!(
            initial_normal.dot(Vec3::NEG_Y) > 0.85,
            "folded roof should face downward, normal {initial_normal:?}"
        );
        let floor_vertices: Vec<(usize, [f32; 3])> = terrain
            .mesh
            .vertices
            .iter()
            .enumerate()
            .filter(|(index, vertex)| {
                terrain
                    .mesh
                    .vert_alive
                    .get(*index)
                    .copied()
                    .unwrap_or(false)
                    && vertex.position[1].abs() < 1.0e-5
                    && vertex.position[0] > -3.5
                    && vertex.position[0] < -0.5
                    && vertex.position[2].abs() < 1.5
            })
            .map(|(index, vertex)| (index, vertex.position))
            .collect();
        assert!(!floor_vertices.is_empty(), "expected floor beneath roof");

        for _ in 0..6 {
            let (_, hit, _, _) = roof_hit(&terrain, -2.0, 0.0).expect("roof hit");
            terrain.sculpt_at(hit, Vec3::ZERO, 0.08, false);
        }

        let (_, final_hit, _, _) = roof_hit(&terrain, -2.0, 0.0).expect("roof hit");
        assert!(
            final_hit.y < initial_hit.y - 0.35,
            "overhang tip should move down, {} -> {}",
            initial_hit.y,
            final_hit.y
        );
        for (index, before) in floor_vertices {
            let after = terrain.mesh.vertices[index].position;
            assert!(
                (after[1] - before[1]).abs() < 1.0e-5,
                "floor vertex {index} moved vertically from {} to {}",
                before[1],
                after[1]
            );
        }
        terrain.mesh.validate_watertight_manifold().unwrap();
    }

    #[test]
    fn watertight_surface_weld_creates_genus_one_arch() {
        let _guard = remesh_stress_lock();
        let mut terrain = folded_overhang_terrain();
        terrain.mesh.validate_watertight_manifold().unwrap();
        assert_eq!(euler_characteristic(&terrain.mesh), 1);

        let seam = pull_and_weld_overhang(&mut terrain).expect("weld should succeed");
        assert!(seam.is_finite());
        terrain.mesh.validate_watertight_manifold().unwrap();
        assert_eq!(
            euler_characteristic(&terrain.mesh),
            -1,
            "welding an arch into a disk must produce genus 1 (chi = -1)"
        );
    }

    #[test]
    fn auto_merge_fuses_approaching_overhang_automatically() {
        let _guard = remesh_stress_lock();
        let mut terrain = folded_overhang_terrain();
        terrain.auto_merge_collisions = true;
        assert_eq!(euler_characteristic(&terrain.mesh), 1);
        for step in 0..10 {
            let Some((_, hit, _, _)) = roof_hit(&terrain, -2.0, 0.0) else {
                break;
            };
            terrain.sculpt_at(hit, Vec3::ZERO, 0.08, false);
            terrain
                .mesh
                .validate_watertight_manifold()
                .unwrap_or_else(|error| panic!("watertight failed after stamp {step}: {error}"));
        }
        assert_eq!(
            euler_characteristic(&terrain.mesh),
            -1,
            "automatic merge should fuse the approaching overhang into a genus-1 arch"
        );
    }

    #[test]
    fn post_weld_sculpting_stays_watertight() {
        let _guard = remesh_stress_lock();
        let mut terrain = folded_overhang_terrain();
        let seam = pull_and_weld_overhang(&mut terrain).expect("weld should succeed");
        assert_eq!(euler_characteristic(&terrain.mesh), -1);
        terrain.auto_merge_collisions = true;
        terrain.dynamic_remesh = true;
        terrain.detail_size = 0.3;
        terrain.brush_radius = 2.0;
        terrain.brush_strength = 0.6;
        for step in 0..15 {
            let angle = step as f32 * 0.7;
            let x = seam.x + 0.35 * angle.cos();
            let z = seam.z + 0.35 * angle.sin();
            let hit = roof_hit(&terrain, x, z)
                .map(|hit| hit.1)
                .unwrap_or(Vec3::new(x, seam.y, z));
            terrain.tool = if step % 2 == 0 {
                SculptTool::SculptN
            } else {
                SculptTool::Smooth
            };
            terrain.sculpt_at(hit, Vec3::ZERO, 0.05, false);
            terrain
                .mesh
                .validate_watertight_manifold()
                .unwrap_or_else(|error| {
                    panic!("watertight failed after weld stamp {step}: {error}")
                });
        }
    }

    #[test]
    fn smooth_subdivides_and_rounds_a_sharp_ninety_degree_plateau_rim() {
        let _guard = remesh_stress_lock();
        let mut terrain = sharp_plateau_terrain();
        terrain.mesh.validate_watertight_manifold().unwrap();
        let tri_count_before = terrain.mesh.alive_triangle_count();
        let rim_region = |point: Vec3| {
            point.x >= 2.0 && point.y >= 0.5 && point.y <= 2.6 && point.z.abs() <= 3.2
        };
        let dihedral_before = max_dihedral_in_region(&terrain.mesh, rim_region);
        assert!(
            dihedral_before > 80.0,
            "expected a sharp 90-degree rim, got {dihedral_before}"
        );
        let rim_z = [-3.0f32, -1.5, 0.0, 1.5, 3.0];
        for step in 0..12 {
            let z = rim_z[step % rim_z.len()];
            terrain.sculpt_at(Vec3::new(3.0, 2.0, z), Vec3::ZERO, 1.0 / 30.0, false);
            terrain
                .mesh
                .validate_watertight_manifold()
                .unwrap_or_else(|error| panic!("watertight failed after Smooth {step}: {error}"));
        }
        terrain.end_stroke();
        terrain.mesh.validate_watertight_manifold().unwrap();
        let tri_count_after = terrain.mesh.alive_triangle_count();
        let dihedral_after = max_dihedral_in_region(&terrain.mesh, rim_region);
        assert!(
            tri_count_after > tri_count_before,
            "corner subdivision should add triangles: {tri_count_before} -> {tri_count_after}"
        );
        assert!(
            dihedral_after < 55.0,
            "smoothing should round the 90-degree rim: {dihedral_before} -> {dihedral_after}"
        );
    }

    #[test]
    fn strict_two_degree_qem_preserves_a_five_degree_curved_slope() {
        let _guard = remesh_stress_lock();
        let mut terrain = mixed_flat_slope_terrain();
        terrain.mesh.validate_watertight_manifold().unwrap();
        let flat_before = zone_triangle_count(&terrain.mesh, f32::NEG_INFINITY, -1.0);
        let slope_before = zone_triangle_count(&terrain.mesh, 1.5, f32::INFINITY);
        assert!(flat_before > 0 && slope_before > 0);
        let collapsed = terrain.optimize_flat_mesh();
        terrain.mesh.validate_watertight_manifold().unwrap();
        let flat_after = zone_triangle_count(&terrain.mesh, f32::NEG_INFINITY, -1.0);
        let slope_after = zone_triangle_count(&terrain.mesh, 1.5, f32::INFINITY);
        assert!(collapsed > 0, "flat zone should actually decimate");
        assert!(
            flat_after * 2 < flat_before,
            "flat-zone triangles should drop below 50%: {flat_before} -> {flat_after}"
        );
        assert_eq!(
            slope_after, slope_before,
            "the 5-degree curved slope must survive 2-degree flat decimation"
        );
    }
}
