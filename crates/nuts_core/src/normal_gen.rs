//! Local, deterministic normal-map generation.
//!
//! The generator is a deterministic multi-scale convolutional feature pyramid:
//! it estimates a perceptual height field, builds smoothed pyramid levels,
//! extracts Scharr gradients at each level and combines them into a
//! tangent-space normal map. No network or external service is involved.

use std::path::{Component, Path};

use glam::Vec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::assets::{entry_for_path, AssetEntry, ImportError, ASSETS_ROOT};

/// Parameters controlling [`generate_normal_map_rgba`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormalGenParams {
    /// Overall relief intensity (`0.1..=10.0`).
    #[serde(default = "default_strength")]
    pub strength: f32,
    /// High-frequency 3x3 Scharr grain weight (`0.0..=2.0`).
    #[serde(default = "default_micro_detail")]
    pub micro_detail_weight: f32,
    /// Medium-frequency octave weight (`0.0..=2.0`).
    #[serde(default = "default_meso_detail")]
    pub meso_detail_weight: f32,
    /// Broad structural bevel weight (`0.0..=2.0`).
    #[serde(default = "default_macro_bevel")]
    pub macro_bevel_weight: f32,
    /// Flip bright-is-high to dark-is-high.
    #[serde(default)]
    pub invert_height: bool,
    /// Sample across image borders instead of clamping at the edges.
    #[serde(default = "default_wrap_edges")]
    pub wrap_edges: bool,
}

fn default_strength() -> f32 {
    2.5
}

fn default_micro_detail() -> f32 {
    1.0
}

fn default_meso_detail() -> f32 {
    0.85
}

fn default_macro_bevel() -> f32 {
    0.70
}

fn default_wrap_edges() -> bool {
    true
}

impl Default for NormalGenParams {
    fn default() -> Self {
        Self {
            strength: 2.5,
            micro_detail_weight: 1.0,
            meso_detail_weight: 0.85,
            macro_bevel_weight: 0.70,
            invert_height: false,
            wrap_edges: true,
        }
    }
}

impl NormalGenParams {
    /// Return a copy with all weights clamped to their documented ranges.
    pub fn clamped(mut self) -> Self {
        self.strength = self.strength.clamp(0.1, 10.0);
        self.micro_detail_weight = self.micro_detail_weight.clamp(0.0, 2.0);
        self.meso_detail_weight = self.meso_detail_weight.clamp(0.0, 2.0);
        self.macro_bevel_weight = self.macro_bevel_weight.clamp(0.0, 2.0);
        self
    }
}

/// Errors produced while generating a normal-map asset.
#[derive(Debug, Error)]
pub enum NormalGenError {
    #[error("normal-map I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid normal-map source image: {0}")]
    Image(#[from] image::ImageError),
    #[error("the normal-map source must live under assets/: {0}")]
    OutsideAssets(String),
    #[error("the normal-map source is not a file: {0}")]
    NotAFile(String),
}

/// Generate a tangent-space RGBA8 normal map from tightly packed RGBA source
/// pixels. The result has exactly `width * height * 4` bytes.
///
/// A flat source produces the neutral tangent normal `[128, 128, 255, 255]`.
pub fn generate_normal_map_rgba(
    width: u32,
    height: u32,
    src_rgba: &[u8],
    params: &NormalGenParams,
) -> Vec<u8> {
    let width = width as usize;
    let height = height as usize;
    if width == 0 || height == 0 {
        return Vec::new();
    }

    let params = params.clamped();

    // Step 1: perceptual height field. Transparent pixels contribute no
    // relief, while opaque luminance drives the estimate.
    let mut heightfield = Vec::with_capacity(width * height);
    for index in 0..width * height {
        let offset = index * 4;
        let (red, green, blue, alpha) = if offset + 3 < src_rgba.len() {
            (
                src_rgba[offset] as f32 / 255.0,
                src_rgba[offset + 1] as f32 / 255.0,
                src_rgba[offset + 2] as f32 / 255.0,
                src_rgba[offset + 3] as f32 / 255.0,
            )
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };
        let mut value = (0.299 * red + 0.587 * green + 0.114 * blue) * alpha;
        if params.invert_height {
            value = 1.0 - value;
        }
        heightfield.push(value);
    }

    // Step 2: separable smoothed feature pyramid. H0 is the raw field, H1 is
    // the medium octave (radius 2), H2 is the broad structural octave (radius 5).
    let pyramid = [
        heightfield.clone(),
        blur_separable(&heightfield, width, height, 2, params.wrap_edges),
        blur_separable(&heightfield, width, height, 5, params.wrap_edges),
    ];

    let micro = params.micro_detail_weight;
    let meso = params.meso_detail_weight;
    let macro_bevel = params.macro_bevel_weight;
    let strength = params.strength;

    // Step 3: Scharr gradients at every pyramid scale, combined with the
    // convolutional feature weights, then reconstructed as tangent normals.
    let mut output = vec![0_u8; width * height * 4];
    for y in 0..height {
        for x in 0..width {
            let mut gradient_x = 0.0;
            let mut gradient_y = 0.0;
            let weights = [micro, meso, macro_bevel];
            for (level, weight) in weights.iter().enumerate() {
                let (gx, gy) =
                    scharr_gradient(&pyramid[level], width, height, x, y, params.wrap_edges);
                gradient_x += gx * weight;
                gradient_y += gy * weight;
            }

            let normal = Vec3::new(-gradient_x * strength, -gradient_y * strength, 1.0)
                .normalize_or(Vec3::Z);
            let encode = |value: f32| ((value * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            let offset = (y * width + x) * 4;
            output[offset] = encode(normal.x);
            output[offset + 1] = encode(normal.y);
            output[offset + 2] = encode(normal.z.clamp(0.5, 1.0));
            output[offset + 3] = 255;
        }
    }

    output
}

/// Generate a normal map next to an existing texture and return its catalog
/// entry.
///
/// The output is named `<stem>_normal.png`. If the source stem already ends in
/// `_normal`, `<stem>_ai.png` is used instead so the source is never
/// overwritten.
pub fn generate_normal_map_for_asset(
    project_root: &Path,
    texture_rel_path: &str,
    params: &NormalGenParams,
) -> Result<AssetEntry, NormalGenError> {
    let relative = Path::new(texture_rel_path);
    if relative.is_absolute()
        || relative
            .components()
            .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(NormalGenError::OutsideAssets(texture_rel_path.to_owned()));
    }

    let source_path = project_root.join(texture_rel_path);
    if !source_path.is_file() {
        return Err(NormalGenError::NotAFile(
            source_path.to_string_lossy().into_owned(),
        ));
    }

    let assets_root = project_root.join(ASSETS_ROOT);
    let parent = source_path
        .parent()
        .ok_or_else(|| NormalGenError::OutsideAssets(texture_rel_path.to_owned()))?;
    if !parent.starts_with(&assets_root) {
        return Err(NormalGenError::OutsideAssets(texture_rel_path.to_owned()));
    }

    let image = image::ImageReader::open(&source_path)?.decode()?.to_rgba8();
    let (width, height) = (image.width(), image.height());
    let normal_pixels = generate_normal_map_rgba(width, height, image.as_raw(), params);

    let stem = source_path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("texture");
    let output_name = if stem.to_ascii_lowercase().ends_with("_normal") {
        format!("{stem}_ai.png")
    } else {
        format!("{stem}_normal.png")
    };
    let output_path = parent.join(output_name);
    image::save_buffer_with_format(
        &output_path,
        &normal_pixels,
        width,
        height,
        image::ColorType::Rgba8,
        image::ImageFormat::Png,
    )?;

    entry_for_path(project_root, &output_path).map_err(NormalGenError::from_import)
}

impl NormalGenError {
    fn from_import(error: ImportError) -> Self {
        match error {
            ImportError::Io(error) => Self::Io(error),
            ImportError::Image(error) => Self::Image(error),
            ImportError::OutsideAssets(path) => Self::OutsideAssets(path),
            ImportError::NotAFile(path) => Self::NotAFile(path.to_string_lossy().into_owned()),
            other => Self::OutsideAssets(other.to_string()),
        }
    }
}

/// Separable Gaussian blur used by the feature pyramid.
fn blur_separable(
    source: &[f32],
    width: usize,
    height: usize,
    radius: usize,
    wrap_edges: bool,
) -> Vec<f32> {
    if radius == 0 {
        return source.to_vec();
    }

    let sigma = radius as f32 * 0.5;
    let mut kernel = Vec::with_capacity(radius * 2 + 1);
    let mut kernel_sum = 0.0;
    for offset in -(radius as isize)..=(radius as isize) {
        let x = offset as f32;
        let weight = (-0.5 * x * x / (sigma * sigma)).exp();
        kernel.push(weight);
        kernel_sum += weight;
    }
    for weight in &mut kernel {
        *weight /= kernel_sum;
    }

    let mut horizontal = vec![0.0; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut value = 0.0;
            for (index, weight) in kernel.iter().enumerate() {
                let sample_x = x as isize + index as isize - radius as isize;
                let sample_x = sample_coordinate(sample_x, width, wrap_edges);
                value += source[y * width + sample_x] * weight;
            }
            horizontal[y * width + x] = value;
        }
    }

    let mut output = vec![0.0; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut value = 0.0;
            for (index, weight) in kernel.iter().enumerate() {
                let sample_y = y as isize + index as isize - radius as isize;
                let sample_y = sample_coordinate(sample_y, height, wrap_edges);
                value += horizontal[sample_y * width + x] * weight;
            }
            output[y * width + x] = value;
        }
    }
    output
}

fn sample_coordinate(coordinate: isize, extent: usize, wrap_edges: bool) -> usize {
    if wrap_edges {
        coordinate.rem_euclid(extent as isize) as usize
    } else {
        coordinate.clamp(0, extent as isize - 1) as usize
    }
}

/// 3x3 Scharr gradient (normalized by 32) with wrap or clamp sampling.
fn scharr_gradient(
    source: &[f32],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    wrap_edges: bool,
) -> (f32, f32) {
    let mut gradient_x = 0.0;
    let mut gradient_y = 0.0;
    const GX: [[f32; 3]; 3] = [[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]];
    const GY: [[f32; 3]; 3] = [[-3.0, -10.0, -3.0], [0.0, 0.0, 0.0], [3.0, 10.0, 3.0]];
    for row in 0..3 {
        for column in 0..3 {
            let sample_x = x as isize + column as isize - 1;
            let sample_y = y as isize + row as isize - 1;
            let sample_x = sample_coordinate(sample_x, width, wrap_edges);
            let sample_y = sample_coordinate(sample_y, height, wrap_edges);
            let sample = source[sample_y * width + sample_x];
            gradient_x += sample * GX[row][column];
            gradient_y += sample * GY[row][column];
        }
    }
    (gradient_x / 32.0, gradient_y / 32.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::AssetKind;
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temporary_root(test_name: &str) -> PathBuf {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "nuts_normal_gen_{test_name}_{}_{}",
            std::process::id(),
            unique
        ))
    }

    fn flat_rgba(width: u32, height: u32, color: [u8; 4]) -> Vec<u8> {
        color
            .iter()
            .copied()
            .cycle()
            .take((width * height * 4) as usize)
            .collect()
    }

    #[test]
    fn flat_images_produce_neutral_tangent_normals() {
        let params = NormalGenParams::default();
        let pixels = flat_rgba(8, 6, [190, 120, 60, 255]);
        let normal = generate_normal_map_rgba(8, 6, &pixels, &params);
        assert_eq!(normal.len(), 8 * 6 * 4);
        for pixel in normal.chunks_exact(4) {
            assert_eq!(pixel, [128, 128, 255, 255]);
        }
    }

    #[test]
    fn contrast_pattern_creates_gradients_and_invert_flips_them() {
        let width = 8;
        let height = 8;
        let mut pixels = Vec::new();
        for _y in 0..height {
            for x in 0..width {
                let value = if x < width / 2 { 0 } else { 255 };
                pixels.extend_from_slice(&[value, value, value, 255]);
            }
        }

        let params = NormalGenParams::default();
        let normal = generate_normal_map_rgba(width, height, &pixels, &params);
        let offset = ((4 * width as usize) + 3) * 4;
        assert!(
            normal[offset] < 128,
            "bright pixels to the right of dark pixels must tilt the normal left"
        );

        let inverted = NormalGenParams {
            invert_height: true,
            ..params
        };
        let normal = generate_normal_map_rgba(width, height, &pixels, &inverted);
        assert!(
            normal[offset] > 128,
            "invert_height must flip the horizontal gradient"
        );
    }

    #[test]
    fn parameters_are_clamped_and_defaults_are_stable() {
        let params = NormalGenParams::default();
        assert_eq!(params.strength, 2.5);
        assert_eq!(params.micro_detail_weight, 1.0);
        assert_eq!(params.meso_detail_weight, 0.85);
        assert_eq!(params.macro_bevel_weight, 0.70);
        assert!(!params.invert_height);
        assert!(params.wrap_edges);

        let clamped = NormalGenParams {
            strength: -5.0,
            micro_detail_weight: 9.0,
            ..params
        }
        .clamped();
        assert_eq!(clamped.strength, 0.1);
        assert_eq!(clamped.micro_detail_weight, 2.0);
    }

    #[test]
    fn generate_normal_map_for_asset_writes_next_to_the_texture() {
        let root = temporary_root("asset");
        let textures = root.join("assets/textures");
        fs::create_dir_all(&textures).expect("create textures");
        let source = textures.join("brick.png");
        let image = image::RgbaImage::from_pixel(6, 4, image::Rgba([120, 80, 40, 255]));
        image.save(&source).expect("save source");

        let params = NormalGenParams::default();
        let entry = generate_normal_map_for_asset(&root, "assets/textures/brick.png", &params)
            .expect("generate asset");
        assert_eq!(entry.kind, AssetKind::Texture2D);
        assert_eq!(entry.name, "brick_normal.png");
        assert_eq!(entry.parent_folder, "assets/textures");
        assert_eq!(entry.relative_path, "assets/textures/brick_normal.png");
        assert!(root.join(&entry.relative_path).is_file());

        let catalog = crate::assets::AssetCatalog::scan(&root);
        assert!(catalog.find(&entry.relative_path).is_some());

        // Regenerating from a normal-map source must not overwrite it.
        let normal_entry =
            generate_normal_map_for_asset(&root, &entry.relative_path, &params).expect("regen");
        assert_eq!(normal_entry.name, "brick_normal_ai.png");
        assert!(root.join(&normal_entry.relative_path).is_file());

        assert!(matches!(
            generate_normal_map_for_asset(&root, "assets/../escape.png", &params),
            Err(NormalGenError::OutsideAssets(_))
        ));

        fs::remove_dir_all(root).ok();
    }
}
