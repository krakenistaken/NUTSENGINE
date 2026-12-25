//! Visual asset thumbnails for the Assets browser.
//!
//! Textures are decoded and composited over a checkerboard, OBJ models are
//! rendered with a tiny CPU z-buffer rasterizer from a 3/4 view, and folders,
//! scenes, scripts and unknown files get crisp generated icons. Every result is
//! uploaded once as an [`egui::TextureHandle`] and cached by asset path.

use std::collections::HashMap;
use std::path::Path;

use glam::Vec3;
use nuts_core::{
    load_character_cached, AssetEntry, AssetKind, CharacterAsset, EmitterShape, MaterialAsset,
    MeshAsset, ShadingModel,
};

/// Edge length of every generated thumbnail, in pixels.
const THUMB_SIZE: usize = 96;

/// Lazily generated thumbnails and parsed meshes shared by the Assets tab.
#[derive(Default)]
pub(crate) struct ThumbnailCache {
    textures: HashMap<String, egui::TextureHandle>,
    meshes: HashMap<String, Option<MeshAsset>>,
    dimensions: HashMap<String, Option<(u32, u32)>>,
}

impl ThumbnailCache {
    /// Drop every cached thumbnail and parsed mesh (after a refresh/import).
    pub(crate) fn clear(&mut self) {
        self.textures.clear();
        self.meshes.clear();
        self.dimensions.clear();
    }

    /// Parse (once) and return one OBJ or static FBX model.
    pub(crate) fn mesh(&mut self, path: &str) -> Option<&MeshAsset> {
        if !self.meshes.contains_key(path) {
            let loaded = MeshAsset::load_from_file(Path::new(path)).ok();
            self.meshes.insert(path.to_owned(), loaded);
        }
        self.meshes.get(path).and_then(|mesh| mesh.as_ref())
    }

    /// Pixel dimensions of a texture, read from the image header once.
    pub(crate) fn texture_dimensions(&mut self, path: &str) -> Option<(u32, u32)> {
        if !self.dimensions.contains_key(path) {
            let dimensions = image::image_dimensions(Path::new(path)).ok();
            self.dimensions.insert(path.to_owned(), dimensions);
        }
        self.dimensions.get(path).copied().flatten()
    }

    /// Invalidate the generated material sphere preview after editing.
    pub(crate) fn invalidate_material(&mut self, path: &str) {
        self.textures.remove(&format!("material:{path}"));
    }

    /// Invalidate the generated character preview after editing.
    pub(crate) fn invalidate_character(&mut self, path: &str) {
        self.textures.remove(&format!("character:{path}"));
    }

    /// Thumbnail for an asset tile, generating and caching it on first use.
    pub(crate) fn thumbnail(
        &mut self,
        ctx: &egui::Context,
        entry: &AssetEntry,
    ) -> Option<&egui::TextureHandle> {
        let key = match entry.kind {
            AssetKind::Folder => "icon:folder".to_owned(),
            AssetKind::Scene => "icon:scene".to_owned(),
            AssetKind::Script => "icon:script".to_owned(),
            AssetKind::Other => "icon:other".to_owned(),
            AssetKind::Model3D => format!("model:{}", entry.relative_path),
            AssetKind::Character => format!("character:{}", entry.relative_path),
            AssetKind::Texture2D => format!("texture:{}", entry.relative_path),
            AssetKind::ParticleEffect => format!("particles:{}", entry.relative_path),
            AssetKind::Prefab => "icon:prefab".to_owned(),
            AssetKind::Material => format!("material:{}", entry.relative_path),
            AssetKind::Animator => "icon:animator".to_owned(),
        };

        if !self.textures.contains_key(&key) {
            let image = match entry.kind {
                AssetKind::Model3D => self.mesh(&entry.relative_path).map(render_model_thumbnail),
                AssetKind::Character => load_character_cached(Path::new("."), &entry.relative_path)
                    .ok()
                    .map(|character| character_thumbnail(&character)),
                AssetKind::Texture2D => texture_thumbnail(Path::new(&entry.relative_path)),
                AssetKind::ParticleEffect => particle_thumbnail(Path::new(&entry.relative_path)),
                AssetKind::Material => material_thumbnail(Path::new(&entry.relative_path)),
                other => Some(icon_image(other)),
            };
            let image = image.unwrap_or_else(|| icon_image(AssetKind::Other));
            let texture = ctx.load_texture(key.clone(), image, egui::TextureOptions::LINEAR);
            self.textures.insert(key.clone(), texture);
        }

        self.textures.get(&key)
    }
}

type Pixel = [u8; 4];

fn canvas() -> Vec<Pixel> {
    vec![[0, 0, 0, 0]; THUMB_SIZE * THUMB_SIZE]
}

fn to_color_image(pixels: Vec<Pixel>) -> egui::ColorImage {
    let bytes: Vec<u8> = pixels.into_iter().flatten().collect();
    egui::ColorImage::from_rgba_unmultiplied([THUMB_SIZE, THUMB_SIZE], &bytes)
}

/// Blend `color` over one pixel.
fn blend(pixels: &mut [Pixel], x: i32, y: i32, color: Pixel) {
    if x < 0 || y < 0 || x >= THUMB_SIZE as i32 || y >= THUMB_SIZE as i32 {
        return;
    }
    let alpha = color[3] as f32 / 255.0;
    if alpha <= 0.0 {
        return;
    }
    let index = y as usize * THUMB_SIZE + x as usize;
    let destination = &mut pixels[index];
    for channel in 0..3 {
        destination[channel] = (color[channel] as f32 * alpha
            + destination[channel] as f32 * (1.0 - alpha))
            .round()
            .clamp(0.0, 255.0) as u8;
    }
    destination[3] = 255;
}

fn fill_rect(pixels: &mut [Pixel], x0: i32, y0: i32, x1: i32, y1: i32, color: Pixel) {
    for y in y0..y1 {
        for x in x0..x1 {
            blend(pixels, x, y, color);
        }
    }
}

fn fill_triangle(pixels: &mut [Pixel], a: (f32, f32), b: (f32, f32), c: (f32, f32), color: Pixel) {
    let area = (b.0 - a.0) * (c.1 - a.1) - (c.0 - a.0) * (b.1 - a.1);
    if area.abs() < 1.0e-6 {
        return;
    }

    let min_x = a.0.min(b.0).min(c.0).floor().max(0.0) as i32;
    let max_x = a.0.max(b.0).max(c.0).ceil().min(THUMB_SIZE as f32 - 1.0) as i32;
    let min_y = a.1.min(b.1).min(c.1).floor().max(0.0) as i32;
    let max_y = a.1.max(b.1).max(c.1).ceil().min(THUMB_SIZE as f32 - 1.0) as i32;

    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            let w0 = ((b.0 - px) * (c.1 - py) - (c.0 - px) * (b.1 - py)) / area;
            let w1 = ((c.0 - px) * (a.1 - py) - (a.0 - px) * (c.1 - py)) / area;
            let w2 = 1.0 - w0 - w1;
            if w0 >= -0.002 && w1 >= -0.002 && w2 >= -0.002 {
                blend(pixels, x, y, color);
            }
        }
    }
}

fn fill_quad(
    pixels: &mut [Pixel],
    a: (f32, f32),
    b: (f32, f32),
    c: (f32, f32),
    d: (f32, f32),
    color: Pixel,
) {
    fill_triangle(pixels, a, b, c, color);
    fill_triangle(pixels, a, c, d, color);
}

fn fill_circle(pixels: &mut [Pixel], cx: f32, cy: f32, radius: f32, color: Pixel) {
    let min_x = (cx - radius).floor().max(0.0) as i32;
    let max_x = (cx + radius).ceil().min(THUMB_SIZE as f32 - 1.0) as i32;
    let min_y = (cy - radius).floor().max(0.0) as i32;
    let max_y = (cy + radius).ceil().min(THUMB_SIZE as f32 - 1.0) as i32;
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let dx = x as f32 + 0.5 - cx;
            let dy = y as f32 + 0.5 - cy;
            if dx * dx + dy * dy <= radius * radius {
                blend(pixels, x, y, color);
            }
        }
    }
}

fn draw_line(pixels: &mut [Pixel], a: (f32, f32), b: (f32, f32), width: f32, color: Pixel) {
    let steps = ((b.0 - a.0).abs().max((b.1 - a.1).abs()) / 0.75)
        .ceil()
        .max(1.0) as usize;
    for step in 0..=steps {
        let t = step as f32 / steps as f32;
        fill_circle(
            pixels,
            a.0 + (b.0 - a.0) * t,
            a.1 + (b.1 - a.1) * t,
            width * 0.5,
            color,
        );
    }
}

/// Generated 96×96 icon for folders, scenes, scripts and generic files.
fn icon_image(kind: AssetKind) -> egui::ColorImage {
    let mut pixels = canvas();
    match kind {
        AssetKind::Folder => folder_icon(&mut pixels),
        AssetKind::Scene => scene_icon(&mut pixels),
        AssetKind::Prefab => prefab_icon(&mut pixels),
        AssetKind::Script => script_icon(&mut pixels),
        _ => other_icon(&mut pixels),
    }
    to_color_image(pixels)
}

fn folder_icon(pixels: &mut [Pixel]) {
    // Tab, then the body with a lighter top edge.
    fill_rect(pixels, 16, 26, 48, 38, [208, 158, 52, 255]);
    fill_rect(pixels, 13, 33, 83, 75, [228, 178, 62, 255]);
    fill_rect(pixels, 13, 33, 83, 41, [246, 204, 96, 255]);
    fill_rect(pixels, 20, 48, 76, 52, [212, 160, 50, 255]);
    draw_line(
        pixels,
        (13.0, 33.0),
        (83.0, 33.0),
        2.0,
        [255, 226, 150, 255],
    );
    draw_line(pixels, (13.0, 74.0), (83.0, 74.0), 2.0, [176, 126, 36, 255]);
}

fn scene_icon(pixels: &mut [Pixel]) {
    let top = (48.0, 18.0);
    let right = (78.0, 34.0);
    let center = (48.0, 50.0);
    let left = (18.0, 34.0);
    let bottom_right = (78.0, 64.0);
    let bottom = (48.0, 80.0);
    let bottom_left = (18.0, 64.0);

    fill_quad(pixels, top, right, center, left, [126, 186, 246, 255]);
    fill_quad(
        pixels,
        center,
        right,
        bottom_right,
        bottom,
        [66, 118, 190, 255],
    );
    fill_quad(
        pixels,
        left,
        center,
        bottom,
        bottom_left,
        [92, 148, 218, 255],
    );

    let outline = [206, 228, 252, 255];
    draw_line(pixels, top, right, 2.0, outline);
    draw_line(pixels, top, left, 2.0, outline);
    draw_line(pixels, right, center, 2.0, outline);
    draw_line(pixels, left, center, 2.0, outline);
    draw_line(pixels, center, bottom, 2.0, outline);
    draw_line(pixels, right, bottom_right, 2.0, outline);
    draw_line(pixels, left, bottom_left, 2.0, outline);
    draw_line(pixels, bottom_right, bottom, 2.0, outline);
    draw_line(pixels, bottom_left, bottom, 2.0, outline);
}

/// Generated icon for reusable entity subtrees: a cyan cube on a stack plate.
fn prefab_icon(pixels: &mut [Pixel]) {
    fill_rect(pixels, 14, 16, 82, 78, [28, 48, 62, 255]);
    fill_rect(pixels, 18, 20, 78, 74, [42, 76, 96, 255]);
    fill_rect(pixels, 22, 24, 74, 70, [34, 62, 80, 255]);

    let top = (48.0, 28.0);
    let right = (72.0, 41.0);
    let center = (48.0, 54.0);
    let left = (24.0, 41.0);
    let bottom_right = (72.0, 59.0);
    let bottom = (48.0, 72.0);
    let bottom_left = (24.0, 59.0);

    fill_quad(pixels, top, right, center, left, [128, 224, 246, 255]);
    fill_quad(
        pixels,
        center,
        right,
        bottom_right,
        bottom,
        [58, 150, 190, 255],
    );
    fill_quad(
        pixels,
        left,
        center,
        bottom,
        bottom_left,
        [86, 190, 215, 255],
    );

    let outline = [196, 240, 252, 255];
    draw_line(pixels, top, right, 2.0, outline);
    draw_line(pixels, top, left, 2.0, outline);
    draw_line(pixels, right, center, 2.0, outline);
    draw_line(pixels, left, center, 2.0, outline);
    draw_line(pixels, center, bottom, 2.0, outline);
    draw_line(pixels, right, bottom_right, 2.0, outline);
    draw_line(pixels, left, bottom_left, 2.0, outline);
    draw_line(pixels, bottom_right, bottom, 2.0, outline);
    draw_line(pixels, bottom_left, bottom, 2.0, outline);

    // Hierarchy stack badge.
    fill_rect(pixels, 60, 64, 84, 84, [22, 34, 44, 255]);
    for (index, color) in [
        [172, 232, 246, 255],
        [120, 200, 224, 255],
        [80, 168, 196, 255],
    ]
    .into_iter()
    .enumerate()
    {
        let y = 68 + index as i32 * 5;
        fill_rect(pixels, 64, y, 80, y + 3, color);
    }
}

fn script_icon(pixels: &mut [Pixel]) {
    // Page with a folded corner.
    fill_rect(pixels, 24, 16, 72, 80, [38, 58, 46, 255]);
    fill_rect(pixels, 27, 19, 69, 77, [54, 82, 64, 255]);
    fill_triangle(
        pixels,
        (58.0, 19.0),
        (69.0, 30.0),
        (58.0, 30.0),
        [34, 54, 42, 255],
    );
    for y in [38, 48, 58] {
        draw_line(
            pixels,
            (33.0, y as f32),
            (63.0, y as f32),
            3.0,
            [128, 222, 156, 255],
        );
    }
    draw_line(
        pixels,
        (33.0, 68.0),
        (50.0, 68.0),
        3.0,
        [128, 222, 156, 255],
    );

    // Lua crescent.
    fill_circle(pixels, 66.0, 64.0, 15.0, [96, 210, 130, 255]);
    fill_circle(pixels, 72.0, 60.0, 12.0, [54, 82, 64, 255]);
}

fn other_icon(pixels: &mut [Pixel]) {
    fill_rect(pixels, 24, 16, 72, 80, [62, 66, 76, 255]);
    fill_rect(pixels, 27, 19, 69, 77, [78, 84, 96, 255]);
    fill_triangle(
        pixels,
        (58.0, 19.0),
        (69.0, 30.0),
        (58.0, 30.0),
        [54, 58, 68, 255],
    );
    for y in [40, 50, 60, 70] {
        draw_line(
            pixels,
            (33.0, y as f32),
            (63.0, y as f32),
            3.0,
            [122, 128, 142, 255],
        );
    }
}

/// Decode a texture, fit it into 96×96 and composite it over a checkerboard.
fn texture_thumbnail(path: &Path) -> Option<egui::ColorImage> {
    let image = image::open(path).ok()?.to_rgba8();
    let (width, height) = image.dimensions();
    let scale = (THUMB_SIZE as f32 / width.max(height).max(1) as f32).min(1.0);
    let target_width = ((width as f32 * scale).round() as u32).max(1);
    let target_height = ((height as f32 * scale).round() as u32).max(1);
    let resized = image::imageops::resize(
        &image,
        target_width,
        target_height,
        image::imageops::FilterType::Triangle,
    );

    let mut pixels = vec![[0u8, 0, 0, 255]; THUMB_SIZE * THUMB_SIZE];
    for y in 0..THUMB_SIZE {
        for x in 0..THUMB_SIZE {
            let cell = ((x / 12) + (y / 12)) % 2;
            pixels[y * THUMB_SIZE + x] = if cell == 0 {
                [56, 59, 66, 255]
            } else {
                [40, 42, 48, 255]
            };
        }
    }

    let offset_x = (THUMB_SIZE - target_width as usize) / 2;
    let offset_y = (THUMB_SIZE - target_height as usize) / 2;
    for y in 0..target_height as usize {
        for x in 0..target_width as usize {
            let source = resized.get_pixel(x as u32, y as u32);
            let alpha = source[3] as f32 / 255.0;
            let index = (offset_y + y) * THUMB_SIZE + offset_x + x;
            for channel in 0..3 {
                pixels[index][channel] = (source[channel] as f32 * alpha
                    + pixels[index][channel] as f32 * (1.0 - alpha))
                    .round() as u8;
            }
        }
    }

    Some(to_color_image(pixels))
}

/// 3D-shaded material sphere used by `.nutmat` asset tiles and the Material
/// Inspector header. The sphere samples the material's albedo and normal map,
/// then evaluates a compact Cook-Torrance GGX studio lighting setup.
fn material_thumbnail(path: &Path) -> Option<egui::ColorImage> {
    let material = MaterialAsset::load_from_file(path)
        .or_else(|_| {
            MaterialAsset::starter_for_path(&path.to_string_lossy())
                .ok_or_else(|| nuts_core::MaterialError::Ron("missing material".to_owned()))
        })
        .unwrap_or_default();

    let albedo_image = material
        .albedo_texture
        .as_deref()
        .and_then(|path| image::open(path).ok().map(|image| image.to_rgba8()));
    let normal_image = material
        .normal_map
        .as_deref()
        .and_then(|path| image::open(path).ok().map(|image| image.to_rgba8()));
    let uv = material.uv_rect();
    let base = Vec3::new(
        material.base_color[0],
        material.base_color[1],
        material.base_color[2],
    );
    let metallic = material.metallic.clamp(0.0, 1.0);
    let smoothness = material.smoothness.clamp(0.0, 1.0);
    let reflectance = material.reflectance.clamp(0.0, 1.0);
    let emission = if material.emission_enabled {
        Vec3::new(
            material.emission_color[0] * material.emission_intensity,
            material.emission_color[1] * material.emission_intensity,
            material.emission_color[2] * material.emission_intensity,
        )
    } else {
        Vec3::ZERO
    };
    let f0_dielectric = Vec3::splat(0.16 * reflectance * reflectance);

    let mut pixels = vec![[0u8, 0, 0, 255]; THUMB_SIZE * THUMB_SIZE];
    let radius = THUMB_SIZE as f32 * 0.42;
    let center = THUMB_SIZE as f32 * 0.5;
    for y in 0..THUMB_SIZE {
        for x in 0..THUMB_SIZE {
            let checker = ((x / 8) + (y / 8)) % 2 == 0;
            let background = if checker {
                [34, 37, 42, 255]
            } else {
                [20, 22, 26, 255]
            };
            let mut pixel = background;
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            let nx = (px - center) / radius;
            let ny = (center - py) / radius;
            let radius_sq = nx * nx + ny * ny;
            if radius_sq <= 1.0 {
                let nz = (1.0 - radius_sq).sqrt();
                let n_geom = Vec3::new(nx, ny, nz);
                let u = 0.5 + nx.atan2(nz) / std::f32::consts::TAU;
                let v = 0.5 - ny.clamp(-1.0, 1.0).asin() / std::f32::consts::PI;
                let sample_u = uv[0] + u * (uv[2] - uv[0]);
                let sample_v = uv[1] + v * (uv[3] - uv[1]);

                let albedo = albedo_image
                    .as_ref()
                    .map(|image| sample_material_pixel(image, sample_u, sample_v))
                    .unwrap_or([1.0; 4]);
                let albedo_rgb = Vec3::new(albedo[0], albedo[1], albedo[2]) * base;

                let normal = normal_image
                    .as_ref()
                    .map(|image| sample_material_pixel(image, sample_u, sample_v))
                    .unwrap_or([0.50196, 0.50196, 1.0, 1.0]);
                let tangent_hint = if n_geom.y.abs() > 0.95 {
                    Vec3::X
                } else {
                    Vec3::Y
                };
                let tangent = n_geom.cross(tangent_hint).normalize_or(Vec3::X);
                let bitangent = n_geom.cross(tangent);
                let normal_strength = material.normal_strength.clamp(0.0, 3.0);
                let sampled_normal = Vec3::new(
                    (normal[0] * 2.0 - 1.0) * normal_strength,
                    (normal[1] * 2.0 - 1.0) * normal_strength,
                    (normal[2] * 2.0 - 1.0).max(0.001),
                )
                .normalize_or(n_geom);
                let shading_normal = (tangent * sampled_normal.x
                    + bitangent * sampled_normal.y
                    + n_geom * sampled_normal.z)
                    .normalize_or(n_geom);

                let view = Vec3::Z;
                let mut shown = if material.shading_model == ShadingModel::Unlit {
                    albedo_rgb
                } else {
                    let key_direction = Vec3::new(-0.45, 0.65, 0.75).normalize();
                    let rim_direction = Vec3::new(0.8, 0.15, 0.35).normalize();
                    let f0 = f0_dielectric.lerp(albedo_rgb, metallic);
                    let mut lit = Vec3::ZERO;
                    lit += pbr_light(
                        shading_normal,
                        view,
                        key_direction,
                        Vec3::new(3.4, 3.25, 3.0),
                        albedo_rgb,
                        metallic,
                        smoothness,
                        f0,
                    );
                    lit += pbr_light(
                        shading_normal,
                        view,
                        rim_direction,
                        Vec3::new(0.55, 0.72, 1.2),
                        albedo_rgb,
                        metallic,
                        smoothness,
                        f0,
                    );
                    let hemisphere = 0.16 + 0.08 * (shading_normal.y * 0.5 + 0.5);
                    let ambient = albedo_rgb * hemisphere * (1.0 - metallic)
                        + f0.lerp(albedo_rgb, 0.4) * (0.1 + hemisphere * 0.6) * metallic;
                    lit + ambient
                };
                shown += emission;
                shown = shown / (shown + Vec3::ONE);
                let srgb = Vec3::new(
                    linear_to_srgb(shown.x),
                    linear_to_srgb(shown.y),
                    linear_to_srgb(shown.z),
                );
                let edge = ((1.0 - radius_sq.sqrt()) * radius).clamp(0.0, 1.0);
                let color = [
                    (srgb.x * 255.0).round().clamp(0.0, 255.0) as u8,
                    (srgb.y * 255.0).round().clamp(0.0, 255.0) as u8,
                    (srgb.z * 255.0).round().clamp(0.0, 255.0) as u8,
                    255,
                ];
                pixel = blend_pixel(background, color, edge);
            }
            pixels[y * THUMB_SIZE + x] = pixel;
        }
    }
    Some(to_color_image(pixels))
}

fn sample_material_pixel(image: &image::RgbaImage, u: f32, v: f32) -> [f32; 4] {
    let width = image.width().max(1);
    let height = image.height().max(1);
    let x = ((u.rem_euclid(1.0) * width as f32).floor() as u32) % width;
    let y = ((v.rem_euclid(1.0) * height as f32).floor() as u32) % height;
    let pixel = image.get_pixel(x, y);
    [
        pixel[0] as f32 / 255.0,
        pixel[1] as f32 / 255.0,
        pixel[2] as f32 / 255.0,
        pixel[3] as f32 / 255.0,
    ]
}

fn pbr_light(
    normal: Vec3,
    view: Vec3,
    direction: Vec3,
    radiance: Vec3,
    albedo: Vec3,
    metallic: f32,
    smoothness: f32,
    f0: Vec3,
) -> Vec3 {
    let n_dot_l = normal.dot(direction).max(0.0);
    if n_dot_l <= 0.0 {
        return Vec3::ZERO;
    }
    let n_dot_v = normal.dot(view).max(0.0001);
    let half = (view + direction).normalize_or(view);
    let n_dot_h = normal.dot(half).max(0.0);
    let v_dot_h = view.dot(half).max(0.0);
    let roughness = (1.0 - smoothness).clamp(0.05, 1.0);
    let alpha = roughness * roughness;
    let alpha_sq = alpha * alpha;
    let denominator = n_dot_h * n_dot_h * (alpha_sq - 1.0) + 1.0;
    let distribution = alpha_sq / (std::f32::consts::PI * denominator * denominator);
    let k = (roughness + 1.0).powi(2) / 8.0;
    let geometry = (n_dot_l / (n_dot_l * (1.0 - k) + k)) * (n_dot_v / (n_dot_v * (1.0 - k) + k));
    let fresnel = f0 + (Vec3::ONE - f0) * (1.0 - v_dot_h).powi(5);
    let specular = fresnel * (distribution * geometry / (4.0 * n_dot_l * n_dot_v).max(0.0001));
    let diffuse = (Vec3::ONE - fresnel) * (1.0 - metallic) * albedo / std::f32::consts::PI;
    (diffuse + specular) * radiance * n_dot_l
}

fn linear_to_srgb(value: f32) -> f32 {
    if value <= 0.003_130_8 {
        12.92 * value
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
    .clamp(0.0, 1.0)
}

fn blend_pixel(background: Pixel, foreground: Pixel, alpha: f32) -> Pixel {
    let alpha = alpha.clamp(0.0, 1.0);
    [
        (foreground[0] as f32 * alpha + background[0] as f32 * (1.0 - alpha)).round() as u8,
        (foreground[1] as f32 * alpha + background[1] as f32 * (1.0 - alpha)).round() as u8,
        (foreground[2] as f32 * alpha + background[2] as f32 * (1.0 - alpha)).round() as u8,
        255,
    ]
}

/// Colored particle burst preview for a `.nutfx` asset.
///
/// Uses the effect's own gradient and start colors, picking a distribution that
/// matches its emitter shape so a campfire looks like a rising flame and a
/// vortex looks like a cyan/magenta ring.
fn particle_thumbnail(path: &Path) -> Option<egui::ColorImage> {
    let config = nuts_core::ParticleConfig::load_from_file(path).ok()?;
    let mut pixels = vec![[0u8, 0, 0, 0]; THUMB_SIZE * THUMB_SIZE];
    let mut rng = nuts_core::ParticleRng::new(0x5EED_1234);

    for index in 0..90 {
        let progress = index as f32 / 90.0;
        let gradient_t = (0.08 + progress * 0.72).clamp(0.0, 1.0);
        let gradient = config.color.gradient.evaluate(gradient_t);
        let start = config.main.start_color_a;
        let color = [
            (gradient[0] * start[0] * 255.0) as i32,
            (gradient[1] * start[1] * 255.0) as i32,
            (gradient[2] * start[2] * 255.0) as i32,
        ];

        let (x, y) = match config.shape.shape {
            EmitterShape::Circle { .. } => {
                let angle = rng.range(0.0, std::f32::consts::TAU);
                let radius = 30.0 + rng.range(-5.0, 5.0);
                (
                    48.0 + angle.cos() * radius,
                    48.0 + angle.sin() * radius * 0.62,
                )
            }
            EmitterShape::Sphere { .. } => {
                let angle = rng.range(0.0, std::f32::consts::TAU);
                let radius = rng.range(5.0, 34.0);
                (48.0 + angle.cos() * radius, 48.0 + angle.sin() * radius)
            }
            EmitterShape::Hemisphere { .. } => {
                let angle = rng.range(0.0, std::f32::consts::PI);
                let radius = rng.range(5.0, 34.0);
                (48.0 + angle.cos() * radius, 58.0 - angle.sin() * radius)
            }
            EmitterShape::Box { .. } => (rng.range(16.0, 80.0), rng.range(34.0, 84.0)),
            EmitterShape::Edge { .. } => (rng.range(18.0, 78.0), rng.range(52.0, 68.0)),
            EmitterShape::Cone { .. } => {
                let spread = rng.range(-1.0, 1.0) * (8.0 + progress * 22.0);
                let rise = rng.range(0.0, 1.0).sqrt();
                (48.0 + spread, 82.0 - rise * 58.0)
            }
        };

        let radius = rng.range(2.2, 7.0) * (1.0 - progress * 0.35);
        draw_additive_glow(&mut pixels, x, y, radius, color);
    }

    // A bright core sells the "energy" of sparks and explosions.
    draw_additive_glow(&mut pixels, 48.0, 68.0, 11.0, [255, 236, 190]);
    draw_additive_glow(&mut pixels, 48.0, 68.0, 5.0, [255, 255, 245]);
    Some(to_color_image(pixels))
}

/// Additively composite a soft radial glow into the icon.
fn draw_additive_glow(pixels: &mut [Pixel], cx: f32, cy: f32, radius: f32, color: [i32; 3]) {
    if radius <= 0.0 {
        return;
    }
    let min_x = (cx - radius).floor().max(0.0) as i32;
    let max_x = (cx + radius).ceil().min(THUMB_SIZE as f32 - 1.0) as i32;
    let min_y = (cy - radius).floor().max(0.0) as i32;
    let max_y = (cy + radius).ceil().min(THUMB_SIZE as f32 - 1.0) as i32;
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let dx = x as f32 + 0.5 - cx;
            let dy = y as f32 + 0.5 - cy;
            let distance = (dx * dx + dy * dy).sqrt();
            if distance > radius {
                continue;
            }
            let falloff = (1.0 - distance / radius).powi(2);
            let index = y as usize * THUMB_SIZE + x as usize;
            for channel in 0..3 {
                let value = pixels[index][channel] as f32 + color[channel] as f32 * falloff;
                pixels[index][channel] = value.clamp(0.0, 255.0) as u8;
            }
            pixels[index][3] = 255;
        }
    }
}

/// Render a 3/4 isometric, z-buffered preview of an OBJ mesh.
fn character_thumbnail(character: &CharacterAsset) -> egui::ColorImage {
    let pose = character.skeleton.bind_pose_local_transforms();
    let mut image = render_model_thumbnail(&character.deformed_mesh(&pose));
    let badge = egui::Color32::from_rgba_unmultiplied(13, 32, 42, 225);
    let accent = egui::Color32::from_rgb(112, 210, 238);
    let left = THUMB_SIZE - 25;
    let top = THUMB_SIZE - 21;
    for y in top..THUMB_SIZE - 4 {
        for x in left..THUMB_SIZE - 4 {
            image.pixels[y * THUMB_SIZE + x] = badge;
        }
    }
    for (x, y) in [
        (left + 5, top + 10),
        (left + 10, top + 6),
        (left + 15, top + 10),
    ] {
        image.pixels[y * THUMB_SIZE + x] = accent;
        image.pixels[(y + 1) * THUMB_SIZE + x] = accent;
    }
    for x in left + 5..left + 16 {
        image.pixels[(top + 10) * THUMB_SIZE + x] = accent;
    }
    image
}

fn render_model_thumbnail(mesh: &MeshAsset) -> egui::ColorImage {
    let mut pixels = vec![[0u8, 0, 0, 0]; THUMB_SIZE * THUMB_SIZE];
    let mut depth = vec![f32::INFINITY; THUMB_SIZE * THUMB_SIZE];

    let center = (mesh.aabb_min + mesh.aabb_max) * 0.5;
    let radius = ((mesh.aabb_max - mesh.aabb_min).length() * 0.5).max(1.0e-4);
    let forward = Vec3::new(-0.85, -0.52, -1.0).normalize();
    let right = forward.cross(Vec3::Y).normalize_or(Vec3::X);
    let up = right.cross(forward).normalize_or(Vec3::Y);
    let light = Vec3::new(0.40, 0.80, 0.44).normalize();
    let scale = THUMB_SIZE as f32 * 0.40 / radius;

    for triangle in mesh.indices.chunks_exact(3) {
        let (Some(v0), Some(v1), Some(v2)) = (
            mesh.vertices.get(triangle[0] as usize),
            mesh.vertices.get(triangle[1] as usize),
            mesh.vertices.get(triangle[2] as usize),
        ) else {
            continue;
        };

        let offsets = [
            v0.position - center,
            v1.position - center,
            v2.position - center,
        ];
        let projected = [
            (
                THUMB_SIZE as f32 * 0.5 + offsets[0].dot(right) * scale,
                THUMB_SIZE as f32 * 0.5 - offsets[0].dot(up) * scale,
                offsets[0].dot(forward),
            ),
            (
                THUMB_SIZE as f32 * 0.5 + offsets[1].dot(right) * scale,
                THUMB_SIZE as f32 * 0.5 - offsets[1].dot(up) * scale,
                offsets[1].dot(forward),
            ),
            (
                THUMB_SIZE as f32 * 0.5 + offsets[2].dot(right) * scale,
                THUMB_SIZE as f32 * 0.5 - offsets[2].dot(up) * scale,
                offsets[2].dot(forward),
            ),
        ];

        let normal = (v1.position - v0.position)
            .cross(v2.position - v0.position)
            .normalize_or_zero();
        let brightness = 0.34 + 0.66 * normal.dot(light).max(0.0);
        let color = [
            (204.0 * brightness) as u8,
            (214.0 * brightness) as u8,
            (236.0 * brightness) as u8,
            255,
        ];

        rasterize_triangle(&mut pixels, &mut depth, projected, color);
    }

    to_color_image(pixels)
}

fn rasterize_triangle(
    pixels: &mut [Pixel],
    depth: &mut [f32],
    vertices: [(f32, f32, f32); 3],
    color: Pixel,
) {
    let [(x0, y0, z0), (x1, y1, z1), (x2, y2, z2)] = vertices;
    let area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
    if area.abs() < 1.0e-6 {
        return;
    }

    let min_x = x0.min(x1).min(x2).floor().max(0.0) as i32;
    let max_x = x0.max(x1).max(x2).ceil().min(THUMB_SIZE as f32 - 1.0) as i32;
    let min_y = y0.min(y1).min(y2).floor().max(0.0) as i32;
    let max_y = y0.max(y1).max(y2).ceil().min(THUMB_SIZE as f32 - 1.0) as i32;

    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            let w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) / area;
            let w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) / area;
            let w2 = 1.0 - w0 - w1;
            if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                continue;
            }

            let z = w0 * z0 + w1 * z1 + w2 * z2;
            let index = y as usize * THUMB_SIZE + x as usize;
            if z < depth[index] {
                depth[index] = z;
                pixels[index] = color;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_icons_are_opaque_and_colored() {
        for kind in [
            AssetKind::Folder,
            AssetKind::Scene,
            AssetKind::Prefab,
            AssetKind::Script,
            AssetKind::Other,
        ] {
            let image = icon_image(kind);
            assert_eq!(image.size, [THUMB_SIZE, THUMB_SIZE]);
            assert!(
                image.pixels.iter().any(|pixel| pixel.a() == 255),
                "{kind:?} icon must draw something"
            );
        }
    }

    #[test]
    fn particle_thumbnail_uses_preset_colors() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("assets/particles/campfire.nutfx");
        let image = particle_thumbnail(&path).expect("campfire thumbnail");
        assert_eq!(image.size, [THUMB_SIZE, THUMB_SIZE]);
        let glowing = image
            .pixels
            .iter()
            .filter(|pixel| pixel.a() == 255 && (pixel.g() > 70 || pixel.r() > 120))
            .count();
        assert!(
            glowing > 500,
            "expected a warm glowing campfire icon, only {glowing} lit pixels"
        );
    }

    #[test]
    fn material_thumbnail_renders_shaded_spheres() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let gold = material_thumbnail(&root.join("assets/materials/brushed_gold.nutmat"))
            .expect("gold sphere thumbnail");
        let center = gold.pixels[(THUMB_SIZE / 2) * THUMB_SIZE + THUMB_SIZE / 2];
        assert!(center.a() == 255);
        assert!(
            center.r() > center.b() && center.g() > center.b(),
            "gold sphere should look warm, got {center:?}"
        );

        let neon = material_thumbnail(&root.join("assets/materials/neon_cyber.nutmat"))
            .expect("neon sphere thumbnail");
        let center = neon.pixels[(THUMB_SIZE / 2) * THUMB_SIZE + THUMB_SIZE / 2];
        assert!(
            center.b() > 100 && center.g() > 100,
            "neon sphere should glow cyan, got {center:?}"
        );
    }

    #[test]
    fn model_thumbnail_renders_visible_pixels() {
        let mesh = MeshAsset::load_obj_from_file(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("..")
                .join("assets/models/spaceship.obj"),
        )
        .expect("load spaceship");
        let image = render_model_thumbnail(&mesh);
        assert_eq!(image.size, [THUMB_SIZE, THUMB_SIZE]);
        let opaque = image.pixels.iter().filter(|pixel| pixel.a() == 255).count();
        assert!(
            opaque > 400,
            "expected a shaded model preview, got {opaque} pixels"
        );
    }
}
