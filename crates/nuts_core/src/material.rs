//! PBR material assets (`.nutmat`) and legacy material fallback handling.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::scene::MeshRenderer;

fn default_normal_strength() -> f32 {
    1.0
}

fn default_smoothness() -> f32 {
    0.5
}

fn default_reflectance() -> f32 {
    0.5
}

fn default_emission_color() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

fn default_emission_intensity() -> f32 {
    1.0
}

fn default_base_color() -> [f32; 4] {
    [1.0, 1.0, 1.0, 1.0]
}

fn default_uv_tiling() -> [f32; 2] {
    [1.0, 1.0]
}

fn default_uv_offset() -> [f32; 2] {
    [0.0, 0.0]
}

fn default_cutoff() -> f32 {
    0.1
}

/// How a material responds to scene lighting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShadingModel {
    PbrLit,
    Unlit,
}

impl Default for ShadingModel {
    fn default() -> Self {
        Self::PbrLit
    }
}

impl ShadingModel {
    pub fn label(self) -> &'static str {
        match self {
            Self::PbrLit => "PBR Lit",
            Self::Unlit => "Unlit",
        }
    }
}

/// How alpha is treated by the renderer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum AlphaMode {
    Opaque,
    Cutout {
        #[serde(default = "default_cutoff")]
        cutoff: f32,
    },
    Transparent,
}

impl Default for AlphaMode {
    fn default() -> Self {
        Self::Opaque
    }
}

impl AlphaMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Opaque => "Opaque",
            Self::Cutout { .. } => "Cutout",
            Self::Transparent => "Transparent",
        }
    }

    /// Fragment alpha threshold. Transparent materials blend and are sorted;
    /// opaque and cutout materials discard only at their authored threshold.
    pub fn cutoff(self) -> f32 {
        match self {
            Self::Opaque => 0.0,
            Self::Cutout { cutoff } => cutoff.clamp(0.0, 1.0),
            Self::Transparent => 0.0,
        }
    }

    /// True when the material belongs in the sorted transparent pass.
    pub fn is_transparent(self) -> bool {
        matches!(self, Self::Transparent)
    }
}

/// A complete PBR material stored as `<name>.nutmat`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialAsset {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub shading_model: ShadingModel,
    #[serde(default)]
    pub alpha_mode: AlphaMode,
    #[serde(default = "default_base_color")]
    pub base_color: [f32; 4],
    #[serde(default)]
    pub albedo_texture: Option<String>,
    #[serde(default)]
    pub normal_map: Option<String>,
    #[serde(default = "default_normal_strength")]
    pub normal_strength: f32,
    #[serde(default)]
    pub metallic: f32,
    #[serde(default = "default_smoothness")]
    pub smoothness: f32,
    #[serde(default = "default_reflectance")]
    pub reflectance: f32,
    #[serde(default)]
    pub emission_enabled: bool,
    #[serde(default = "default_emission_color")]
    pub emission_color: [f32; 3],
    #[serde(default = "default_emission_intensity")]
    pub emission_intensity: f32,
    #[serde(default = "default_uv_tiling")]
    pub uv_tiling: [f32; 2],
    #[serde(default = "default_uv_offset")]
    pub uv_offset: [f32; 2],
    /// Disable back-face culling for curtains, foliage cards and other
    /// intentionally one-sided meshes. Closed meshes should stay `false`.
    #[serde(default)]
    pub double_sided: bool,
}

impl Default for MaterialAsset {
    fn default() -> Self {
        Self {
            name: "Material".to_owned(),
            shading_model: ShadingModel::PbrLit,
            alpha_mode: AlphaMode::Opaque,
            base_color: default_base_color(),
            albedo_texture: None,
            normal_map: None,
            normal_strength: default_normal_strength(),
            metallic: 0.0,
            smoothness: default_smoothness(),
            reflectance: default_reflectance(),
            emission_enabled: false,
            emission_color: default_emission_color(),
            emission_intensity: default_emission_intensity(),
            uv_tiling: default_uv_tiling(),
            uv_offset: default_uv_offset(),
            double_sided: false,
        }
    }
}

impl MaterialAsset {
    /// Clamp every numeric property to its supported range.
    pub fn clamped(mut self) -> Self {
        self.normal_strength = self.normal_strength.clamp(0.0, 3.0);
        self.metallic = self.metallic.clamp(0.0, 1.0);
        self.smoothness = self.smoothness.clamp(0.0, 1.0);
        self.reflectance = self.reflectance.clamp(0.0, 1.0);
        self.emission_intensity = self.emission_intensity.clamp(0.0, 20.0);
        self
    }

    /// `[u_min, v_min, u_max, v_max]` implied by tiling and offset.
    pub fn uv_rect(&self) -> [f32; 4] {
        [
            self.uv_offset[0],
            self.uv_offset[1],
            self.uv_offset[0] + self.uv_tiling[0],
            self.uv_offset[1] + self.uv_tiling[1],
        ]
    }

    pub fn save_to_file(&self, path: &Path) -> Result<(), MaterialError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let text =
            ron::ser::to_string_pretty(&self.clone().clamped(), ron::ser::PrettyConfig::default())
                .map_err(|error| MaterialError::Ron(error.to_string()))?;
        fs::write(path, text)?;
        Ok(())
    }

    pub fn load_from_file(path: &Path) -> Result<Self, MaterialError> {
        let text = fs::read_to_string(path)?;
        let material: Self =
            ron::from_str(&text).map_err(|error| MaterialError::Ron(error.to_string()))?;
        Ok(material.clamped())
    }

    /// Resolve one of the six bundled starter materials by relative path.
    pub fn starter_for_path(path: &str) -> Option<Self> {
        let file_name = Path::new(path)
            .file_name()
            .and_then(|name| name.to_str())?
            .to_ascii_lowercase();
        match file_name.as_str() {
            "default_lit.nutmat" => Some(Self::default_lit()),
            "checker_floor.nutmat" => Some(Self::checker_floor()),
            "wooden_crate.nutmat" => Some(Self::wooden_crate()),
            "brushed_gold.nutmat" => Some(Self::brushed_gold()),
            "neon_cyber.nutmat" => Some(Self::neon_cyber()),
            "badge_sprite.nutmat" => Some(Self::badge_sprite()),
            _ => None,
        }
    }

    pub fn default_lit() -> Self {
        Self {
            name: "Default Lit".to_owned(),
            ..Self::default()
        }
    }

    pub fn checker_floor() -> Self {
        Self {
            name: "Checker Floor".to_owned(),
            base_color: [1.0, 1.0, 1.0, 1.0],
            albedo_texture: Some("assets/textures/checker.png".to_owned()),
            normal_map: Some("assets/textures/checker_normal.png".to_owned()),
            uv_tiling: [1.0, 1.0],
            metallic: 0.05,
            smoothness: 0.4,
            ..Self::default()
        }
    }

    pub fn wooden_crate() -> Self {
        Self {
            name: "Wooden Crate".to_owned(),
            albedo_texture: Some("assets/textures/crate_box.png".to_owned()),
            normal_map: Some("assets/textures/crate_box_normal.png".to_owned()),
            normal_strength: 1.25,
            metallic: 0.0,
            smoothness: 0.45,
            ..Self::default()
        }
    }

    pub fn brushed_gold() -> Self {
        Self {
            name: "Brushed Gold".to_owned(),
            base_color: [1.0, 0.80, 0.32, 1.0],
            metallic: 0.92,
            smoothness: 0.85,
            reflectance: 0.9,
            ..Self::default()
        }
    }

    pub fn neon_cyber() -> Self {
        Self {
            name: "Neon Cyber".to_owned(),
            base_color: [0.15, 0.95, 1.0, 1.0],
            emission_enabled: true,
            emission_color: [0.1, 0.85, 1.0],
            emission_intensity: 2.5,
            smoothness: 0.65,
            ..Self::default()
        }
    }

    pub fn badge_sprite() -> Self {
        Self {
            name: "Badge Sprite".to_owned(),
            shading_model: ShadingModel::Unlit,
            alpha_mode: AlphaMode::Cutout { cutoff: 0.05 },
            albedo_texture: Some("assets/textures/badge_star.png".to_owned()),
            ..Self::default()
        }
    }

    /// Build a material from the pre-Phase-12 `MeshRenderer` fields.
    pub fn from_legacy(mesh: &MeshRenderer) -> Self {
        let mut material = Self {
            name: "Legacy Material".to_owned(),
            shading_model: if mesh.unlit {
                ShadingModel::Unlit
            } else {
                ShadingModel::PbrLit
            },
            base_color: mesh.color,
            albedo_texture: mesh.texture_path.clone(),
            normal_map: mesh.normal_map_path.clone(),
            normal_strength: mesh.normal_strength.clamp(0.0, 3.0),
            metallic: 0.0,
            smoothness: (1.0 - mesh.roughness).clamp(0.0, 1.0),
            reflectance: mesh.specular.clamp(0.0, 1.0),
            uv_tiling: [
                (mesh.uv_rect[2] - mesh.uv_rect[0]).max(0.001),
                (mesh.uv_rect[3] - mesh.uv_rect[1]).max(0.001),
            ],
            uv_offset: [mesh.uv_rect[0], mesh.uv_rect[1]],
            ..Self::default()
        };
        if mesh.unlit && mesh.texture_path.is_some() {
            material.alpha_mode = AlphaMode::Cutout { cutoff: 0.05 };
        }
        material
    }
}

impl MeshRenderer {
    /// Resolve the assigned `.nutmat`, falling back to bundled presets or a
    /// material synthesized from the legacy renderer fields.
    pub fn resolve_material(&self, project_root: &Path) -> MaterialAsset {
        if let Some(relative_path) = self.material_path.as_deref() {
            if let Ok(material) = MaterialAsset::load_from_file(&project_root.join(relative_path)) {
                return material;
            }
            if let Some(material) = MaterialAsset::starter_for_path(relative_path) {
                return material;
            }
        }
        MaterialAsset::from_legacy(self)
    }
}

/// Errors produced while loading or saving a `.nutmat` asset.
#[derive(Debug, Error)]
pub enum MaterialError {
    #[error("material I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid material RON: {0}")]
    Ron(String),
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(test_name: &str) -> PathBuf {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "nuts_material_{test_name}_{}_{}",
            std::process::id(),
            unique
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        path
    }

    fn starters() -> Vec<MaterialAsset> {
        vec![
            MaterialAsset::default_lit(),
            MaterialAsset::checker_floor(),
            MaterialAsset::wooden_crate(),
            MaterialAsset::brushed_gold(),
            MaterialAsset::neon_cyber(),
            MaterialAsset::badge_sprite(),
        ]
    }

    #[test]
    fn starter_materials_round_trip_through_ron() {
        for material in starters() {
            let text = ron::ser::to_string_pretty(&material, ron::ser::PrettyConfig::default())
                .expect("serialize material");
            let decoded: MaterialAsset = ron::from_str(&text).expect("parse material");
            assert_eq!(decoded, material);
        }
    }

    #[test]
    fn material_files_round_trip_and_expose_uv_rect() {
        let root = temp_dir("roundtrip");
        let path = root.join("assets/materials/test.nutmat");
        let material = MaterialAsset {
            uv_offset: [0.25, 0.5],
            uv_tiling: [2.0, 4.0],
            ..MaterialAsset::wooden_crate()
        };
        material.save_to_file(&path).expect("save");
        let loaded = MaterialAsset::load_from_file(&path).expect("load");
        assert_eq!(loaded, material.clamped());
        assert_eq!(loaded.uv_rect(), [0.25, 0.5, 2.25, 4.5]);
        fs::remove_dir_all(root).ok();
    }

    #[test]
    fn legacy_renderer_fields_synthesize_a_material() {
        let mut mesh = MeshRenderer::new(crate::PrimitiveKind::Cube, [0.2, 0.4, 0.6, 1.0]);
        mesh.texture_path = Some("assets/textures/crate_box.png".to_owned());
        mesh.specular = 0.7;
        mesh.roughness = 0.25;
        mesh.uv_rect = [0.0, 0.0, 3.0, 2.0];
        let material = MaterialAsset::from_legacy(&mesh);
        assert_eq!(material.base_color, [0.2, 0.4, 0.6, 1.0]);
        assert_eq!(
            material.albedo_texture.as_deref(),
            Some("assets/textures/crate_box.png")
        );
        assert!((material.reflectance - 0.7).abs() < f32::EPSILON);
        assert!((material.smoothness - 0.75).abs() < f32::EPSILON);
        assert_eq!(material.uv_rect(), [0.0, 0.0, 3.0, 2.0]);
    }

    #[test]
    fn resolve_material_prefers_disk_then_starter_then_legacy() {
        let root = temp_dir("resolve");
        let materials = root.join("assets/materials");
        let custom = MaterialAsset {
            name: "Custom".to_owned(),
            base_color: [0.2, 0.9, 0.3, 1.0],
            ..MaterialAsset::default()
        };
        custom
            .save_to_file(&materials.join("custom.nutmat"))
            .expect("save custom");

        let mut mesh = MeshRenderer::new(crate::PrimitiveKind::Cube, [1.0; 4]);
        mesh.material_path = Some("assets/materials/custom.nutmat".to_owned());
        assert_eq!(mesh.resolve_material(&root), custom);

        mesh.material_path = Some("assets/materials/brushed_gold.nutmat".to_owned());
        assert_eq!(mesh.resolve_material(&root), MaterialAsset::brushed_gold());

        mesh.material_path = None;
        mesh.texture_path = Some("assets/textures/checker.png".to_owned());
        let legacy = mesh.resolve_material(&root);
        assert_eq!(
            legacy.albedo_texture.as_deref(),
            Some("assets/textures/checker.png")
        );
        fs::remove_dir_all(root).ok();
    }
}
