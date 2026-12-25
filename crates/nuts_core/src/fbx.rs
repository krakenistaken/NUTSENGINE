//! FBX import: ASCII/binary parsing, static model extraction and rigged
//! character conversion.
//!
//! The importer intentionally focuses on the data the engine consumes:
//! control-point geometry, polygon indices, normals/UVs, cluster skin weights,
//! model/bone transforms, animation takes and PBR material properties. It is
//! tolerant of extra FBX nodes and keeps unknown data out of runtime types.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Read;
use std::path::Path;

use flate2::read::ZlibDecoder;
use glam::{EulerRot, Mat4, Quat, Vec2, Vec3};
use thiserror::Error;

use crate::assets::{AssetCatalog, AssetEntry};
use crate::character::{
    AnimationClip, Bone, BoneTrack, CharacterAsset, Skeleton, SkinnedMeshData, SkinnedVertex,
    TransformKey,
};
use crate::material::MaterialAsset;
use crate::mesh::{MeshAsset, MeshVertex};
use crate::scene::Transform;

/// Result of importing one FBX source.
#[derive(Debug, Clone)]
pub enum FbxImportOutcome {
    StaticModel {
        model_entry: AssetEntry,
        material_path: String,
    },
    RiggedCharacter {
        nutchar_entry: AssetEntry,
        material_path: String,
        take_count: usize,
    },
}

/// Errors produced by the FBX importer.
#[derive(Debug, Error)]
pub enum FbxError {
    #[error("FBX I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid FBX: {0}")]
    Parse(String),
    #[error("the FBX has no mesh geometry")]
    NoMesh,
    #[error("the target folder must be inside assets/: {0}")]
    OutsideAssets(String),
    #[error("material write failed: {0}")]
    Material(#[from] crate::material::MaterialError),
    #[error("character write failed: {0}")]
    Character(#[from] crate::character::CharacterError),
}

#[derive(Debug, Clone, Default)]
struct FbxNode {
    name: String,
    values: Vec<String>,
    children: Vec<FbxNode>,
}

impl FbxNode {
    fn child(&self, name: &str) -> Option<&FbxNode> {
        self.children.iter().find(|child| child.name == name)
    }

    fn children_named<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a FbxNode> {
        self.children.iter().filter(move |child| child.name == name)
    }

    fn first_string(&self) -> Option<&str> {
        self.values.first().map(String::as_str)
    }

    fn id(&self) -> Option<i64> {
        self.values.first()?.trim().parse().ok()
    }

    fn display_name(&self) -> Option<String> {
        for value in &self.values {
            if let Some((_, name)) = value.split_once("::") {
                if !name.is_empty() {
                    return Some(name.to_owned());
                }
            }
            if value.contains('\0') || value.contains('\u{1}') {
                let name = value
                    .split('\0')
                    .next()
                    .unwrap_or(value)
                    .split('\u{1}')
                    .next()
                    .unwrap_or(value);
                if !name.is_empty() && name != value {
                    return Some(name.to_owned());
                }
            }
        }
        self.values.get(1).cloned()
    }

    fn numbers(&self) -> Vec<f64> {
        let source = self.child("a").unwrap_or(self);
        source
            .values
            .iter()
            .flat_map(|value| value.split([',', ' ', '\t', '\n', '\r']))
            .filter_map(|value| value.trim().parse::<f64>().ok())
            .collect()
    }
}

#[derive(Debug, Clone)]
struct FbxDocument {
    roots: Vec<FbxNode>,
}

impl FbxDocument {
    fn find_node(&self, name: &str) -> Option<&FbxNode> {
        fn find<'a>(nodes: &'a [FbxNode], name: &str) -> Option<&'a FbxNode> {
            for node in nodes {
                if node.name == name {
                    return Some(node);
                }
                if let Some(found) = find(&node.children, name) {
                    return Some(found);
                }
            }
            None
        }
        find(&self.roots, name)
    }

    fn all_nodes<'a>(&'a self, name: &'a str) -> Vec<&'a FbxNode> {
        fn walk<'a>(nodes: &'a [FbxNode], name: &str, out: &mut Vec<&'a FbxNode>) {
            for node in nodes {
                if node.name == name {
                    out.push(node);
                }
                walk(&node.children, name, out);
            }
        }
        let mut out = Vec::new();
        walk(&self.roots, name, &mut out);
        out
    }

    fn objects(&self) -> Option<&FbxNode> {
        self.find_node("Objects")
    }

    /// Meters per FBX scene unit, using the file's `UnitScaleFactor`.
    ///
    /// FBX stores `UnitScaleFactor` relative to centimeters: 1 means the scene
    /// is authored in centimeters, 100 means meters, and 2.54 means inches.
    /// Files with no `GlobalSettings` are treated as already being in engine
    /// units for backwards compatibility with the hand-written test fixtures.
    fn unit_scale(&self) -> f32 {
        let Some(global) = self.find_node("GlobalSettings") else {
            return 1.0;
        };
        let Some(property) = find_property(global, "UnitScaleFactor") else {
            return 1.0;
        };
        let Some(factor) = numeric_values(property).last().copied() else {
            return 1.0;
        };
        if !factor.is_finite() || factor <= 0.0 {
            return 1.0;
        }
        ((factor / 100.0) as f32).clamp(1.0e-5, 1000.0)
    }

    fn connections(&self) -> Vec<(String, i64, i64)> {
        self.find_node("Connections")
            .map(|node| {
                node.children
                    .iter()
                    .filter(|child| child.name == "C")
                    .filter_map(|child| {
                        Some((
                            child.values.first()?.clone(),
                            child.values.get(1)?.parse().ok()?,
                            child.values.get(2)?.parse().ok()?,
                        ))
                    })
                    .collect()
            })
            .unwrap_or_default()
    }
}

/// Parse an FBX file and return a static bind-pose mesh.
pub fn load_static_mesh(path: &Path) -> Result<MeshAsset, FbxError> {
    let parsed = parse_fbx(path)?;
    if let Some(skinned) = parsed.skinned_mesh {
        let bind = parsed.skeleton.bind_pose_local_transforms();
        Ok(skinned.deform_to_mesh_asset(&parsed.skeleton.compute_skinning_matrices(&bind)))
    } else {
        parsed.static_mesh.ok_or(FbxError::NoMesh)
    }
}

/// Import a `.fbx` into a project, generating its material and, for a rigged
/// source, its `.nutchar` asset.
pub fn import_fbx_into_project(
    fbx_src_path: &Path,
    project_root: &Path,
    target_rel_folder: &str,
) -> Result<FbxImportOutcome, FbxError> {
    let parsed = parse_fbx(fbx_src_path)?;
    let target_folder = normalize_asset_folder(target_rel_folder)?;
    let stem = fbx_src_path
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or("Imported")
        .to_owned();
    let target_dir = project_root.join(&target_folder);
    fs::create_dir_all(&target_dir)?;

    let material_rel = format!("assets/materials/{stem}.nutmat");
    let material_path = project_root.join(&material_rel);
    parsed.material.save_to_file(&material_path)?;

    let fbx_rel = format!("{target_folder}/{stem}.fbx");
    let fbx_dest = project_root.join(&fbx_rel);
    let same_file = fs::canonicalize(fbx_src_path).ok() == fs::canonicalize(&fbx_dest).ok();
    if !same_file {
        fs::copy(fbx_src_path, &fbx_dest)?;
    }

    let entry = |relative: &str| -> Result<AssetEntry, FbxError> {
        AssetCatalog::scan(project_root)
            .find(relative)
            .cloned()
            .ok_or_else(|| FbxError::Parse(format!("could not catalogue {relative}")))
    };

    if parsed.skeleton.bones.is_empty() {
        let model_entry = entry(&fbx_rel)?;
        Ok(FbxImportOutcome::StaticModel {
            model_entry,
            material_path: material_rel,
        })
    } else {
        let character_rel = format!("{target_folder}/{stem}.nutchar");
        let character = CharacterAsset {
            name: stem.clone(),
            source_fbx_path: Some(fbx_rel),
            material_path: Some(material_rel.clone()),
            skeleton: parsed.skeleton,
            mesh: parsed.skinned_mesh.unwrap_or_default(),
            animations: parsed.animations,
        };
        let take_count = character.animations.len();
        character.save_to_file(&project_root.join(&character_rel))?;
        let nutchar_entry = entry(&character_rel)?;
        Ok(FbxImportOutcome::RiggedCharacter {
            nutchar_entry,
            material_path: material_rel,
            take_count,
        })
    }
}

struct ParsedFbx {
    static_mesh: Option<MeshAsset>,
    skinned_mesh: Option<SkinnedMeshData>,
    skeleton: Skeleton,
    animations: Vec<AnimationClip>,
    material: MaterialAsset,
}

impl ParsedFbx {
    /// FBX geometry, skeletons and animation translations are converted from
    /// the file's unit system into engine meters exactly once at import time.
    fn scale_to_meters(&mut self, scale: f32) {
        if !scale.is_finite() || (scale - 1.0).abs() <= f32::EPSILON {
            return;
        }
        if let Some(mesh) = self.static_mesh.as_mut() {
            for vertex in &mut mesh.vertices {
                vertex.position *= scale;
            }
            mesh.aabb_min *= scale;
            mesh.aabb_max *= scale;
        }
        if let Some(mesh) = self.skinned_mesh.as_mut() {
            for vertex in &mut mesh.vertices {
                vertex.position *= scale;
            }
            mesh.aabb_min *= scale;
            mesh.aabb_max *= scale;
        }
        for bone in &mut self.skeleton.bones {
            bone.local_bind_transform.position *= scale;
        }
        if !self.skeleton.bones.is_empty() {
            self.skeleton.recompute_inverse_bind_matrices();
        }
        for clip in &mut self.animations {
            for track in &mut clip.tracks {
                for key in &mut track.keys {
                    key.local_transform.position *= scale;
                }
            }
        }
    }
}

fn parse_fbx(path: &Path) -> Result<ParsedFbx, FbxError> {
    let bytes = fs::read(path)?;
    let document = if is_binary_fbx(&bytes) {
        parse_binary(&bytes)?
    } else {
        let source = String::from_utf8_lossy(&bytes);
        parse_ascii(&source)?
    };
    let mut parsed = extract_document(&document)?;
    parsed.scale_to_meters(document.unit_scale());
    Ok(parsed)
}

fn is_binary_fbx(bytes: &[u8]) -> bool {
    bytes.starts_with(b"Kaydara FBX Binary  \0\x1a\0")
}

// ---------------------------------------------------------------------------
// ASCII parser
// ---------------------------------------------------------------------------

fn parse_ascii(source: &str) -> Result<FbxDocument, FbxError> {
    let mut roots = Vec::new();
    let mut stack: Vec<FbxNode> = Vec::new();
    let source = source.trim_start_matches('\u{feff}');
    let source = break_ascii_braces(source);
    for raw_line in source.lines() {
        let line = strip_ascii_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('}') {
            finish_node(&mut roots, &mut stack);
            continue;
        }
        let (header, opens) = split_open_brace(line);
        let Some((name, values)) = parse_ascii_header(header) else {
            // Numeric array data in the text format is usually written as
            // `a: 0,1,2` on one line, but some exporters wrap long arrays onto
            // following lines without repeating the `a:` prefix.
            if let Some(array) = stack.last_mut().and_then(|parent| {
                parent
                    .children
                    .iter_mut()
                    .rev()
                    .find(|child| child.name == "a")
            }) {
                array.values.extend(parse_ascii_values(header));
            }
            continue;
        };
        let node = FbxNode {
            name,
            values,
            children: Vec::new(),
        };
        if opens {
            stack.push(node);
        } else {
            attach_node(&mut roots, &mut stack, node);
        }
    }
    while !stack.is_empty() {
        finish_node(&mut roots, &mut stack);
    }
    Ok(FbxDocument { roots })
}

fn break_ascii_braces(source: &str) -> String {
    let mut output = String::with_capacity(source.len() + 16);
    let mut quote = None;
    for character in source.chars() {
        match character {
            '"' | '\'' if quote == Some(character) => {
                quote = None;
                output.push(character);
            }
            '"' | '\'' if quote.is_none() => {
                quote = Some(character);
                output.push(character);
            }
            '{' if quote.is_none() => {
                output.push(character);
                output.push('\n');
            }
            '}' if quote.is_none() => {
                output.push('\n');
                output.push(character);
                output.push('\n');
            }
            _ => output.push(character),
        }
    }
    output
}

fn strip_ascii_comment(line: &str) -> &str {
    let mut quote = None;
    for (index, character) in line.char_indices() {
        match character {
            '"' | '\'' if quote == Some(character) => quote = None,
            '"' | '\'' if quote.is_none() => quote = Some(character),
            ';' if quote.is_none() => return &line[..index],
            _ => {}
        }
    }
    line
}

fn split_open_brace(line: &str) -> (&str, bool) {
    let mut quote = None;
    for (index, character) in line.char_indices() {
        match character {
            '"' | '\'' if quote == Some(character) => quote = None,
            '"' | '\'' if quote.is_none() => quote = Some(character),
            '{' if quote.is_none() => return (&line[..index], true),
            _ => {}
        }
    }
    (line, false)
}

fn parse_ascii_header(header: &str) -> Option<(String, Vec<String>)> {
    let mut quote = None;
    let mut colon = None;
    for (index, character) in header.char_indices() {
        match character {
            '"' | '\'' if quote == Some(character) => quote = None,
            '"' | '\'' if quote.is_none() => quote = Some(character),
            ':' if quote.is_none() => {
                colon = Some(index);
                break;
            }
            _ => {}
        }
    }
    let colon = colon?;
    let name = header[..colon].trim().to_owned();
    if name.is_empty() {
        return None;
    }
    Some((name, parse_ascii_values(&header[colon + 1..])))
}

fn parse_ascii_values(source: &str) -> Vec<String> {
    let mut values = Vec::new();
    let mut current = String::new();
    let mut quote = None;
    for character in source.chars() {
        match character {
            '"' | '\'' if quote == Some(character) => quote = None,
            '"' | '\'' if quote.is_none() => quote = Some(character),
            ',' if quote.is_none() => {
                push_ascii_value(&mut values, &mut current);
            }
            _ if quote.is_some() => current.push(character),
            _ => current.push(character),
        }
    }
    push_ascii_value(&mut values, &mut current);
    values
}

fn push_ascii_value(values: &mut Vec<String>, current: &mut String) {
    let value = current.trim().trim_matches('"').trim_matches('\'').trim();
    if !value.is_empty() && value != "*" {
        values.push(value.to_owned());
    }
    current.clear();
}

fn attach_node(roots: &mut Vec<FbxNode>, stack: &mut [FbxNode], node: FbxNode) {
    if let Some(parent) = stack.last_mut() {
        parent.children.push(node);
    } else {
        roots.push(node);
    }
}

fn finish_node(roots: &mut Vec<FbxNode>, stack: &mut Vec<FbxNode>) {
    let Some(node) = stack.pop() else {
        return;
    };
    attach_node(roots, stack, node);
}

// ---------------------------------------------------------------------------
// Binary parser
// ---------------------------------------------------------------------------

fn parse_binary(bytes: &[u8]) -> Result<FbxDocument, FbxError> {
    if bytes.len() < 27 {
        return Err(FbxError::Parse("truncated binary header".to_owned()));
    }
    let version = read_u32_at(bytes, 23)?;
    let mut offset = 27usize;
    let roots = parse_binary_nodes(bytes, &mut offset, bytes.len(), version)?;
    Ok(FbxDocument { roots })
}

fn parse_binary_nodes(
    bytes: &[u8],
    offset: &mut usize,
    end: usize,
    version: u32,
) -> Result<Vec<FbxNode>, FbxError> {
    let mut nodes = Vec::new();
    let header_size = if version >= 7500 { 25 } else { 13 };
    while *offset + header_size <= end {
        let (node_end, property_count, property_len) = if version >= 7500 {
            (
                read_u64(bytes, offset)? as usize,
                read_u64(bytes, offset)? as usize,
                read_u64(bytes, offset)? as usize,
            )
        } else {
            (
                read_u32(bytes, offset)? as usize,
                read_u32(bytes, offset)? as usize,
                read_u32(bytes, offset)? as usize,
            )
        };
        let name_len = read_u8(bytes, offset)? as usize;
        if node_end == 0 {
            break;
        }
        if *offset + name_len > end || node_end > end {
            return Err(FbxError::Parse("invalid binary node bounds".to_owned()));
        }
        let name = String::from_utf8_lossy(&bytes[*offset..*offset + name_len]).into_owned();
        *offset += name_len;
        let mut values = Vec::with_capacity(property_count);
        let property_end = *offset + property_len;
        for _ in 0..property_count {
            values.push(read_binary_property(bytes, offset, property_end)?);
        }
        *offset = property_end;
        let children = parse_binary_nodes(bytes, offset, node_end, version)?;
        nodes.push(FbxNode {
            name,
            values,
            children,
        });
        *offset = node_end;
    }
    Ok(nodes)
}

fn read_binary_property(bytes: &[u8], offset: &mut usize, end: usize) -> Result<String, FbxError> {
    let kind = *bytes
        .get(*offset)
        .ok_or_else(|| FbxError::Parse("truncated binary property".to_owned()))?;
    *offset += 1;
    let value = match kind {
        b'Y' => read_i16(bytes, offset)?.to_string(),
        b'C' | b'B' => (read_u8(bytes, offset)? != 0).to_string(),
        b'I' => read_i32(bytes, offset)?.to_string(),
        b'F' => read_f32(bytes, offset)?.to_string(),
        b'D' => read_f64(bytes, offset)?.to_string(),
        b'L' => read_i64(bytes, offset)?.to_string(),
        b'S' => {
            let length = read_u32(bytes, offset)? as usize;
            let value = slice(bytes, offset, length)?;
            String::from_utf8_lossy(value).into_owned()
        }
        b'R' => {
            let length = read_u32(bytes, offset)? as usize;
            slice(bytes, offset, length)?;
            String::new()
        }
        b'f' | b'd' | b'l' | b'i' | b'b' => read_binary_array(bytes, offset, kind)?,
        _ => {
            return Err(FbxError::Parse(format!(
                "unknown binary property type 0x{kind:02x}"
            )))
        }
    };
    if *offset > end {
        return Err(FbxError::Parse("binary property overflow".to_owned()));
    }
    Ok(value)
}

fn read_binary_array(bytes: &[u8], offset: &mut usize, kind: u8) -> Result<String, FbxError> {
    let count = read_u32(bytes, offset)? as usize;
    let encoding = read_u32(bytes, offset)?;
    let compressed_len = read_u32(bytes, offset)? as usize;
    let element_size = match kind {
        b'f' | b'i' => 4,
        b'd' | b'l' => 8,
        b'b' => 1,
        _ => return Err(FbxError::Parse("invalid binary array type".to_owned())),
    };
    let raw_len = if encoding == 1 {
        compressed_len
    } else {
        count * element_size
    };
    let raw = slice(bytes, offset, raw_len)?;
    let data = if encoding == 1 {
        let mut decoder = ZlibDecoder::new(raw);
        let mut decoded = Vec::new();
        decoder
            .read_to_end(&mut decoded)
            .map_err(|error| FbxError::Parse(format!("zlib array decode failed: {error}")))?;
        decoded
    } else {
        raw.to_vec()
    };
    let expected = count * element_size;
    if data.len() < expected {
        return Err(FbxError::Parse("truncated binary array".to_owned()));
    }
    let mut values = Vec::with_capacity(count);
    for index in 0..count {
        let start = index * element_size;
        let value = match kind {
            b'f' => f32::from_le_bytes(data[start..start + 4].try_into().unwrap()).to_string(),
            b'd' => f64::from_le_bytes(data[start..start + 8].try_into().unwrap()).to_string(),
            b'i' => i32::from_le_bytes(data[start..start + 4].try_into().unwrap()).to_string(),
            b'l' => i64::from_le_bytes(data[start..start + 8].try_into().unwrap()).to_string(),
            b'b' => (data[start] != 0).to_string(),
            _ => unreachable!(),
        };
        values.push(value);
    }
    Ok(values.join(","))
}

fn slice<'a>(bytes: &'a [u8], offset: &mut usize, length: usize) -> Result<&'a [u8], FbxError> {
    let end = *offset + length;
    let value = bytes
        .get(*offset..end)
        .ok_or_else(|| FbxError::Parse("truncated binary data".to_owned()))?;
    *offset = end;
    Ok(value)
}

fn read_u8(bytes: &[u8], offset: &mut usize) -> Result<u8, FbxError> {
    let value = *bytes
        .get(*offset)
        .ok_or_else(|| FbxError::Parse("truncated u8".to_owned()))?;
    *offset += 1;
    Ok(value)
}

fn read_i16(bytes: &[u8], offset: &mut usize) -> Result<i16, FbxError> {
    Ok(i16::from_le_bytes(
        slice(bytes, offset, 2)?.try_into().unwrap(),
    ))
}

fn read_u32(bytes: &[u8], offset: &mut usize) -> Result<u32, FbxError> {
    Ok(u32::from_le_bytes(
        slice(bytes, offset, 4)?.try_into().unwrap(),
    ))
}

fn read_u32_at(bytes: &[u8], offset: usize) -> Result<u32, FbxError> {
    let value = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| FbxError::Parse("truncated u32".to_owned()))?;
    Ok(u32::from_le_bytes(value.try_into().unwrap()))
}

fn read_u64(bytes: &[u8], offset: &mut usize) -> Result<u64, FbxError> {
    Ok(u64::from_le_bytes(
        slice(bytes, offset, 8)?.try_into().unwrap(),
    ))
}

fn read_i32(bytes: &[u8], offset: &mut usize) -> Result<i32, FbxError> {
    Ok(i32::from_le_bytes(
        slice(bytes, offset, 4)?.try_into().unwrap(),
    ))
}

fn read_f32(bytes: &[u8], offset: &mut usize) -> Result<f32, FbxError> {
    Ok(f32::from_le_bytes(
        slice(bytes, offset, 4)?.try_into().unwrap(),
    ))
}

fn read_i64(bytes: &[u8], offset: &mut usize) -> Result<i64, FbxError> {
    Ok(i64::from_le_bytes(
        slice(bytes, offset, 8)?.try_into().unwrap(),
    ))
}

fn read_f64(bytes: &[u8], offset: &mut usize) -> Result<f64, FbxError> {
    Ok(f64::from_le_bytes(
        slice(bytes, offset, 8)?.try_into().unwrap(),
    ))
}

// ---------------------------------------------------------------------------
// FBX semantic extraction
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct ModelRecord {
    id: i64,
    name: String,
    transform: Transform,
    static_transform: ModelStaticTransform,
    parent_id: Option<i64>,
}

#[derive(Debug, Clone, Copy)]
struct ModelStaticTransform {
    pre_rotation: Vec3,
    post_rotation: Vec3,
    rotation_offset: Vec3,
    rotation_pivot: Vec3,
    scaling_offset: Vec3,
    scaling_pivot: Vec3,
    rotation_order: u32,
}

impl Default for ModelStaticTransform {
    fn default() -> Self {
        Self {
            pre_rotation: Vec3::ZERO,
            post_rotation: Vec3::ZERO,
            rotation_offset: Vec3::ZERO,
            rotation_pivot: Vec3::ZERO,
            scaling_offset: Vec3::ZERO,
            scaling_pivot: Vec3::ZERO,
            rotation_order: 0,
        }
    }
}

impl ModelRecord {
    fn local_matrix_with(&self, base: &Transform) -> Mat4 {
        model_local_matrix(&self.static_transform, base)
    }

    fn local_transform(&self) -> Transform {
        transform_from_matrix(self.local_matrix_with(&self.transform))
    }
}

#[derive(Clone)]
struct GeometryBuffers {
    control_points: Vec<Vec3>,
    polygons: Vec<Vec<usize>>,
    normals: Vec<f64>,
    uvs: Vec<f64>,
    uv_indices: Vec<f64>,
}

fn geometry_buffers(geometry: &FbxNode) -> Option<GeometryBuffers> {
    let positions = geometry.child("Vertices")?.numbers();
    if positions.is_empty() {
        return None;
    }
    let control_points = positions
        .chunks_exact(3)
        .map(|v| Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32))
        .collect::<Vec<_>>();
    let polygon_indices = geometry
        .child("PolygonVertexIndex")
        .map(FbxNode::numbers)
        .unwrap_or_default()
        .into_iter()
        .map(|value| value as i64)
        .collect::<Vec<_>>();
    let polygons = polygon_corners(&polygon_indices);
    if polygons.is_empty() {
        return None;
    }
    Some(GeometryBuffers {
        control_points,
        polygons,
        normals: find_layer_numbers(geometry, "LayerElementNormal", "Normals"),
        uvs: find_layer_numbers(geometry, "LayerElementUV", "UV"),
        uv_indices: find_layer_numbers(geometry, "LayerElementUV", "UVIndex"),
    })
}

fn geometry_model_id(
    connections: &[(String, i64, i64)],
    geometry_id: i64,
    model_ids: &HashSet<i64>,
) -> Option<i64> {
    connections
        .iter()
        .find(|(kind, child, parent)| {
            kind == "OO" && *child == geometry_id && model_ids.contains(parent)
        })
        .map(|(_, _, parent)| *parent)
}

fn merge_static_geometries(
    geometries: &[(i64, GeometryBuffers)],
    connections: &[(String, i64, i64)],
    model_ids: &HashSet<i64>,
    model_bind: &HashMap<i64, Mat4>,
) -> MeshAsset {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut aabb_min = Vec3::splat(f32::INFINITY);
    let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
    for (geometry_id, geometry) in geometries {
        let matrix = geometry_model_id(connections, *geometry_id, model_ids)
            .and_then(|model_id| model_bind.get(&model_id).copied())
            .unwrap_or(Mat4::IDENTITY);
        let normal_matrix = matrix.inverse().transpose();
        let base = vertices.len() as u32;
        let mut corner = 0usize;
        for polygon in &geometry.polygons {
            if polygon.len() < 3 {
                continue;
            }
            for control in polygon {
                let local_position = geometry
                    .control_points
                    .get(*control)
                    .copied()
                    .unwrap_or(Vec3::ZERO);
                let normal = normal_for_corner(&geometry.normals, *control);
                let uv = uv_for_corner(&geometry.uvs, &geometry.uv_indices, corner, *control);
                let position = matrix.transform_point3(local_position);
                let normal = normal_matrix.transform_vector3(normal).normalize_or(normal);
                vertices.push(MeshVertex {
                    position,
                    normal,
                    tangent: tangent_for(normal),
                    uv,
                });
                aabb_min = aabb_min.min(position);
                aabb_max = aabb_max.max(position);
                corner += 1;
            }
            let start = base + (vertices.len() as u32 - base - polygon.len() as u32);
            for triangle in 1..polygon.len() - 1 {
                indices.extend_from_slice(&[
                    start,
                    start + triangle as u32,
                    start + triangle as u32 + 1,
                ]);
            }
        }
    }
    if vertices.is_empty() {
        aabb_min = Vec3::ZERO;
        aabb_max = Vec3::ZERO;
    }
    MeshAsset {
        vertices,
        indices,
        aabb_min,
        aabb_max,
    }
}

fn merge_skinned_model_parts(
    geometries: &[(i64, GeometryBuffers)],
    connections: &[(String, i64, i64)],
    model_ids: &HashSet<i64>,
    skeleton: &Skeleton,
    model_bone_indices: &HashMap<i64, usize>,
) -> SkinnedMeshData {
    let bind = skeleton.bind_pose_local_transforms();
    let global = skeleton.compute_global_bone_matrices(&bind);
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut aabb_min = Vec3::splat(f32::INFINITY);
    let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
    for (geometry_id, geometry) in geometries {
        let model_id = geometry_model_id(connections, *geometry_id, model_ids);
        let bone_index = model_id
            .and_then(|model_id| model_bone_indices.get(&model_id).copied())
            .or_else(|| skeleton.bones.first().map(|_| 0))
            .unwrap_or(0);
        let matrix = global.get(bone_index).copied().unwrap_or(Mat4::IDENTITY);
        let normal_matrix = matrix.inverse().transpose();
        let base = vertices.len() as u32;
        let mut corner = 0usize;
        for polygon in &geometry.polygons {
            if polygon.len() < 3 {
                continue;
            }
            for control in polygon {
                let local_position = geometry
                    .control_points
                    .get(*control)
                    .copied()
                    .unwrap_or(Vec3::ZERO);
                let position = matrix.transform_point3(local_position);
                let normal = normal_matrix
                    .transform_vector3(normal_for_corner(&geometry.normals, *control))
                    .normalize_or(Vec3::Y);
                vertices.push(SkinnedVertex {
                    position,
                    normal,
                    tangent: tangent_for(normal),
                    uv: uv_for_corner(&geometry.uvs, &geometry.uv_indices, corner, *control),
                    joint_indices: [bone_index.min(u16::MAX as usize) as u16, 0, 0, 0],
                    joint_weights: [1.0, 0.0, 0.0, 0.0],
                });
                aabb_min = aabb_min.min(position);
                aabb_max = aabb_max.max(position);
                corner += 1;
            }
            let start = base + (vertices.len() as u32 - base - polygon.len() as u32);
            for triangle in 1..polygon.len() - 1 {
                indices.extend_from_slice(&[
                    start,
                    start + triangle as u32,
                    start + triangle as u32 + 1,
                ]);
            }
        }
    }
    if vertices.is_empty() {
        aabb_min = Vec3::ZERO;
        aabb_max = Vec3::ZERO;
    }
    SkinnedMeshData {
        vertices,
        indices,
        aabb_min,
        aabb_max,
    }
}

fn model_bind_matrices(
    models: &[ModelRecord],
    skeleton: &Skeleton,
    model_bone_indices: &HashMap<i64, usize>,
) -> HashMap<i64, Mat4> {
    let mut result = HashMap::new();
    let bind = skeleton.bind_pose_local_transforms();
    let global = skeleton.compute_global_bone_matrices(&bind);
    for model in models {
        if let Some(index) = model_bone_indices.get(&model.id).copied() {
            if let Some(matrix) = global.get(index) {
                result.insert(model.id, *matrix);
            }
        }
    }
    result
}

fn extract_document(document: &FbxDocument) -> Result<ParsedFbx, FbxError> {
    let objects = document
        .objects()
        .ok_or_else(|| FbxError::Parse("missing Objects node".to_owned()))?;
    let connections = document.connections();
    let model_nodes = objects.children_named("Model").collect::<Vec<_>>();
    let model_ids = model_nodes
        .iter()
        .filter_map(|node| node.id())
        .collect::<HashSet<_>>();
    let mut models = Vec::new();
    for node in model_nodes {
        let Some(id) = node.id() else { continue };
        let name = node.display_name().unwrap_or_else(|| format!("Bone{id}"));
        let transform = model_transform(node);
        let static_transform = model_static_transform(node);
        let parent_id = connections
            .iter()
            .find(|(kind, child, parent)| {
                kind == "OO" && *child == id && model_ids.contains(parent)
            })
            .map(|(_, _, parent)| *parent);
        models.push(ModelRecord {
            id,
            name,
            transform,
            static_transform,
            parent_id,
        });
    }

    let geometry_nodes = objects
        .children_named("Geometry")
        .filter(|node| {
            node.child("Vertices").is_some() && node.child("PolygonVertexIndex").is_some()
        })
        .collect::<Vec<_>>();
    if geometry_nodes.is_empty() {
        return Err(FbxError::NoMesh);
    }
    let geometry_data = geometry_nodes
        .iter()
        .filter_map(|node| {
            let id = node.id()?;
            geometry_buffers(node).map(|buffers| (id, buffers))
        })
        .collect::<Vec<_>>();
    if geometry_data.is_empty() {
        return Err(FbxError::NoMesh);
    }

    let all_model_ids = models.iter().map(|model| model.id).collect::<HashSet<_>>();
    let all_model_bones = models.iter().map(|model| model.id).collect::<Vec<_>>();
    let cluster_nodes = document
        .all_nodes("Deformer")
        .into_iter()
        .filter(|node| node.values.iter().any(|value| value.contains("Cluster")))
        .collect::<Vec<_>>();
    let bone_ids = cluster_bones(&cluster_nodes, &connections, &models);
    let (skin_skeleton, skin_bone_indices) = build_skeleton(&models, &connections, &bone_ids);
    let material = extract_material(objects, &connections, geometry_nodes[0]);
    let has_animation =
        document.find_node("Takes").is_some() || !document.all_nodes("AnimationStack").is_empty();

    if !skin_skeleton.bones.is_empty() {
        let (control_points, polygons, normals, uvs, uv_indices) = {
            let geometry = &geometry_data[0].1;
            (
                geometry.control_points.clone(),
                geometry.polygons.clone(),
                geometry.normals.clone(),
                geometry.uvs.clone(),
                geometry.uv_indices.clone(),
            )
        };
        let influences = collect_influences(
            &cluster_nodes,
            &connections,
            &skin_bone_indices,
            &control_points,
        );
        let (vertices, indices, aabb_min, aabb_max) = build_skinned_geometry(
            &control_points,
            &polygons,
            &normals,
            &uvs,
            &uv_indices,
            &influences,
        );
        let animations = extract_animations(document, &skin_skeleton, &models);
        return Ok(ParsedFbx {
            static_mesh: None,
            skinned_mesh: Some(SkinnedMeshData {
                vertices,
                indices,
                aabb_min,
                aabb_max,
            }),
            skeleton: skin_skeleton,
            animations,
            material,
        });
    }

    // Real-world FBX files commonly animate a hierarchy of rigid mesh parts
    // instead of using a Skin/Cluster deformer. Treat such animated hierarchies
    // as characters too: every mesh part becomes a weighted 1.0 bone, which
    // preserves the authored part animation through the normal Character path.
    if has_animation && !models.is_empty() {
        let (skeleton, model_bone_indices) =
            build_skeleton(&models, &connections, &all_model_bones);
        if !skeleton.bones.is_empty() {
            let mesh = merge_skinned_model_parts(
                &geometry_data,
                &connections,
                &all_model_ids,
                &skeleton,
                &model_bone_indices,
            );
            let animations = extract_animations(document, &skeleton, &models);
            return Ok(ParsedFbx {
                static_mesh: None,
                skinned_mesh: Some(mesh),
                skeleton,
                animations,
                material,
            });
        }
    }

    // Static models can contain several mesh nodes (for example a modular
    // weapon or a multi-part prop). Merge them into one MeshAsset so the first
    // arbitrary Geometry is not mistaken for the whole model.
    let (bind_skeleton, model_bone_indices) =
        build_skeleton(&models, &connections, &all_model_bones);
    let model_bind = model_bind_matrices(&models, &bind_skeleton, &model_bone_indices);
    let mesh = merge_static_geometries(&geometry_data, &connections, &all_model_ids, &model_bind);
    Ok(ParsedFbx {
        static_mesh: Some(mesh),
        skinned_mesh: None,
        skeleton: Skeleton::default(),
        animations: Vec::new(),
        material,
    })
}

fn model_transform(node: &FbxNode) -> Transform {
    let mut transform = Transform::default();
    let apply = |name: &str, target: &mut Vec3| {
        if let Some(property) = find_property(node, name) {
            let values = property
                .values
                .iter()
                .filter_map(|value| value.parse::<f32>().ok())
                .collect::<Vec<_>>();
            if values.len() >= 3 {
                *target = Vec3::new(values[0], values[1], values[2]);
            }
        }
        if let Some(child) = node.child(name) {
            let values = child.numbers();
            if values.len() >= 3 {
                *target = Vec3::new(values[0] as f32, values[1] as f32, values[2] as f32);
            }
        }
    };
    apply("Lcl Translation", &mut transform.position);
    apply("Lcl Rotation", &mut transform.rotation_euler_deg);
    apply("Lcl Scaling", &mut transform.scale);
    transform
}

fn model_static_transform(node: &FbxNode) -> ModelStaticTransform {
    let mut transform = ModelStaticTransform::default();
    let vec3 = |name: &str, target: &mut Vec3| {
        if let Some(property) = find_property(node, name) {
            let values = numeric_values(property);
            if values.len() >= 3 {
                *target = Vec3::new(values[0] as f32, values[1] as f32, values[2] as f32);
            }
        }
    };
    vec3("PreRotation", &mut transform.pre_rotation);
    vec3("PostRotation", &mut transform.post_rotation);
    vec3("RotationOffset", &mut transform.rotation_offset);
    vec3("RotationPivot", &mut transform.rotation_pivot);
    vec3("ScalingOffset", &mut transform.scaling_offset);
    vec3("ScalingPivot", &mut transform.scaling_pivot);
    transform.rotation_order = find_property(node, "RotationOrder")
        .and_then(|property| numeric_values(property).last().copied())
        .map(|value| value.max(0.0) as u32)
        .unwrap_or(0);
    transform
}

fn euler_rotation(degrees: Vec3, order: u32) -> Quat {
    let x = Quat::from_rotation_x(degrees.x.to_radians());
    let y = Quat::from_rotation_y(degrees.y.to_radians());
    let z = Quat::from_rotation_z(degrees.z.to_radians());
    // FBX Euler orders are applied in the listed axis order (extrinsic).
    match order {
        1 => y * z * x,
        2 => x * z * y,
        3 => z * x * y,
        4 => y * x * z,
        5 => x * y * z,
        _ => z * y * x,
    }
}

fn model_local_matrix(static_transform: &ModelStaticTransform, base: &Transform) -> Mat4 {
    // FBX SDK local transform:
    // T * Roff * Rp * Rpre * R * Rpost^-1 * Rp^-1 * Soff * Sp * S * Sp^-1.
    // Baking this matrix into the skeleton bind pose and animation keys keeps
    // joint PreRotation and pivots intact without runtime FBX dependencies.
    let rotation = euler_rotation(base.rotation_euler_deg, static_transform.rotation_order);
    let pre_rotation = euler_rotation(
        static_transform.pre_rotation,
        static_transform.rotation_order,
    );
    let post_rotation = euler_rotation(
        static_transform.post_rotation,
        static_transform.rotation_order,
    );
    let rotation_pivot = Mat4::from_translation(static_transform.rotation_pivot);
    let scaling_pivot = Mat4::from_translation(static_transform.scaling_pivot);
    Mat4::from_translation(base.position)
        * Mat4::from_translation(static_transform.rotation_offset)
        * rotation_pivot
        * Mat4::from_quat(pre_rotation)
        * Mat4::from_quat(rotation)
        * Mat4::from_quat(post_rotation).inverse()
        * rotation_pivot.inverse()
        * Mat4::from_translation(static_transform.scaling_offset)
        * scaling_pivot
        * Mat4::from_scale(base.scale)
        * scaling_pivot.inverse()
}

fn transform_from_matrix(matrix: Mat4) -> Transform {
    let (scale, rotation, position) = matrix.to_scale_rotation_translation();
    let (x, y, z) = rotation.to_euler(EulerRot::XYZ);
    Transform {
        position,
        rotation_euler_deg: Vec3::new(x.to_degrees(), y.to_degrees(), z.to_degrees()),
        scale,
    }
}

fn find_property<'a>(node: &'a FbxNode, name: &str) -> Option<&'a FbxNode> {
    node.children_named("Properties70")
        .flat_map(|properties| properties.children_named("P"))
        .find(|property| property.values.first().map(String::as_str) == Some(name))
}

fn find_layer_numbers(node: &FbxNode, layer_name: &str, field: &str) -> Vec<f64> {
    node.children_named(layer_name)
        .flat_map(|layer| layer.children_named(field))
        .next()
        .map(FbxNode::numbers)
        .unwrap_or_default()
}

fn polygon_corners(values: &[i64]) -> Vec<Vec<usize>> {
    let mut polygons = Vec::new();
    let mut current = Vec::new();
    for value in values {
        let index = if *value < 0 {
            (-*value - 1) as usize
        } else {
            *value as usize
        };
        current.push(index);
        if *value < 0 {
            polygons.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        polygons.push(current);
    }
    polygons
}

fn build_skinned_geometry(
    control_points: &[Vec3],
    polygons: &[Vec<usize>],
    normals: &[f64],
    uvs: &[f64],
    uv_indices: &[f64],
    influences: &[Vec<(u16, f32)>],
) -> (Vec<SkinnedVertex>, Vec<u32>, Vec3, Vec3) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut corner_index = 0usize;
    for polygon in polygons {
        if polygon.len() < 3 {
            continue;
        }
        let start = vertices.len() as u32;
        for control in polygon {
            let position = control_points.get(*control).copied().unwrap_or(Vec3::ZERO);
            let normal = normal_for_corner(normals, *control);
            let uv = uv_for_corner(uvs, uv_indices, corner_index, *control);
            let weights = influences
                .get(*control)
                .cloned()
                .unwrap_or_else(|| vec![(0, 1.0)]);
            let mut joint_indices = [0u16; 4];
            let mut joint_weights = [0.0f32; 4];
            for (slot, (index, weight)) in weights.iter().take(4).enumerate() {
                joint_indices[slot] = *index;
                joint_weights[slot] = *weight;
            }
            let total: f32 = joint_weights.iter().sum();
            if total > f32::EPSILON {
                for weight in &mut joint_weights {
                    *weight /= total;
                }
            } else {
                joint_weights[0] = 1.0;
            }
            vertices.push(SkinnedVertex {
                position,
                normal,
                tangent: tangent_for(normal),
                uv,
                joint_indices,
                joint_weights,
            });
            corner_index += 1;
        }
        for triangle in 1..polygon.len() - 1 {
            indices.extend_from_slice(&[
                start,
                start + triangle as u32,
                start + triangle as u32 + 1,
            ]);
        }
    }
    let mut aabb_min = Vec3::splat(f32::INFINITY);
    let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
    for vertex in &vertices {
        aabb_min = aabb_min.min(vertex.position);
        aabb_max = aabb_max.max(vertex.position);
    }
    (vertices, indices, aabb_min, aabb_max)
}

fn normal_for_corner(normals: &[f64], control_index: usize) -> Vec3 {
    if control_index * 3 + 2 < normals.len() {
        Vec3::new(
            normals[control_index * 3] as f32,
            normals[control_index * 3 + 1] as f32,
            normals[control_index * 3 + 2] as f32,
        )
        .normalize_or(Vec3::Y)
    } else {
        Vec3::Y
    }
}

fn uv_for_corner(uvs: &[f64], uv_indices: &[f64], corner: usize, control: usize) -> Vec2 {
    let index = if uv_indices.len() > corner {
        uv_indices[corner] as usize
    } else {
        control
    };
    if index * 2 + 1 < uvs.len() {
        Vec2::new(uvs[index * 2] as f32, uvs[index * 2 + 1] as f32)
    } else {
        Vec2::ZERO
    }
}

fn tangent_for(normal: Vec3) -> Vec3 {
    normal.cross(Vec3::Z).normalize_or(Vec3::X)
}

fn cluster_bones(
    clusters: &[&FbxNode],
    connections: &[(String, i64, i64)],
    models: &[ModelRecord],
) -> Vec<i64> {
    let mut bones = Vec::new();
    for cluster in clusters {
        let Some(cluster_id) = cluster.id() else {
            continue;
        };
        if let Some((_, child, _)) = connections
            .iter()
            .find(|(kind, _, parent)| kind == "OO" && *parent == cluster_id)
        {
            if models.iter().any(|model| model.id == *child) {
                bones.push(*child);
            }
        }
    }
    bones.sort_unstable();
    bones.dedup();
    bones
}

fn build_skeleton(
    models: &[ModelRecord],
    connections: &[(String, i64, i64)],
    initial_bones: &[i64],
) -> (Skeleton, HashMap<i64, usize>) {
    if initial_bones.is_empty() {
        return (Skeleton::default(), HashMap::new());
    }
    let by_id = models
        .iter()
        .enumerate()
        .map(|(index, model)| (model.id, index))
        .collect::<HashMap<_, _>>();
    let mut ids = initial_bones.iter().copied().collect::<HashSet<_>>();
    // Include ancestors so Root is represented even when it is not clustered.
    for id in initial_bones {
        let mut current = *id;
        while let Some((_, child, parent)) = connections
            .iter()
            .find(|(kind, child, _)| kind == "OO" && *child == current)
        {
            if by_id.contains_key(parent) {
                ids.insert(*parent);
                current = *parent;
            } else {
                break;
            }
            let _ = child;
        }
    }
    let mut ordered = models
        .iter()
        .filter(|model| ids.contains(&model.id))
        .collect::<Vec<_>>();
    ordered.sort_by_key(|model| model.id);
    let index_by_id = ordered
        .iter()
        .enumerate()
        .map(|(index, model)| (model.id, index))
        .collect::<HashMap<_, _>>();
    let bone_index_by_id = index_by_id.clone();
    let bones = ordered
        .iter()
        .map(|model| Bone {
            name: model.name.clone(),
            parent_index: model
                .parent_id
                .and_then(|parent| index_by_id.get(&parent).copied()),
            local_bind_transform: model.local_transform(),
            inverse_bind_matrix: Mat4::IDENTITY,
        })
        .collect::<Vec<_>>();
    let mut skeleton = Skeleton { bones };
    skeleton.recompute_inverse_bind_matrices();
    (skeleton, bone_index_by_id)
}

fn collect_influences(
    clusters: &[&FbxNode],
    connections: &[(String, i64, i64)],
    bone_index_by_id: &HashMap<i64, usize>,
    control_points: &[Vec3],
) -> Vec<Vec<(u16, f32)>> {
    let mut influences = vec![Vec::new(); control_points.len()];
    for cluster in clusters {
        let Some(cluster_id) = cluster.id() else {
            continue;
        };
        let Some((_, bone_id, _)) = connections
            .iter()
            .find(|(kind, _, parent)| kind == "OO" && *parent == cluster_id)
        else {
            continue;
        };
        let Some(bone_index) = bone_index_by_id.get(bone_id).copied() else {
            continue;
        };
        let indexes = cluster
            .child("Indexes")
            .map(FbxNode::numbers)
            .unwrap_or_default();
        let weights = cluster
            .child("Weights")
            .map(FbxNode::numbers)
            .unwrap_or_default();
        for (index, weight) in indexes.into_iter().zip(weights) {
            let index = index as usize;
            if index < influences.len() {
                influences[index].push((bone_index as u16, weight as f32));
            }
        }
    }
    for vertex in &mut influences {
        vertex.sort_by(|left, right| right.1.total_cmp(&left.1));
        vertex.truncate(4);
    }
    influences
}

fn extract_material(
    objects: &FbxNode,
    connections: &[(String, i64, i64)],
    geometry: &FbxNode,
) -> MaterialAsset {
    let Some(material) = objects.children_named("Material").next() else {
        return MaterialAsset::default();
    };
    let mut asset = MaterialAsset::default();
    asset.name = material
        .display_name()
        .unwrap_or_else(|| "FBX Material".to_owned());
    if let Some(values) = find_property(material, "DiffuseColor").map(|node| numeric_values(node)) {
        if values.len() >= 3 {
            asset.base_color = [values[0] as f32, values[1] as f32, values[2] as f32, 1.0];
        }
    }
    if let Some(values) = find_property(material, "SpecularColor").map(|node| numeric_values(node))
    {
        if values.len() >= 3 {
            asset.reflectance = ((values[0] + values[1] + values[2]) / 3.0).clamp(0.0, 1.0) as f32;
            asset.metallic =
                ((values[0] + values[1] + values[2]) / 3.0 * 0.25).clamp(0.0, 1.0) as f32;
        }
    }
    if let Some(values) = find_property(material, "ShininessExponent")
        .or_else(|| find_property(material, "Shininess"))
        .map(|node| numeric_values(node))
    {
        if let Some(value) = values.first() {
            asset.smoothness = (*value as f32 / 100.0).clamp(0.0, 1.0);
        }
    }
    if let Some(values) = find_property(material, "Emissive").map(|node| numeric_values(node)) {
        if values.len() >= 3 {
            asset.emission_enabled = values.iter().any(|value| *value > 0.0);
            asset.emission_color = [values[0] as f32, values[1] as f32, values[2] as f32];
        }
    }

    if let Some(geometry_id) = geometry.id() {
        let material_ids = connections
            .iter()
            .filter(|(kind, _, parent)| kind == "OO" && *parent == geometry_id)
            .map(|(_, child, _)| *child)
            .collect::<HashSet<_>>();
        for texture in objects.children_named("Texture") {
            let Some(texture_id) = texture.id() else {
                continue;
            };
            if !material_ids.contains(&texture_id)
                && !connection_between(connections, texture_id, material.id())
            {
                continue;
            }
            let path = texture
                .child("RelativeFilename")
                .or_else(|| texture.child("FileName"))
                .and_then(|node| node.first_string())
                .map(|value| value.replace('\\', "/"));
            if let Some(path) = path {
                let lower = path.to_ascii_lowercase();
                if lower.contains("normal") {
                    asset.normal_map = Some(path);
                } else if lower.ends_with(".png")
                    || lower.ends_with(".jpg")
                    || lower.ends_with(".jpeg")
                    || lower.ends_with(".bmp")
                {
                    asset.albedo_texture = Some(path);
                }
            }
        }
    }
    asset
}

fn connection_between(connections: &[(String, i64, i64)], child: i64, parent: Option<i64>) -> bool {
    parent.is_some_and(|parent| {
        connections
            .iter()
            .any(|(_, c, p)| *c == child && *p == parent)
    })
}

fn numeric_values(node: &FbxNode) -> Vec<f64> {
    node.values
        .iter()
        .filter_map(|value| value.parse::<f64>().ok())
        .collect()
}

fn extract_animations(
    document: &FbxDocument,
    skeleton: &Skeleton,
    models: &[ModelRecord],
) -> Vec<AnimationClip> {
    let mut clips = Vec::new();
    let takes = document
        .find_node("Takes")
        .map(|node| node.children_named("Take").collect::<Vec<_>>())
        .unwrap_or_default();
    let animation_stacks = document
        .all_nodes("AnimationStack")
        .into_iter()
        .map(|node| node.clone())
        .collect::<Vec<_>>();
    for take in takes.iter().copied().chain(animation_stacks.iter()) {
        let name = take
            .display_name()
            .unwrap_or_else(|| format!("Take {}", clips.len() + 1))
            .trim_start_matches("Take::")
            .to_owned();
        let mut clip = AnimationClip {
            name,
            ..AnimationClip::default()
        };
        for track_node in take.children_named("BoneTrack") {
            let Some(bone_index) = track_node
                .values
                .first()
                .and_then(|value| value.parse::<usize>().ok())
            else {
                continue;
            };
            let bone_name = skeleton
                .bones
                .get(bone_index)
                .map(|bone| bone.name.clone())
                .or_else(|| track_node.values.get(1).cloned())
                .unwrap_or_else(|| format!("Bone {bone_index}"));
            let mut track = BoneTrack {
                bone_index,
                bone_name: bone_name.clone(),
                keys: Vec::new(),
            };
            for key in track_node.children_named("Key") {
                let values = key
                    .values
                    .iter()
                    .filter_map(|value| value.parse::<f32>().ok())
                    .collect::<Vec<_>>();
                if values.len() < 10 {
                    continue;
                }
                let base = Transform {
                    position: Vec3::new(values[1], values[2], values[3]),
                    rotation_euler_deg: Vec3::new(values[4], values[5], values[6]),
                    scale: Vec3::new(values[7], values[8], values[9]),
                };
                let local_transform = models
                    .iter()
                    .find(|model| model.name == bone_name)
                    .map_or(base, |model| {
                        transform_from_matrix(model.local_matrix_with(&base))
                    });
                track.keys.push(TransformKey {
                    time: values[0].max(0.0),
                    local_transform,
                });
            }
            track
                .keys
                .sort_by(|left, right| left.time.total_cmp(&right.time));
            if !track.keys.is_empty() {
                clip.duration = clip
                    .duration
                    .max(track.keys.last().map(|key| key.time).unwrap_or(0.0));
                clip.tracks.push(track);
            }
        }
        if !clip.tracks.is_empty() {
            clips.push(clip);
        }
    }
    if clips.is_empty() {
        clips = extract_curve_animations(document, skeleton, models);
    }
    clips
}

#[derive(Default)]
struct CurveChannel {
    times: Vec<f32>,
    values: Vec<f32>,
}

fn connection_property_name(
    document: &FbxDocument,
    child_id: i64,
    parent_id: i64,
) -> Option<String> {
    document
        .find_node("Connections")?
        .children_named("C")
        .find(|connection| {
            connection.values.first().map(String::as_str) == Some("OP")
                && connection
                    .values
                    .get(1)
                    .and_then(|value| value.parse::<i64>().ok())
                    == Some(child_id)
                && connection
                    .values
                    .get(2)
                    .and_then(|value| value.parse::<i64>().ok())
                    == Some(parent_id)
        })
        .and_then(|connection| connection.values.get(3).cloned())
}

fn axis_from_property(property: &str) -> Option<usize> {
    match property.rsplit('|').next()?.trim() {
        "X" | "x" => Some(0),
        "Y" | "y" => Some(1),
        "Z" | "z" => Some(2),
        _ => None,
    }
}

fn extract_curve_animations(
    document: &FbxDocument,
    skeleton: &Skeleton,
    models: &[ModelRecord],
) -> Vec<AnimationClip> {
    let connections = document.connections();
    let model_ids = models.iter().map(|model| model.id).collect::<HashSet<_>>();
    let stack_ids = document
        .all_nodes("AnimationStack")
        .into_iter()
        .filter_map(|node| node.id().map(|id| (id, node.clone())))
        .collect::<HashMap<_, _>>();
    let layer_stack = connections
        .iter()
        .filter(|(_, child, parent)| stack_ids.contains_key(parent) && !model_ids.contains(child))
        .map(|(_, child, parent)| (*child, *parent))
        .collect::<HashMap<_, _>>();
    let curve_nodes = document.all_nodes("AnimationCurveNode");
    let mut grouped: HashMap<i64, HashMap<usize, [[CurveChannel; 3]; 3]>> = HashMap::new();
    for curve_node in curve_nodes {
        let Some(node_id) = curve_node.id() else {
            continue;
        };
        let Some(bone_model) = connections
            .iter()
            .find(|(_, child, parent)| *child == node_id && model_ids.contains(parent))
            .map(|(_, _, parent)| *parent)
        else {
            continue;
        };
        let Some(bone_index) = skeleton.find_bone_index(
            models
                .iter()
                .find(|model| model.id == bone_model)
                .map(|model| model.name.as_str())
                .unwrap_or_default(),
        ) else {
            continue;
        };
        let stack_id = connections
            .iter()
            .find_map(|(_, child, parent)| {
                if *child != node_id {
                    return None;
                }
                stack_ids
                    .get(parent)
                    .map(|_| *parent)
                    .or_else(|| layer_stack.get(parent).copied())
            })
            .or_else(|| stack_ids.keys().next().copied())
            .unwrap_or(0);
        let name = curve_node
            .display_name()
            .unwrap_or_default()
            .to_ascii_uppercase();
        let channel = match name.as_str() {
            "T" | "TRANSLATION" => 0,
            "R" | "ROTATION" => 1,
            "S" | "SCALE" | "SCALING" => 2,
            _ => continue,
        };
        let curves = document
            .all_nodes("AnimationCurve")
            .into_iter()
            .filter(|curve| {
                curve.id().is_some_and(|curve_id| {
                    connections
                        .iter()
                        .any(|(_, child, parent)| *child == curve_id && *parent == node_id)
                })
            })
            .collect::<Vec<_>>();
        let entry = grouped
            .entry(stack_id)
            .or_default()
            .entry(bone_index)
            .or_default();
        for (curve_index, curve) in curves.into_iter().enumerate() {
            let Some(curve_id) = curve.id() else {
                continue;
            };
            let axis = connection_property_name(document, curve_id, node_id)
                .as_deref()
                .and_then(axis_from_property)
                .or_else(|| (curve_index < 3).then_some(curve_index))
                .unwrap_or(0);
            let mut times = curve
                .child("KeyTime")
                .map(FbxNode::numbers)
                .unwrap_or_default()
                .into_iter()
                .map(|time| {
                    if time > 10_000.0 {
                        (time / 46_186_158_000.0) as f32
                    } else {
                        time as f32
                    }
                })
                .collect::<Vec<_>>();
            let values = curve
                .child("KeyValueFloat")
                .map(FbxNode::numbers)
                .unwrap_or_default()
                .into_iter()
                .map(|value| value as f32)
                .collect::<Vec<_>>();
            let count = times.len().min(values.len());
            times.truncate(count);
            let mut values = values;
            values.truncate(count);
            if count > 0 {
                entry[channel][axis].times = times;
                entry[channel][axis].values = values;
            }
        }
    }

    let mut clips = Vec::new();
    for (stack_id, bones) in grouped {
        let name = stack_ids
            .get(&stack_id)
            .and_then(|node| node.display_name())
            .unwrap_or_else(|| "Take".to_owned());
        let mut clip = AnimationClip {
            name: name.trim_start_matches("AnimStack::").to_owned(),
            ..AnimationClip::default()
        };
        let bind = skeleton.bind_pose_local_transforms();
        for (bone_index, channels) in bones {
            let model = models
                .iter()
                .find(|model| {
                    skeleton
                        .bones
                        .get(bone_index)
                        .is_some_and(|bone| bone.name == model.name)
                })
                .cloned();
            let mut times = channels
                .iter()
                .flat_map(|channel| channel.iter().flat_map(|curve| curve.times.iter().copied()))
                .collect::<Vec<_>>();
            times.sort_by(|left, right| left.total_cmp(right));
            times.dedup_by(|left, right| (*left - *right).abs() < 1.0e-4);
            let mut track = BoneTrack {
                bone_index,
                bone_name: skeleton
                    .bones
                    .get(bone_index)
                    .map(|bone| bone.name.clone())
                    .unwrap_or_default(),
                keys: Vec::new(),
            };
            for time in times {
                let mut transform = model
                    .as_ref()
                    .map(|model| model.transform)
                    .or_else(|| bind.get(bone_index).copied())
                    .unwrap_or_default();
                for (channel, curves) in channels.iter().enumerate() {
                    for (axis, curve) in curves.iter().enumerate() {
                        if curve.times.is_empty() {
                            continue;
                        }
                        let value = sample_curve(curve, time);
                        match channel {
                            0 => transform.position[axis] = value,
                            1 => transform.rotation_euler_deg[axis] = value,
                            _ => transform.scale[axis] = value,
                        }
                    }
                }
                let transform = model.as_ref().map_or(transform, |model| {
                    transform_from_matrix(model.local_matrix_with(&transform))
                });
                track.keys.push(TransformKey {
                    time,
                    local_transform: transform,
                });
            }
            if !track.keys.is_empty() {
                clip.duration = clip
                    .duration
                    .max(track.keys.last().map(|key| key.time).unwrap_or(0.0));
                clip.tracks.push(track);
            }
        }
        if !clip.tracks.is_empty() {
            clips.push(clip);
        }
    }
    clips
}

fn sample_curve(curve: &CurveChannel, time: f32) -> f32 {
    if curve.times.is_empty() {
        return 0.0;
    }
    if time <= curve.times[0] {
        return curve.values.first().copied().unwrap_or(0.0);
    }
    let last = curve.times.len() - 1;
    if time >= curve.times[last] {
        return curve.values.get(last).copied().unwrap_or(0.0);
    }
    let upper = curve
        .times
        .iter()
        .position(|sample| *sample >= time)
        .unwrap_or(last);
    let left = upper.saturating_sub(1);
    let span = (curve.times[upper] - curve.times[left]).max(f32::EPSILON);
    let fraction = ((time - curve.times[left]) / span).clamp(0.0, 1.0);
    curve.values[left] + (curve.values[upper] - curve.values[left]) * fraction
}

fn normalize_asset_folder(folder: &str) -> Result<String, FbxError> {
    let folder = folder.trim().trim_matches(['/', '\\']).replace('\\', "/");
    if folder == "assets" || folder.starts_with("assets/") {
        Ok(folder)
    } else if folder.is_empty() {
        Ok("assets".to_owned())
    } else {
        Err(FbxError::OutsideAssets(folder))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::AssetKind;
    use std::path::PathBuf;

    const STATIC_FBX: &str = r#"
; simple static FBX-like scene
Objects: {
    Geometry: 100, "Geometry::Obelisk", "Mesh" {
        Vertices: *12 {
            a: -0.5,0,-0.5,0.5,0,-0.5,0.5,2,-0.5,-0.5,2,-0.5
        }
        PolygonVertexIndex: *6 {
            a: 0,1,2,-1,0,2,3,-1
        }
        LayerElementNormal: 0 {
            Normals: *12 { a: 0,1,0,0,1,0,0,1,0,0,1,0 }
        }
    }
    Material: 200, "Material::Stone", "" {
        Properties70: {
            P: "DiffuseColor", "Color", "", "A",0.35,0.32,0.28,1
            P: "ShininessExponent", "Number", "", "A",24
        }
    }
    Model: 300, "Model::Obelisk", "Mesh" {
        Properties70: {
            P: "Lcl Translation", "Lcl Translation", "", "A",0,0,0
        }
    }
}
Connections: {
    C: "OO", 100, 300
    C: "OO", 200, 300
}
"#;

    const RIGGED_FBX: &str = r#"
Objects: {
    Geometry: 100, "Geometry::CyberBot", "Mesh" {
        Vertices: *12 { a: -0.5,0,-0.5, 0.5,0,-0.5, 0.5,2,-0.5, -0.5,2,-0.5 }
        PolygonVertexIndex: *6 { a: 0,1,2,-1, 0,2,3,-1 }
        LayerElementNormal: 0 { Normals: *12 { a: 0,0,-1,0,0,-1,0,0,-1,0,0,-1 } }
    }
    Model: 300, "Model::Root", "LimbNode" { Properties70: { P: "Lcl Translation", "Lcl Translation", "", "A",0,0,0 } }
    Model: 301, "Model::Spine", "LimbNode" { Properties70: { P: "Lcl Translation", "Lcl Translation", "", "A",0,1,0 } }
    Deformer: 400, "Deformer::Skin", "Skin" { }
    Deformer: 401, "SubDeformer::Cluster", "Cluster" {
        Indexes: *4 { a: 0,1,2,3 }
        Weights: *4 { a: 1,1,1,1 }
    }
    Material: 200, "Material::CyberBot", "" { Properties70: { P: "DiffuseColor", "Color", "", "A",0.2,0.8,1,1 } }
}
Connections: {
    C: "OO", 100, 300
    C: "OO", 200, 300
    C: "OO", 400, 100
    C: "OO", 401, 400
    C: "OO", 300, 401
    C: "OO", 301, 401
}
Takes: {
    Take: 1, "Take::Idle", "" {
        BoneTrack: 0, "Root" {
            Key: 0, 0,0,0, 0,0,0, 1,1,1
            Key: 1, 0,0.1,0, 0,0,0, 1,1,1
        }
    }
    Take: 2, "Take::Walk", "" {
        BoneTrack: 0, "Root" {
            Key: 0, 0,0,0, 0,0,0, 1,1,1
            Key: 1, 0,0,0, 0,0,0, 1,1,1
        }
    }
}
"#;

    fn write_temp(name: &str, source: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "nuts_fbx_{}_{}_{}.fbx",
            std::process::id(),
            crate::hub::unix_now(),
            name
        ));
        std::fs::write(&path, source).expect("write fbx");
        path
    }

    #[test]
    fn binary_array_values_are_split_by_the_number_reader() {
        let node = FbxNode {
            name: "Vertices".to_owned(),
            values: vec!["-1,0,0,1,2,3".to_owned()],
            children: Vec::new(),
        };
        assert_eq!(node.numbers(), vec![-1.0, 0.0, 0.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn ascii_wrapped_array_lines_are_joined() {
        let document = parse_ascii(
            r#"
Objects: {
    Geometry: 1, "Geometry::Wrapped", "Mesh" {
        Vertices: *6 {
            a: 0,0,0,
                1,0,0,
                0,1,0
        }
    }
}
"#,
        )
        .expect("parse wrapped text");
        let geometry = document.find_node("Geometry").expect("geometry");
        let vertices = geometry.child("Vertices").expect("vertices");
        assert_eq!(
            vertices.child("a").expect("array").numbers(),
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        );
    }

    #[test]
    fn static_fbx_import_creates_material_and_model() {
        let root = std::env::temp_dir().join(format!("nuts_fbx_static_{}", crate::hub::unix_now()));
        std::fs::create_dir_all(root.join("assets/models")).expect("mkdir");
        let path = write_temp("static", STATIC_FBX);
        let stem = path
            .file_stem()
            .and_then(|value| value.to_str())
            .unwrap_or("static");
        let expected_material = format!("assets/materials/{stem}.nutmat");
        let outcome = import_fbx_into_project(&path, &root, "assets/models").expect("import");
        match outcome {
            FbxImportOutcome::StaticModel {
                model_entry,
                material_path,
            } => {
                assert_eq!(model_entry.kind, AssetKind::Model3D);
                assert_eq!(material_path, expected_material);
                assert!(root.join(&material_path).is_file());
            }
            _ => panic!("static fbX must remain a model"),
        }
        std::fs::remove_file(path).ok();
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn rigged_fbx_import_creates_character_and_animation_takes() {
        let root = std::env::temp_dir().join(format!("nuts_fbx_rigged_{}", crate::hub::unix_now()));
        std::fs::create_dir_all(root.join("assets/characters")).expect("mkdir");
        let path = write_temp("rigged", RIGGED_FBX);
        let stem = path
            .file_stem()
            .and_then(|value| value.to_str())
            .unwrap_or("rigged");
        let expected_material = format!("assets/materials/{stem}.nutmat");
        let outcome = import_fbx_into_project(&path, &root, "assets/characters").expect("import");
        match outcome {
            FbxImportOutcome::RiggedCharacter {
                nutchar_entry,
                material_path,
                take_count,
            } => {
                assert_eq!(nutchar_entry.kind, AssetKind::Character);
                assert_eq!(material_path, expected_material);
                assert!(root.join(&material_path).is_file());
                assert_eq!(take_count, 2);
                let character =
                    CharacterAsset::load_from_file(&root.join(&nutchar_entry.relative_path))
                        .expect("load character");
                assert!(!character.skeleton.bones.is_empty());
                assert_eq!(character.animations.len(), 2);
            }
            _ => panic!("rigged fbx must become a character"),
        }
        std::fs::remove_file(path).ok();
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn fbx_unit_scale_uses_global_settings() {
        let document = parse_ascii(
            r#"
GlobalSettings: {
    Properties70: {
        P: "UnitScaleFactor", "double", "Number", "", 1
    }
}
"#,
        )
        .expect("parse units");
        assert!((document.unit_scale() - 0.01).abs() < 1.0e-6);

        let document = parse_ascii(
            r#"
GlobalSettings: {
    Properties70: {
        P: "UnitScaleFactor", "double", "Number", "", 100
    }
}
"#,
        )
        .expect("parse meters");
        assert!((document.unit_scale() - 1.0).abs() < 1.0e-6);

        assert!(
            (parse_ascii("Objects: { }")
                .expect("parse empty")
                .unit_scale()
                - 1.0)
                .abs()
                < 1.0e-6
        );
    }

    #[test]
    fn standard_animation_curves_become_a_clip() {
        let document = parse_ascii(
            r#"
Objects: {
    AnimationStack: 500, "AnimStack::Wave", "" { }
    AnimationLayer: 501, "AnimLayer::BaseLayer", "" { }
    AnimationCurveNode: 502, "AnimCurveNode::T", "" {
        Properties70: { P: "d|X", "Number", "", "A",0 }
    }
    AnimationCurve: 503, "AnimCurve::", "" {
        KeyTime: *2 { a: 0, 46186158000 }
        KeyValueFloat: *2 { a: 0, 1.5 }
    }
    AnimationCurveNode: 504, "AnimCurveNode::filmboxTypeID", "" {
        Properties70: { P: "d|filmboxTypeID", "Integer", "", "A",5 }
    }
    AnimationCurve: 505, "AnimCurve::", "" {
        KeyTime: *2 { a: 0, 46186158000 }
        KeyValueFloat: *2 { a: 5, 42 }
    }
}
Connections: {
    C: "OO", 501, 500
    C: "OO", 502, 501
    C: "OO", 502, 301
    C: "OP", 503, 502, "d|X"
    C: "OO", 504, 501
    C: "OO", 504, 301
    C: "OP", 505, 504, "d|filmboxTypeID"
}
"#,
        )
        .expect("parse standard animation");
        let skeleton = Skeleton {
            bones: vec![Bone {
                name: "Spine".to_owned(),
                parent_index: None,
                local_bind_transform: Transform::default(),
                inverse_bind_matrix: Mat4::IDENTITY,
            }],
        };
        let models = vec![ModelRecord {
            id: 301,
            name: "Spine".to_owned(),
            transform: Transform::default(),
            static_transform: ModelStaticTransform::default(),
            parent_id: None,
        }];
        let clips = extract_curve_animations(&document, &skeleton, &models);
        assert_eq!(clips.len(), 1);
        assert_eq!(clips[0].name, "Wave");
        let pose = clips[0].sample_pose(&skeleton, 0.5);
        assert!((pose[0].position.x - 0.75).abs() < 1.0e-4);
        assert!((pose[0].position.y).abs() < 1.0e-6);
        assert!((pose[0].position.z).abs() < 1.0e-6);
    }
}
