//! Wavefront `.obj` loading for NUTSSTUDIO 3D assets.
//!
//! The parser is intentionally small and dependency-free: it reads `v`, `vt`,
//! `vn` and `f` statements, supports every common face-corner spelling
//! (`v`, `v/vt`, `v//vn`, `v/vt/vn`), positive and negative indices, and fan
//! triangulates arbitrary convex polygons. Faces without normals receive flat
//! face normals computed from the triangle's cross product.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use glam::{Vec2, Vec3};
use thiserror::Error;

/// One vertex of a loaded mesh.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshVertex {
    pub position: Vec3,
    pub normal: Vec3,
    /// Tangent-space X axis aligned with increasing U.
    pub tangent: Vec3,
    pub uv: Vec2,
}

/// Indexed triangle mesh loaded from a Wavefront `.obj` file.
#[derive(Debug, Clone, PartialEq)]
pub struct MeshAsset {
    /// Unique vertices referenced by [`Self::indices`].
    pub vertices: Vec<MeshVertex>,
    /// Triangle indices into [`Self::vertices`].
    pub indices: Vec<u32>,
    /// Minimum corner of the local-space bounds.
    pub aabb_min: Vec3,
    /// Maximum corner of the local-space bounds.
    pub aabb_max: Vec3,
}

impl MeshAsset {
    /// Number of unique vertices.
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    /// Number of triangles.
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Local-space bounds size along each axis.
    pub fn aabb_size(&self) -> Vec3 {
        self.aabb_max - self.aabb_min
    }

    /// Parse an OBJ file from memory.
    pub fn load_obj_from_str(source: &str) -> Result<Self, MeshError> {
        let mut positions: Vec<Vec3> = Vec::new();
        let mut texcoords: Vec<Vec2> = Vec::new();
        let mut normals: Vec<Vec3> = Vec::new();
        let mut vertices: Vec<MeshVertex> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
        let mut vertex_cache: HashMap<(usize, usize, usize), u32> = HashMap::new();

        for (index, raw_line) in source.lines().enumerate() {
            let line_number = index + 1;
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }

            let mut parts = line.split_whitespace();
            let Some(keyword) = parts.next() else {
                continue;
            };

            match keyword {
                "v" => positions.push(parse_position(&mut parts, line_number)?),
                "vt" => {
                    let u = parse_float(parts.next(), line_number, "texture u")?;
                    let v = parse_float(parts.next(), line_number, "texture v")?;
                    // OBJ V points up; flip it for top-left image coordinates.
                    texcoords.push(Vec2::new(u, 1.0 - v));
                }
                "vn" => normals.push(parse_position(&mut parts, line_number)?.normalize_or_zero()),
                "f" => {
                    let corners = parts
                        .map(|token| {
                            parse_face_corner(
                                token,
                                positions.len(),
                                texcoords.len(),
                                normals.len(),
                                line_number,
                            )
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    if corners.len() < 3 {
                        return Err(MeshError::Parse {
                            line: line_number,
                            message: "a face needs at least three vertices".to_owned(),
                        });
                    }

                    // Fan triangulation handles triangles, quads and convex n-gons.
                    for window in 1..corners.len() - 1 {
                        push_triangle(
                            &corners[0],
                            &corners[window],
                            &corners[window + 1],
                            &positions,
                            &texcoords,
                            &normals,
                            &mut vertices,
                            &mut indices,
                            &mut vertex_cache,
                        );
                    }
                }
                // Groups, materials, smoothing groups and curves are not needed.
                _ => {}
            }
        }

        if positions.is_empty() {
            return Err(MeshError::NoPositions);
        }
        if indices.is_empty() {
            return Err(MeshError::NoFaces);
        }

        let mut aabb_min = Vec3::splat(f32::INFINITY);
        let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
        for position in &positions {
            aabb_min = aabb_min.min(*position);
            aabb_max = aabb_max.max(*position);
        }
        if !aabb_min.is_finite() || !aabb_max.is_finite() {
            return Err(MeshError::Parse {
                line: 0,
                message: "mesh bounds are not finite".to_owned(),
            });
        }

        Ok(Self {
            vertices,
            indices,
            aabb_min,
            aabb_max,
        })
    }

    /// Load an OBJ file from disk.
    pub fn load_obj_from_file(path: &Path) -> Result<Self, MeshError> {
        let source = fs::read_to_string(path)?;
        Self::load_obj_from_str(&source)
    }

    /// Load an OBJ or static FBX mesh from disk.
    pub fn load_from_file(path: &Path) -> Result<Self, MeshError> {
        let extension = path
            .extension()
            .and_then(|value| value.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        match extension.as_str() {
            "fbx" => crate::fbx::load_static_mesh(path)
                .map_err(|error| MeshError::Fbx(error.to_string())),
            "gltf" | "glb" => Self::load_gltf_from_file(path),
            // `.nutmesh` is NUTSSTUDIO's interchange name for static polygon
            // meshes; the OBJ parser accepts both text exports and converted
            // third-party geometry.
            "nutmesh" => Self::load_obj_from_file(path),
            _ => Self::load_obj_from_file(path),
        }
    }

    /// Load a glTF 2.0 (`.gltf`/`.glb`) static mesh without external crates.
    pub fn load_gltf_from_file(path: &Path) -> Result<Self, MeshError> {
        let bytes = fs::read(path)?;
        let (document, binary_chunk) = if bytes.starts_with(b"glTF") {
            parse_glb(&bytes)?
        } else {
            let document: serde_json::Value = serde_json::from_slice(&bytes)
                .map_err(|error| MeshError::Gltf(format!("invalid JSON: {error}")))?;
            (document, None)
        };
        Self::load_gltf_document(path, &document, binary_chunk.as_deref())
    }

    fn load_gltf_document(
        path: &Path,
        document: &serde_json::Value,
        binary_chunk: Option<&[u8]>,
    ) -> Result<Self, MeshError> {
        let buffers = load_gltf_buffers(path, document, binary_chunk)?;
        let mut builder = GltfMeshBuilder::default();
        let meshes = document
            .get("meshes")
            .and_then(|value| value.as_array())
            .into_iter()
            .flatten();
        for mesh in meshes {
            let primitives = mesh
                .get("primitives")
                .and_then(|value| value.as_array())
                .into_iter()
                .flatten();
            for primitive in primitives {
                builder.append_primitive(document, &buffers, primitive)?;
            }
        }

        if builder.vertices.is_empty() {
            return Err(MeshError::NoPositions);
        }
        builder.finish()
    }
}

/// Errors produced while reading OBJ meshes.
#[derive(Debug, Error)]
pub enum MeshError {
    #[error("mesh I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid OBJ at line {line}: {message}")]
    Parse { line: usize, message: String },
    #[error("mesh has no vertex positions")]
    NoPositions,
    #[error("mesh has no faces")]
    NoFaces,
    #[error("invalid FBX: {0}")]
    Fbx(String),
    #[error("invalid glTF: {0}")]
    Gltf(String),
}

/// Accumulates every triangle primitive from a glTF document.
#[derive(Default)]
struct GltfMeshBuilder {
    vertices: Vec<MeshVertex>,
    indices: Vec<u32>,
}

impl GltfMeshBuilder {
    fn append_primitive(
        &mut self,
        document: &serde_json::Value,
        buffers: &[Option<Vec<u8>>],
        primitive: &serde_json::Value,
    ) -> Result<(), MeshError> {
        if primitive
            .get("mode")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(4)
            != 4
        {
            return Ok(());
        }
        let attributes = primitive
            .get("attributes")
            .and_then(serde_json::Value::as_object)
            .ok_or_else(|| MeshError::Gltf("primitive without attributes".to_owned()))?;
        let position_index = attributes
            .get("POSITION")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| MeshError::Gltf("primitive without POSITION".to_owned()))?;
        let positions = read_gltf_vec3(document, buffers, position_index)?;
        let normals = match attributes.get("NORMAL").and_then(serde_json::Value::as_u64) {
            Some(index) => read_gltf_vec3(document, buffers, index)?,
            None => Vec::new(),
        };
        let uvs = match attributes
            .get("TEXCOORD_0")
            .and_then(serde_json::Value::as_u64)
        {
            Some(index) => read_gltf_vec2(document, buffers, index)?,
            None => Vec::new(),
        };

        let base = self.vertices.len() as u32;
        for (index, position) in positions.iter().enumerate() {
            self.vertices.push(MeshVertex {
                position: *position,
                normal: normals.get(index).copied().unwrap_or(Vec3::ZERO),
                tangent: Vec3::X,
                uv: uvs.get(index).copied().unwrap_or(Vec2::ZERO),
            });
        }

        let indices = match primitive.get("indices").and_then(serde_json::Value::as_u64) {
            Some(index) => read_gltf_indices(document, buffers, index)?,
            None => (0..positions.len() as u32).collect(),
        };
        for index in indices {
            if index as usize >= positions.len() {
                return Err(MeshError::Gltf(format!(
                    "index {index} is outside {} position vertices",
                    positions.len()
                )));
            }
            self.indices.push(base + index);
        }
        Ok(())
    }

    fn finish(mut self) -> Result<MeshAsset, MeshError> {
        self.indices.truncate(self.indices.len() / 3 * 3);
        if self.indices.is_empty() {
            return Err(MeshError::NoFaces);
        }

        // glTF primitives may omit NORMAL. Accumulate triangle normals so the
        // fallback shading normals follow the surface instead of a single axis.
        let mut accumulated = vec![Vec3::ZERO; self.vertices.len()];
        for triangle in self.indices.chunks_exact(3) {
            let Some(a) = self.vertices.get(triangle[0] as usize) else {
                continue;
            };
            let Some(b) = self.vertices.get(triangle[1] as usize) else {
                continue;
            };
            let Some(c) = self.vertices.get(triangle[2] as usize) else {
                continue;
            };
            let normal = (b.position - a.position).cross(c.position - a.position);
            if normal.length_squared() > 1.0e-12 {
                for index in triangle {
                    if let Some(value) = accumulated.get_mut(*index as usize) {
                        *value += normal;
                    }
                }
            }
        }
        for (index, vertex) in self.vertices.iter_mut().enumerate() {
            if vertex.normal.length_squared() < 1.0e-12 {
                vertex.normal = accumulated[index].normalize_or(Vec3::Y);
            } else {
                vertex.normal = vertex.normal.normalize_or(Vec3::Y);
            }
        }

        let mut aabb_min = Vec3::splat(f32::INFINITY);
        let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
        for vertex in &self.vertices {
            aabb_min = aabb_min.min(vertex.position);
            aabb_max = aabb_max.max(vertex.position);
        }
        if !aabb_min.is_finite() || !aabb_max.is_finite() {
            return Err(MeshError::Gltf("mesh bounds are not finite".to_owned()));
        }

        Ok(MeshAsset {
            vertices: self.vertices,
            indices: self.indices,
            aabb_min,
            aabb_max,
        })
    }
}

/// Parse a binary glTF container into its JSON document and BIN chunk.
fn parse_glb(bytes: &[u8]) -> Result<(serde_json::Value, Option<Vec<u8>>), MeshError> {
    if bytes.len() < 12 {
        return Err(MeshError::Gltf("GLB header is too short".to_owned()));
    }
    let mut offset = 12usize;
    let mut document = None;
    let mut binary = None;
    while offset + 8 <= bytes.len() {
        let length = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
        let kind = u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().unwrap());
        let start = offset + 8;
        let end = start
            .checked_add(length)
            .filter(|end| *end <= bytes.len())
            .ok_or_else(|| MeshError::Gltf("GLB chunk exceeds file size".to_owned()))?;
        if kind == 0x4E4F_534A {
            document = Some(
                serde_json::from_slice(&bytes[start..end])
                    .map_err(|error| MeshError::Gltf(format!("invalid GLB JSON: {error}")))?,
            );
        } else if kind == 0x004E_4942 {
            binary = Some(bytes[start..end].to_vec());
        }
        offset = end;
    }
    let document = document.ok_or_else(|| MeshError::Gltf("GLB has no JSON chunk".to_owned()))?;
    Ok((document, binary))
}

/// Resolve external/data-URI buffers or the GLB binary chunk.
fn load_gltf_buffers(
    path: &Path,
    document: &serde_json::Value,
    binary_chunk: Option<&[u8]>,
) -> Result<Vec<Option<Vec<u8>>>, MeshError> {
    let base = path.parent().unwrap_or_else(|| Path::new("."));
    let mut buffers = Vec::new();
    if let Some(definitions) = document
        .get("buffers")
        .and_then(serde_json::Value::as_array)
    {
        for (index, definition) in definitions.iter().enumerate() {
            let loaded = match definition.get("uri").and_then(serde_json::Value::as_str) {
                Some(uri) if uri.starts_with("data:") => {
                    let payload = uri
                        .split_once(',')
                        .map(|(_, payload)| payload)
                        .ok_or_else(|| MeshError::Gltf("malformed data URI".to_owned()))?;
                    Some(decode_base64(payload)?)
                }
                Some(uri) => Some(fs::read(base.join(uri))?),
                None if index == 0 => binary_chunk.map(<[u8]>::to_vec),
                None => None,
            };
            buffers.push(loaded);
        }
    }
    Ok(buffers)
}

/// Shared accessor resolution returning (buffer, base offset, stride, count,
/// component type, component count).
fn gltf_accessor_layout<'a>(
    document: &serde_json::Value,
    buffers: &'a [Option<Vec<u8>>],
    index: u64,
) -> Result<(&'a [u8], usize, usize, usize, u64, usize), MeshError> {
    let accessor = document
        .get("accessors")
        .and_then(serde_json::Value::as_array)
        .and_then(|accessors| accessors.get(index as usize))
        .ok_or_else(|| MeshError::Gltf(format!("missing accessor {index}")))?;
    let view_index = accessor
        .get("bufferView")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| MeshError::Gltf(format!("accessor {index} has no bufferView")))?;
    let view = document
        .get("bufferViews")
        .and_then(serde_json::Value::as_array)
        .and_then(|views| views.get(view_index as usize))
        .ok_or_else(|| MeshError::Gltf(format!("missing bufferView {view_index}")))?;
    let buffer_index = view
        .get("buffer")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| MeshError::Gltf(format!("bufferView {view_index} has no buffer")))?;
    let buffer = buffers
        .get(buffer_index as usize)
        .and_then(Option::as_ref)
        .ok_or_else(|| MeshError::Gltf(format!("missing buffer {buffer_index}")))?;
    let count = accessor
        .get("count")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| MeshError::Gltf(format!("accessor {index} has no count")))?
        as usize;
    let component_type = accessor
        .get("componentType")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| MeshError::Gltf(format!("accessor {index} has no componentType")))?;
    let type_name = accessor
        .get("type")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| MeshError::Gltf(format!("accessor {index} has no type")))?;
    let components = match type_name {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        other => {
            return Err(MeshError::Gltf(format!(
                "unsupported accessor type {other}"
            )))
        }
    };
    let component_size = match component_type {
        5120 | 5121 => 1,
        5122 | 5123 => 2,
        5125 | 5126 => 4,
        other => {
            return Err(MeshError::Gltf(format!(
                "unsupported component type {other}"
            )))
        }
    };
    let view_offset = view
        .get("byteOffset")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0) as usize;
    let accessor_offset = accessor
        .get("byteOffset")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0) as usize;
    let stride = view
        .get("byteStride")
        .and_then(serde_json::Value::as_u64)
        .map(|value| value as usize)
        .filter(|value| *value > 0)
        .unwrap_or(component_size * components);
    Ok((
        buffer,
        view_offset + accessor_offset,
        stride,
        count,
        component_type,
        components,
    ))
}

fn read_gltf_f32(buffer: &[u8], offset: usize) -> Result<f32, MeshError> {
    let bytes = buffer
        .get(offset..offset + 4)
        .ok_or_else(|| MeshError::Gltf("accessor exceeds its buffer".to_owned()))?;
    Ok(f32::from_le_bytes(bytes.try_into().unwrap()))
}

fn read_gltf_vec3(
    document: &serde_json::Value,
    buffers: &[Option<Vec<u8>>],
    index: u64,
) -> Result<Vec<Vec3>, MeshError> {
    let (buffer, base, stride, count, component_type, components) =
        gltf_accessor_layout(document, buffers, index)?;
    if component_type != 5126 || components < 3 {
        return Err(MeshError::Gltf(
            "POSITION/NORMAL accessors must be VEC3 float".to_owned(),
        ));
    }
    let mut values = Vec::with_capacity(count);
    for item in 0..count {
        let start = base + item * stride;
        values.push(Vec3::new(
            read_gltf_f32(buffer, start)?,
            read_gltf_f32(buffer, start + 4)?,
            read_gltf_f32(buffer, start + 8)?,
        ));
    }
    Ok(values)
}

fn read_gltf_vec2(
    document: &serde_json::Value,
    buffers: &[Option<Vec<u8>>],
    index: u64,
) -> Result<Vec<Vec2>, MeshError> {
    let (buffer, base, stride, count, component_type, components) =
        gltf_accessor_layout(document, buffers, index)?;
    if component_type != 5126 || components < 2 {
        return Err(MeshError::Gltf(
            "TEXCOORD_0 accessor must be VEC2 float".to_owned(),
        ));
    }
    let mut values = Vec::with_capacity(count);
    for item in 0..count {
        let start = base + item * stride;
        values.push(Vec2::new(
            read_gltf_f32(buffer, start)?,
            1.0 - read_gltf_f32(buffer, start + 4)?,
        ));
    }
    Ok(values)
}

fn read_gltf_indices(
    document: &serde_json::Value,
    buffers: &[Option<Vec<u8>>],
    index: u64,
) -> Result<Vec<u32>, MeshError> {
    let (buffer, base, stride, count, component_type, components) =
        gltf_accessor_layout(document, buffers, index)?;
    if components != 1 {
        return Err(MeshError::Gltf("index accessor must be SCALAR".to_owned()));
    }
    let mut values = Vec::with_capacity(count);
    for item in 0..count {
        let start = base + item * stride;
        let value = match component_type {
            5121 => *buffer
                .get(start)
                .ok_or_else(|| MeshError::Gltf("index exceeds buffer".to_owned()))?
                as u32,
            5123 => {
                let bytes = buffer
                    .get(start..start + 2)
                    .ok_or_else(|| MeshError::Gltf("index exceeds buffer".to_owned()))?;
                u16::from_le_bytes(bytes.try_into().unwrap()) as u32
            }
            5125 => {
                let bytes = buffer
                    .get(start..start + 4)
                    .ok_or_else(|| MeshError::Gltf("index exceeds buffer".to_owned()))?;
                u32::from_le_bytes(bytes.try_into().unwrap())
            }
            _ => {
                return Err(MeshError::Gltf(
                    "index accessor must use u8, u16 or u32".to_owned(),
                ))
            }
        };
        values.push(value);
    }
    Ok(values)
}

/// Decode the base64 payload used by embedded glTF buffers.
fn decode_base64(input: &str) -> Result<Vec<u8>, MeshError> {
    let mut output = Vec::with_capacity(input.len() * 3 / 4);
    let mut accumulator = 0u32;
    let mut bits = 0u32;
    for byte in input.bytes() {
        if byte == b'=' || byte.is_ascii_whitespace() {
            continue;
        }
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return Err(MeshError::Gltf("invalid base64 data URI".to_owned())),
        } as u32;
        accumulator = (accumulator << 6) | value;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            output.push((accumulator >> bits) as u8);
            accumulator &= (1u32 << bits).wrapping_sub(1);
        }
    }
    Ok(output)
}

/// One resolved face corner.
#[derive(Debug, Clone, Copy)]
struct FaceCorner {
    position: usize,
    uv: Option<usize>,
    normal: Option<usize>,
}

fn parse_position<'a>(
    parts: &mut impl Iterator<Item = &'a str>,
    line: usize,
) -> Result<Vec3, MeshError> {
    Ok(Vec3::new(
        parse_float(parts.next(), line, "x")?,
        parse_float(parts.next(), line, "y")?,
        parse_float(parts.next(), line, "z")?,
    ))
}

fn parse_float(token: Option<&str>, line: usize, label: &str) -> Result<f32, MeshError> {
    let token = token.ok_or_else(|| MeshError::Parse {
        line,
        message: format!("missing {label} component"),
    })?;
    let value = token.parse::<f32>().map_err(|_| MeshError::Parse {
        line,
        message: format!("invalid {label} value '{token}'"),
    })?;
    if !value.is_finite() {
        return Err(MeshError::Parse {
            line,
            message: format!("{label} value '{token}' is not finite"),
        });
    }
    Ok(value)
}

fn parse_face_corner(
    token: &str,
    position_count: usize,
    uv_count: usize,
    normal_count: usize,
    line: usize,
) -> Result<FaceCorner, MeshError> {
    let mut fields = token.split('/');
    let position = resolve_index(fields.next(), position_count, line, "position")?;
    let uv = match fields.next().filter(|field| !field.is_empty()) {
        Some(field) => Some(resolve_index(Some(field), uv_count, line, "texture")?),
        None => None,
    };
    let normal = match fields.next().filter(|field| !field.is_empty()) {
        Some(field) => Some(resolve_index(Some(field), normal_count, line, "normal")?),
        None => None,
    };

    Ok(FaceCorner {
        position,
        uv,
        normal,
    })
}

/// Resolve a 1-based or negative OBJ index into a 0-based index.
fn resolve_index(
    token: Option<&str>,
    count: usize,
    line: usize,
    label: &str,
) -> Result<usize, MeshError> {
    let token = token.ok_or_else(|| MeshError::Parse {
        line,
        message: format!("missing {label} index"),
    })?;
    let value = token.parse::<i64>().map_err(|_| MeshError::Parse {
        line,
        message: format!("invalid {label} index '{token}'"),
    })?;
    if value == 0 {
        return Err(MeshError::Parse {
            line,
            message: format!("{label} index 0 is not valid in OBJ"),
        });
    }

    let resolved = if value > 0 {
        value - 1
    } else {
        count as i64 + value
    };
    if resolved < 0 || resolved >= count as i64 {
        return Err(MeshError::Parse {
            line,
            message: format!("{label} index '{token}' is out of range"),
        });
    }
    Ok(resolved as usize)
}

/// Append one triangle, deduplicating explicit-normal corners and flat-shading
/// triangles that are missing normals.
#[allow(clippy::too_many_arguments)]
fn push_triangle(
    a: &FaceCorner,
    b: &FaceCorner,
    c: &FaceCorner,
    positions: &[Vec3],
    texcoords: &[Vec2],
    normals: &[Vec3],
    vertices: &mut Vec<MeshVertex>,
    indices: &mut Vec<u32>,
    vertex_cache: &mut HashMap<(usize, usize, usize), u32>,
) {
    let corners = [a, b, c];
    let p0 = positions[a.position];
    let p1 = positions[b.position];
    let p2 = positions[c.position];
    let face_normal = (p1 - p0).cross(p2 - p0).normalize_or_zero();
    let face_normal = if face_normal.length_squared() < 0.5 {
        Vec3::Y
    } else {
        face_normal
    };

    let triangle_uvs = corners.map(|corner| {
        corner
            .uv
            .and_then(|index| texcoords.get(index).copied())
            .unwrap_or(Vec2::ZERO)
    });
    let triangle_tangent = triangle_tangent(
        p0,
        p1,
        p2,
        triangle_uvs[0],
        triangle_uvs[1],
        triangle_uvs[2],
    );

    let shared = corners.iter().all(|corner| corner.normal.is_some());
    if shared {
        for corner in corners {
            let normal_index = corner.normal.unwrap_or(0);
            let uv_index = corner.uv.unwrap_or(usize::MAX);
            let key = (corner.position, uv_index, normal_index);
            let index = *vertex_cache.entry(key).or_insert_with(|| {
                let normal = normals
                    .get(normal_index)
                    .copied()
                    .unwrap_or(Vec3::Y)
                    .normalize_or_zero();
                let normal = if normal.length_squared() < 0.5 {
                    face_normal
                } else {
                    normal
                };
                vertices.push(MeshVertex {
                    position: positions[corner.position],
                    normal,
                    tangent: orthogonal_tangent(triangle_tangent, normal),
                    uv: corner.uv.map(|uv| texcoords[uv]).unwrap_or(Vec2::ZERO),
                });
                (vertices.len() - 1) as u32
            });
            indices.push(index);
        }
    } else {
        for corner in corners {
            vertices.push(MeshVertex {
                position: positions[corner.position],
                normal: face_normal,
                tangent: orthogonal_tangent(triangle_tangent, face_normal),
                uv: corner.uv.map(|uv| texcoords[uv]).unwrap_or(Vec2::ZERO),
            });
            indices.push((vertices.len() - 1) as u32);
        }
    }
}

/// Per-triangle tangent from position and UV edge deltas.
fn triangle_tangent(p0: Vec3, p1: Vec3, p2: Vec3, uv0: Vec2, uv1: Vec2, uv2: Vec2) -> Vec3 {
    let edge1 = p1 - p0;
    let edge2 = p2 - p0;
    let delta_uv1 = uv1 - uv0;
    let delta_uv2 = uv2 - uv0;
    let determinant = delta_uv1.x * delta_uv2.y - delta_uv2.x * delta_uv1.y;
    if determinant.abs() <= 1.0e-8 {
        Vec3::ZERO
    } else {
        (edge1 * delta_uv2.y - edge2 * delta_uv1.y) / determinant
    }
}

/// Gram-Schmidt tangent orthogonalization with a deterministic fallback for
/// degenerate UVs or zero-length tangents.
fn orthogonal_tangent(tangent: Vec3, normal: Vec3) -> Vec3 {
    let normal = normal.normalize_or(Vec3::Y);
    let projected = tangent - normal * normal.dot(tangent);
    projected
        .try_normalize()
        .unwrap_or_else(|| fallback_tangent(normal))
}

fn fallback_tangent(normal: Vec3) -> Vec3 {
    let hint = if normal.y.abs() < 0.9 {
        Vec3::Y
    } else {
        Vec3::X
    };
    normal.cross(hint).try_normalize().unwrap_or(Vec3::X)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CUBE_OBJ: &str = "\
# a unit quad facing +Y
v -0.5 0.0 -0.5
v 0.5 0.0 -0.5
v 0.5 0.0 0.5
v -0.5 0.0 0.5
vt 0.0 0.0
vt 1.0 0.0
vt 1.0 1.0
vt 0.0 1.0
vn 0.0 1.0 0.0
f 1/1/1 2/2/1 3/3/1 4/4/1
";

    #[test]
    fn parses_quads_into_triangles_with_uvs_and_normals() {
        let mesh = MeshAsset::load_obj_from_str(CUBE_OBJ).expect("parse quad");
        assert_eq!(mesh.vertex_count(), 4);
        assert_eq!(mesh.triangle_count(), 2);
        assert_eq!(mesh.indices, vec![0, 1, 2, 0, 2, 3]);
        assert_eq!(mesh.aabb_min, Vec3::new(-0.5, 0.0, -0.5));
        assert_eq!(mesh.aabb_max, Vec3::new(0.5, 0.0, 0.5));

        // V is flipped from OBJ's bottom-left origin to top-left image space.
        assert_eq!(mesh.vertices[0].uv, Vec2::new(0.0, 1.0));
        assert_eq!(mesh.vertices[1].uv, Vec2::new(1.0, 1.0));
        assert!((mesh.vertices[0].normal - Vec3::Y).length() < 1.0e-6);
        for vertex in &mesh.vertices {
            assert!(
                (vertex.tangent.length() - 1.0).abs() < 1.0e-5,
                "tangent must be unit length, got {}",
                vertex.tangent
            );
            assert!(
                vertex.tangent.dot(vertex.normal).abs() < 1.0e-5,
                "tangent must be orthogonal to the normal"
            );
            assert!(vertex.tangent.is_finite());
        }
    }

    #[test]
    fn supports_face_corner_spellings_and_negative_indices() {
        let obj = "\
v 0 0 0
v 1 0 0
v 0 1 0
vt 0 0
vt 1 0
vt 0 1
vn 0 0 1
f -3/-3/-1 -2/-2/-1 -1/-1/-1
";
        let mesh = MeshAsset::load_obj_from_str(obj).expect("negative indices");
        assert_eq!(mesh.triangle_count(), 1);
        assert_eq!(mesh.vertices[0].position, Vec3::ZERO);
        assert_eq!(mesh.vertices[1].position, Vec3::X);
        assert_eq!(mesh.vertices[2].position, Vec3::Y);
        assert!((mesh.vertices[0].normal - Vec3::Z).length() < 1.0e-6);

        let no_uv = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nf 1//1 2//1 3//1\n";
        let mesh = MeshAsset::load_obj_from_str(no_uv).expect("v//vn");
        assert_eq!(mesh.vertex_count(), 3);
        assert_eq!(mesh.vertices[0].uv, Vec2::ZERO);
        for vertex in &mesh.vertices {
            assert!(vertex.tangent.is_finite());
            assert!((vertex.tangent.length() - 1.0).abs() < 1.0e-5);
            assert!(vertex.tangent.dot(vertex.normal).abs() < 1.0e-5);
        }

        let v_only = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
        let mesh = MeshAsset::load_obj_from_str(v_only).expect("v only");
        assert_eq!(mesh.triangle_count(), 1);
    }

    #[test]
    fn fan_triangulates_convex_polygons() {
        let obj = "\
v 0 0 0
v 1 0 0
v 2 1 0
v 1 2 0
v 0 2 0
f 1 2 3 4 5
";
        let mesh = MeshAsset::load_obj_from_str(obj).expect("pentagon");
        assert_eq!(mesh.triangle_count(), 3);
        assert_eq!(mesh.indices.len(), 9);
    }

    #[test]
    fn missing_normals_receive_flat_face_normals() {
        let obj = "\
v 0 0 0
v 1 0 0
v 0 1 0
v 0 0 1
f 1 2 3
f 1 4 2
";
        let mesh = MeshAsset::load_obj_from_str(obj).expect("no normals");
        assert_eq!(mesh.triangle_count(), 2);
        assert_eq!(mesh.vertex_count(), 6);
        for vertex in &mesh.vertices {
            assert!(
                (vertex.normal.length() - 1.0).abs() < 1.0e-5,
                "flat normals must be unit length"
            );
        }
        assert!((mesh.vertices[0].normal - Vec3::Z).length() < 1.0e-6);
        assert!((mesh.vertices[3].normal - Vec3::Y).length() < 1.0e-6);
    }

    #[test]
    fn rejects_empty_and_invalid_meshes() {
        assert!(matches!(
            MeshAsset::load_obj_from_str(""),
            Err(MeshError::NoPositions)
        ));
        assert!(matches!(
            MeshAsset::load_obj_from_str("v 0 0 0\nv 1 0 0\nv 0 1 0\n"),
            Err(MeshError::NoFaces)
        ));
        assert!(MeshAsset::load_obj_from_str("v 0 0 0\nf 1 2 3\n").is_err());
        assert!(MeshAsset::load_obj_from_str("v 0 0 nope\n").is_err());
    }

    #[test]
    fn loads_gltf_external_buffers_and_triangles() {
        let directory = std::env::temp_dir().join(format!(
            "nutstudio_gltf_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or_default()
        ));
        fs::create_dir_all(&directory).expect("create temp gltf folder");
        let mut buffer = Vec::new();
        for value in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            buffer.extend_from_slice(&value.to_le_bytes());
        }
        for index in [0u16, 1, 2] {
            buffer.extend_from_slice(&index.to_le_bytes());
        }
        fs::write(directory.join("triangle.bin"), &buffer).expect("write gltf buffer");
        let document = format!(
            r#"{{
                "asset": {{ "version": "2.0" }},
                "buffers": [{{ "byteLength": {}, "uri": "triangle.bin" }}],
                "bufferViews": [
                    {{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }},
                    {{ "buffer": 0, "byteOffset": 36, "byteLength": 6 }}
                ],
                "accessors": [
                    {{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }},
                    {{ "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }}
                ],
                "meshes": [{{
                    "primitives": [{{
                        "attributes": {{ "POSITION": 0 }},
                        "indices": 1
                    }}]
                }}]
            }}"#,
            buffer.len()
        );
        let path = directory.join("triangle.gltf");
        fs::write(&path, document).expect("write gltf document");

        let mesh = MeshAsset::load_gltf_from_file(&path).expect("load gltf");
        assert_eq!(mesh.triangle_count(), 1);
        assert_eq!(mesh.vertices[0].position, Vec3::ZERO);
        assert_eq!(mesh.vertices[1].position, Vec3::X);
        assert_eq!(mesh.vertices[2].position, Vec3::Y);
        assert!(mesh.vertices[0].normal.z > 0.99);

        fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn loads_the_starter_models_from_disk() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("assets/models");
        for name in ["spaceship.obj", "crystal_gem.obj", "torus_ring.obj"] {
            let mesh = MeshAsset::load_obj_from_file(&root.join(name))
                .unwrap_or_else(|error| panic!("failed to load {name}: {error}"));
            assert!(
                mesh.vertex_count() >= 12,
                "{name} should have enough vertices"
            );
            assert!(
                mesh.triangle_count() >= 12,
                "{name} should have enough triangles"
            );
            assert!(mesh.aabb_min.is_finite() && mesh.aabb_max.is_finite());
            assert!(mesh.aabb_size().length() > 0.1);
            assert!(mesh
                .vertices
                .iter()
                .all(|vertex| (vertex.normal.length() - 1.0).abs() < 1.0e-3));
            assert!(
                mesh.vertices.iter().any(|vertex| vertex.uv != Vec2::ZERO),
                "{name} should carry UV coordinates"
            );
        }

        let torus = MeshAsset::load_obj_from_file(&root.join("torus_ring.obj")).expect("torus");
        assert_eq!(torus.triangle_count(), 384, "16x12 torus topology");
    }
}
