//! Exact triangle geometry used by `ColliderShape::Mesh` physics and previews.
//!
//! Primitive and imported meshes share this representation so collision,
//! raycasts and the editor wireframe all operate on the same vertices,
//! triangles, normals and deduplicated edges.

use std::collections::BTreeSet;

use glam::Vec3;

use crate::mesh::MeshAsset;
use crate::picking::Ray;
use crate::scene::PrimitiveKind;

/// One resolved mesh-collider triangle set in the entity's local space.
#[derive(Debug, Clone)]
pub struct MeshColliderGeometry {
    pub vertices: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
    /// Undirected index pairs, sorted so each wireframe edge is drawn once.
    pub unique_edges: Vec<[u32; 2]>,
    pub local_aabb_min: Vec3,
    pub local_aabb_max: Vec3,
}

impl MeshColliderGeometry {
    /// Convert an imported mesh asset (OBJ/FBX/glTF) into collider geometry.
    pub fn from_mesh_asset(mesh: &MeshAsset) -> Self {
        let vertices: Vec<Vec3> = mesh.vertices.iter().map(|vertex| vertex.position).collect();
        let normals: Vec<Vec3> = mesh
            .vertices
            .iter()
            .map(|vertex| vertex.normal.normalize_or(Vec3::Y))
            .collect();
        let triangles = mesh
            .indices
            .chunks_exact(3)
            .filter(|indices| {
                indices
                    .iter()
                    .all(|index| (*index as usize) < vertices.len())
            })
            .map(|indices| [indices[0], indices[1], indices[2]])
            .collect();
        Self::from_parts(vertices, normals, triangles)
    }

    /// Build the exact collider geometry for a built-in primitive.
    pub fn for_primitive(primitive: PrimitiveKind) -> Option<Self> {
        match primitive {
            PrimitiveKind::Cube => Some(Self::cube()),
            PrimitiveKind::Plane => Some(Self::plane()),
            PrimitiveKind::SpriteQuad => Some(Self::sprite_quad()),
        }
    }

    /// Number of collision triangles.
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    /// Local positions of one triangle, rejecting out-of-range indices.
    pub fn triangle_positions(&self, triangle: &[u32; 3]) -> Option<[Vec3; 3]> {
        Some([
            *self.vertices.get(triangle[0] as usize)?,
            *self.vertices.get(triangle[1] as usize)?,
            *self.vertices.get(triangle[2] as usize)?,
        ])
    }

    /// Outward normal for one triangle, using authored vertex normals to keep
    /// quads authored clockwise (such as the primitive plane) facing outward.
    pub fn triangle_normal(&self, triangle: &[u32; 3]) -> Option<Vec3> {
        let [a, b, c] = self.triangle_positions(triangle)?;
        let mut normal = (b - a).cross(c - a).normalize_or(Vec3::Y);
        let authored = self
            .normals
            .get(triangle[0] as usize)
            .copied()
            .unwrap_or(Vec3::Y);
        if authored.length_squared() > 1.0e-8 && authored.dot(normal) < 0.0 {
            normal = -normal;
        }
        Some(normal)
    }

    /// Closest point on the mesh plus its triangle normal and distance.
    pub fn closest_surface(&self, point: Vec3) -> Option<(Vec3, Vec3, f32)> {
        if self.triangles.is_empty() {
            return None;
        }
        let mut best: Option<(Vec3, Vec3, f32)> = None;
        for triangle in &self.triangles {
            let Some([a, b, c]) = self.triangle_positions(triangle) else {
                continue;
            };
            let closest = closest_point_on_triangle(point, a, b, c);
            let distance = point.distance(closest);
            if best
                .as_ref()
                .map(|(_, _, best_distance)| distance < *best_distance)
                .unwrap_or(true)
            {
                let normal = self.triangle_normal(triangle).unwrap_or(Vec3::Y);
                best = Some((closest, normal, distance));
            }
        }
        best
    }

    /// Local-space Möller-Trumbore raycast against every triangle.
    pub fn raycast_local(&self, ray: Ray) -> Option<(f32, Vec3, Vec3)> {
        if self.triangles.is_empty() {
            return None;
        }
        ray_aabb(ray, self.local_aabb_min, self.local_aabb_max, f32::INFINITY)?;
        let mut best: Option<(f32, Vec3, Vec3)> = None;
        for triangle in &self.triangles {
            let Some([a, b, c]) = self.triangle_positions(triangle) else {
                continue;
            };
            let Some(distance) = ray_triangle(ray, a, b, c) else {
                continue;
            };
            if best
                .as_ref()
                .map(|(best_distance, _, _)| distance < *best_distance)
                .unwrap_or(true)
            {
                let normal = self.triangle_normal(triangle).unwrap_or(Vec3::Y);
                best = Some((distance, ray.at(distance), normal));
            }
        }
        best
    }

    /// Sweep a sphere along a local-space ray against the triangle fronts.
    ///
    /// Each triangle is pushed out by `radius` along its outward normal and
    /// tested with Möller-Trumbore, which keeps sphere casts consistent with
    /// the exact raycast path without a separate collision mesh.
    pub fn sphere_cast_local(&self, ray: Ray, radius: f32) -> Option<(f32, Vec3, Vec3)> {
        if radius <= 0.0 {
            return self.raycast_local(ray);
        }
        if self.triangles.is_empty() {
            return None;
        }
        ray_aabb(
            ray,
            self.local_aabb_min - Vec3::splat(radius),
            self.local_aabb_max + Vec3::splat(radius),
            f32::INFINITY,
        )?;
        let mut best: Option<(f32, Vec3, Vec3)> = None;
        for triangle in &self.triangles {
            let Some([a, b, c]) = self.triangle_positions(triangle) else {
                continue;
            };
            let normal = self.triangle_normal(triangle).unwrap_or(Vec3::Y);
            let offset = normal * radius;
            let Some(distance) = ray_triangle(ray, a + offset, b + offset, c + offset) else {
                continue;
            };
            if best
                .as_ref()
                .map(|(best_distance, _, _)| distance < *best_distance)
                .unwrap_or(true)
            {
                best = Some((distance, ray.at(distance), normal));
            }
        }
        best
    }

    fn from_parts(vertices: Vec<Vec3>, normals: Vec<Vec3>, triangles: Vec<[u32; 3]>) -> Self {
        let mut edge_set = BTreeSet::new();
        for triangle in &triangles {
            for (left, right) in [
                (triangle[0], triangle[1]),
                (triangle[1], triangle[2]),
                (triangle[2], triangle[0]),
            ] {
                if left == right {
                    continue;
                }
                edge_set.insert([left.min(right), left.max(right)]);
            }
        }
        let unique_edges: Vec<[u32; 2]> = edge_set.into_iter().collect();

        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for vertex in &vertices {
            min = min.min(*vertex);
            max = max.max(*vertex);
        }
        if !min.is_finite() || !max.is_finite() {
            min = Vec3::ZERO;
            max = Vec3::ZERO;
        }

        Self {
            vertices,
            normals,
            triangles,
            unique_edges,
            local_aabb_min: min,
            local_aabb_max: max,
        }
    }

    fn cube() -> Self {
        let half = 0.5;
        let vertices = vec![
            Vec3::new(-half, -half, -half),
            Vec3::new(half, -half, -half),
            Vec3::new(half, half, -half),
            Vec3::new(-half, half, -half),
            Vec3::new(-half, -half, half),
            Vec3::new(half, -half, half),
            Vec3::new(half, half, half),
            Vec3::new(-half, half, half),
        ];
        let normals = vertices
            .iter()
            .map(|vertex| vertex.normalize_or(Vec3::Y))
            .collect();
        let triangles = vec![
            [4, 5, 6],
            [4, 6, 7],
            [1, 0, 3],
            [1, 3, 2],
            [5, 1, 2],
            [5, 2, 6],
            [0, 4, 7],
            [0, 7, 3],
            [7, 6, 2],
            [7, 2, 3],
            [0, 1, 5],
            [0, 5, 4],
        ];
        Self::from_parts(vertices, normals, triangles)
    }

    fn plane() -> Self {
        let vertices = vec![
            Vec3::new(-0.5, 0.0, -0.5),
            Vec3::new(0.5, 0.0, -0.5),
            Vec3::new(0.5, 0.0, 0.5),
            Vec3::new(-0.5, 0.0, 0.5),
        ];
        let normals = vec![Vec3::Y; 4];
        // Counter-clockwise from +Y so the plane's collision normal is up.
        let triangles = vec![[0, 2, 1], [0, 3, 2]];
        Self::from_parts(vertices, normals, triangles)
    }

    fn sprite_quad() -> Self {
        let vertices = vec![
            Vec3::new(-0.5, -0.5, 0.0),
            Vec3::new(0.5, -0.5, 0.0),
            Vec3::new(0.5, 0.5, 0.0),
            Vec3::new(-0.5, 0.5, 0.0),
        ];
        let normals = vec![Vec3::Z; 4];
        let triangles = vec![[0, 1, 2], [0, 2, 3]];
        Self::from_parts(vertices, normals, triangles)
    }
}

/// Closest point on a triangle; the same barycentric clamp used by terrain.
pub fn closest_point_on_triangle(point: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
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

/// Local-space ray/AABB test returning the entry parameter.
pub fn ray_aabb(ray: Ray, min: Vec3, max: Vec3, limit: f32) -> Option<f32> {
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
    if t_max < 0.0 || t_min > limit {
        return None;
    }
    Some(t_min)
}

/// Möller-Trumbore ray/triangle intersection.
pub fn ray_triangle(ray: Ray, a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cube_has_twelve_triangles_and_unique_edges() {
        let cube = MeshColliderGeometry::for_primitive(PrimitiveKind::Cube).expect("cube");
        assert_eq!(cube.triangles.len(), 12);
        assert_eq!(cube.unique_edges.len(), 18);
        assert_eq!(cube.local_aabb_min, Vec3::splat(-0.5));
        assert_eq!(cube.local_aabb_max, Vec3::splat(0.5));
    }

    #[test]
    fn plane_normal_points_up() {
        let plane = MeshColliderGeometry::for_primitive(PrimitiveKind::Plane).expect("plane");
        for triangle in &plane.triangles {
            assert!(plane.triangle_normal(triangle).unwrap().y > 0.99);
        }
        let hit = plane
            .raycast_local(Ray::new(Vec3::new(0.0, 5.0, 0.0), Vec3::NEG_Y))
            .expect("ray hits plane");
        assert!((hit.0 - 5.0).abs() < 1.0e-4);
        assert!(hit.2.y > 0.99);
    }
}
